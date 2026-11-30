"""Background worker process for geometry recognition and runs.

The GUI hands jobs to one separate Python process, so a long recognition or run never takes the interpreter lock away
from the window (it stays responsive) and a job can be stopped at any time by ending the process. The process is
started at the first job and kept for the next ones (it caches the last model mesh); it ends when the GUI closes.
Messages to the GUI: ('log', text), ('prog', fraction or None, i18n key, values), ('mesh', key, parts),
('ok', kind, payload, seconds), ('err', kind, (key, values) or None, traceback or None).
"""
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing.connection import Client, Listener

from .launch import log_dir

_FAMILY = 'AF_PIPE' if os.name == 'nt' else 'AF_UNIX'
_ENV_KEY = 'COOLTOOL_WORKER_KEY'
_START_TIMEOUT = 30.0


def worker_log_path():
    return os.path.join(log_dir(), f'worker_{os.getpid()}.log')


class WorkerClient:
    """GUI side: start / talk to / stop the worker process."""

    def __init__(self):
        self.proc = None
        self.conn = None
        self.kind = None          # job in progress

    def alive(self):
        return self.proc is not None and self.proc.poll() is None and self.conn is not None

    def _start(self):
        self.close()
        key = secrets.token_bytes(16)
        addr = (r'\\.\pipe\cooltool-%d-%s' % (os.getpid(), secrets.token_hex(6))) if os.name == 'nt' else None
        lst = Listener(addr, family=_FAMILY, authkey=key)
        is_compiled = bool(getattr(sys, 'frozen', False) or '__compiled__' in globals())
        if is_compiled:
            cwd = os.path.dirname(os.path.abspath(sys.executable))
            cmd = [sys.executable, '--worker', lst.address]
            env = dict(os.environ, **{_ENV_KEY: key.hex()})
        else:
            cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cmd = [sys.executable, '-m', 'cooltool.worker', lst.address]
            env = dict(os.environ, **{_ENV_KEY: key.hex()})
            env['PYTHONPATH'] = cwd + os.pathsep + env.get('PYTHONPATH', '')
        flags = 0x08000000 if os.name == 'nt' else 0          # CREATE_NO_WINDOW
        log_path = worker_log_path()
        try:
            err_fh = open(log_path, 'w', encoding='utf-8')
        except OSError:
            err_fh = subprocess.DEVNULL
        try:
            self.proc = subprocess.Popen(cmd, cwd=cwd, env=env,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=err_fh, creationflags=flags)
        finally:
            if err_fh is not subprocess.DEVNULL:
                err_fh.close()
        box = {}

        def _accept():
            try:
                box['conn'] = lst.accept()
            except Exception as e:  # noqa: BLE001
                box['err'] = e

        th = threading.Thread(target=_accept, daemon=True)
        th.start()
        t0, failed = time.monotonic(), False
        while th.is_alive():
            th.join(0.1)
            if th.is_alive() and (self.proc.poll() is not None or time.monotonic() - t0 > _START_TIMEOUT):
                failed = True
                try:
                    Client(lst.address, family=_FAMILY, authkey=key).close()   # unblocks accept()
                except OSError:
                    pass
                th.join(2.0)
        lst.close()
        conn = box.get('conn')
        if failed or conn is None:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc, self.conn = None, None
            raise RuntimeError(f'worker process did not start (see {log_path})')
        self.conn = conn

    def submit(self, kind, args):
        if not self.alive():
            self._start()
        self.kind = kind
        self.conn.send((kind, args))

    def messages(self):
        """all messages waiting now (non-blocking); a dead worker gives one 'err' message"""
        out = []
        if self.conn is None:
            return out
        try:
            while self.conn.poll():
                out.append(self.conn.recv())
        except (EOFError, OSError):
            if self.kind is not None:
                out.append(('err', self.kind, None, 'worker process ended unexpectedly'))
            self.close()
        for m in out:
            if m[0] in ('ok', 'err'):
                self.kind = None
        return out

    def stop(self):
        """end the running job (the process is restarted at the next job)"""
        self.close()

    def close(self):
        self.kind = None
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        self.conn = None
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        self.proc = None


def _serve(conn):
    from . import view3d
    from .errors import InputError
    from .geometry import analyse
    from .mesh_io import read_model
    from .solver import solve_models

    cache = {}

    def send(m):
        conn.send(m)

    while True:
        try:
            kind, a = conn.recv()
        except (EOFError, OSError):
            return
        t0 = time.time()
        last = [None]

        def log(s):
            send(('log', str(s)))

        def progress(frac, key, **kw):
            p = last[0]
            if frac is not None and p is not None and p[0] is not None and p[1] == key and abs(frac - p[0]) < 0.005:
                return
            last[0] = (frac, key)
            send(('prog', frac, key, kw))

        try:
            if kind == 'geom':
                key = a['key']
                m = cache.get(key)
                if m is None:
                    progress(None, 'p_read')
                    cache.clear()                  # keep one model in memory
                    m = read_model(a['path'], stl_unit_mm=a['unit'], tol_linear_mm=a['tol'])
                    cache[key] = m
                    log(f"{os.path.basename(a['path'])}: {len(m.F)} triangles")
                if a.get('need_mesh', True):
                    send(('mesh', key, view3d.prepare(m.V, m.F, preview=a.get('preview', True))))
                g = analyse(m, dx=a['dx'], flip=a['flip'], log=log, axis=a['axis'], progress=progress)
                send(('ok', kind, g, time.time() - t0))
            elif kind == 'run':
                R = solve_models(a['geom'], a['case'], log=log, progress=progress)
                send(('ok', kind, R, time.time() - t0))
            else:
                raise ValueError(kind)
        except InputError as e:
            send(('err', kind, (e.key, e.kw), None))
        except Exception:  # noqa: BLE001
            send(('err', kind, None, traceback.format_exc()))


def main():
    conn = Client(sys.argv[1], family=_FAMILY, authkey=bytes.fromhex(os.environ.pop(_ENV_KEY)))
    try:
        _serve(conn)
    finally:
        conn.close()


if __name__ == '__main__':
    main()
