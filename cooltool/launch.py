"""Lightweight stdlib-only GUI launcher so startup/import errors under pythonw are logged and shown."""
import os
import sys
import time
import traceback


def log_dir():
    d = os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'cooltool')
    os.makedirs(d, exist_ok=True)
    return d


def error_log_path():
    return os.path.join(log_dir(), 'cooltool_error.log')


def report(text):
    p = error_log_path()
    try:
        with open(p, 'a', encoding='utf-8') as fh:
            fh.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n' + text + '\n')
    except OSError:
        pass
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    tail = lines[-1] if lines else 'Unexpected error'
    msg = tail + '\n\nlog: ' + p
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, msg, 'cooltool', 0x10)
        except Exception:  # noqa: BLE001
            pass


def main():
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == '--worker':
        # Compiled/frozen worker subprocess dispatch (runs worker.main instead of spawning another GUI window)
        sys.argv = [sys.argv[0], args[1]]
        from cooltool.worker import main as worker_main
        worker_main()
        return
    if args:
        # CLI dispatch (e.g. `cooltool.exe --cli ...` or `cooltool.exe model.stp --case ...`)
        cli_args = args[1:] if args[0] == '--cli' else args
        from cooltool.cli import main as cli_main
        raise SystemExit(cli_main(cli_args))
    try:
        from cooltool.gui import main as gui_main
        gui_main()
    except Exception:  # noqa: BLE001
        report(traceback.format_exc())


if __name__ == '__main__':
    main()
