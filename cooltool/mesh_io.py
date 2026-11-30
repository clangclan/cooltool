"""Read a solid model (STEP via cascadio/OpenCASCADE, or STL) into a welded triangle mesh in millimetres."""
import json
import os
import re
import struct

import numpy as np

from .errors import InputError


class Mesh:
    """Triangle mesh. V: (n,3) float64 [mm], F: (m,3) int64 vertex indices (welded)."""

    def __init__(self, V, F, source=''):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, np.int64)
        self.source = source

    @property
    def bbox(self):
        return self.V.min(0), self.V.max(0)

    def transformed(self, R=None, t=None):
        V = self.V
        if R is not None:
            V = V @ np.asarray(R, float).T
        if t is not None:
            V = V + np.asarray(t, float)
        return Mesh(V, self.F, self.source)


def weld(V, F, tol=1e-4):
    """Merge coincident vertices (tolerance in mm). Face meshes from OpenCASCADE share edge discretisation, so
    welding by position gives a connected surface whose plane sections chain into closed loops."""
    q = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return V[first], F2[ok]


def _glb_arrays(b):
    if len(b) < 20 or b[:4] != b'glTF':
        raise InputError('err_step_convert', detail='GLB header missing')
    jlen = struct.unpack('<I', b[12:16])[0]
    js = json.loads(b[20:20 + jlen])
    off = 20 + jlen
    blen = struct.unpack('<I', b[off:off + 4])[0]
    binc = memoryview(b)[off + 8:off + 8 + blen]
    ctype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    ncomp = {'SCALAR': 1, 'VEC3': 3}

    def acc(i):
        a = js['accessors'][i]
        bv = js['bufferViews'][a['bufferView']]
        dt = np.dtype(ctype[a['componentType']])
        n = a['count'] * ncomp[a['type']]
        start = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = bv.get('byteStride', 0)
        k = ncomp[a['type']]
        if stride and stride != dt.itemsize * k:
            raw = np.frombuffer(binc, np.uint8, count=stride * a['count'], offset=start)
            arr = np.lib.stride_tricks.as_strided(raw, (a['count'], stride), (stride, 1))[:, :dt.itemsize * k]
            return np.ascontiguousarray(arr).view(dt).reshape(a['count'], k)
        return np.frombuffer(binc, dt, count=n, offset=start).reshape(-1, k) if k > 1 else \
            np.frombuffer(binc, dt, count=n, offset=start)

    # node transforms (translation/rotation/scale/matrix); flatten scene graph
    nodes = js.get('nodes', [])

    def node_mat(nd):
        if 'matrix' in nd:
            return np.array(nd['matrix'], float).reshape(4, 4).T
        M = np.eye(4)
        if 'scale' in nd:
            M = np.diag(list(nd['scale']) + [1.0]) @ M
        if 'rotation' in nd:
            x, y, z, w = nd['rotation']
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            R4 = np.eye(4); R4[:3, :3] = R
            M = R4 @ M
        if 'translation' in nd:
            T4 = np.eye(4); T4[:3, 3] = nd['translation']
            M = T4 @ M
        return M

    Vs, Fs, nv = [], [], 0
    roots = js['scenes'][js.get('scene', 0)]['nodes'] if js.get('scenes') else range(len(nodes))
    stack = [(i, np.eye(4)) for i in roots]
    while stack:
        i, P = stack.pop()
        nd = nodes[i]
        M = P @ node_mat(nd)
        if 'mesh' in nd:
            for pr in js['meshes'][nd['mesh']]['primitives']:
                if pr.get('mode', 4) != 4:
                    continue
                V = acc(pr['attributes']['POSITION']).astype(float)
                V = V @ M[:3, :3].T + M[:3, 3]
                I = acc(pr['indices']).astype(np.int64).reshape(-1, 3) if 'indices' in pr else \
                    np.arange(len(V)).reshape(-1, 3)
                Vs.append(V); Fs.append(I + nv); nv += len(V)
        for c in nd.get('children', []):
            stack.append((c, M))
    if not Vs:
        raise InputError('err_step_empty')
    return np.vstack(Vs), np.vstack(Fs)


_PREFIX = {b'': 1000.0, b'.MILLI.': 1.0, b'.CENTI.': 10.0, b'.DECI.': 100.0, b'.KILO.': 1e6, b'.MICRO.': 1e-3}


def step_length_unit_mm(data):
    """Length unit of a STEP file in mm (SI_UNIT prefix or INCH/FOOT conversion units). Defaults to mm."""
    m = re.search(rb'LENGTH_UNIT\s*\(\s*\)[^;]*?SI_UNIT\s*\(\s*([.A-Z$]*)\s*,\s*\.METRE\.', data)
    if m:
        pre = m.group(1).strip()
        return _PREFIX.get(b'' if pre == b'$' else pre, 1.0)
    m = re.search(rb"CONVERSION_BASED_UNIT\s*\(\s*'([A-Z]+)'", data)
    if m:
        return {b'INCH': 25.4, b'FOOT': 304.8}.get(m.group(1).upper(), 1.0)
    return 1.0


def read_step(path, tol_linear_mm=0.01, tol_angular=0.2):
    try:
        import cascadio
    except ImportError:
        raise InputError('err_no_cascadio')
    with open(path, 'rb') as fh:
        data = fh.read()
    if b'ISO-10303-21' not in data[:200]:
        raise InputError('err_not_step', path=path)
    unit_mm = step_length_unit_mm(data)
    try:
        # cascadio meshes in the file's own length unit; the glTF output is in metres
        b = cascadio.to_glb_bytes(data, tol_linear=tol_linear_mm / unit_mm, tol_angular=tol_angular)
    except Exception as e:  # noqa: BLE001 - cascadio raises generic errors
        raise InputError('err_step_convert', detail=str(e))
    V, F = _glb_arrays(b)
    V = V * 1e3  # m -> mm
    V, F = weld(V, F)
    return Mesh(V, F, path)


def read_stl(path, unit_mm=1.0):
    with open(path, 'rb') as fh:
        data = fh.read()
    if len(data) < 84:
        raise InputError('err_stl_short', path=path)
    n = struct.unpack('<I', data[80:84])[0]
    if 84 + 50 * n == len(data):
        rec = np.frombuffer(data, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
        V = rec['v'].reshape(-1, 3).astype(float)
    else:
        txt = data.decode('ascii', errors='replace')
        if 'vertex' not in txt:
            raise InputError('err_stl_parse', path=path)
        vals = [ln.split()[1:4] for ln in txt.splitlines() if ln.strip().startswith('vertex')]
        V = np.array(vals, float)
        if len(V) % 3:
            raise InputError('err_stl_parse', path=path)
    F = np.arange(len(V)).reshape(-1, 3)
    V, F = weld(V * unit_mm, F)
    return Mesh(V, F, path)


def write_stl(path, V, F):
    V = np.asarray(V, float); F = np.asarray(F)
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True); ln[ln == 0] = 1
    nrm /= ln
    rec = np.zeros(len(F), np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    rec['n'] = nrm; rec['v'] = tri
    with open(path, 'wb') as fh:
        fh.write(b'cooltool example'.ljust(80, b' '))
        fh.write(struct.pack('<I', len(F)))
        fh.write(rec.tobytes())


def read_model(path, stl_unit_mm=1.0, tol_linear_mm=0.01):
    if not os.path.isfile(path):
        raise InputError('err_file_missing', path=path)
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.stp', '.step'):
        m = read_step(path, tol_linear_mm=tol_linear_mm)
    elif ext == '.stl':
        m = read_stl(path, stl_unit_mm)
    else:
        raise InputError('err_ext', path=path)
    if len(m.F) < 100:
        raise InputError('err_mesh_small', n=len(m.F))
    return m
