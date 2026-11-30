"""Plane sections of a welded triangle mesh: x = const planes -> closed polygons (y, z) in mm."""
import numpy as np


class Slicer:
    """Precomputes per-triangle x ranges so many parallel sections are cheap. The mesh axis must be +x."""

    def __init__(self, V, F):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, np.int64)
        X = self.V[:, 0][self.F]
        self.xmin = X.min(1)
        self.xmax = X.max(1)
        o = np.argsort(self.xmin)
        self.order = o
        self.xmin_sorted = self.xmin[o]

    def section(self, x0):
        """Return list of closed loops, each an (n,2) array of (y, z). Open chains (non-watertight mesh) are
        returned separately as the second item so callers can flag them."""
        V, F = self.V, self.F
        # nudge the plane off any vertex so every crossing edge has a strict sign change
        span = max(1.0, abs(x0))
        k = np.searchsorted(self.xmin_sorted, x0, side='right')
        cand = self.order[:k]
        cand = cand[self.xmax[cand] >= x0]
        if len(cand) == 0:
            return [], []
        for it in range(6):
            tri = F[cand]
            d = V[tri, 0] - x0
            if np.min(np.abs(d)) > 1e-9 * span:
                break
            x0 = x0 + 3.7e-7 * span * (it + 1)
            # Refresh candidate list after nudging x0 so triangles whose xmin was crossed are not dropped
            k = np.searchsorted(self.xmin_sorted, x0, side='right')
            cand = self.order[:k]
            cand = cand[self.xmax[cand] >= x0]
            if len(cand) == 0:
                return [], []
        tri = F[cand]
        d = V[tri, 0] - x0
        s = d > 0
        cnt = s.sum(1)
        m = (cnt == 1) | (cnt == 2)
        tri, d, s = tri[m], d[m], s[m]
        if len(tri) == 0:
            return [], []
        # the two edges with a sign change in each crossing triangle
        e_pairs = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            e_pairs.append(s[:, a] != s[:, b])
        E = np.stack(e_pairs, 1)  # (m,3) bool, exactly two True
        idx = np.argsort(~E, axis=1, kind='stable')[:, :2]  # edge numbers 0..2 of the two crossing edges
        ea = np.array([[0, 1], [1, 2], [2, 0]])
        n = len(tri)
        pts = np.empty((n, 2, 2))
        keys = np.empty((n, 2), np.int64)
        NV = len(V) + 1
        for j in range(2):
            ed = ea[idx[:, j]]
            va = tri[np.arange(n), ed[:, 0]]
            vb = tri[np.arange(n), ed[:, 1]]
            da = V[va, 0] - x0
            db = V[vb, 0] - x0
            t = da / (da - db)
            P = V[va] + (V[vb] - V[va]) * t[:, None]
            pts[:, j] = P[:, 1:]
            lo = np.minimum(va, vb); hi = np.maximum(va, vb)
            keys[:, j] = lo * NV + hi
        return _chain(pts, keys)


def _chain(pts, keys):
    # map edge key -> list of segment indices
    flat = keys.reshape(-1)
    order = np.argsort(flat, kind='stable')
    fs = flat[order]
    pos = {}
    pt_of = {}
    for i in range(len(fs)):
        kk = int(fs[i])
        seg = order[i] // 2
        end = order[i] % 2
        pos.setdefault(kk, []).append((seg, end))
        pt_of[kk] = pts[seg, end]
    used = np.zeros(len(pts), bool)
    loops, opens = [], []
    for s0 in range(len(pts)):
        if used[s0]:
            continue
        used[s0] = True
        chain_keys = [int(keys[s0, 0]), int(keys[s0, 1])]
        start = chain_keys[0]
        cur = chain_keys[1]
        closed = False
        while True:
            nxt = None
            for seg, end in pos.get(cur, ()):
                if not used[seg]:
                    nxt = (seg, end)
                    break
            if nxt is None:
                break
            seg, end = nxt
            used[seg] = True
            other = int(keys[seg, 1 - end])
            if other == start:
                closed = True
                break
            chain_keys.append(other)
            cur = other
        poly = np.array([pt_of[k] for k in chain_keys])
        if closed and len(poly) >= 3:
            loops.append(poly)
        elif len(poly) >= 2:
            opens.append(poly)
    if opens:
        more, opens = _join_open(opens)
        loops += more
    return loops, opens


GAP_TOL = 0.05  # mm; tessellation gaps between CAD faces with non-conforming edges


def _join_open(opens, tol=None):
    """Greedily join open chains whose end points lie within tol (non-watertight tessellation).
    Returns (closed loops, still-open chains)."""
    tol = GAP_TOL if tol is None else tol
    chains = [c for c in opens]
    loops = []
    changed = True
    while changed and chains:
        changed = False
        # close chains whose own ends meet
        rest = []
        for c in chains:
            if len(c) >= 3 and np.linalg.norm(c[0] - c[-1]) < tol:
                loops.append(c)
                changed = True
            else:
                rest.append(c)
        chains = rest
        if len(chains) < 2:
            break
        ends = np.array([[c[0], c[-1]] for c in chains])  # (k,2,2)
        best = None
        for i in range(len(chains)):
            for ei in (0, 1):
                e = ends[i, ei]
                d0 = np.linalg.norm(ends[:, 0] - e, axis=1)
                d1 = np.linalg.norm(ends[:, 1] - e, axis=1)
                d0[i] = d1[i] = np.inf
                j0, j1 = int(np.argmin(d0)), int(np.argmin(d1))
                if d0[j0] < tol and (best is None or d0[j0] < best[0]):
                    best = (d0[j0], i, ei, j0, 0)
                if d1[j1] < tol and (best is None or d1[j1] < best[0]):
                    best = (d1[j1], i, ei, j1, 1)
        if best is not None:
            _, i, ei, j, ej = best
            ci = chains[i][::-1] if ei == 0 else chains[i]
            cj = chains[j][::-1] if ej == 1 else chains[j]
            new = np.vstack([ci, cj])
            chains = [c for k, c in enumerate(chains) if k not in (i, j)] + [new]
            changed = True
    return loops, chains


def _next(a):
    """a shifted by one (same as np.roll(a, -1), faster for short arrays)"""
    return np.concatenate((a[1:], a[:1]))


def poly_area(P):
    """Signed area (counter-clockwise positive)."""
    y, z = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(y, _next(z)) - np.dot(z, _next(y)))


def poly_centroid(P):
    y, z = P[:, 0], P[:, 1]
    y1, z1 = _next(y), _next(z)
    c = y * z1 - y1 * z
    A = 0.5 * c.sum()
    if abs(A) < 1e-30:
        return P.mean(0)
    return np.array([((y + y1) * c).sum() / (6 * A), ((z + z1) * c).sum() / (6 * A)])


def poly_perimeter(P):
    return float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1).sum())


def point_in_poly(pt, P, bbox=None):
    """even-odd ray test; bbox (ymin, ymax, zmin, zmax) of P, if given, rejects outside points first (the ray test
    gives False for them too)"""
    y, z = pt
    if bbox is not None and not (bbox[0] <= y <= bbox[1] and bbox[2] <= z <= bbox[3]):
        return False
    yy, zz = P[:, 0], P[:, 1]
    y1, z1 = _next(yy), _next(zz)
    cond = (zz > z) != (z1 > z)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = yy + (z - zz) * (y1 - yy) / (z1 - zz)
    return bool(np.count_nonzero(cond & (y < xi)) % 2)
