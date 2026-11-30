"""Software z-buffer renderer for the 3-D model view (numpy only, no OpenGL needed).

Draws the full triangle mesh at the screen resolution with correct per-pixel hiding, flat shading and feature lines,
so thin walls and small channels stay clean (matplotlib's mplot3d sorts whole polygons and needs a reduced mesh).
Scanline rasterisation: every triangle is split into pixel rows, so the work is about the covered pixel count.
"""
import math

import numpy as np

BG = np.array([255, 255, 255], np.uint8)
FRONT = np.array([0.70, 0.73, 0.78])
BACK = np.array([0.86, 0.60, 0.42])      # inner side of surfaces, seen through the cut-away
CHUNK = 1_500_000                        # pixel candidates per batch (memory bound)


class View:
    """Orbit camera around the model centre. Z is up in the model frame; elev/azim in degrees."""

    def __init__(self, V):
        lo, hi = V.min(0), V.max(0)
        self.center = 0.5 * (lo + hi)
        self.radius = 0.5 * float(np.linalg.norm(hi - lo)) or 1.0
        self.reset()

    def reset(self):
        self.elev, self.azim, self.zoom, self.pan = 20.0, -60.0, 1.0, np.zeros(2)

    def basis(self):
        e, a = math.radians(self.elev), math.radians(self.azim)
        d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])   # towards the eye
        r = np.array([-math.sin(a), math.cos(a), 0.0])
        u = np.cross(d, r)
        return r, u, d

    def scale(self, W, H):
        return self.zoom * 0.5 * min(W, H) / (1.08 * self.radius)

    def project(self, P, W, H):
        """model points (..., 3) -> screen x, y [px] (y down) and depth (larger = nearer)."""
        r, u, d = self.basis()
        Q = np.asarray(P, float) - self.center
        s = self.scale(W, H)
        x = W / 2 + self.pan[0] + s * (Q @ r)
        y = H / 2 + self.pan[1] - s * (Q @ u)
        return x, y, Q @ d

    def view_dir(self):
        return self.basis()[2]


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(ln > 0, ln, 1.0)


def rasterise(x, y, z, F, W, H):
    """Scanline z-buffer. x, y, z per vertex (screen px, depth); returns the visible face index per pixel (-1 = none)
    and the depth buffer."""
    X = x[F].astype(np.float64); Y = y[F].astype(np.float64); Z = z[F].astype(np.float64)
    area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    y0 = np.ceil(Y.min(1) - 0.5).clip(0, H); y1 = np.floor(Y.max(1) - 0.5).clip(-1, H - 1)
    ok = (np.abs(area) > 1e-9) & (y1 >= y0) & (X.max(1) >= 0) & (X.min(1) <= W)
    fid = np.nonzero(ok)[0]
    X, Y, Z, area = X[fid], Y[fid], Z[fid], area[fid]
    y0 = y0[fid].astype(np.int64); nrow = (y1[fid].astype(np.int64) - y0 + 1)
    # depth plane z = a x + b y + c
    a = ((Z[:, 1] - Z[:, 0]) * (Y[:, 2] - Y[:, 0]) - (Z[:, 2] - Z[:, 0]) * (Y[:, 1] - Y[:, 0])) / area
    b = ((X[:, 1] - X[:, 0]) * (Z[:, 2] - Z[:, 0]) - (X[:, 2] - X[:, 0]) * (Z[:, 1] - Z[:, 0])) / area
    c = Z[:, 0] - a * X[:, 0] - b * Y[:, 0]
    zbuf = np.full(W * H, -np.inf)
    fbuf = np.full(W * H, -1, np.int64)
    edges = ((0, 1), (1, 2), (2, 0))
    # batches of triangles by their row count, then rows -> pixel spans
    order = np.argsort(nrow, kind='stable')
    cum = np.cumsum(nrow[order])
    start = 0
    while start < len(order):
        stop = int(np.searchsorted(cum, (cum[start - 1] if start else 0) + CHUNK // 8, 'right'))
        stop = max(stop, start + 1)
        t = order[start:stop]
        start = stop
        tr = np.repeat(t, nrow[t])
        k = np.arange(len(tr)) - np.repeat(np.cumsum(nrow[t]) - nrow[t], nrow[t])
        py = y0[tr] + k
        yc = py + 0.5
        xl = np.full(len(tr), np.inf); xr = np.full(len(tr), -np.inf)
        for i, j in edges:
            ya, yb = Y[tr, i], Y[tr, j]
            xa, xb = X[tr, i], X[tr, j]
            m = (np.minimum(ya, yb) <= yc) & (yc <= np.maximum(ya, yb)) & (ya != yb)
            xi = xa + (yc - ya) * (xb - xa) / np.where(ya != yb, yb - ya, 1.0)
            xl = np.where(m, np.minimum(xl, xi), xl)
            xr = np.where(m, np.maximum(xr, xi), xr)
        px0 = np.ceil(xl - 0.5).clip(0, W).astype(np.int64)
        px1 = np.floor(xr - 0.5).clip(-1, W - 1).astype(np.int64)
        cnt = np.where(np.isfinite(xl), px1 - px0 + 1, 0).clip(0)
        keep = cnt > 0
        tr, py, px0, cnt = tr[keep], py[keep], px0[keep], cnt[keep]
        # rows -> pixels, in sub-batches that fit the memory bound
        cc = np.cumsum(cnt)
        s0 = 0
        while s0 < len(tr):
            s1 = max(int(np.searchsorted(cc, (cc[s0 - 1] if s0 else 0) + CHUNK, 'right')), s0 + 1)
            tt, yy, xx0, nn = tr[s0:s1], py[s0:s1], px0[s0:s1], cnt[s0:s1]
            s0 = s1
            ft = np.repeat(tt, nn)
            px = np.repeat(xx0, nn) + (np.arange(int(nn.sum())) - np.repeat(np.cumsum(nn) - nn, nn))
            pyy = np.repeat(yy, nn)
            dep = a[ft] * (px + 0.5) + b[ft] * (pyy + 0.5) + c[ft]
            pix = pyy * W + px
            np.maximum.at(zbuf, pix, dep)
            win = dep >= zbuf[pix]
            fbuf[pix[win]] = fid[ft[win]]
    return fbuf.reshape(H, W), zbuf.reshape(H, W)


def shade(fbuf, zbuf, normals, view_dir, lines=True):
    """RGB image from the face buffer: two-sided Lambert with a head light, inner sides tinted, feature lines."""
    H, W = fbuf.shape
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    hit = fbuf >= 0
    if not hit.any():
        return img
    n = normals[fbuf[hit]]
    L = view_dir + np.array([0.25, 0.15, 0.35]) * 0.6
    L = L / np.linalg.norm(L)
    front = (n @ view_dir) >= 0
    lam = 0.30 + 0.70 * np.abs(n @ L)
    col = np.where(front[:, None], FRONT, BACK) * lam[:, None]
    img[hit] = (np.clip(col, 0, 1) * 255).astype(np.uint8)
    if lines:
        N = np.zeros((H, W, 3)); N[hit] = n
        line = np.zeros((H, W), bool)
        span = float(np.ptp(zbuf[hit])) or 1.0
        for dy, dx in ((0, 1), (1, 0)):
            a = (slice(0, H - dy), slice(0, W - dx)); b = (slice(dy, H), slice(dx, W))
            h1, h2 = hit[a], hit[b]
            crease = (np.abs((N[a] * N[b]).sum(-1)) < 0.80) & h1 & h2
            with np.errstate(invalid='ignore'):
                jump = h1 & h2 & (np.abs(zbuf[a] - zbuf[b]) > 0.01 * span)
            sil = h1 != h2
            m = crease | jump | sil
            line[a] |= m
        img[line] = (img[line] * 0.35).astype(np.uint8)
    return img


def render(V, F, normals, view, W, H, keep=None, lines=True):
    """Full render: returns an (H, W, 3) uint8 image. keep: optional face mask (cut-away)."""
    W, H = max(int(W), 8), max(int(H), 8)
    if keep is not None:
        F = F[keep]; normals = normals[keep]
    x, y, z = view.project(V, W, H)
    fbuf, zbuf = rasterise(x, y, z, F, W, H)
    return shade(fbuf, zbuf, normals, view.view_dir(), lines)
