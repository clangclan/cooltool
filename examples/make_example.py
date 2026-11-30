r"""Make a simple VIRTUAL regeneratively cooled chamber as a watertight STL solid (example and test geometry).

Hot-gas contour: cylinder R 25 mm (x 0..60), smooth convergence to the throat R 10 mm at x 95, smooth divergence to
R 20 mm at x 130. Wall 0.8 mm, 36 rectangular channels 0.9 mm wide x 1.2 mm high on a 15 deg helix from x 3 to
x 127 (capped ends), closeout 2.0 mm. All numbers are invented for the example.

    python examples\make_example.py [out.stl] [--coarse]
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from cooltool.mesh_io import write_stl  # noqa: E402

R_CH, R_T, R_E = 25.0, 10.0, 20.0
X_C, X_T, X_E = 60.0, 95.0, 130.0
T_WALL, W_CH, H_CH, T_CLOSE = 0.8, 0.9, 1.2, 2.0
N_CH, BETA_DEG = 36, 15.0
X_A, X_B = 3.0, 127.0


def _hermite(u, a, b, ma, mb, L):
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    h11 = u ** 3 - u ** 2
    return h00 * a + h10 * L * ma + h01 * b + h11 * L * mb


def r_hot(x):
    x = np.asarray(x, float)
    r = np.full_like(x, R_CH)
    m = (x > X_C) & (x <= X_T)
    r[m] = _hermite((x[m] - X_C) / (X_T - X_C), R_CH, R_T, 0.0, 0.0, X_T - X_C)
    m = x > X_T
    r[m] = _hermite((x[m] - X_T) / (X_E - X_T), R_T, R_E, 0.0, 0.45, X_E - X_T)
    return r


def _revolve(xs, rs, M, out=True):
    """surface of revolution x along xs, radius rs, M segments -> (V, F) with a seam-free ring topology"""
    th = np.linspace(0, 2 * math.pi, M, endpoint=False)
    V = np.array([(x, r * math.cos(t), r * math.sin(t)) for x, r in zip(xs, rs) for t in th])
    F = []
    for i in range(len(xs) - 1):
        for j in range(M):
            a, b = i * M + j, i * M + (j + 1) % M
            c, d = a + M, b + M
            F += [(a, c, b), (b, c, d)] if out else [(a, b, c), (b, d, c)]
    return V, np.array(F)


def make(coarse=False):
    M = 144 if coarse else 240
    nx = 140 if coarse else 260
    xs = np.linspace(0.0, X_E, nx)
    ri = r_hot(xs)
    ro = ri + T_WALL + H_CH + T_CLOSE
    Vs, Fs = [], []
    off = 0

    def add(V, F):
        nonlocal off
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)

    # wall body: outer surface, inner (hot) surface, end annuli
    add(*_revolve(xs, ro, M, True))
    add(*_revolve(xs, ri, M, False))
    th = np.linspace(0, 2 * math.pi, M, endpoint=False)
    for x, a, b, flip in ((xs[0], ri[0], ro[0], True), (xs[-1], ri[-1], ro[-1], False)):
        V = np.array([(x, a * math.cos(t), a * math.sin(t)) for t in th] +
                     [(x, b * math.cos(t), b * math.sin(t)) for t in th])
        F = []
        for j in range(M):
            p, q = j, (j + 1) % M
            tri = [(p, M + p, q), (q, M + p, M + q)]
            F += [(t[0], t[2], t[1]) for t in tri] if flip else tri
        add(V, np.array(F))
    # channels: rectangles in the axial plane, swept along a helix of constant angle, capped at both ends
    xc = np.linspace(X_A, X_B, nx)
    rb = r_hot(xc) + T_WALL
    rm = rb + 0.5 * H_CH
    dth = math.tan(math.radians(BETA_DEG)) / rm
    thc = np.r_[0.0, np.cumsum(0.5 * (dth[1:] + dth[:-1]) * np.diff(xc))]
    for k in range(N_CH):
        th0 = 2 * math.pi * k / N_CH
        rings = []
        for x, r0, rmid, tc in zip(xc, rb, rm, thc):
            half = 0.5 * W_CH / rmid
            pts = []
            for rr, dt in ((r0, -half), (r0, half), (r0 + H_CH, half), (r0 + H_CH, -half)):
                t = th0 + tc + dt
                pts.append((x, rr * math.cos(t), rr * math.sin(t)))
            rings.append(pts)
        V = np.array([p for ring in rings for p in ring])
        F = []
        for i in range(len(rings) - 1):
            for j in range(4):
                a, b = 4 * i + j, 4 * i + (j + 1) % 4
                c, d = a + 4, b + 4
                F += [(a, b, c), (b, d, c)]
        last = 4 * (len(rings) - 1)
        F += [(0, 2, 1), (0, 3, 2), (last, last + 1, last + 2), (last, last + 2, last + 3)]
        add(V, np.array(F))
    return np.vstack(Vs), np.vstack(Fs)


def main(argv):
    out = next((a for a in argv if not a.startswith('--')), os.path.join(HERE, 'example_chamber.stl'))
    V, F = make(coarse='--coarse' in argv)
    write_stl(out, V, F)
    print(f'{out}: {len(F)} triangles')


if __name__ == '__main__':
    main(sys.argv[1:])
