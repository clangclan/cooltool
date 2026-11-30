"""Channel recognition: slice the wall solid with planes normal to the chamber axis and extract, per axial
station, the hot-gas contour and the cooling-channel cross-section (normal to the channel direction).

Conventions: lengths in mm in this module; x along the axis from the injector end (x = 0 at the first slice
plane of the solid) towards the nozzle exit.
"""
import json
import math
import os

import numpy as np

from .errors import InputError
from .slicer import Slicer, poly_area, poly_centroid, poly_perimeter, point_in_poly

GEOM_VERSION = 1


# ----------------------------------------------------------------------------------------------------------- axis
def _rot_to_x(axis):
    """Rotation matrix mapping unit vector `axis` onto +x."""
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    ex = np.array([1.0, 0, 0])
    v = np.cross(a, ex); s = np.linalg.norm(v); c = float(a @ ex)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def _circularity(P):
    A = abs(poly_area(P)); L = poly_perimeter(P)
    return 4 * math.pi * A / L ** 2 if L > 0 else 0.0


def _axis_score(V, F, R, nsl=7):
    """Slice the rotated mesh at a few planes; score = slices that show a near-circular loop which contains
    other loops (a wall ring with channels). Returns (score, list of hot-loop centroids (x, y, z))."""
    Vr = V @ R.T
    S = Slicer(Vr, F)
    x0, x1 = Vr[:, 0].min(), Vr[:, 0].max()
    score, cents = 0, []
    for x in np.linspace(x0, x1, nsl + 2)[1:-1]:
        loops, _ = S.section(x)
        if len(loops) < 3:
            continue
        circ = [(abs(poly_area(p)), p) for p in loops if _circularity(p) > 0.97 and abs(poly_area(p)) > 1.0]
        if not circ:
            continue
        # hot wall candidate: smallest circular loop that has other loop centroids outside it but near it
        circ.sort(key=lambda t: t[0])
        A, P = circ[0]
        c = poly_centroid(P)
        n_out = sum(1 for q in loops if q is not P and not point_in_poly(poly_centroid(q), P))
        if n_out >= 3:
            score += 1
            cents.append((x, c[0], c[1]))
    return score, cents


AXIS_MODES = ('auto', 'x', 'y', 'z')


def _noprog(frac, key, **kw):
    pass


def detect_axis(mesh, axis='auto', progress=_noprog):
    """Find the chamber axis among the principal and coordinate directions (axis='auto'), or check the given model
    axis ('x', 'y', 'z'); return (R, t) such that p' = R p + t has the axis on the x' line through y' = z' = 0.
    Raises InputError if none fits."""
    if axis not in AXIS_MODES:
        raise InputError('err_choice', name='axis', v=axis)
    V, F = mesh.V, mesh.F
    if axis == 'auto':
        cands = [np.eye(3)[i] for i in range(3)]
        C = V - V.mean(0)
        w, U = np.linalg.eigh(C.T @ C)
        cands += [U[:, i] for i in range(3)]
    else:
        cands = [np.eye(3)['xyz'.index(axis)]]
    best = None
    for ic, a in enumerate(cands):
        progress(0.10 * ic / len(cands), 'p_axis')
        R = _rot_to_x(a)
        sc, cents = _axis_score(V, F, R)
        if best is None or sc > best[0]:
            best = (sc, R, cents)
        if sc >= 7 and np.allclose(np.abs(a), np.round(np.abs(a))):
            break
    sc, R, cents = best
    if sc < 3:
        raise InputError('err_no_axis' if axis == 'auto' else 'err_no_axis_forced', ax=axis.upper())
    cents = np.array(cents)
    # refine: fit line y(x), z(x) through hot-loop centroids, rotate it onto x
    py = np.polyfit(cents[:, 0], cents[:, 1], 1) if len(cents) > 1 else [0, cents[0, 1]]
    pz = np.polyfit(cents[:, 0], cents[:, 2], 1) if len(cents) > 1 else [0, cents[0, 2]]
    d = np.array([1.0, py[0], pz[0]]); d /= np.linalg.norm(d)
    R2 = _rot_to_x(d) @ R
    Vr = V @ R2.T
    S = Slicer(Vr, F)
    xs = np.linspace(Vr[:, 0].min(), Vr[:, 0].max(), 9)[1:-1]
    cc = []
    for x in xs:
        loops, _ = S.section(x)
        circ = sorted([(abs(poly_area(p)), p) for p in loops if _circularity(p) > 0.97 and abs(poly_area(p)) > 1.0],
                      key=lambda t: t[0])
        if circ:
            cc.append(poly_centroid(circ[0][1]))
    cc = np.median(np.array(cc), 0) if cc else np.zeros(2)
    t = np.array([-Vr[:, 0].min(), -cc[0], -cc[1]])
    return R2, t


# ------------------------------------------------------------------------------------------------ station slicing
def _classify(loops):
    """Split loops of one section into hot wall / outer boundaries / channel holes / others."""
    items = []
    for P in loops:
        A = abs(poly_area(P))
        if A < 1e-4:
            continue
        lo, hi = P.min(0), P.max(0)
        items.append(dict(P=P, A=A, c=poly_centroid(P), axis=point_in_poly((0.0, 0.0), P),
                          bb=(lo[0], hi[0], lo[1], hi[1])))
    ax = sorted([it for it in items if it['axis']], key=lambda t: t['A'])
    nonax = [it for it in items if not it['axis']]
    if len(ax) < 2:
        return None
    hot, outer = ax[0], ax[-1]
    extra_ring = len(ax) > 2           # annular cavity (manifold) or second shell
    # depth of each non-axis loop = number of loops containing its centroid
    for it in nonax:
        d = 0
        for o in items:
            if o is it or o['A'] <= it['A']:
                continue
            if point_in_poly(it['c'], o['P'], o['bb']):
                d += 1
        it['depth'] = d
    holes = [it for it in nonax if it['depth'] == 1]
    islands = [it for it in nonax if it['depth'] != 1]
    return dict(hot=hot, outer=outer, rings=ax[1:-1], extra_ring=extra_ring, holes=holes, islands=islands)


def _group_channels(holes, r_hot):
    """Pick the dominant group of equal channels among the holes (by area and centroid radius)."""
    if not holes:
        return [], []
    A = np.array([h['A'] for h in holes])
    r = np.array([math.hypot(*h['c']) for h in holes])
    best = None
    for i in range(len(holes)):
        m = (np.abs(A / A[i] - 1) < 0.25) & (np.abs(r - r[i]) < max(0.5, 0.1 * r[i]))
        if best is None or m.sum() > best.sum():
            best = m
    ch = [h for h, k in zip(holes, best) if k]
    other = [h for h, k in zip(holes, best) if not k]
    return ch, other


N_STATIONS_AUTO, N_STATIONS_MAX = 600, 4000


def slice_stations(mesh, R, t, dx=None, n_max=None, progress=_noprog):
    """n_max: station cap (default 600 for the automatic spacing, 4000 for a spacing the user asked for)"""
    V = mesh.V @ np.asarray(R).T + np.asarray(t)
    S = Slicer(V, mesh.F)
    x0, x1 = V[:, 0].min(), V[:, 0].max()
    L = x1 - x0
    if n_max is None:
        n_max = N_STATIONS_AUTO if dx is None else N_STATIONS_MAX
    if dx is None:
        dx = max(L / 400.0, 0.1)
    n = int(min(n_max, max(20, round(L / dx))))
    xs = np.linspace(x0, x1, n + 1)[1:-1]
    raw = []
    n_open = 0
    step = max(1, len(xs) // 100)
    for k, x in enumerate(xs):
        if k % step == 0:
            progress(0.12 + 0.68 * k / len(xs), 'p_slice', i=k, n=len(xs))
        loops, opens = S.section(x)
        n_open += len(opens)
        cl = _classify(loops)
        if cl is None:
            raw.append(dict(x=x, ok=False))
            continue
        r_hot = math.sqrt(cl['hot']['A'] / math.pi)
        ch, other = _group_channels(cl['holes'], r_hot)
        raw.append(dict(x=x, ok=True, cl=cl, ch=ch, other=other, r_hot=r_hot,
                        circ=_circularity(cl['hot']['P']), hot_off=float(np.hypot(*cl['hot']['c']))))
    return xs, raw, n_open


# ------------------------------------------------------------------------------------------- channel properties
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _theta_rate(th_a, th_b, dx, N):
    """Mean rotation dθ/dx between two stations by nearest-angle pairing; None if pairing is ambiguous."""
    if len(th_a) != len(th_b) or len(th_a) == 0:
        return None
    a = np.sort(np.asarray(th_a)); b = np.sort(np.asarray(th_b))
    D = _wrap(b[None, :] - a[:, None])
    j = np.argmin(np.abs(D), 1)
    d = D[np.arange(len(a)), j]
    if len(set(j.tolist())) != len(a) or np.max(np.abs(d)) > math.pi / max(N, 1):
        return None
    if np.std(d) > 0.25 * math.pi / max(N, 1):
        return None
    return float(np.mean(d)) / dx


def _normal_section(P2, x0, c_xyz, tvec, nvec):
    """Project a slice polygon (y,z at x0) along the channel direction t onto the plane normal to t.
    Returns area, perimeter, extent along the wall normal (height) and along the binormal (width)."""
    P3 = np.column_stack([np.full(len(P2), x0), P2])
    tq = tvec / np.linalg.norm(tvec)
    Q = P3 - np.outer((P3 - c_xyz) @ tq, tq)
    e1 = nvec - (nvec @ tq) * tq; e1 /= np.linalg.norm(e1)
    e2 = np.cross(tq, e1)
    q = np.column_stack([(Q - c_xyz) @ e1, (Q - c_xyz) @ e2])
    return abs(poly_area(q)), poly_perimeter(q), float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1]))


class Geometry:
    """Per-station cooling geometry (all arrays along x; lengths in mm, angles in degrees)."""

    FIELDS = ('x', 'r_hot', 'n_ch', 'A_ch', 'P_ch', 'Dh', 'w', 'h', 't_wall', 't_close', 'w_land',
              'beta', 'ds_dx', 'r_c', 'cv_area', 'gap_ratio', 'valid')
    OPTIONAL = {'gap_ratio': 1.0, 'cv_area': 0.0, 't_close': float('nan')}

    def __init__(self, **kw):
        n = len(kw.get('x', []))
        for k in self.FIELDS:
            v = kw.get(k)
            if v is None or (len(v) == 0 and n):
                if k in self.OPTIONAL:
                    v = np.full(n, self.OPTIONAL[k])
                else:
                    raise InputError('err_geom_field', name=k)
            setattr(self, k, np.asarray(v, float))
            if len(getattr(self, k)) != n:
                raise InputError('err_geom_field', name=k)
        self.valid = self.valid.astype(bool)
        self.meta = dict(kw.get('meta', {}))
        self.warnings = list(kw.get('warnings', []))
        self.contour_x = np.asarray(kw.get('contour_x', self.x), float)
        self.contour_r = np.asarray(kw.get('contour_r', self.r_hot), float)

    # derived -------------------------------------------------------------------------------------------------
    def _contour_xy(self):
        x, r = self.contour_x, self.contour_r
        if x.ndim == 1 and r.ndim == 1 and len(x) == len(r) and len(x) >= 2:
            return x, r
        return self.x, self.r_hot

    @property
    def i_throat(self):
        _, r = self._contour_xy()
        return int(np.argmin(r))

    @property
    def x_t(self):
        x, _ = self._contour_xy()
        return float(x[self.i_throat])

    @property
    def r_t(self):
        _, r = self._contour_xy()
        return float(r[self.i_throat])

    def throat_curvature(self):
        """Radius of curvature of the hot-gas wall at the throat [mm] from a parabola fit within ±0.6 r_t."""
        x, r = self._contour_xy()
        it = self.i_throat
        xt, rt = float(x[it]), float(r[it])
        m = np.abs(x - xt) < 0.6 * rt
        if m.sum() < 5:
            m = np.abs(np.arange(len(x)) - it) <= 3
        if m.sum() < 3:
            return float('nan')
        a = np.polyfit(x[m] - xt, r[m], 2)[0]
        return 1.0 / (2 * a) if a > 1e-9 else float('inf')

    def cooled(self):
        """Index range of the cooled region (contiguous valid stations between meta x_in/x_out)."""
        xa, xb = sorted((self.meta['x_cool_a'], self.meta['x_cool_b']))
        return np.where((self.x >= xa - 1e-9) & (self.x <= xb + 1e-9))[0]

    # io -----------------------------------------------------------------------------------------------------
    def to_dict(self):
        d = {k: np.asarray(getattr(self, k)).tolist() for k in self.FIELDS}
        d['valid'] = [bool(v) for v in self.valid]
        d['contour_x'] = self.contour_x.tolist(); d['contour_r'] = self.contour_r.tolist()
        d['meta'] = self.meta; d['warnings'] = self.warnings; d['version'] = GEOM_VERSION
        return d

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(self.to_dict(), fh, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as fh:
            d = json.load(fh)
        if d.get('version') != GEOM_VERSION:
            raise InputError('err_geom_version', path=path)
        return cls(**d)

    def copy(self):
        return Geometry(**json.loads(json.dumps(self.to_dict())))


def analyse(mesh, dx=None, R=None, t=None, flip=None, log=print, axis='auto', progress=None):
    """Full channel recognition. Returns Geometry. R,t: optional axis transform (else detected).
    flip: None = automatic injector-end detection, 'invert' = the opposite of the automatic result (the GUI / CLI
    option for a wrong detection), True/False = force reversing the axis direction or not.
    axis: 'auto' (detect) or the model axis 'x', 'y', 'z' the chamber is revolved about.
    progress: optional callback progress(fraction 0..1, i18n key, **values) for a progress bar."""
    progress = progress or _noprog
    if R is None:
        R, t = detect_axis(mesh, axis, progress)
    R = np.asarray(R, float); t = np.asarray(t, float)
    xs, raw, n_open = slice_stations(mesh, R, t, dx, progress=progress)
    progress(0.80, 'p_channels')
    warnings = []
    if dx is not None and len(xs) > 1 and xs[1] - xs[0] > 1.01 * dx:
        warnings.append(('warn_dx_capped', dict(dx=float(dx), dx_used=float(xs[1] - xs[0]), n=len(xs))))
    if n_open:
        warnings.append(('warn_open_mesh', dict(n=n_open)))
    ok = [s for s in raw if s['ok']]
    if len(ok) < 10:
        raise InputError('err_no_wall_ring')
    counts = np.array([len(s['ch']) if s['ok'] else 0 for s in raw])
    vals, cnt = np.unique(counts[counts >= 2], return_counts=True)
    if len(vals) == 0:
        raise InputError('err_no_channels')
    N = int(vals[np.argmax(cnt)])
    good = np.array([s['ok'] and len(s['ch']) == N and not s['cl']['extra_ring'] for s in raw])
    # longest contiguous run of good stations, bridging short gaps (ports, local CAD features)
    max_gap = max(3, len(raw) // 50)
    runs, st = [], None
    for i, gd in enumerate(good):
        if gd and st is None:
            st = i
        if not gd and st is not None:
            runs.append([st, i - 1]); st = None
    if st is not None:
        runs.append([st, len(good) - 1])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    ia, ib = max(merged, key=lambda r: good[r[0]:r[1] + 1].sum())
    if good[ia:ib + 1].sum() < 10:
        raise InputError('err_channels_inconsistent', n=N)
    n_bridged = int((~good[ia:ib + 1]).sum())
    if n_bridged:
        warnings.append(('warn_channel_gaps', dict(n=n_bridged)))
    if good.sum() > good[ia:ib + 1].sum() + 2:
        warnings.append(('warn_channels_outside', dict(n=int(good.sum() - good[ia:ib + 1].sum()))))

    # hot-gas contour over all ring stations
    cx = np.array([s['x'] for s in raw if s['ok']]); cr = np.array([s['r_hot'] for s in raw if s['ok']])
    circ = np.array([s['circ'] for s in raw if s['ok']])
    if np.min(circ) < 0.98:
        warnings.append(('warn_hot_not_round', dict(c=float(np.min(circ)))))
    # injector end: the end whose contour is flat (chamber); nozzle exit: diverging end
    n5 = max(3, len(cx) // 20)
    sl_a = abs(np.polyfit(cx[:n5], cr[:n5], 1)[0]); sl_b = abs(np.polyfit(cx[-n5:], cr[-n5:], 1)[0])
    auto_flip = bool(sl_b < sl_a)
    do_flip = auto_flip if flip is None else (not auto_flip if flip == 'invert' else bool(flip))
    x_end = float(mesh.V.shape and (np.asarray(mesh.V) @ R.T + t)[:, 0].max())

    # per-station channel properties
    x_all = np.array([raw[i]['x'] for i in range(ia, ib + 1)])
    good_c = good[ia:ib + 1]
    st_list = [raw[i] for i in range(ia, ib + 1) if good[i]]
    xs_c = np.array([s['x'] for s in st_list])
    th = [np.array([math.atan2(h['c'][1], h['c'][0]) for h in s['ch']]) for s in st_list]
    rc = np.array([np.median([math.hypot(*h['c']) for h in s['ch']]) for s in st_list])
    rh = np.array([s['r_hot'] for s in st_list])
    rate = np.full(len(st_list), np.nan)
    for i in range(len(st_list) - 1):
        q = _theta_rate(th[i], th[i + 1], xs_c[i + 1] - xs_c[i], N)
        if q is not None:
            rate[i] = q if np.isnan(rate[i]) else 0.5 * (rate[i] + q)
            rate[i + 1] = q
    bad_rate = np.isnan(rate)
    if bad_rate.mean() > 0.2:
        warnings.append(('warn_helix_tracking', dict(f=float(bad_rate.mean() * 100))))
    if np.any(~bad_rate):
        rate[bad_rate] = np.interp(xs_c[bad_rate], xs_c[~bad_rate], rate[~bad_rate])
    else:
        rate[:] = 0.0
    # light smoothing of the rotation rate and radii derivatives (5-point moving average)
    k = np.ones(5) / 5
    rate_s = np.convolve(np.pad(rate, 2, mode='edge'), k, 'valid')
    drc = np.gradient(rc, xs_c); drh = np.gradient(rh, xs_c)
    drc = np.convolve(np.pad(drc, 2, mode='edge'), k, 'valid')
    drh = np.convolve(np.pad(drh, 2, mode='edge'), k, 'valid')
    out = {f: np.zeros(len(st_list)) for f in Geometry.FIELDS}
    pstep = max(1, len(st_list) // 50)
    for i, s in enumerate(st_list):
        if i % pstep == 0:
            progress(0.80 + 0.19 * i / len(st_list), 'p_section', i=i, n=len(st_list))
        x0 = s['x']
        rows = []
        for h, thj in zip(s['ch'], th[i]):
            c2 = np.asarray(h['c'])
            rr = math.hypot(*c2)
            er = np.array([0.0, c2[0] / rr, c2[1] / rr]); et = np.array([0.0, -er[2], er[1]])
            ex = np.array([1.0, 0, 0])
            tvec = ex + drc[i] * er + rr * rate_s[i] * et
            nvec = -drh[i] * ex + er
            A, Pn, hh, ww = _normal_section(h['P'], x0, np.array([x0, c2[0], c2[1]]), tvec, nvec)
            pr = np.hypot(h['P'][:, 0], h['P'][:, 1])
            rows.append((A, Pn, hh, ww, pr.min(), pr.max(), rr, float(np.linalg.norm(tvec))))
        rows = np.array(rows)
        A, Pn, hh, ww, rmin, rmax, rr, tn = np.median(rows, 0)
        # outer boundary radius near each channel (closeout): min radius of outer loop points
        po = s['cl']['outer']['P']; ro = np.hypot(po[:, 0], po[:, 1])
        cos_a = 1.0 / math.sqrt(1 + drh[i] ** 2)
        beta = math.degrees(math.atan2(rr * abs(rate_s[i]), math.sqrt(1 + drc[i] ** 2)))
        ths = np.sort(th[i])
        gaps = np.diff(np.r_[ths, ths[0] + 2 * math.pi])
        dth = float(np.median(gaps))          # local channel spacing (a wide land, e.g. a sensor land, is excluded)
        pitch_n = rr * dth * math.cos(math.radians(beta))
        out['gap_ratio'][i] = (2 * math.pi / N) / dth
        out['x'][i] = x0
        out['r_hot'][i] = s['r_hot']
        out['n_ch'][i] = N
        out['A_ch'][i] = A
        out['P_ch'][i] = Pn
        out['Dh'][i] = 4 * A / Pn
        out['w'][i] = ww
        out['h'][i] = hh
        out['t_wall'][i] = (rmin - s['r_hot']) * cos_a
        out['t_close'][i] = (np.min(ro) - rmax) * cos_a
        out['w_land'][i] = pitch_n - ww
        out['beta'][i] = beta
        out['ds_dx'][i] = tn
        out['r_c'][i] = rr
        out['cv_area'][i] = float(np.std(rows[:, 0]) / A) if A > 0 else 1.0
        out['valid'][i] = 1.0
    if not good_c.all():
        full = {}
        for f, v in out.items():
            full[f] = np.interp(x_all, xs_c, v)
        full['x'] = x_all
        full['valid'] = good_c.astype(float)
        out = full
    if np.nanmax(out['cv_area']) > 0.1:
        warnings.append(('warn_channels_unequal', dict(cv=float(np.nanmax(out['cv_area']) * 100))))
    if np.any(out['t_wall'] <= 0) or np.any(out['w_land'] <= 0):
        warnings.append(('warn_negative_dims', {}))
    others = sorted({len(s['other']) for s in st_list})
    if others != [0]:
        warnings.append(('warn_other_cavities', dict(n=max(others))))
    if do_flip:
        out = {k: (v[::-1].copy() if k != 'x' else (x_end - v[::-1])) for k, v in out.items()}
        cx_f = x_end - cx[::-1]; cr = cr[::-1]; cx = cx_f
    out['valid'] = out['valid'].astype(bool)
    meta = dict(R=R.tolist(), t=t.tolist(), flip=do_flip, auto_flip=auto_flip, x_end=x_end, N=N,
                x_cool_a=float(out['x'][0]), x_cool_b=float(out['x'][-1]),
                inlet_end='exit', dx=float(np.median(np.diff(xs))), source=os.path.basename(getattr(mesh, 'source', '')),
                n_faces=int(len(mesh.F)), roughness_um=None, axis_mode=axis)
    g = Geometry(**out, meta=meta, warnings=warnings, contour_x=cx, contour_r=cr)
    _sanity(g)
    log(f'channels N={N}, cooled x {g.meta["x_cool_a"]:.2f}..{g.meta["x_cool_b"]:.2f} mm, '
        f'throat r={g.r_t:.3f} mm at x={g.x_t:.2f} mm')
    return g


def frame_to_model(meta, x, y, z):
    """Analysis coordinates (x from the injector end along the axis, y, z normal to it) -> model coordinates [mm]."""
    x = np.asarray(x, float)
    xf = meta['x_end'] - x if meta.get('flip') else x
    P = np.stack(np.broadcast_arrays(xf, np.asarray(y, float), np.asarray(z, float)), -1)
    R = np.asarray(meta['R'], float)
    return (P - np.asarray(meta['t'], float)) @ R


def axis_in_model(meta):
    """(unit vector injector -> nozzle in model coordinates, short name such as '+Z' or '(0.71, 0, 0.71)')."""
    d = np.asarray(meta['R'], float)[0] * (-1.0 if meta.get('flip') else 1.0)
    i = int(np.argmax(np.abs(d)))
    if abs(d[i]) > 0.9995:
        return d, ('+' if d[i] > 0 else '-') + 'XYZ'[i]
    return d, '(' + ', '.join(f'{v:.3f}' for v in d) + ')'


def _sanity(g):
    if not (0.5 < g.r_t < 2000):
        raise InputError('err_throat_size', r=g.r_t)
    i = g.i_throat
    if i < 2 or i > len(g.contour_r) - 3:
        g.warnings.append(('warn_no_throat', {}))


EDIT_SCALES = ('t_wall', 'w_land', 'A_ch')


def apply_edits(g, N=None, x_a=None, x_b=None, Rc_throat_mm=None, scale=None):
    """Copy of g with user corrections from the review screen:
      N            channel count (channel size kept; the land width follows the pitch change)
      x_a, x_b     cooled range [mm]
      Rc_throat_mm throat curvature radius used by Bartz (None = fitted from the contour)
      scale        {'t_wall': s, 'w_land': s, 'A_ch': s}; A_ch scales the channel section similarly
                   (w, h, Dh, perimeter by sqrt(s)).
    Recorded in meta['edits'] so saved results show what was changed."""
    e = g.copy()
    edits = {}
    if N is not None and int(N) != int(round(np.nanmedian(e.n_ch))):
        N = int(N)
        if not 1 <= N <= 2000:
            raise InputError('err_value_range', name='n_ch', v=N, lo=1, hi=2000)
        pitch = e.w + e.w_land
        n_old = e.n_ch.copy()
        e.n_ch = np.full_like(e.n_ch, N)
        e.w_land = pitch * n_old / N - e.w
        if np.any(e.w_land <= 0):
            raise InputError('err_geom_nonpositive', name='w_land', x=float(e.x[np.argmax(e.w_land <= 0)]))
        e.meta['N'] = N
        edits['N'] = N
    for k, v in (('x_cool_a', x_a), ('x_cool_b', x_b)):
        if v is not None:
            v = float(v)
            if not (e.x[0] - 1e-6 <= v <= e.x[-1] + 1e-6):
                raise InputError('err_value_range', name='x', v=v, lo=round(float(e.x[0]), 2), hi=round(float(e.x[-1]), 2))
            e.meta[k] = v
            edits[k] = v
    if Rc_throat_mm is not None:
        rc = float(Rc_throat_mm)
        if not 0 < rc < 1e4:
            raise InputError('err_value_range', name='Rc_throat_mm', v=rc, lo=0, hi=1e4)
        e.meta['Rc_throat_mm'] = rc
        edits['Rc_throat_mm'] = rc
    for k, s in (scale or {}).items():
        if k not in EDIT_SCALES or s is None or float(s) == 1.0:
            continue
        s = float(s)
        if not 0.05 < s < 20:
            raise InputError('err_value_range', name=k, v=s, lo=0.05, hi=20)
        if k == 'A_ch':
            f = math.sqrt(s)
            pitch = e.w + e.w_land
            e.A_ch = e.A_ch * s
            for q in ('P_ch', 'Dh', 'w', 'h'):
                setattr(e, q, getattr(e, q) * f)
            e.w_land = pitch - e.w
            if np.any(e.w_land <= 0):
                raise InputError('err_geom_nonpositive', name='w_land', x=float(e.x[np.argmax(e.w_land <= 0)]))
        else:
            setattr(e, k, getattr(e, k) * s)
        edits['scale_' + k] = s
    if edits:
        e.meta['edits'] = dict(e.meta.get('edits', {}), **edits)
    return e
