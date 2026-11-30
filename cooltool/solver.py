"""Steady 1D regenerative-cooling solver (no calibration tables; correlations only).

Per axial station: hot gas (Cantera equilibrium + Bartz / Ambrok) -> radial conduction through the hot wall (k(T) of
the wall material, cylindrical) with a 2D analytical cross-section model (rib as a fin with the Lau-Tan lateral Biot
correction; monolithic closeout roof as a second fin coupled at the rib tip; 12-harmonic Fourier spreading across the
pitch for the peak hot-wall temperature; implicit zero-sum axial wall conduction between stations, adiabatic ends).
Coolant h_c: Gnielinski (entrance and roughness factors) x signed curvature factor of the centre-line normal curvature
(Niino et al.) x variable-property wall-layer factor (wallayer.py; also on friction); laminar developing flow (VDI G1
+ Shah developing friction with rectangular aspect-ratio factors + Ito curved-pipe Dean friction) below Re 2300,
blended to Re 4000, with smooth near-critical continuity across 0.94..1.00 Pc. The coolant is marched along the channel
with coupled total-enthalpy energy and compressible momentum balances (friction incl. roughness and total 3-D
curvature, plus acceleration). An outer loop couples chamber pressure (m_dot c*/A_t), regenerative enthalpy pick-up of
the fuel, axial wall conduction and, optionally, the jacket pressure (outlet = Pc + injector pressure drop).

Units: SI internally (geometry from Geometry in mm is converted here).
"""
import math
import time

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from .coolant import get_coolant
from .errors import InputError, SolverError
from .gas import HotGas, FUELS, OXIDIZERS
from .materials import Material, MATERIALS
from .wallayer import WallFactor

G0 = 9.80665
VERSION = 'cooltool-1.0'

DEFAULTS = dict(
    coolant='IPA', mdot_c=0.08, T_in=293.15,
    p_mode='inlet', P_in=60e5, dP_inj=10e5, CdA_mm2=None,
    coolant_is_fuel=True, mdot_fuel=None,
    fuel='IPA', oxidizer='N2O', of_mode='OF', OF=4.7, mdot_ox=None,
    pc_mode='flow', Pc=40e5, eta_cstar=1.0,
    material='CuCrZr', k_const=None, T_allow=None, roughness_um=30.0,
    inlet_end='exit', C_hg=1.0, gas_model='bartz', q_rad=0.0, frozen=False,
)
GAS_MODELS = ('bartz', 'ambrok')
K_RELAM = 3e-6      # acceleration parameter above which a turbulent boundary layer starts to relaminarize


class Case:
    """Input set. All values SI. Use Case(**kw); validate() raises InputError with a readable key."""

    def __init__(self, **kw):
        bad = set(kw) - set(DEFAULTS)
        if bad:
            raise InputError('err_unknown_input', keys=', '.join(sorted(bad)))
        d = dict(DEFAULTS); d.update(kw)
        self.__dict__.update(d)

    def to_dict(self):
        return {k: getattr(self, k) for k in DEFAULTS}

    def validate(self):
        def pos(name, v, lo=0.0, hi=float('inf')):
            try:
                ok = v is not None and math.isfinite(float(v)) and lo < float(v) < hi
            except (TypeError, ValueError):
                ok = False
            if not ok:
                sc = {'P_in': 1e5, 'dP_inj': 1e5, 'Pc': 1e5}.get(name, 1.0)   # messages in user units (bar)
                vv = v / sc if isinstance(v, (int, float)) else v
                raise InputError('err_value_range', name=name, v=vv, lo=lo / sc, hi=hi / sc)
        pos('mdot_c', self.mdot_c, 0.0, 1e3)
        pos('T_in', self.T_in, 10.0, 1500.0)
        if self.p_mode not in ('inlet', 'injector_dp', 'injector_cda'):
            raise InputError('err_choice', name='p_mode', v=self.p_mode)
        if self.p_mode == 'inlet':
            pos('P_in', self.P_in, 1e4, 1e9)
        elif self.p_mode == 'injector_dp':
            pos('dP_inj', self.dP_inj, 0.0, 1e9)
        else:
            pos('CdA_mm2', self.CdA_mm2, 0.0, 1e6)
        if self.fuel not in FUELS:
            raise InputError('err_fuel', name=self.fuel)
        if self.oxidizer not in OXIDIZERS:
            raise InputError('err_oxidizer', name=self.oxidizer)
        if self.of_mode == 'OF':
            pos('OF', self.OF, 0.05, 40.0)
        elif self.of_mode == 'mdot_ox':
            pos('mdot_ox', self.mdot_ox, 0.0, 1e4)
        else:
            raise InputError('err_choice', name='of_mode', v=self.of_mode)
        if not self.coolant_is_fuel or self.mdot_fuel is not None:
            pos('mdot_fuel', self.mdot_fuel, 0.0, 1e4)
        if self.pc_mode not in ('flow', 'given'):
            raise InputError('err_choice', name='pc_mode', v=self.pc_mode)
        if self.pc_mode == 'given':
            pos('Pc', self.Pc, 1e4, 1e9)
        pos('eta_cstar', self.eta_cstar, 0.5, 1.05)
        if self.material not in MATERIALS and self.k_const is None:
            raise InputError('err_material', mat=self.material)
        if self.k_const is not None:
            pos('k_const', self.k_const, 0.1, 5000.0)
        if self.T_allow is not None:
            pos('T_allow', self.T_allow, 200.0, 4000.0)
        if self.roughness_um is None or not (0 <= float(self.roughness_um) < 500):
            raise InputError('err_value_range', name='roughness_um', v=self.roughness_um, lo=0, hi=500)
        if self.inlet_end not in ('exit', 'injector'):
            raise InputError('err_choice', name='inlet_end', v=self.inlet_end)
        pos('C_hg', self.C_hg, 0.05, 5.0)
        if self.gas_model not in GAS_MODELS:
            raise InputError('err_choice', name='gas_model', v=self.gas_model)
        if not (0 <= float(self.q_rad) < 1e8):
            raise InputError('err_value_range', name='q_rad', v=self.q_rad, lo=0, hi=1e8)
        if self.coolant_is_fuel and self.coolant != self.fuel and not (
                self.coolant == 'n-Dodecane' and self.fuel == 'RP-1'):
            raise InputError('err_coolant_fuel_mismatch', c=self.coolant, f=self.fuel)

    @property
    def m_fuel(self):
        if self.mdot_fuel is not None:
            return float(self.mdot_fuel)
        return float(self.mdot_c)


# ---------------------------------------------------------------------------------------------- correlations
def f_colebrook(Re, rel_rough):
    """Turbulent Darcy friction factor (Colebrook-White via 2 Newton steps from Haaland; accurate to <1e-7)."""
    Re = max(Re, 100.0)
    rr = max(rel_rough, 0.0)
    inv_sq = -1.8 * math.log10((rr / 3.7) ** 1.11 + 6.9 / Re)
    for _ in range(2):
        arg = rr / 3.7 + 2.51 * inv_sq / Re
        g = inv_sq + 2.0 * math.log10(arg)
        dg = 1.0 + 2.0 * (2.51 / Re) / (arg * math.log(10.0))
        inv_sq -= g / dg
    return 1.0 / (inv_sq * inv_sq)


_NU3_LOG_WH = np.log([0.05, 0.1, 0.125, 0.1667, 0.25, 0.3333, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 20.0])
_NU3_VAL = np.array([7.605, 7.048, 6.796, 6.411, 5.763, 5.252, 4.542, 3.572, 3.141, 3.240, 3.440, 3.814, 4.087,
                     4.284, 4.766])


def _laminar_duct_factors(w, h, A):
    """Fully-developed laminar (f*Re, Nu_H1) accounting for rectangular aspect ratio (Shah & London 1978: Eq. 337
    for friction and 3-sided heated, insulated-roof H1 for Nu), smoothly blended with circular pipe (64, 4.364)
    using cross-section fill ratio A/(w*h)."""
    wh = max(w, 1e-12) / max(h, 1e-12)
    fill = A / max(w * h, 1e-18)
    if fill <= 0.80:
        return 64.0, 4.364
    a = min(wh, 1.0 / wh)
    fre_rect = 96.0 * (1.0 - 1.3553 * a + 1.9467 * a ** 2 - 1.7012 * a ** 3 + 0.9564 * a ** 4 - 0.2537 * a ** 5)
    nu_rect = float(np.interp(math.log(wh), _NU3_LOG_WH, _NU3_VAL))
    if fill >= 0.90:
        return fre_rect, nu_rect
    b = (fill - 0.80) / 0.10
    return 64.0 + b * (fre_rect - 64.0), 4.364 + b * (nu_rect - 4.364)


def _fapp_re(xp, fre_fd=64.0):
    """Shah (1978) apparent Fanning f*Re for developing laminar flow."""
    xp = max(xp, 1e-7)
    f16 = fre_fd * 0.25
    s = 3.44 / math.sqrt(xp)
    return s + (f16 + 1.25 / (4.0 * xp) - s) / (1.0 + 0.00021 / (xp * xp))


def f_lam_dev(Re, Dh, z, fre_fd=64.0):
    """Local Darcy friction factor for hydrodynamically developing laminar flow: d(f_app * z)/dz."""
    z = max(z, 1e-5)
    dz = 0.02 * z
    Re = max(Re, 1.0)
    inv = 1.0 / (Dh * Re)
    gp = _fapp_re((z + dz) * inv, fre_fd) * (z + dz)
    gm = _fapp_re((z - dz) * inv, fre_fd) * (z - dz)
    return max(4.0 * (gp - gm) / (2.0 * dz) / Re, fre_fd / Re)


def f_curv_lam(Re, Dh, ktot):
    """Ito (1959) / White laminar curved-pipe friction multiplier vs Dean number De = Re * sqrt(Dh * k / 2)."""
    De = Re * math.sqrt(max(0.5 * Dh * ktot, 0.0))
    if De <= 11.6:
        return 1.0
    a = 1.0 - (11.6 / De) ** 0.45
    return min(1.0 / max(1.0 - a ** (1.0 / 0.45), 0.1), 5.0)


def f_curv_turb(Re, Dh, ktot):
    """Ito (1959) turbulent curved-pipe friction multiplier."""
    if ktot <= 0.0:
        return 1.0
    Dnf = Re * (0.5 * Dh * ktot) ** 2
    return min(Dnf ** 0.05, 1.3) if Dnf > 1.0 else 1.0


RE_LAM, RE_TURB = 2300.0, 4000.0


def _gam(Re):
    return 0.0 if Re < RE_LAM else (1.0 if Re >= RE_TURB else (Re - RE_LAM) / (RE_TURB - RE_LAM))


def nu_lam_developing(Re, Pr, Dh, z, nu_fd=4.364):
    """VDI Heat Atlas (G1): local Nu, constant heat flux, thermally and hydrodynamically developing; z from inlet."""
    z = max(z, 1e-6)
    n2 = 1.302 * (Re * Pr * Dh / z) ** (1.0 / 3.0)
    n3 = 0.462 * Pr ** (1.0 / 3.0) * (Re * Dh / z) ** 0.5
    return (nu_fd ** 3 + 0.6 ** 3 + (n2 - 0.6) ** 3 + n3 ** 3) ** (1.0 / 3.0)


def nu_turb(Re, Pr, Dh, z, rel_rough):
    """Gnielinski (smooth Colebrook friction), local entrance factor, roughness factor sqrt(f_r/f_s) <= 2."""
    f0 = f_colebrook(Re, 0.0)
    Nu = (f0 / 8.0) * (Re - 1000.0) * Pr / (1.0 + 12.7 * math.sqrt(f0 / 8.0) * (Pr ** (2.0 / 3.0) - 1.0))
    if rel_rough > 0.0:
        Nu *= min((f_colebrook(Re, rel_rough) / f0) ** 0.5, 2.0)
    Nu *= 1.0 + (1.0 / 9.0) * (Dh / max(z, Dh)) ** (2.0 / 3.0)
    return Nu


def nusselt(Re, Pr, Dh, z, rel_rough, curv, corr, nu_fd=4.364):
    """Laminar developing (VDI G1 with duct-shape Nu_fd; no fully-developed supercritical collapse) blended linearly
    to turbulent (x curvature x variable-property wall-layer factor) between Re 2300 and 4000."""
    gam = _gam(Re)
    Nu = 0.0
    if gam < 1.0:
        Nu += (1.0 - gam) * nu_lam_developing(min(Re, RE_LAM), Pr, Dh, z, nu_fd=nu_fd)
    if gam > 0.0:
        Nu += gam * nu_turb(max(Re, RE_TURB), Pr, Dh, z, rel_rough) * curv * corr
    return Nu


def friction_factor(Re, Dh, z, rel_rough, ktot, Ff, fre_fd=64.0):
    """Blended Darcy friction factor: developing curved laminar (Shah + Ito, duct-shape f*Re) to rough curved
    turbulent (Colebrook + Ito x wall-layer factor Ff)."""
    gam = _gam(Re)
    f = 0.0
    if gam < 1.0:
        Re_l = min(Re, RE_LAM)
        f += (1.0 - gam) * f_lam_dev(Re_l, Dh, z, fre_fd=fre_fd) * f_curv_lam(Re_l, Dh, ktot)
    if gam > 0.0:
        f += gam * f_colebrook(Re, rel_rough) * f_curv_turb(Re, Dh, ktot) * Ff
    return f


def _project_q_ax(q_raw, q_lo, Ag):
    """Exact active-set projection onto {q >= q_lo, sum(q * Ag) = 0} (monotone lock, finite termination)."""
    q = np.array(q_raw, float, copy=True)
    n = len(q)
    locked = np.zeros(n, dtype=bool)
    for _ in range(n + 1):
        newly = (~locked) & (q < q_lo)
        if np.any(newly):
            q[newly] = q_lo[newly]
            locked |= newly
        imbal = float(np.dot(q, Ag))
        if abs(imbal) <= 1e-12:
            break
        free = ~locked if imbal > 0.0 else np.ones(n, dtype=bool)
        if not np.any(free):
            break
        q[free] -= imbal / float(np.sum(Ag[free]))
        if not np.any((~locked) & (q < q_lo - 1e-12)):
            if abs(float(np.dot(q, Ag))) <= 1e-12:
                break
    return q


class _Station:
    __slots__ = ('x', 'r', 'eps', 'sup', 'A', 'Dh', 'w', 'h', 't', 'wl', 'w_fin', 'P_fin', 'w_roof', 't_close',
                 'dsdx', 'rc', 'beta', 'ah', 'N', 'valid', 'gasL', 'Taw', 'drdx', 'z', 'P', 'gr', 'ah_loc',
                 'Fh', 'Ff', 'Fh_sup', 'Ff_sup', 'fre_fd', 'nu_fd', 'kn', 'ktot', 'dsdx_a', 'J', 'K', 'q_ax',
                 'f_modes')


class Result:
    def __init__(self):
        self.arrays = {}
        self.summary = {}
        self.warnings = []
        self.case = {}
        self.geometry_meta = {}
        self.models = {}       # gas model -> Result of every model run for the same case (solve_models)

    def __getitem__(self, k):
        return self.arrays[k]


ARRAY_KEYS = ('x', 'r_hot', 'Tb', 'P', 'rho', 'vel', 'Re', 'hc', 'hg', 'Taw', 'q', 'Twg', 'Twc', 'eta_fin',
              'Tsat_margin', 'chf_ratio', 'phase', 'M', 'p_gas', 'A_ch', 'Dh', 't_wall', 'w_land', 'beta', 'F_h',
              'F_f', 'K_acc')


class Solver:
    def __init__(self, geometry, case, log=None, progress=None, _shared=None):
        self.g = geometry
        self.case = case
        self.log = log or (lambda s: None)
        self.progress = progress or (lambda frac, key, **kw: None)
        self._pb = (0.0, 1.0, 1, 0, 0)     # progress: base, span, marches expected, marches done, outer iteration
        self.warnings = []
        case.validate()
        sh = _shared or {}
        self.fluid = sh.get('fluid') or get_coolant(case.coolant)
        self.mat = Material(case.material, case.k_const, case.T_allow)
        self.wf = sh.get('wf') or WallFactor(self.fluid)
        self._gas_cache = sh.get('gas_cache') if 'gas_cache' in sh else {}
        self._build_stations()

    # ---------------------------------------------------------------------------------------------- geometry
    def _build_stations(self):
        g = self.g
        idx = g.cooled()
        if len(idx) < 5:
            raise InputError('err_cooled_short')
        for k in ('A_ch', 'P_ch', 'Dh', 'w', 'h', 't_wall', 'w_land', 'ds_dx', 'gap_ratio'):
            v = getattr(g, k)[idx]
            if not np.all(np.isfinite(v)) or np.any(v <= 0):
                bad = g.x[idx][~(np.isfinite(v) & (v > 0))]
                raise InputError('err_geom_nonpositive', name=k, x=float(bad[0]))
        x = g.x[idx]
        if np.any(np.diff(x) <= 0):
            raise InputError('err_geom_order')
        r = g.r_hot[idx]
        drdx = np.gradient(r, x)
        # normal curvature of the channel centre line seen from the hot wall (> 0: hot wall on the outside of the
        # bend): meridional curvature cos^2(beta) minus the helix wrap 1/r_c sin^2(beta); r_c smoothed over ~2 mm
        rc = g.r_c[idx] * 1e-3
        nw = max(1, int(round(1.0 / max(np.median(np.diff(x)), 1e-6))))
        if len(rc) > 2 * nw + 2:
            ker = np.ones(2 * nw + 1) / (2 * nw + 1)
            rcs = np.convolve(np.pad(rc, nw, mode='edge'), ker, mode='valid')
        else:
            rcs = rc
        xm = x * 1e-3
        rcp = np.gradient(rcs, xm)
        rcpp = np.gradient(rcp, xm)
        bt = np.radians(g.beta[idx])
        kn_all = rcpp / (1.0 + rcp ** 2) ** 1.5 * np.cos(bt) ** 2 - np.sin(bt) ** 2 / (rcs * np.sqrt(1.0 + rcp ** 2))
        # total 3-D channel curvature: sqrt(kn^2 + kg^2), where geodesic curvature kg = (dbeta/dx) / (ds/dx)
        dbdx = np.gradient(bt, xm)
        kg_all = dbdx / np.maximum(g.ds_dx[idx], 1.0)
        ktot_all = np.hypot(kn_all, kg_all)

        rt = g.r_t * 1e-3
        Rc = g.meta.get('Rc_throat_mm') or g.throat_curvature()
        if not math.isfinite(Rc) or Rc <= 0:
            Rc = g.r_t
            self.warn('warn_rc_default', rc=Rc)
        self.Rc_t = Rc * 1e-3
        self.At = math.pi * rt ** 2
        self.Dt = 2.0 * rt
        # gas-side boundary-layer history for the Ambrok model: J = int r^-0.75 / pi ds along the full hot-gas wall
        # contour from the injector face (half a slice before the first contour slice; falls back to cooled x/r_hot)
        cx_raw = np.asarray(g.contour_x, float)
        cr_raw = np.asarray(g.contour_r, float)
        use_contour = False
        if cx_raw.ndim == 1 and cr_raw.ndim == 1 and len(cx_raw) == len(cr_raw) and len(cx_raw) >= 2:
            cfin = np.isfinite(cx_raw) & np.isfinite(cr_raw) & (cr_raw > 0)
            if (int(np.count_nonzero(cfin)) >= 2 and np.all(np.diff(cx_raw[cfin]) > 0)
                    and cx_raw[cfin][0] <= x[0] + 1e-6 and cx_raw[cfin][-1] >= x[-1] - 1e-6):
                xg, rg = cx_raw[cfin] * 1e-3, cr_raw[cfin] * 1e-3
                use_contour = True
        if not use_contour:
            fin = np.isfinite(g.x) & np.isfinite(g.r_hot) & (g.r_hot > 0)
            xg, rg = g.x[fin] * 1e-3, g.r_hot[fin] * 1e-3
        x_face = xg[0] - 0.5 * (xg[1] - xg[0])
        xj = np.r_[x_face, xg]
        rj = np.r_[rg[0], rg]
        ds_wall = np.hypot(np.diff(xj), np.diff(rj))
        fj = rj ** -0.75 / math.pi
        Jg = np.r_[0.0, np.cumsum(0.5 * (fj[1:] + fj[:-1]) * ds_wall)]
        order = idx if self.case.inlet_end == 'injector' else idx[::-1]
        st = []
        for i in order:
            s = _Station()
            s.x = g.x[i] * 1e-3
            s.r = g.r_hot[i] * 1e-3
            s.eps = (g.r_hot[i] / g.r_t) ** 2
            s.sup = g.x[i] > g.x_t
            s.A = g.A_ch[i] * 1e-6
            s.Dh = g.Dh[i] * 1e-3
            s.w = g.w[i] * 1e-3
            s.h = g.h[i] * 1e-3
            s.t = g.t_wall[i] * 1e-3
            s.wl = g.w_land[i] * 1e-3
            s.dsdx = g.ds_dx[i]
            s.rc = g.r_c[i] * 1e-3
            s.beta = math.radians(g.beta[i])
            s.N = int(round(g.n_ch[i]))
            s.drdx = float(np.interp(g.x[i], x, drdx))
            s.ah = 2.0 * math.pi * s.r * math.sqrt(1.0 + s.drdx ** 2) / s.N   # hot area per channel per m of x
            s.valid = bool(g.valid[i])
            s.P = g.P_ch[i] * 1e-3
            s.gr = max(float(g.gap_ratio[i]), 1e-3)
            s.ah_loc = s.ah / s.gr        # hot area per channel at the local channel spacing
            # Fin wetted perimeter split cleanly into floor (w), sidewalls (P_fin <= 2h), and closeout roof (w_roof)
            s.P_fin = min(max(s.P - s.w, 0.0), 2.0 * s.h)
            s.w_roof = min(max(s.P - s.w - s.P_fin, 0.0), s.w)
            tc_mm = float(g.t_close[i]) if i < len(g.t_close) else float('nan')
            s.t_close = tc_mm * 1e-3 if (math.isfinite(tc_mm) and tc_mm > 0.0) else float('nan')
            # Effective mean fin conduction thickness: equals w_land for rectangular channels; accounts for wider
            # mean land beside circular/teardrop channels when w_land is the minimum pinch width
            pitch_loc = 2.0 * math.pi * s.rc / (s.N * s.gr) * math.cos(s.beta)
            if abs((s.wl + s.w) - pitch_loc) < 0.08 * max(pitch_loc, 1e-6):
                s.w_fin = s.wl + max(s.w - s.A / max(s.h, 1e-9), 0.0)
            else:
                s.w_fin = s.wl
            s.Fh = s.Ff = s.Fh_sup = s.Ff_sup = 1.0
            s.q_ax = 0.0
            s.fre_fd, s.nu_fd = _laminar_duct_factors(s.w, s.h, s.A)
            # Precompute 12 Fourier harmonics for exact 2D lateral spreading across the hot-wall pitch (w + w_fin)
            p_2d = s.w + s.w_fin
            modes = []
            if s.w > 0.0 and s.w_fin > 0.0 and p_2d > 0.0:
                for n in range(1, 13):
                    lam = 2.0 * math.pi * n / p_2d
                    lt = min(lam * s.t, 40.0)
                    sn = math.sin(math.pi * n * s.w / p_2d)
                    an = 2.0 / (math.pi * n) * sn
                    c_cc = (2.0 * sn * sn / ((math.pi * n) ** 2)) * (p_2d * p_2d / (s.w * s.w_fin))
                    modes.append((lam, math.sinh(lt), math.cosh(lt), an, c_cc, -1.0 if (n & 1) else 1.0))
            s.f_modes = tuple(modes)
            s.kn = float(np.interp(g.x[i], x, kn_all))
            s.ktot = float(np.interp(g.x[i], x, ktot_all))
            # the boundary-layer growth length starts at the injector face, where Ambrok's h ~ s^-0.2 is singular; the
            # wall spreads heat axially over about its own thickness, so no station sees a shorter growth length
            # (keeps the result independent of the slice spacing)
            s.J = max(float(np.interp(s.x, xj, Jg)), s.t * s.r ** -0.75 / math.pi)
            s.K = 0.0
            st.append(s)
        # wetted area per unit hot area changes abruptly where the wall curvature steps (tangency points); the wall
        # spreads heat axially over roughly its own depth, so the coolant-side area factor ds/dx is averaged over
        # +-(t + h) around each station (the path length for friction keeps the local value)
        xs = np.array([q.x for q in st])
        ds_loc = np.array([q.dsdx for q in st])
        for q in st:
            half = q.t + q.h
            m = np.abs(xs - q.x) <= half
            q.dsdx_a = float(np.mean(ds_loc[m])) if np.any(m) else q.dsdx
        z = 0.0
        for i, s in enumerate(st):   # path length from the channel inlet (half a step for the first station)
            if i == 0:
                z = 0.5 * abs(st[1].x - s.x) * s.dsdx
            else:
                z += abs(s.x - st[i - 1].x) * 0.5 * (s.dsdx + st[i - 1].dsdx)
            s.z = z
        self.st = st
        self.N = st[0].N
        if max(s.gr for s in st) > 1.05:
            self.warn('warn_wide_land', r=max(s.gr for s in st))
        eps_max = max(s.eps for s in st if s.sup) if any(s.sup for s in st) else 1.0
        self.eps_max = eps_max

    def warn(self, key, **kw):
        if (key, kw) not in self.warnings:
            self.warnings.append((key, kw))

    # ------------------------------------------------------------------------------------------- wall model
    def _nc_weight(self, P):
        """Smooth blend weight in (0, 1) across 0.94..1.00 Pc to eliminate critical-pressure crossing cliffs."""
        Pc = self.fluid.Pcrit
        if P >= Pc or P <= 0.94 * Pc:
            return 0.0
        return (P / Pc - 0.94) / 0.06

    def _coolant_hc_single(self, s, bulk, P, m_ch, Fh):
        """Twc-independent coolant heat-transfer coefficient hc [W/m2K] and Reynolds number at one state."""
        fl = self.fluid
        G = m_ch / s.A
        Re = G * s.Dh / bulk.mu
        rr = self.case.roughness_um * 1e-6 / s.Dh
        # curvature (Niino et al. 1982): Nu x Dn^(+-0.05), + when the hot wall is on the outside of the bend
        curv = 1.0
        Dn = Re * (0.5 * s.Dh * abs(s.kn)) ** 2
        if Dn > 1.0:
            curv = min(max(Dn ** (0.05 if s.kn > 0.0 else -0.05), 0.7), 1.3)
        if bulk.phase == 'TP':
            # Saturated-liquid lower bound up to x = 0.9; smooth post-dryout ramp to saturated vapour over 0.9..1.0
            t_min_l = fl.Tmin_P(P) + 0.1 if hasattr(fl, 'Tmin_P') else fl.Tmin
            Ls = fl.props_PT(P, max(bulk.T - 0.5, t_min_l))
            Re_l = G * s.Dh / Ls.mu
            Nu_l = nusselt(Re_l, Ls.Pr, s.Dh, s.z, rr, curv, 1.0, nu_fd=s.nu_fd)
            hc_l = Nu_l * Ls.k / s.Dh
            if bulk.x > 0.9:
                Vs = fl.props_PT(P, min(bulk.T + 0.5, fl.Tmax))
                Re_v = G * s.Dh / Vs.mu
                Nu_v = nusselt(Re_v, Vs.Pr, s.Dh, s.z, rr, curv, 1.0, nu_fd=s.nu_fd)
                hc_v = Nu_v * Vs.k / s.Dh
                a = min(max((bulk.x - 0.9) / 0.1, 0.0), 1.0)
                hc = (1.0 - a) * hc_l + a * hc_v
            else:
                hc = hc_l
            return hc, Re_l
        Nu = nusselt(Re, bulk.Pr, s.Dh, s.z, rr, curv, Fh, nu_fd=s.nu_fd)
        hc = Nu * bulk.k / s.Dh
        return hc, Re

    def _coolant_hc(self, s, bulk, P, m_ch):
        """Coolant hc and Re with single-pass smooth near-critical continuity across 0.94..1.00 Pc."""
        hc, Re = self._coolant_hc_single(s, bulk, P, m_ch, s.Fh)
        w_nc = self._nc_weight(P)
        if w_nc > 0.0:
            P_sup = min(self.fluid.Pcrit * 1.002, self.fluid.Pmax)
            try:
                bulk_sup = self.fluid.state(P_sup, bulk.h)
                hc_s, Re_s = self._coolant_hc_single(s, bulk_sup, P_sup, m_ch, s.Fh_sup)
                hc = (1.0 - w_nc) * hc + w_nc * hc_s
                Re = (1.0 - w_nc) * Re + w_nc * Re_s
            except SolverError:
                pass
        return hc, Re

    def _wall(self, s, bulk, P, m_ch, gas):
        Taw = gas.Taw(s.gasL)
        Tb = bulk.T
        if Taw <= Tb:
            raise SolverError('err_taw_below_tb', x=s.x * 1e3)
        hc, Re = self._coolant_hc(s, bulk, P, m_ch)
        mf = self.mdot_tot / self.At
        if self.case.gas_model == 'ambrok':
            hg_base = gas.ambrok_base(s.r, self.mdot_tot, s.J, self.case.C_hg)
        else:
            hg_base = gas.bartz_base(s.eps, self.Dt, self.Rc_t, mf, self.case.C_hg)
        Rw = s.r * math.log(1.0 + s.t / s.r)     # m: q_wall * Rw / k = Twg_mean - Twc
        mat_k = self.mat.k
        mat_km = self.mat.k_mean
        gas_sig = gas.sigma
        gasL = s.gasL
        q_rad = self.case.q_rad
        q_ax = s.q_ax
        sw, sh, sPfin, swfin, swroof, stclose = s.w, s.h, s.P_fin, s.w_fin, s.w_roof, s.t_close
        has_roof = math.isfinite(stclose) and stclose > 0.0 and swroof > 0.0
        p_2d = sw + swfin
        f_fl = sw / p_2d
        f_ld = swfin / p_2d
        proj = s.dsdx_a / s.ah_loc
        f_modes = s.f_modes
        hg_ref = hg_base * gas_sig(gasL, min(max(Tb + 250.0, 400.0), Taw))
        out = {}

        def _fin_and_2d(kw, hg_use):
            # 1. Exact 2D parabolic lateral Biot resistance inside the rib (Lau & Tan 1973)
            hc_f = 1.0 / (1.0 / hc + swfin / (6.0 * kw))
            m = math.sqrt((sPfin / max(sh, 1e-12)) * hc_f / (kw * swfin))
            mL = m * sh
            th = math.tanh(mL)
            eta0 = th / mL if mL > 1e-9 else 1.0
            # 2. Convective-tip closeout roof fin (Incropera & DeWitt Table 3.4) when monolithic t_close is present
            if has_roof:
                hc_r = 1.0 / (1.0 / hc + stclose / (3.0 * kw))
                mr = math.sqrt(hc_r / (kw * stclose))
                mrL = mr * 0.5 * swroof
                eta_r = math.tanh(mrL) / mrL if mrL > 1e-9 else 1.0
                R_roof = 1.0 / max(eta_r * hc_r * swroof, 1e-12) + 0.25 * (swfin + stclose) / (
                    kw * max(stclose, swfin))
                bi = (1.0 / (R_roof * swfin)) / max(m * kw, 1e-12)
                K_fin = (hc_f * sPfin * eta0 + 1.0 / R_roof) / (1.0 + bi * th)
            else:
                K_fin = hc_f * sPfin * eta0
            # 3. Exact 2D Fourier lateral spreading resistance across hot-wall slab (pitch p_2d = w + w_fin)
            h_fl = hc
            h_ld = max(K_fin / max(swfin, 1e-12), 1e-9)
            G_cc = 0.0
            for lam, sh_lt, ch_lt, _an, c_cc, _sgn in f_modes:
                kl = kw * lam
                denom = kl * sh_lt + hg_use * ch_lt
                G_cc += c_cc * (kl * ch_lt + hg_use * sh_lt) / (kl * denom)
            r_fl = 1.0 / h_fl + G_cc
            r_ld = 1.0 / h_ld + G_cc
            denom_r = f_fl * r_ld + f_ld * r_fl
            w_fl = r_ld / denom_r
            w_ld = r_fl / denom_r
            R_pitch = f_fl * w_fl / h_fl + f_ld * w_ld / h_ld
            U_cool = proj * p_2d / R_pitch
            eta_eff = min(max(K_fin / max(hc * (sPfin + (swroof if has_roof else 0.0)), 1e-12), 0.0), 1.0)
            return U_cool, eta_eff, w_fl, w_ld

        def resid(Twc):
            kw = mat_k(Twc)
            U_cool, eta_eff, w_fl, w_ld = _fin_and_2d(kw, hg_ref)
            q_cool = U_cool * (Twc - Tb)
            q_wall = q_cool - 0.5 * q_ax
            Twg_m = Twc + q_wall * Rw / kw
            Twg_m = Twc + q_wall * Rw / mat_km(Twc, Twg_m)
            Twg_m = Twc + q_wall * Rw / mat_km(Twc, Twg_m)
            hg = hg_base * gas_sig(gasL, max(Twg_m, 200.0))
            qg = hg * (Taw - Twg_m) + q_rad
            out['q'] = q_cool; out['q_gas'] = qg; out['eta'] = eta_eff; out['Twg_mean'] = Twg_m
            out['hg'] = hg; out['Twc'] = Twc; out['U_cool'] = U_cool; out['kw'] = kw
            out['w_fl'] = w_fl; out['w_ld'] = w_ld
            return (qg + q_ax) - q_cool

        # Bracket Twc cleanly (note q_ax can be negative at a sharp peak, never below -qg in equilibrium)
        lo = Tb + 1e-4
        flo = resid(lo)
        if flo < 0.0:
            # Extremely rare case: negative axial flux exceeds local gas flux at Tb -> drop axial flux locally
            q_ax = 0.0
            flo = resid(lo)
            if flo < 0.0:
                raise SolverError('err_wall_bracket', x=s.x * 1e3)
        hi = Taw - 1e-3
        fhi = resid(hi)
        if fhi > 0.0:
            for mult in (1.25, 1.6, 2.2, 3.5):
                hi_try = Tb + mult * (Taw - Tb)
                if resid(hi_try) < 0.0:
                    hi = hi_try
                    fhi = -1.0
                    break
            if fhi > 0.0:
                raise SolverError('err_wall_bracket', x=s.x * 1e3)
        Twc_sol = brentq(resid, lo, hi, xtol=1e-4, rtol=1e-10, maxiter=100)
        resid(Twc_sol)
        # Re-evaluate 2D hot-wall peak temperature excess above Twg_mean using exact converged hg & k_mean
        kw_m = mat_km(Twc_sol, out['Twg_mean'])
        hg_sol = out['hg']
        G_land = 0.0
        G_floor = 0.0
        for lam, sh_lt, ch_lt, an, _c_cc, sgn in f_modes:
            R_g = 1.0 / (kw_m * lam * sh_lt + hg_sol * ch_lt)
            G_land += an * R_g * sgn
            G_floor += an * R_g
        q_proj = out['q'] / (proj * p_2d)
        dQ = (out['w_fl'] - out['w_ld']) * q_proj
        dT_2d = max(-dQ * G_land, -dQ * G_floor, 0.0)
        out['Twg'] = out['Twg_mean'] + dT_2d
        out['hc'] = hc; out['Re'] = Re; out['Taw'] = Taw
        if Twc_sol > self.fluid.Tmax and (self.fluid.Tsat(P) is None or bulk.phase != 'L'):
            self.warn('warn_wall_props_clamped', T=self.fluid.Tmax)
        return out

    def _solve_station(self, s, bulk, P, m_ch, gas, max_it=8):
        """Solve wall temperature coupled to the turbulent wall-layer property factors (Fh, Ff) at this station."""
        wsol = self._wall(s, bulk, P, m_ch, gas)
        w_nc = self._nc_weight(P)
        if (bulk.phase == 'TP' and w_nc == 0.0) or wsol['Re'] < RE_LAM:
            s.Fh = s.Ff = s.Fh_sup = s.Ff_sup = 1.0
            wsol['Fh'] = wsol['Ff'] = 1.0
            return wsol
        wf = self.wf
        P_sup = min(self.fluid.Pcrit * 1.002, self.fluid.Pmax) if w_nc > 0.0 else P
        bulk_sup = None
        if w_nc > 0.0:
            try:
                bulk_sup = self.fluid.state(P_sup, bulk.h)
            except SolverError:
                w_nc = 0.0
        for _ in range(max_it):
            Re = max(wsol['Re'], RE_TURB)
            if w_nc > 0.0:
                Fh_sup_new, Ff_sup_new = wf(P_sup, bulk_sup.T, wsol['Twc'], Re, 'S', turb=True)
                if bulk.phase == 'TP':
                    Fh_sub_new, Ff_sub_new = 1.0, 1.0
                else:
                    Fh_sub_new, Ff_sub_new = wf(P, bulk.T, wsol['Twc'], Re, bulk.phase, turb=True)
                s.Ff = Ff_sub_new
                s.Ff_sup = Ff_sup_new
                err = max(abs(Fh_sub_new - s.Fh), abs(Fh_sup_new - s.Fh_sup))
                if err < 0.004:
                    s.Fh, s.Fh_sup = Fh_sub_new, Fh_sup_new
                    wsol = self._wall(s, bulk, P, m_ch, gas)
                    break
                s.Fh += 0.65 * (Fh_sub_new - s.Fh)
                s.Fh_sup += 0.65 * (Fh_sup_new - s.Fh_sup)
                wsol = self._wall(s, bulk, P, m_ch, gas)
            else:
                Fh_new, Ff_new = wf(P, bulk.T, wsol['Twc'], Re, bulk.phase, turb=True)
                s.Ff = s.Ff_sup = Ff_new
                if abs(Fh_new - s.Fh) < 0.004:
                    s.Fh = s.Fh_sup = Fh_new
                    wsol = self._wall(s, bulk, P, m_ch, gas)
                    break
                s.Fh += 0.65 * (Fh_new - s.Fh)
                s.Fh_sup = s.Fh
                wsol = self._wall(s, bulk, P, m_ch, gas)
        if w_nc > 0.0:
            wsol['Fh'] = (1.0 - w_nc) * s.Fh + w_nc * s.Fh_sup
            wsol['Ff'] = (1.0 - w_nc) * s.Ff + w_nc * s.Ff_sup
        else:
            wsol['Fh'], wsol['Ff'] = s.Fh, s.Ff
        return wsol

    def _update_axial_conduction(self, wall_rec, relax=0.8):
        """Implicit 1D axial wall conduction along the hot liner + ribs (exact zero-sum energy conservation)."""
        n = len(wall_rec)
        if n < 3:
            return
        # Order by increasing x
        rec = sorted(wall_rec, key=lambda r: r['s'].x)
        xs = np.array([r['s'].x for r in rec])
        rs = np.array([r['s'].r for r in rec])
        dx_c = np.empty(n)
        dx_c[0] = 0.5 * (xs[1] - xs[0])
        dx_c[1:-1] = 0.5 * (xs[2:] - xs[:-2])
        dx_c[-1] = 0.5 * (xs[-1] - xs[-2])
        Ag = np.array([r['s'].ah * r['s'].N for r in rec]) * dx_c
        # Axial conduction area: hot wall liner + fin ribs
        Aax = np.empty(n)
        kw = np.empty(n)
        Ug = np.empty(n)
        Uc = np.empty(n)
        Taw = np.empty(n)
        Tb = np.empty(n)
        for j, r in enumerate(rec):
            s = r['s']
            w = r['w']
            kw_j = self.mat.k(0.5 * (w['Twg_mean'] + w['Twc']))
            kw[j] = kw_j
            a_liner = 2.0 * math.pi * (s.r + 0.5 * s.t) * s.t
            a_ribs = s.N * s.w_fin * s.h * math.cos(s.beta)
            Aax[j] = a_liner + a_ribs
            Rw_half = 0.5 * s.r * math.log(1.0 + s.t / s.r) / kw_j
            Ug[j] = Ag[j] / (1.0 / max(w['hg'], 1e-6) + Rw_half)
            Uc[j] = Ag[j] / (Rw_half + 1.0 / max(w['U_cool'], 1e-6))
            Taw[j] = w['Taw']
            Tb[j] = r['Tb']
        ds = np.hypot(np.diff(xs), np.diff(rs))
        # Face conductances between j and j+1 (harmonic conductivity x mean area / arc length)
        k_face = 2.0 * kw[:-1] * kw[1:] / np.maximum(kw[:-1] + kw[1:], 1e-12)
        G_ax = k_face * 0.5 * (Aax[:-1] + Aax[1:]) / np.maximum(ds, 1e-9)
        ab = np.zeros((3, n))
        diag = Ug + Uc
        diag[:-1] += G_ax
        diag[1:] += G_ax
        ab[0, 1:] = -G_ax
        ab[1, :] = diag
        ab[2, :-1] = -G_ax
        rhs = Ug * Taw + Uc * Tb + self.case.q_rad * Ag
        Tm = solve_banded((1, 1), ab, rhs)
        Q_net = np.zeros(n)
        flux_face = G_ax * (Tm[1:] - Tm[:-1])  # W flowing from j+1 into j
        Q_net[:-1] += flux_face
        Q_net[1:] -= flux_face
        # Exact active-set projection onto {q >= -0.85*q_gas, sum(q * Ag) = 0}, also verified after relaxation
        q_lo = np.array([-0.85 * max(r['w']['q_gas'], 0.0) for r in rec], float)
        q_new = _project_q_ax(Q_net / np.maximum(Ag, 1e-18), q_lo, Ag)
        q_old = np.array([r['s'].q_ax for r in rec], float)
        q_upd = _project_q_ax(q_old + relax * (q_new - q_old), q_lo, Ag)
        for j, r in enumerate(rec):
            r['s'].q_ax = float(q_upd[j])

    def _coolant_f(self, s, bulk, P, Re, rough_m):
        """Darcy friction factor with single-pass smooth near-critical continuity across 0.94..1.00 Pc."""
        rr = rough_m / s.Dh
        f = friction_factor(Re, s.Dh, s.z, rr, s.ktot, s.Ff, fre_fd=s.fre_fd)
        w_nc = self._nc_weight(P)
        if w_nc > 0.0:
            P_sup = min(self.fluid.Pcrit * 1.002, self.fluid.Pmax)
            try:
                bulk_sup = self.fluid.state(P_sup, bulk.h)
                Re_s = (Re * bulk.mu) / max(bulk_sup.mu, 1e-12)
                f_s = friction_factor(Re_s, s.Dh, s.z, rr, s.ktot, s.Ff_sup, fre_fd=s.fre_fd)
                f = (1.0 - w_nc) * f + w_nc * f_s
            except SolverError:
                pass
        return f

    # --------------------------------------------------------------------------------------------- jacket march
    def _march(self, P_in, gas, store=False, warm=False):
        fl = self.fluid
        c = self.case
        m_ch = c.mdot_c / self.N
        P = P_in
        h = fl.h_PT(P, c.T_in)
        rows = []
        wall_rec = []
        Q = 0.0
        prev = None
        base, span, n_exp, n_done, k_out = self._pb
        nst = len(self.st)
        pstep = max(1, nst // 40)
        rough_m = c.roughness_um * 1e-6
        for i, s in enumerate(self.st):
            if i % pstep == 0:
                sub = min(0.97, (n_done + i / nst) / n_exp)
                self.progress(base + span * sub, 'p_march', k=k_out + 1, i=i, n=nst)
            if i == 0:
                bulk = fl.state(P, h)
                wsol = self._solve_station(s, bulk, P, m_ch, gas, max_it=8)
                f = self._coolant_f(s, bulk, P, wsol['Re'], rough_m)
            else:
                if not warm:
                    # Warm-start wall-layer factors from the previous station on the first march
                    s.Fh, s.Ff = prev['Fh'], prev['Ff']
                    s.Fh_sup, s.Ff_sup = prev['Fh_sup'], prev['Ff_sup']
                dx = abs(s.x - prev['s'].x)
                Qp = prev['Qx']
                P_prev = P
                h_prev = h
                G0_, G1_ = m_ch / prev['s'].A, m_ch / s.A
                u0 = G0_ / prev['bulk'].rho
                ht0 = h_prev + 0.5 * u0 * u0
                # 1. Predictor (fast, reuses warm-started Fh/Ff; no extra WallFactor solves)
                h1 = h_prev + Qp * dx / c.mdot_c
                bulk1 = fl.state(P_prev, h1)
                w1 = self._wall(s, bulk1, P_prev, m_ch, gas)
                Qx1 = w1['q'] * s.ah * s.N
                h1 = h_prev + 0.5 * (Qp + Qx1) * dx / c.mdot_c
                bulk1 = fl.state(P_prev, h1)
                # 2. Converge station wall & wall-layer factors at predicted state BEFORE committing momentum/energy
                wsol = self._solve_station(s, bulk1, P_prev, m_ch, gas, max_it=8)
                Qx = wsol['q'] * s.ah * s.N
                # 3. Coupled compressible total-enthalpy energy + momentum balance evaluated at downstream (P, h)
                Q_seg = 0.5 * (Qp + Qx) * dx
                Q += Q_seg
                ht1 = ht0 + Q_seg / c.mdot_c
                f0 = prev['f']
                fr0 = f0 * G0_ ** 2 / (2.0 * prev['bulk'].rho * prev['s'].Dh) * prev['s'].dsdx
                P_try = P_prev
                h_try = h_prev + Q_seg / c.mdot_c
                bulk = bulk1
                f = prev['f']
                for _c in range(8):
                    bulk_c = fl.state(P_try, h_try)
                    u1 = G1_ / bulk_c.rho
                    h_next = ht1 - 0.5 * u1 * u1
                    Re_c = G1_ * s.Dh / bulk_c.mu
                    f = self._coolant_f(s, bulk_c, P_try, Re_c, rough_m)
                    fr = 0.5 * (fr0 + f * G1_ ** 2 / (2.0 * bulk_c.rho * s.Dh) * s.dsdx) * dx
                    acc = 0.5 * (G0_ + G1_) * (u1 - u0)
                    P_next = P_prev - fr - acc
                    if not P_next > 0.0:
                        raise SolverError('err_pressure_negative', x=s.x * 1e3)
                    dp_err = abs(P_next - P_try)
                    dh_err = abs(h_next - h_try)
                    P_try, h_try = P_next, h_next
                    # Always take at least one correction pass at updated (P, h), and scale tolerances to segment steps
                    dp_tol = 1e-4 * max(abs(P_next - P_prev), 1e-3) + 1e-7 * max(P_next, 1.0)
                    dh_tol = 1e-4 * max(abs(h_next - h_prev), 1e-2) + 1e-8 * max(abs(h_next), 1.0)
                    if _c >= 1 and dp_err <= dp_tol and dh_err <= dh_tol:
                        break
                P, h = P_try, h_try
                bulk = fl.state(P, h)
                # 4. Final wall solve at exact committed (P, h) (reuses converged Fh/Ff; re-checks wf only if |dP| large)
                if abs(P - P_prev) > 0.5e5 or abs(bulk.T - bulk1.T) > 2.0:
                    wsol = self._solve_station(s, bulk, P, m_ch, gas, max_it=4)
                else:
                    wsol = self._wall(s, bulk, P, m_ch, gas)
                    w_nc = self._nc_weight(P)
                    wsol['Fh'] = (1.0 - w_nc) * s.Fh + w_nc * s.Fh_sup if w_nc > 0.0 else s.Fh
                    wsol['Ff'] = (1.0 - w_nc) * s.Ff + w_nc * s.Ff_sup if w_nc > 0.0 else s.Ff
                f = self._coolant_f(s, bulk, P, wsol['Re'], rough_m)
            Qx = wsol['q'] * s.ah * s.N
            prev = dict(s=s, Qx=Qx, f=f, bulk=bulk, Fh=s.Fh, Ff=s.Ff, Fh_sup=s.Fh_sup, Ff_sup=s.Ff_sup)
            wall_rec.append(dict(s=s, w=wsol, Tb=bulk.T))
            if store:
                rows.append(self._row(s, bulk, P, wsol, m_ch, gas))
        self._last_wall_rec = wall_rec
        return P, h, Q, rows

    def _row(self, s, bulk, P, w, m_ch, gas):
        fl = self.fluid
        Ts = fl.Tsat(P)
        tsm, chf = float('nan'), float('nan')
        if Ts is not None and bulk.phase in ('L', 'TP'):
            tsm = Ts - w['Twc']
            # Pool-boiling CHF (Zuber + Ivey-Morris subcooling): reference metric on boiling subcritical liquid only
            if bulk.phase == 'L' and tsm <= 0.0:
                try:
                    Ls = fl.props_PT(P, Ts - 0.3); Vs = fl.props_PT(P, Ts + 0.3)
                    hfg = Vs.h - Ls.h
                    sig = fl.sigma(Ts)
                    if hfg >= 1e3 and sig > 0.0 and Ls.rho > Vs.rho > 0.0:
                        qz = 0.131 * hfg * Vs.rho ** 0.5 * (sig * G0 * (Ls.rho - Vs.rho)) ** 0.25
                        sub = max(Ts - bulk.T, 0.0)
                        qchf = qz * (1.0 + 0.1 * (Ls.rho / Vs.rho) ** 0.75 * Ls.cp * sub / hfg)
                        p_fin_eff = s.P_fin + (s.w_roof if (math.isfinite(s.t_close) and s.t_close > 0.0) else 0.0)
                        qwet = w['q'] * s.ah_loc / ((s.w + w['eta'] * p_fin_eff) * s.dsdx_a)
                        chf = qwet / qchf
                except SolverError:
                    pass
        return dict(x=s.x * 1e3, r_hot=s.r * 1e3, Tb=bulk.T, P=P, rho=bulk.rho, vel=m_ch / s.A / bulk.rho,
                    Re=w['Re'], hc=w['hc'], hg=w['hg'], Taw=w['Taw'], q=w['q_gas'], Twg=w['Twg'], Twc=w['Twc'],
                    eta_fin=w['eta'], Tsat_margin=tsm, chf_ratio=chf,
                    phase={'L': 0, 'S': 1, 'V': 2, 'TP': 3}[bulk.phase], M=s.gasL['M'], p_gas=s.gasL['p'],
                    A_ch=s.A * 1e6, Dh=s.Dh * 1e3, t_wall=s.t * 1e3, w_land=s.wl * 1e3, beta=math.degrees(s.beta),
                    F_h=w.get('Fh', s.Fh), F_f=w.get('Ff', s.Ff), K_acc=s.K)

    # ------------------------------------------------------------------------------------------------- driver
    def _gas(self, Pc, dh, cstar_only=False):
        c = self.case
        T_fuel = c.T_in if c.coolant_is_fuel else None
        key = (round(Pc, 0), round(dh, 0), cstar_only, T_fuel)
        gas = self._gas_cache.get(key)
        if gas is None:
            gas = HotGas(c.fuel, c.oxidizer, self.OF, Pc, dh_fuel=dh, frozen=c.frozen, T_fuel=T_fuel,
                         eps_limit=self.eps_max, cstar_only=cstar_only)
            self._gas_cache[key] = gas
        if cstar_only:
            return gas
        if self.eps_max > gas.eps_max:
            raise SolverError('err_gas_eps', eps=self.eps_max)
        for s in self.st:
            s.gasL = gas.local(s.eps, s.sup)
        # acceleration parameter K = nu / u^2 du/dx = mu / (G u) du/dx of the core flow (mass flux G = rho u)
        srt = sorted(self.st, key=lambda q: q.x)
        xs = np.array([q.x for q in srt])
        u = np.array([gas.velocity(q.gasL) for q in srt])
        if len(xs) > 2:
            dudx = np.gradient(u, xs)
            for q, uu, du in zip(srt, u, dudx):
                mu = gas.mu0 * (q.gasL['T'] / gas.T0) ** 0.6
                G = self.mdot_tot / (math.pi * q.r * q.r)
                q.K = float(mu / (G * max(uu, 1e-6)) * du)
        return gas

    def run(self, max_outer=12):
        t0 = time.time()
        c = self.case
        self.warnings = list(getattr(self, 'warnings', []))
        mf = c.m_fuel
        if c.of_mode == 'OF':
            self.OF = float(c.OF); mo = self.OF * mf
        else:
            mo = float(c.mdot_ox); self.OF = mo / mf
        if not (0.05 <= self.OF <= 40):
            raise InputError('err_of_range', of=self.OF)
        self.mdot_tot = mf + mo
        Pc = c.Pc if c.pc_mode == 'given' else 30e5
        dh = 0.0
        P_in = c.P_in if c.p_mode == 'inlet' else None
        hist = []
        Q = None
        twg_prev = None
        conv = False
        single = not c.coolant_is_fuel and c.pc_mode == 'given' and c.p_mode == 'inlet'
        base, span = 0.0, 0.5
        warm = False
        for k in range(max_outer):
            self._pb = (base, span, 1 if c.p_mode == 'inlet' else 5, 0, k)
            self.progress(base, 'p_gas', k=k + 1)
            # chamber pressure from flow (fast throat-only fixed point on c*, then one full expansion)
            if c.pc_mode != 'given':
                for _ in range(20):
                    g_th = self._gas(Pc, dh, cstar_only=True)
                    Pc_new = self.mdot_tot * g_th.cstar * c.eta_cstar / self.At
                    if abs(Pc_new - Pc) < 1e-5 * Pc:
                        Pc = Pc_new
                        break
                    Pc = Pc_new
            gas = self._gas(Pc, dh, cstar_only=False)
            # jacket pressure
            if c.p_mode != 'inlet':
                for j in range(12):
                    if P_in is None:
                        P_in = Pc + 1.2 * self._dp_inj(None) + 5e5
                    try:
                        P_out, h_out, Qj, _ = self._march(P_in, gas, warm=warm)
                    except SolverError as ex:
                        if ex.key == 'err_pressure_negative' and j < 6:
                            P_in = max(P_in * 1.6, P_in + 10e5)
                            continue
                        raise
                    warm = True
                    b_, s_, n_, d_, k_ = self._pb
                    self._pb = (b_, s_, max(n_, d_ + 2), d_ + 1, k_)
                    target = Pc + self._dp_inj(self.fluid.state(P_out, h_out).rho)
                    if abs(P_out - target) < 1e-4 * target:
                        break
                    P_in += (target - P_out)
                    if P_in <= 0.0:
                        raise SolverError('err_pressure_negative', x=0.0)
            P_out, h_out, Qn, rows = self._march(P_in, gas, store=True, warm=warm)
            warm = True
            p_ok = True
            if c.p_mode != 'inlet':
                target_f = Pc + self._dp_inj(self.fluid.state(P_out, h_out).rho)
                p_ok = abs(P_out - target_f) < 5e-4 * max(target_f, 1.0)
            # Couple 1D axial wall conduction (converge in 2-3 fast sweeps; zero-sum energy conserving)
            twg_cur = np.array([r['Twg'] for r in rows], float)
            dtwg = float(np.max(np.abs(twg_cur - twg_prev))) if twg_prev is not None else float('inf')
            twg_prev = twg_cur
            q_ax_prev = np.array([s.q_ax for s in self.st])
            self._update_axial_conduction(self._last_wall_rec, relax=(0.65 if k < 3 else 0.40))
            dq_ax = float(np.max(np.abs(np.array([s.q_ax for s in self.st]) - q_ax_prev)))
            q_scale = max(float(np.max([r['q'] for r in rows])), 1.0)
            ax_ok = (dq_ax < 5e-3 * q_scale) or (dtwg < 0.25)
            hist.append(dict(k=k, Pc=Pc, P_in=P_in, P_out=P_out, Q=Qn, T0=gas.T0, cstar=gas.cstar))
            base, span = base + span, 0.5 * (1.0 - base - span)
            self.log(f'outer {k}: Pc={Pc/1e5:.3f} bar, P_in={P_in/1e5:.3f} bar, Q={Qn/1e3:.3f} kW')
            dh_new = Qn / c.mdot_c if c.coolant_is_fuel else 0.0
            if (Q is not None and abs(Qn - Q) < 2e-4 * max(Qn, 1.0)
                    and abs(dh_new - dh) < 1e-3 * max(dh_new, 1.0) and ax_ok and p_ok):
                conv = True
                dh = dh_new
                if dq_ax > 1e-4 * q_scale:
                    P_out, h_out, Qn, rows = self._march(P_in, gas, store=True, warm=True)
                break
            Q = Qn
            dh = dh_new
            if single and ax_ok and p_ok:
                conv = True
                if dq_ax > 1e-4 * q_scale:
                    P_out, h_out, Qn, rows = self._march(P_in, gas, store=True, warm=True)
                break
        if not conv:
            self.warn('warn_outer_unconverged', n=max_outer)
        return self._result(rows, gas, Pc, P_in, P_out, h_out, Qn, hist, conv, time.time() - t0)

    def _dp_inj(self, rho_out):
        c = self.case
        if c.p_mode == 'injector_dp':
            return float(c.dP_inj)
        if rho_out is None:
            rho_out = 500.0
        CdA = c.CdA_mm2 * 1e-6
        return (c.m_fuel / CdA) ** 2 / (2.0 * rho_out)

    def _result(self, rows, gas, Pc, P_in, P_out, h_out, Q, hist, conv, dt):
        c = self.case
        R = Result()
        if c.inlet_end == 'exit':
            rows = rows[::-1]   # arrays always in increasing x
        R.arrays = {k: np.array([r[k] for r in rows], float) for k in ARRAY_KEYS}
        a = R.arrays
        i = int(np.nanargmax(a['Twg']))
        out_state = self.fluid.state(P_out, h_out)
        T_allow = self.mat.T_allow
        # Pool-boiling CHF reference applies only to subcritical liquid stations where the wall reaches saturation
        eligible_chf = (
            (a['phase'] == 0)
            & np.isfinite(a['Tsat_margin'])
            & (a['Tsat_margin'] <= 0.0)
            & np.isfinite(a['chf_ratio'])
        )
        boil_chf = a['chf_ratio'][eligible_chf]
        chf_boil_max = float(np.max(boil_chf)) if boil_chf.size else None
        R.summary = dict(
            version=VERSION, converged=conv, runtime_s=dt,
            Twg_max=float(a['Twg'][i]), x_Twg_max=float(a['x'][i]), q_max=float(np.nanmax(a['q'])),
            Q_kW=Q / 1e3, T_out=out_state.T, T_in=c.T_in, dT_cool=out_state.T - c.T_in,
            P_in=P_in, P_out=P_out, dP_jacket=P_in - P_out, Pc=Pc, OF=self.OF, mdot_tot=self.mdot_tot,
            cstar=gas.cstar * c.eta_cstar, cstar_ideal=gas.cstar, T0=gas.T0, gamma0=gas.gam0,
            Pr0=gas.Pr0, mu0=gas.mu0, cp0=gas.cp0, At_mm2=self.At * 1e6, Rc_throat_mm=self.Rc_t * 1e3,
            T_allow=T_allow, margin_Twg=T_allow - float(a['Twg'][i]), T_melt=self.mat.T_melt,
            vel_max=float(np.nanmax(a['vel'])), N=self.N, gas_model=c.gas_model,
            dP_inj=P_out - Pc, Tsat_margin_min=float(np.nanmin(a['Tsat_margin'])) if np.any(
                np.isfinite(a['Tsat_margin'])) else None,
            chf_ratio_max=chf_boil_max,
            outer=hist, species=[(n, float(x)) for n, x in gas.chamber_species])
        S = R.summary
        if S['margin_Twg'] < 0:
            self.warn('warn_twg_over', T=S['Twg_max'], Ta=T_allow)
        if S['Twg_max'] > self.mat.T_melt:
            self.warn('warn_twg_melt', T=S['Twg_max'])
        if S['P_out'] < Pc:
            self.warn('warn_pout_below_pc', P=S['P_out'] / 1e5, Pc=Pc / 1e5)
        if np.any(a['phase'] == 3):
            self.warn('warn_two_phase', x=float(a['x'][np.argmax(a['phase'] == 3)]))
        if S['Tsat_margin_min'] is not None and S['Tsat_margin_min'] < 0:
            self.warn('warn_boiling', dT=-S['Tsat_margin_min'])
        if chf_boil_max is not None and chf_boil_max > 0.5:
            self.warn('warn_chf', r=chf_boil_max)
        near = (np.abs(a['P'] / self.fluid.Pcrit - 1.0) < 0.05)
        if np.any(near):
            self.warn('warn_near_critical', P=float(self.fluid.Pcrit / 1e5))
        km = int(np.argmax(a['K_acc']))
        S['K_max'], S['x_K_max'] = float(a['K_acc'][km]), float(a['x'][km])
        hi = a['K_acc'] > K_RELAM
        if np.any(hi):
            self.warn('warn_relam', K=S['K_max'], xa=float(a['x'][hi].min()), xb=float(a['x'][hi].max()))
        if np.any(a['Re'] < 4000):
            self.warn('warn_low_re', Re=float(np.nanmin(a['Re'])))
        if not np.all(self.g.valid[self.g.cooled()]):
            self.warn('warn_interpolated_stations', n=int((~self.g.valid[self.g.cooled()]).sum()))
        R.warnings = list(self.warnings) + [tuple(w) for w in self.g.warnings]
        R.case = c.to_dict()
        R.geometry_meta = dict(self.g.meta)
        return R


def solve(geometry, case, log=None, progress=None):
    """progress: optional callback progress(fraction 0..1, i18n key, **values) for a progress bar"""
    return Solver(geometry, case, log, progress).run()


def solve_models(geometry, case, log=None, progress=None, models=GAS_MODELS):
    """the same case once per gas-side model (case.gas_model first). Returns the first Result; its .models holds
    every model's Result (the first one included), in run order."""
    case.validate()
    order = [case.gas_model] + [m for m in models if m != case.gas_model]
    prog = progress or (lambda frac, key, **kw: None)
    log = log or (lambda s: None)
    # Share coolant fluid, WallFactor cache, and HotGas cache across models
    fl = get_coolant(case.coolant)
    shared = dict(fluid=fl, wf=WallFactor(fl), gas_cache={})
    out = {}
    for k, m in enumerate(order):
        c = Case(**dict(case.to_dict(), gas_model=m))
        lo, span = k / len(order), 1.0 / len(order)

        def sub(frac, key, _lo=lo, _span=span, **kw):
            prog(None if frac is None else _lo + _span * frac, key, **kw)
        log(f'gas-side model: {m}')
        out[m] = Solver(geometry, c, log, sub, _shared=shared).run()
    first = out[order[0]]
    for R in out.values():
        R.models = out
    return first
