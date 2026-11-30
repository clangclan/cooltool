"""Variable-property wall-layer factor for heated channel flow.

Fully developed flow in a pipe of the hydraulic diameter, solved radially with a Prandtl mixing length (turbulent)
or exact laminar shear (laminar):
  l = R (0.14 - 0.08 (1-eta)^2 - 0.06 (1-eta)^4) (1 - exp(-y*/A+)),  y* = y sqrt(tau_w rho(y)) / mu(y)
(Nikuradse outer length, van Driest damping in semi-local wall units; Huang, Coleman & Bradshaw 1995, Patel et al.
2015, Pecnik & Patel 2017). Energy in enthalpy form q = (k/cp + mu_t/Pr_t) dh/dy, so the pseudo-critical cp peak and
liquid-to-vapour-like property changes across the wall layer are handled; Kays-Crawford turbulent Prandtl number.

Only RATIOS are used: F_h = Nu(variable properties) / Nu(constant properties at Tb), F_f likewise for friction.
They multiply the Gnielinski / laminar Nu and the friction factor, so the model's own constant-property bias cancels.
"""
import numpy as np

KAPPA_OUT = (0.14, 0.08, 0.06)
APLUS = 26.0
PRT_INF, C_KC = 0.85, 0.3
_S_PRT = float(np.sqrt(PRT_INF))
_S2_PRT = PRT_INF
_S3_PRT = _S_PRT ** 3
N_GRID = 160
DT_ONSET0, DT_ONSET1 = 0.5, 1.0


def _cumtrapz(f, dy):
    c = np.empty_like(f)
    c[0] = 0.0
    np.cumsum(0.5 * (f[1:] + f[:-1]) * dy, out=c[1:])
    return c


def _trapz(f, dy):
    return float(np.dot(0.5 * (f[1:] + f[:-1]), dy))


def prt_kc(pet):
    """Kays-Crawford turbulent Prandtl number (Kays 1994), Pe_t = (mu_t/mu) Pr."""
    s = _S_PRT
    z = C_KC * np.asarray(pet, float)
    small = z * s < 20.0
    zs = np.where(small, z, 1.0)
    zb = np.where(small, 1.0, z)
    t_small = zs / s - zs ** 2 * (1.0 - np.exp(-1.0 / np.maximum(zs * s, 1e-300)))
    t_big = 1.0 / (2.0 * _S2_PRT) - 1.0 / (6.0 * zb * _S3_PRT)
    return 1.0 / (1.0 / (2.0 * PRT_INF) + np.where(small, t_small, t_big))


_R = 0.5e-3
_ETA = np.r_[0.0, np.geomspace(1e-6, 1.0, N_GRID - 1)]
_Y = _ETA * _R
_DY = np.diff(_Y)
_RR = _R - _Y
_RR_OV_R = _RR / _R
_R_OV_RR = np.where(_RR > 0.0, _R / np.maximum(_RR, 1e-30), 0.0)
_LN = _R * (KAPPA_OUT[0] - KAPPA_OUT[1] * (1.0 - _ETA) ** 2 - KAPPA_OUT[2] * (1.0 - _ETA) ** 4)
_EXP_INIT = np.exp(-_ETA / 0.01)


def _lookup4(tab, T):
    """Interpolate (rho, mu, k, cp) at array T with a single index computation."""
    Tg = tab['T']
    n1 = len(Tg) - 2
    inv_dt = tab.get('inv_dt')
    if inv_dt is not None:
        pos = (T - Tg[0]) * inv_dt
        idx = np.clip(pos.astype(np.int64), 0, n1)
        f = np.clip(pos - idx, 0.0, 1.0)
    else:
        idx = np.clip(np.searchsorted(Tg, T, side='right') - 1, 0, n1)
        t0 = Tg[idx]
        f = np.clip((T - t0) / np.maximum(Tg[idx + 1] - t0, 1e-30), 0.0, 1.0)
    idx1 = idx + 1
    r, m, k, c = tab['rho'], tab['mu'], tab['k'], tab['cp']
    return (
        r[idx] + f * (r[idx1] - r[idx]),
        m[idx] + f * (m[idx1] - m[idx]),
        k[idx] + f * (k[idx1] - k[idx]),
        c[idx] + f * (c[idx1] - c[idx]),
    )


def _lookup_scalar(tab, T, key):
    Tg = tab['T']
    arr = tab[key]
    inv_dt = tab.get('inv_dt')
    if inv_dt is not None:
        pos = (T - Tg[0]) * inv_dt
        if pos <= 0.0:
            return float(arr[0])
        i = int(pos)
        n1 = len(Tg) - 2
        if i > n1:
            return float(arr[-1])
        f = pos - i
        return float(arr[i] + f * (arr[i + 1] - arr[i]))
    return float(np.interp(T, Tg, arr))


def solve(tab, Tb, Tw, Re, const=False, turb=True, it_max=80, tol=2e-3, warm=None):
    """tab: dict of 1-D arrays T, H, rho, mu, k, cp (increasing T, one pressure).
    Returns (Nu, f) when warm is None; if warm is a dict, uses/updates warm['theta'] and warm['tau_r'] for
    warm-starting adjacent stations. If const=True, uses the exact constant-property cp_b reference."""
    y, dy, r, lN, R = _Y, _DY, _RR, _LN, _R
    rhob = _lookup_scalar(tab, Tb, 'rho')
    mub = _lookup_scalar(tab, Tb, 'mu')
    kb = _lookup_scalar(tab, Tb, 'k')
    cpb = _lookup_scalar(tab, Tb, 'cp')
    G = Re * mub / (2.0 * R)
    Mtot = G * R * R * 0.5
    if const:
        rho = np.full(N_GRID, rhob)
        mu = np.full(N_GRID, mub)
        k = np.full(N_GRID, kb)
        cp = np.full(N_GRID, cpb)
        if turb:
            tau = 0.316 * Re ** -0.25 / 8.0 * G * G / rhob
            for _m in range(40):
                taur = tau * _RR_OV_R
                ll = lN * (1.0 - np.exp(-y * np.sqrt(tau * rho) / mu / APLUS))
                dudy = 2.0 * taur / (mu + np.sqrt(mu * mu + 4.0 * rho * ll * ll * taur))
                u = _cumtrapz(dudy, dy)
                rur = rho * u * r
                Mc = _trapz(rur, dy)
                e = Mtot / Mc
                tau *= e ** 1.75
                if abs(e - 1.0) < 1e-9:
                    break
            mut = rho * ll * ll * dudy
            Mcum = Mc - _cumtrapz(rur, dy)
            phi = _R_OV_RR * (Mcum / Mc)
            gam = k / cp + mut / prt_kc(mut * cp / k)
        else:
            u1 = _cumtrapz(_RR_OV_R / mu, dy)
            rur1 = rho * u1 * r
            Mc1 = _trapz(rur1, dy)
            tau = Mtot / Mc1
            Mcum = Mc1 - _cumtrapz(rur1, dy)
            phi = _R_OV_RR * (Mcum / Mc1)
            gam = k / cp
            rur = tau * rur1
            Mc = Mtot
        I = _cumtrapz(phi / gam, dy)
        J = _trapz(rur * I, dy) / Mc
        # Exact constant-property Nu: qw = cpb * (Tw - Tb) / J -> Nu = cpb * 2R / (kb * J)
        Nu = cpb * 2.0 * R / (kb * J)
        f = 8.0 * tau * rhob / (G * G)
        return Nu, f

    hb = _lookup_scalar(tab, Tb, 'H')
    hw = _lookup_scalar(tab, Tw, 'H')
    tau0 = (0.316 * Re ** -0.25 if turb else 64.0 / Re) / 8.0 * G * G / rhob
    if warm is not None and 'theta' in warm:
        T = Tb + (Tw - Tb) * warm['theta']
        tau = tau0 * warm.get('tau_r', 1.0)
        if not (tau > 0.0 and np.isfinite(tau)):
            tau = tau0
    else:
        T = Tb + (Tw - Tb) * _EXP_INIT
        tau = tau0
    qw = 0.0
    prev_res = None
    omega = 0.65
    Htab, Ttab = tab['H'], tab['T']
    conv = False
    for _ in range(it_max):
        rho, mu, k, cp = _lookup4(tab, T)
        if turb:
            for _m in range(40):
                taur = tau * _RR_OV_R
                ll = lN * (1.0 - np.exp(-y * np.sqrt(tau * rho) / mu / APLUS))
                dudy = 2.0 * taur / (mu + np.sqrt(mu * mu + 4.0 * rho * ll * ll * taur))
                u = _cumtrapz(dudy, dy)
                rur = rho * u * r
                Mc = _trapz(rur, dy)
                e = Mtot / Mc
                tau *= e ** 1.75
                if abs(e - 1.0) < 1e-9:
                    break
            mut = rho * ll * ll * dudy
            Mcum = Mc - _cumtrapz(rur, dy)
            phi = _R_OV_RR * (Mcum / Mc)
            gam = k / cp + mut / prt_kc(mut * cp / k)
        else:
            u1 = _cumtrapz(_RR_OV_R / mu, dy)
            rur1 = rho * u1 * r
            Mc1 = _trapz(rur1, dy)
            tau = Mtot / Mc1
            Mcum = Mc1 - _cumtrapz(rur1, dy)
            phi = _R_OV_RR * (Mcum / Mc1)
            gam = k / cp
            rur = tau * rur1
            Mc = Mtot
        I = _cumtrapz(phi / gam, dy)                # (h_w - h(y)) / q_w
        J = _trapz(rur * I, dy) / Mc
        qw = (hw - hb) / J
        Tn = np.interp(hw - qw * I, Htab, Ttab)
        res = Tn - T
        dT = float(np.max(np.abs(res)))
        if prev_res is not None:
            dr = res - prev_res
            den = float(np.dot(dr, dr))
            if den > 1e-24:
                omega = -omega * float(np.dot(prev_res, dr)) / den
                omega = min(max(omega, 0.25), 1.35)
        prev_res = res
        T = T + omega * res
        if dT < tol:
            conv = True
            break
    if warm is not None and conv and Tw > Tb + 1.0:
        th = np.clip((T - Tb) / (Tw - Tb), 0.0, 1.0)
        if np.all(np.isfinite(th)):
            warm['theta'] = th
            warm['tau_r'] = min(max(tau / max(tau0, 1e-30), 0.05), 3.0)
    Nu = qw * 2.0 * R / (kb * (Tw - Tb))
    f = 8.0 * tau * rhob / (G * G)
    return Nu, f


class WallFactor:
    """F_h, F_f per (P, Tb, Tw, Re, turb) for one coolant, with pressure-binned property tables and a memo of
    results in small bands (Tb 0.5 K, Tw 2 K, Re 2 %)."""

    def __init__(self, fluid):
        self.fl = fluid
        self.tabs = {}
        self.memo = {}
        self.const = {}
        self._warm = {}

    def _pk(self, P, side):
        """Bin pressure to 0.5 bar without ever crossing the critical pressure or fluid bounds."""
        fl = self.fl
        Pk = round(P / 0.5e5) * 0.5e5
        if side == 'S':
            lo = fl.Pcrit * 1.0002
            Pk = min(max(Pk, lo), fl.Pmax)
        else:
            hi = fl.Pcrit * 0.9998
            Pk = min(max(Pk, fl.Pmin), hi)
        return Pk

    def _tab(self, P, side):
        Pk = self._pk(P, side)
        key = (round(Pk / 1e3), side)
        t = self.tabs.get(key)
        if t is None:
            fl = self.fl
            if hasattr(fl, 'TG') and hasattr(fl, '_row'):
                # Native 0.5 K tabulated fluid (e.g. IPA): no coarse resampling, preserves the sharp T_pc cp peak
                r = fl._row(Pk, side)
                TG = fl.TG
                if side == 'S':
                    m = slice(None)
                else:
                    Ts = fl.Tsat(Pk)
                    if side == 'L':
                        m = TG <= Ts - 0.5
                    else:
                        m = TG >= Ts + 0.5
                    if int(np.count_nonzero(m)) < 2:
                        m = slice(None)
                T = np.ascontiguousarray(TG[m], float)
                H = np.ascontiguousarray(r['H'][m], float)
                cp = np.maximum(np.gradient(H, T), 1.0)
                dt = float(T[1] - T[0]) if len(T) > 1 else 1.0
                t = dict(
                    T=T, H=H,
                    rho=np.ascontiguousarray(r['rho'][m], float),
                    mu=np.ascontiguousarray(r['mu'][m], float),
                    k=np.ascontiguousarray(r['k'][m], float),
                    cp=cp,
                    inv_dt=1.0 / dt,
                )
            else:
                Ts = None if side == 'S' else fl.Tsat(Pk)
                t_lo = fl.Tmin_P(Pk) if hasattr(fl, 'Tmin_P') else fl.Tmin
                lo, hi = t_lo + 0.5, fl.Tmax
                if lo >= hi - 1.0:
                    lo = max(fl.Tmin, hi - 2.0)
                if Ts is not None:
                    if side == 'L':
                        hi = max(lo + 1.0, Ts - 0.5)
                    else:
                        lo = min(hi - 1.0, Ts + 0.5)
                if side == 'S' and lo < fl.Tcrit < hi:
                    # Cluster 0.5 K spacing across the pseudo-critical region so the cp peak is resolved
                    a = max(lo, fl.Tcrit - 25.0)
                    b = min(hi, fl.Tcrit + 65.0)
                    segs = []
                    if a > lo + 1.0:
                        segs.append(np.linspace(lo, a, max(40, int((a - lo) / 2.5)), endpoint=False))
                    segs.append(np.linspace(a, b, max(80, int((b - a) / 0.5)), endpoint=False))
                    segs.append(np.linspace(b, hi, max(60, int((hi - b) / 3.0))))
                    T = np.unique(np.concatenate(segs))
                else:
                    T = np.linspace(lo, hi, 400)
                st = [fl.props_PT(Pk, float(x)) for x in T]
                H = np.array([s.h for s in st], float)
                rho = np.array([s.rho for s in st], float)
                mu = np.array([s.mu for s in st], float)
                k = np.array([s.k for s in st], float)
                cp = np.array([s.cp for s in st], float)
                # Above CoolProp's Tmax in supercritical/vapour wall layers, extend smoothly with ideal-gas scaling
                # (constant Z(P, Tmax), mu ~ T^0.70, k ~ T^0.85, cp = cp(Tmax)) rather than freezing cold density
                # at Tmax (solver still warns warn_wall_props_clamped whenever Twc > fl.Tmax).
                if side in ('S', 'V') and hi < 1500.0:
                    T_ext = np.linspace(hi, 1500.0, 81)[1:]
                    tr = T_ext / hi
                    s_hi = st[-1]
                    T = np.concatenate([T, T_ext])
                    H = np.concatenate([H, H[-1] + s_hi.cp * (T_ext - hi)])
                    rho = np.concatenate([rho, s_hi.rho / tr])
                    mu = np.concatenate([mu, s_hi.mu * tr ** 0.70])
                    k = np.concatenate([k, s_hi.k * tr ** 0.85])
                    cp = np.concatenate([cp, np.full_like(T_ext, s_hi.cp)])
                H = np.maximum.accumulate(H + 1e-6 * np.arange(len(H)))
                t = dict(T=T, H=H, rho=rho, mu=mu, k=k, cp=cp, inv_dt=None)
            self.tabs[key] = t
        return t

    def __call__(self, P, Tb, Tw, Re, phase, turb=True):
        if phase == 'TP' or Tw <= Tb + DT_ONSET0:
            return 1.0, 1.0
        side = 'S' if phase == 'S' else ('L' if phase == 'L' else 'V')
        tab = self._tab(P, side)
        Tw = min(Tw, float(tab['T'][-1]))
        Tb = min(max(Tb, float(tab['T'][0])), float(tab['T'][-1]) - 1e-3)
        dT = Tw - Tb
        if dT <= DT_ONSET0:
            return 1.0, 1.0
        Tws = max(Tw, Tb + DT_ONSET1)
        Tws = min(Tws, float(tab['T'][-1]))
        if Tws <= Tb + 1e-3:
            return 1.0, 1.0
        Re_eff = max(Re, 2300.0) if turb else 1000.0
        pk_key = round(self._pk(P, side) / 1e3)
        re_key = round(np.log(Re_eff) / 0.02) if turb else 0
        mk = (pk_key, side, turb, round(Tb * 2.0), round(Tws * 0.5), re_key)
        v = self.memo.get(mk)
        if v is None:
            ck = (pk_key, side, turb, mk[3], re_key)
            c = self.const.get(ck)
            if c is None:
                c = self.const[ck] = solve(tab, Tb, Tb + 1.0, Re_eff, const=True, turb=turb)
            wm = self._warm.setdefault((side, turb), {}) if turb else None
            Nu, f = solve(tab, Tb, Tws, Re_eff, turb=turb, warm=wm)
            v = (float(np.clip(Nu / c[0], 0.05, 3.0)), float(np.clip(f / c[1], 0.05, 3.0)))
            self.memo[mk] = v
        if dT < DT_ONSET1:
            a = (dT - DT_ONSET0) / (DT_ONSET1 - DT_ONSET0)
            return 1.0 + a * (v[0] - 1.0), 1.0 + a * (v[1] - 1.0)
        return v
