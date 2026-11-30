"""Coolant thermophysical properties.

Interface (SI units): Fluid.state(P, h) -> State; Fluid.h_PT(P, T); Fluid.props_PT(P, T) -> State;
Fluid.Tsat(P) (None at/above Pc); Fluid.sigma(T) surface tension.
- 'IPA': tabulated real-fluid isopropanol (1-70 bar, 280-1500 K; DIPPR liquid, volume-translated Peng-Robinson,
  Chung / JST / Stiel-Thodos transport, Lee-Kesler saturation, homogeneous two-phase).
- other fluids: CoolProp HEOS (reference equations of state), limited to CoolProp's validity range.
States outside the range raise SolverError (no silent extrapolation).
"""
import bisect
import io
import math
import os
import sys

import numpy as np

from .errors import SolverError, InputError

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_ipa_table():
    try:
        from . import _ipa_blob  # optional encrypted in-memory table embedded at standalone build time
        return np.load(io.BytesIO(_ipa_blob.load_bytes()))
    except ImportError:
        pass
    for base in (HERE, os.path.dirname(os.path.abspath(sys.executable)), getattr(sys, '_MEIPASS', '')):
        if not base:
            continue
        for cand in (os.path.join(base, 'data', 'ipa_table.npz'),
                     os.path.join(base, 'cooltool', 'data', 'ipa_table.npz')):
            if os.path.exists(cand):
                return np.load(cand)
    return np.load(os.path.join(HERE, 'data', 'ipa_table.npz'))


class State:
    __slots__ = ('P', 'h', 'T', 'rho', 'cp', 'mu', 'k', 'x', 'phase')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k, float('nan')))

    @property
    def Pr(self):
        return self.cp * self.mu / self.k


# ------------------------------------------------------------------------------------------------------------ IPA
class IPA:
    name = 'IPA'
    label = ('이소프로필 알코올 (IPA)', 'Isopropanol (IPA)')

    def __init__(self):
        d = _load_ipa_table()
        self.TG = d['T']
        self.Tc, self.Pc, self.om = float(d['Tc']), float(d['Pc']), float(d['omega'])
        self.Psub, self.Psup = d['P_sub'], d['P_sup']
        self.PG = np.r_[self.Psub, self.Psup]
        self.nsub = len(self.Psub)
        keys = ('H', 'rho', 'mu', 'k', 'cp')
        self.tab = {b: {k: d[b + '_' + k] for k in keys} for b in 'LVS'}
        for b in 'LVS':  # strictly increasing enthalpy rows for inversion
            H = self.tab[b]['H']
            self.tab[b]['H'] = np.maximum.accumulate(H + 1e-6 * np.arange(H.shape[1]), axis=1)
        self.Pmin, self.Pmax = float(self.PG[0]), float(self.PG[-1])
        self.Tmin, self.Tmax = float(self.TG[0]), float(self.TG[-1])
        self._cache = {}
        self._TGl = self.TG.tolist()
        self.MW = float(d['MW'])
        # precompute fast log(P) -> Tsat lookup (sub-0.1 mK accuracy vs 60-iter bisection)
        ts = np.linspace(200.0, self.Tc, 4000)
        self._ts_T = ts.tolist()
        self._ts_lnP = [math.log(max(self.psat(float(t)), 1e-30)) for t in ts]

    def _row(self, P, br):
        key = (round(P, -2), br)  # 1 mbar bins
        r = self._cache.get(key)
        if r is not None:
            return r
        i = int(np.clip(np.searchsorted(self.PG, P, side='right') - 1, 0, len(self.PG) - 2))
        w = (P - self.PG[i]) / (self.PG[i + 1] - self.PG[i])

        def arr(j):
            if j < self.nsub:
                return self.tab[br if br in 'LV' else 'L'], j
            return self.tab['S'], j - self.nsub
        (A0, i0), (A1, i1) = arr(i), arr(i + 1)
        r = {k: (1 - w) * A0[k][i0] + w * A1[k][i1] for k in A0}
        r['_l'] = {k: v.tolist() for k, v in r.items()}        # python floats for the scalar lookups in _at
        if len(self._cache) > 2000:
            self._cache.clear()
        self._cache[key] = r
        return r

    def psat(self, T):
        Tr = min(T / self.Tc, 1.0)
        f0 = 5.92714 - 6.09648 / Tr - 1.28862 * math.log(Tr) + 0.169347 * Tr ** 6
        f1 = 15.2518 - 15.6875 / Tr - 13.4721 * math.log(Tr) + 0.43577 * Tr ** 6
        return self.Pc * math.exp(f0 + self.om * f1)

    def Tsat(self, P):
        if P >= self.Pc:
            return None
        lnP = math.log(max(P, 1e-30))
        L, T = self._ts_lnP, self._ts_T
        if lnP <= L[0]:
            return T[0]
        if lnP >= L[-1]:
            return T[-1]
        i = bisect.bisect_right(L, lnP) - 1
        return T[i] + (lnP - L[i]) / (L[i + 1] - L[i]) * (T[i + 1] - T[i])

    def sigma(self, T):
        return 0.0612 * max(1 - T / self.Tc, 0.0) ** 1.2

    def _check(self, P, T=None):
        if not (self.Pmin <= P <= self.Pmax):
            raise SolverError('err_prop_range', fluid=self.name, P=P / 1e5, T=T if T else float('nan'),
                              Pmin=self.Pmin / 1e5, Pmax=self.Pmax / 1e5, Tmin=self.Tmin, Tmax=self.Tmax)
        if T is not None and not (self.Tmin - 1 <= T <= self.Tmax):
            raise SolverError('err_prop_range', fluid=self.name, P=P / 1e5, T=T,
                              Pmin=self.Pmin / 1e5, Pmax=self.Pmax / 1e5, Tmin=self.Tmin, Tmax=self.Tmax)

    def _at(self, r, P, T, h, x, ph):
        TG = self._TGl
        i = min(max(bisect.bisect_left(TG, T) - 1, 0), len(TG) - 2)
        t0, t1 = TG[i], TG[i + 1]
        w = min(max((T - t0) / (t1 - t0), 0.0), 1.0)      # np.interp clamps outside the table the same way
        L = r['_l']
        H0, H1 = L['H'][i], L['H'][i + 1]
        dH = H1 - H0
        f = lambda k: L[k][i] + w * (L[k][i + 1] - L[k][i])  # noqa: E731
        # ignore the 1e-6 monotonicity jitter on flat extrapolated regions
        cp = dH / (t1 - t0) if dH > 1e-3 else f('cp')
        return State(P=P, h=h, T=T, rho=f('rho'), cp=cp, mu=f('mu'), k=f('k'), x=x, phase=ph)

    def _sat(self, P):
        Ts = self.Tsat(P)
        rl, rv = self._row(P, 'L'), self._row(P, 'V')
        f = lambda r, k: float(np.interp(Ts, self.TG, r[k]))
        return Ts, rl, rv, f(rl, 'H'), f(rv, 'H'), f(rl, 'rho'), f(rv, 'rho')

    def _checked_enthalpy(self, P, h, h_min, h_max):
        if math.isfinite(h) and math.isfinite(h_min) and math.isfinite(h_max) and h_min <= h_max:
            scale = max(1.0, abs(h_min), abs(h_max))
            tol = 16.0 * math.ulp(scale)
            if h_min - tol <= h <= h_max + tol:
                return min(max(h, h_min), h_max)
        raise SolverError('err_prop_h_range', fluid=self.name, P=P / 1e5, h=h, lo=h_min, hi=h_max)

    def state(self, P, h):
        self._check(P)
        if P >= self.Pc:
            r = self._row(P, 'S')
            h = self._checked_enthalpy(P, h, float(r['H'][0]), float(r['H'][-1]))
            T = float(np.interp(h, r['H'], self.TG))
            self._check(P, T)
            return self._at(r, P, T, h, float('nan'), 'S')
        Ts, rl, rv, hl, hv, dl, dv = self._sat(P)
        h_min_l, h_max_v = float(rl['H'][0]), float(rv['H'][-1])
        h = self._checked_enthalpy(P, h, h_min_l, h_max_v)
        x = (h - hl) / max(hv - hl, 1.0)
        if x <= 0:
            T = float(np.interp(h, rl['H'], self.TG)); self._check(P, T)
            return self._at(rl, P, min(T, Ts), h, x, 'L')
        if x >= 1:
            T = float(np.interp(h, rv['H'], self.TG)); self._check(P, T)
            return self._at(rv, P, max(T, Ts), h, x, 'V')
        sl = self._at(rl, P, Ts, hl, 0.0, 'L')
        rho = 1.0 / ((1 - x) / dl + x / dv)
        # two-phase bulk: liquid-only transport (lower bound for heat transfer before dry-out)
        return State(P=P, h=h, T=Ts, rho=rho, cp=1e9, mu=sl.mu, k=sl.k, x=x, phase='TP')

    def h_PT(self, P, T):
        self._check(P, T)
        if P >= self.Pc:
            return float(np.interp(T, self.TG, self._row(P, 'S')['H']))
        Ts = self.Tsat(P)
        return float(np.interp(T, self.TG, self._row(P, 'L' if T <= Ts else 'V')['H']))

    def props_PT(self, P, T):
        self._check(P, min(max(T, self.Tmin), self.Tmax))
        T = min(max(T, self.Tmin), self.Tmax)
        if P >= self.Pc:
            r = self._row(P, 'S'); ph = 'S'
        else:
            Ts = self.Tsat(P)
            r = self._row(P, 'L' if T <= Ts else 'V'); ph = 'L' if T <= Ts else 'V'
        return self._at(r, P, T, float(np.interp(T, self.TG, r['H'])), float('nan'), ph)

    @property
    def Tcrit(self):
        return self.Tc

    @property
    def Pcrit(self):
        return self.Pc

    def Tmin_P(self, P):
        return self.Tmin


# ------------------------------------------------------------------------------------------------------- CoolProp
class CoolPropFluid:
    def __init__(self, name, label):
        try:
            import CoolProp.CoolProp as CP
        except ImportError:
            raise InputError('err_no_coolprop')
        self.CP = CP
        self.name = name
        self.label = label
        self.AS = CP.AbstractState('HEOS', name)
        self.AS_sat = CP.AbstractState('HEOS', name)
        self._sat_cache = {}
        self.Tc = CP.PropsSI('Tcrit', name); self.Pc = CP.PropsSI('pcrit', name)
        self.Tmin = CP.PropsSI('Tmin', name); self.Tmax = CP.PropsSI('Tmax', name)
        self.Pmin = 0.5e5; self.Pmax = CP.PropsSI('pmax', name)
        self.MW = CP.PropsSI('molar_mass', name)
        self._sig_ok = True

    def _sat_info(self, P):
        """Cached (Tsat, hl, hv, mu_l, k_l) at subcritical P (1 mbar bins); reuses self.AS_sat."""
        key = round(P, -2)
        v = self._sat_cache.get(key)
        if v is None:
            A = self.AS_sat
            Pk = min(max(float(key), self.Pmin), self.Pc * 0.99999)
            A.update(self.CP.PQ_INPUTS, Pk, 0.0)
            Ts = A.T(); hl = A.hmass()
            try:
                mul, kl = A.viscosity(), A.conductivity()
            except ValueError:
                mul, kl = float('nan'), float('nan')
            A.update(self.CP.PQ_INPUTS, Pk, 1.0)
            hv = A.hmass()
            v = (Ts, hl, hv, mul, kl)
            if len(self._sat_cache) > 2000:
                self._sat_cache.clear()
            self._sat_cache[key] = v
        return v

    @property
    def Tcrit(self):
        return self.Tc

    @property
    def Pcrit(self):
        return self.Pc

    def Tmin_P(self, P):
        """Minimum valid liquid/supercritical temperature at pressure P (respecting the melting curve)."""
        lo = self.Tmin
        try:
            tm = self.AS_sat.melting_line(self.CP.iT, self.CP.iP, P)
            if math.isfinite(tm) and tm > lo:
                lo = tm
        except (ValueError, RuntimeError):
            pass
        return lo

    def _range(self, P, T):
        raise SolverError('err_prop_range', fluid=self.name, P=P / 1e5, T=T, Pmin=self.Pmin / 1e5,
                          Pmax=self.Pmax / 1e5, Tmin=self.Tmin, Tmax=self.Tmax)

    def _fill(self, P, h, x, ph):
        A = self.AS
        T = A.T()
        if not (self.Tmin - 0.5 <= T <= self.Tmax + 0.5):
            self._range(P, T)
        if ph == 'TP':
            _, _, _, mul, kl = self._sat_info(P)
            return State(P=P, h=h, T=T, rho=A.rhomass(), cp=1e9, mu=mul, k=kl, x=x, phase='TP')
        try:
            mu, k = A.viscosity(), A.conductivity()
        except ValueError:
            raise SolverError('err_prop_transport', fluid=self.name, P=P / 1e5, T=T)
        return State(P=P, h=h, T=T, rho=A.rhomass(), cp=A.cpmass(), mu=mu, k=k, x=x, phase=ph)

    def _phase(self, P, h):
        if P >= self.Pc:
            return float('nan'), 'S'
        _, hl, hv, _, _ = self._sat_info(P)
        x = (h - hl) / max(hv - hl, 1.0)
        return x, ('L' if x <= 0 else 'V' if x >= 1 else 'TP')

    def state(self, P, h):
        if not (self.Pmin <= P <= self.Pmax):
            self._range(P, float('nan'))
        try:
            self.AS.update(self.CP.HmassP_INPUTS, h, P)
        except ValueError:
            self._range(P, float('nan'))
        x, ph = self._phase(P, h)
        return self._fill(P, h, x, ph)

    def h_PT(self, P, T):
        if not (self.Tmin <= T <= self.Tmax) or not (self.Pmin <= P <= self.Pmax):
            self._range(P, T)
        try:
            self.AS.update(self.CP.PT_INPUTS, P, T)
            return self.AS.hmass()
        except ValueError:
            self._range(P, T)

    def props_PT(self, P, T):
        T = min(max(T, self.Tmin), self.Tmax)
        Ts = self.Tsat(P)
        if Ts is not None and abs(T - Ts) < 1e-3:
            T = Ts + (1e-3 if T >= Ts else -1e-3)
        try:
            self.AS.update(self.CP.PT_INPUTS, P, T)
            ph = 'S' if P >= self.Pc else ('L' if (Ts is None or T < Ts) else 'V')
            return self._fill(P, self.AS.hmass(), float('nan'), ph)
        except ValueError:
            self._range(P, T)

    def Tsat(self, P):
        if P >= self.Pc:
            return None
        return self._sat_info(P)[0]

    def sigma(self, T):
        try:
            return self.CP.PropsSI('I', 'T', min(T, self.Tc - 0.5), 'Q', 0, self.name)
        except ValueError:
            return 0.02 * max(1 - T / self.Tc, 0) ** 1.25


COOLANTS = {
    'IPA': None,
    'Ethanol': ('에탄올', 'Ethanol'),
    'Methanol': ('메탄올', 'Methanol'),
    'Water': ('물', 'Water'),
    'n-Dodecane': ('n-도데칸 (케로신 대용)', 'n-Dodecane (kerosene surrogate)'),
    'Methane': ('메탄', 'Methane'),
    'Hydrogen': ('수소', 'Hydrogen'),
    'Ammonia': ('암모니아', 'Ammonia'),
    'n-Propane': ('프로판', 'Propane'),
}


def get_coolant(name):
    if name == 'IPA':
        return IPA()
    if name not in COOLANTS:
        raise InputError('err_coolant', name=name)
    return CoolPropFluid(name, COOLANTS[name])
