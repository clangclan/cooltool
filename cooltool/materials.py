"""Wall materials: thermal conductivity k(T) [W/m/K] and a default allowable hot-wall temperature [K].

Values are generic handbook-level data (±5-15 %); check against your supplier's data for design work.
"""
import bisect
import numpy as np

# 3-point Gauss-Legendre nodes and weights on [0, 1] (exact up to degree 5; k(T) is piecewise linear/smooth)
_GL3_X0, _GL3_X1, _GL3_X2 = 0.11270166537925831, 0.5, 0.8872983346207417
_GL3_W0, _GL3_W1, _GL3_W2 = 5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0

# CuCrZr: Wiedemann-Franz with copper resistivity (Matula 1979) + alloy residual fitted to k(293 K) = 320 W/mK
_rT = np.array([273.15, 293.15, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1358])
_rV = np.array([1.543, 1.678, 1.725, 2.402, 3.090, 3.792, 4.514, 5.262, 6.041, 6.858, 7.717, 8.626, 9.592,
                10.171]) * 1e-8
_L0 = 2.44e-8


def _wf(k293):
    res = _L0 * 293.15 / k293 - float(np.interp(293.15, _rT, _rV))
    T = np.arange(250.0, 1400.1, 10.0)
    return T, _L0 * T / (np.interp(T, _rT, _rV) + res)


_T_cucrzr, _k_cucrzr = _wf(320.0)
_T_cu, _k_cu = _wf(390.0)

MATERIALS = {
    # key: (label ko, label en, (T, k) table, default allowable hot-wall T [K], melting/solidus [K])
    'CuCrZr': ('CuCrZr (석출경화)', 'CuCrZr (precipitation hardened)', (_T_cucrzr, _k_cucrzr), 873.0, 1348.0),
    'Cu': ('무산소 구리 (OFHC)', 'Oxygen-free copper (OFHC)', (_T_cu, _k_cu), 773.0, 1356.0),
    'GRCop42': ('GRCop-42', 'GRCop-42',
                (np.array([300, 500, 700, 900, 1100.0]), np.array([325, 330, 325, 315, 300.0])), 1000.0, 1350.0),
    'IN718': ('Inconel 718', 'Inconel 718',
              (np.array([300, 500, 700, 900, 1100, 1300.0]), np.array([11.4, 14.5, 17.6, 20.7, 23.8, 26.9])),
              1000.0, 1530.0),
    'SS316L': ('SUS 316L', 'Stainless 316L',
               (np.array([300, 500, 700, 900, 1100.0]), np.array([13.4, 16.6, 19.8, 22.6, 25.4])), 900.0, 1650.0),
    'AlSi10Mg': ('AlSi10Mg (적층)', 'AlSi10Mg (AM)',
                 (np.array([300, 400, 500, 600.0]), np.array([130, 140, 145, 150.0])), 473.0, 830.0),
}


class Material:
    def __init__(self, key='CuCrZr', k_const=None, T_allow=None):
        if key not in MATERIALS and k_const is None:
            from .errors import InputError
            raise InputError('err_material', mat=key)
        self.key = key
        self.k_const = None if k_const is None else float(k_const)
        if key in MATERIALS:
            _, _, (self.T, self.kv), Ta, Tm = MATERIALS[key]
        else:
            self.T, self.kv, Ta, Tm = np.array([200.0, 2000.0]), np.array([k_const, k_const]), 1000.0, 2000.0
        self.T_allow = float(T_allow) if T_allow is not None else Ta
        self.T_melt = Tm
        self._Tl = self.T.tolist()
        self._kl = self.kv.tolist()
        self._n = len(self._Tl)

    def k(self, T):
        if self.k_const is not None:
            return self.k_const
        Tl, kl = self._Tl, self._kl
        if T <= Tl[0]:
            return kl[0]
        if T >= Tl[-1]:
            return kl[-1]
        i = bisect.bisect_right(Tl, T) - 1
        t0 = Tl[i]
        return kl[i] + (T - t0) / (Tl[i + 1] - t0) * (kl[i + 1] - kl[i])

    def k_mean(self, T1, T2):
        """Conductivity integral mean between two temperatures (Kirchhoff), 3-point Gauss-Legendre."""
        if self.k_const is not None:
            return self.k_const
        dT = T2 - T1
        if abs(dT) < 1e-9:
            return self.k(T1)
        kf = self.k
        return (_GL3_W0 * kf(T1 + dT * _GL3_X0) +
                _GL3_W1 * kf(T1 + dT * _GL3_X1) +
                _GL3_W2 * kf(T1 + dT * _GL3_X2))
