"""Hot-gas side with Cantera: chamber equilibrium (HP), shifting-equilibrium isentropic expansion along the
contour area ratio, Bartz / Ambrok heat-transfer coefficient with the sigma property correction.

Propellants are given as element formulas with their enthalpy of formation in the injected state, so liquid
fuels outside the mechanism's species list (IPA, ethanol, RP-1 ...) are handled exactly by element balance.
"""
import math
import threading

import numpy as np

from .errors import InputError, SolverError

MECH = 'gri30_highT.yaml'   # C/H/O/N/Ar species with NASA-9 style fits to 6000 K and transport data
R_U = 8314.462618
_TLOCAL = threading.local()

# key: (ko, en, element dict per molecule, MW [kg/kmol], h_f of the injected state at T_ref [J/kmol], T_ref [K],
#       approx. specific heat of the injected state [J/kg/K] for small inlet-temperature corrections)
FUELS = {
    'IPA': ('이소프로필 알코올 (액체)', 'Isopropanol (liquid)', {'C': 3, 'H': 8, 'O': 1}, 60.096, -318.1e6, 298.15, 2600.0),
    'Ethanol': ('에탄올 (액체)', 'Ethanol (liquid)', {'C': 2, 'H': 6, 'O': 1}, 46.068, -277.0e6, 298.15, 2440.0),
    'Methanol': ('메탄올 (액체)', 'Methanol (liquid)', {'C': 1, 'H': 4, 'O': 1}, 32.042, -239.2e6, 298.15, 2530.0),
    'RP-1': ('RP-1 / 케로신 (액체, CH1.953)', 'RP-1 / kerosene (liquid, CH1.953)', {'C': 1, 'H': 1.9532}, 13.9067,
             -24.717e6, 298.15, 2000.0),
    'Methane': ('메탄 (액체, 111 K)', 'Methane (liquid, 111 K)', {'C': 1, 'H': 4}, 16.043, -74.87e6 - 8.17e6 - 6.47e6,
                111.7, 3480.0),
    'Hydrogen': ('수소 (액체, 20 K)', 'Hydrogen (liquid, 20 K)', {'H': 2}, 2.016, -9.012e6, 20.3, 9700.0),
}
OXIDIZERS = {
    # N2O sat. liquid at 20 C (50.6 bar): h_f,ig(298.15 K) = +82.05 kJ/mol, real-fluid (h_L,sat(293.15) - h_ig(298.15))
    # = -11.23 kJ/mol (7.48 kJ/mol latent heat + 3.75 kJ/mol saturated-vapour departure enthalpy from ideal gas).
    'N2O': ('아산화질소 (액체, 20 °C 포화)', 'Nitrous oxide (sat. liquid, 20 °C)', {'N': 2, 'O': 1}, 44.013,
            82.05e6 - 11.23e6, 293.15, 2000.0),
    'LOX': ('액체 산소 (90 K)', 'Liquid oxygen (90 K)', {'O': 2}, 31.999, -12.98e6, 90.2, 1700.0),
    'H2O2_90': ('과산화수소 90 % (액체)', 'Hydrogen peroxide 90 % (liquid)', {'H': 2.0, 'O': 1.8266}, 31.240,
                -204.8e6, 298.15, 2600.0),
    'GOX': ('기체 산소 (298 K)', 'Gaseous oxygen (298 K)', {'O': 2}, 31.999, 0.0, 298.15, 920.0),
}
# H2O2 90 %: per kg 0.9 kg H2O2 (h_f,l -187.8 kJ/mol) + 0.1 kg H2O (-285.8 kJ/mol) = 32.01 mol; one mean
# "molecule" H2 O1.8266, MW 31.24, h_f -204.8 kJ/mol, so the element amounts are exact.


def _ct():
    try:
        import cantera as ct
    except ImportError:
        raise InputError('err_no_cantera')
    return ct


def _solution():
    """Thread-local cached Cantera Solution so the YAML mechanism is parsed only once per thread."""
    g = getattr(_TLOCAL, 'gas', None)
    if g is None:
        g = _ct().Solution(MECH)
        _TLOCAL.gas = g
    return g


class HotGas:
    """Chamber and expansion state for one propellant pair and mixture ratio."""

    def __init__(self, fuel, oxidizer, OF, Pc, dh_fuel=0.0, frozen=False, T_fuel=None, T_ox=None,
                 eps_limit=None, cstar_only=False):
        if fuel not in FUELS:
            raise InputError('err_fuel', name=fuel)
        if oxidizer not in OXIDIZERS:
            raise InputError('err_oxidizer', name=oxidizer)
        if not (0.05 <= OF <= 40):
            raise InputError('err_of_range', of=OF)
        self.ct = _ct()
        self.gas = _solution()
        self.fuel, self.ox, self.OF, self.Pc = fuel, oxidizer, float(OF), float(Pc)
        self.frozen = frozen
        f, o = FUELS[fuel], OXIDIZERS[oxidizer]
        # enthalpy per kg of mixture [J/kg]
        hf = f[4] / f[3] + dh_fuel + (0.0 if T_fuel is None else f[6] * (T_fuel - f[5]))
        ho = o[4] / o[3] + (0.0 if T_ox is None else o[6] * (T_ox - o[5]))
        self.h0 = (hf + self.OF * ho) / (1.0 + self.OF)
        # element moles per kg of mixture
        el = {}
        for comp, mass in ((f, 1.0 / (1.0 + self.OF)), (o, self.OF / (1.0 + self.OF))):
            for e, n in comp[2].items():
                el[e] = el.get(e, 0.0) + n * mass / comp[3]
        self.elements = el
        self._chamber()
        if cstar_only:
            self._throat_only()
        else:
            self._expansion(eps_limit=eps_limit)

    def _set_elements(self, T, P):
        g = self.gas
        X = {}
        # seed composition with the right element ratios: C->CO/C, H->H2, rest O2/N2
        nC, nH, nO, nN = (self.elements.get(k, 0.0) for k in 'CHON')
        X['CO'] = nC
        X['H2'] = nH / 2.0
        rem_O = nO - nC
        if rem_O >= 0:
            X['O2'] = rem_O / 2.0
        else:
            X['C'] = -rem_O; X['CO'] = nC + rem_O
        if nN:
            X['N2'] = nN / 2.0
        X = {k: v for k, v in X.items() if v > 0}
        g.TPX = T, P, X
        # check element balance
        tot = sum(self.elements.values())
        for e, n in self.elements.items():
            if n > 0:
                got = g.elemental_mole_fraction(e)
                want = n / tot
                if abs(got - want) > 1e-6 * max(want, 1e-12) + 1e-9:
                    raise SolverError('err_gas_elements', e=e)

    def _chamber(self):
        g = self.gas
        self._set_elements(3000.0, self.Pc)
        try:
            g.equilibrate('TP')
            g.HP = self.h0, self.Pc
            g.equilibrate('HP')
        except Exception as ex:  # noqa: BLE001
            raise SolverError('err_gas_equil', detail=str(ex))
        if not (500 < g.T < 6000):
            raise SolverError('err_gas_T', T=g.T)
        self.T0 = g.T
        self.s0 = g.entropy_mass
        self.X0 = g.X.copy()
        self.cp0 = g.cp_mass                       # frozen
        self.gam0 = g.cp_mass / g.cv_mass
        self.mu0 = g.viscosity
        self.k0 = g.thermal_conductivity
        self.Pr0 = self.cp0 * self.mu0 / self.k0
        self.MW0 = g.mean_molecular_weight
        self.chamber_species = sorted(zip(g.species_names, g.X), key=lambda t: -t[1])[:8]

    def _state_sp(self, p):
        g = self.gas
        if self.frozen:
            g.SPX = self.s0, p, self.X0
        else:
            g.SP = self.s0, p
            g.equilibrate('SP')
        dh = self.h0 - g.enthalpy_mass
        u = math.sqrt(max(2.0 * dh, 0.0))
        return g.T, g.density, g.enthalpy_mass, u, g.cp_mass / g.cv_mass, g.mean_molecular_weight

    def _find_throat(self):
        """Golden-section search for the exact isentropic throat pressure (maximum mass flux)."""
        g = self.gas
        g.TPX = self.T0, self.Pc, self.X0
        a, b = 0.35 * self.Pc, 0.78 * self.Pc
        gr = (math.sqrt(5.0) - 1.0) * 0.5
        c = b - gr * (b - a)
        d = a + gr * (b - a)

        def G_at(p):
            try:
                _, rho, _, u, _, _ = self._state_sp(p)
                return rho * u
            except Exception:  # noqa: BLE001
                return -1.0

        Gc, Gd = G_at(c), G_at(d)
        for _ in range(28):
            if Gc > Gd:
                b, d, Gd = d, c, Gc
                c = b - gr * (b - a)
                Gc = G_at(c)
            else:
                a, c, Gc = c, d, Gd
                d = a + gr * (b - a)
                Gd = G_at(d)
            if (b - a) < 1e-5 * self.Pc:
                break
        pt = 0.5 * (a + b)
        Gt = G_at(pt)
        if not (Gt > 0.0):
            raise SolverError('err_gas_throat')
        return pt, Gt

    def _throat_only(self):
        pt, Gt = self._find_throat()
        self.pt = pt
        self.Gt = Gt
        self.cstar = self.Pc / Gt
        self.eps_max = 1.0

    def _expansion(self, eps_limit=None):
        """Tables of area ratio -> p, T, M, gamma, u, Taw along the isentrope (shifting equilibrium unless frozen).
        Uses true equilibrium sound speed a_s = sqrt((dp/drho)_s) and equilibrium recovery temperature Taw(p, h_aw)."""
        g = self.gas
        pt, Gt = self._find_throat()
        self.pt = pt
        self.Gt = Gt
        self.cstar = self.Pc / Gt
        r_rec = self.Pr0 ** (1.0 / 3.0)

        # Build pressure grid: clustered near both Pc (where u ~ sqrt(1 - p/Pc)) and throat pt (where du/d(1/eps) steep)
        rt = pt / self.Pc
        u_sub = np.r_[np.geomspace(1e-5, 0.5, 42, endpoint=False), 1.0 - np.geomspace(0.5, 1e-3, 30)]
        pr_sub = 1.0 - u_sub * max(1.0 - rt, 1e-4)
        pr_sup = np.geomspace(rt, 2e-4, 150)
        pr = np.r_[pr_sub, pr_sup]

        rows = []
        X_rows = []
        g.TPX = self.T0, self.Pc, self.X0
        eps_stop = max(float(eps_limit) * 1.25, 2.0) if eps_limit is not None else None
        for r in pr:
            p = self.Pc * r
            try:
                T, rho, h, u, gam_f, mw = self._state_sp(p)
            except Exception:  # noqa: BLE001
                break
            G = rho * u
            if G <= 0.0:
                continue
            rows.append((p, T, rho, h, G, u, gam_f, mw))
            X_rows.append(None if self.frozen else g.X.copy())
            if p < pt and eps_stop is not None and (Gt / G) > eps_stop:
                break
            if T < 300.0:
                break

        R = np.array(rows, float)
        p_a, T_a, rho_a, h_a, G_a, u_a, gam_f_a, mw_a = R.T
        it = int(np.argmax(G_a))
        if it == 0 or it == len(R) - 1:
            raise SolverError('err_gas_throat')
        # Ensure exact throat point is consistent with Gt
        Gt = max(Gt, float(G_a[it]))
        self.Gt = Gt
        self.cstar = self.Pc / Gt

        # True isentropic exponent gam_s = d(ln p)/d(ln rho) along the isentrope -> exact equilibrium sound speed
        if self.frozen:
            gam_a = gam_f_a
            a_a = np.sqrt(gam_f_a * R_U / mw_a * T_a)
            Taw_a = T_a + r_rec * (self.T0 - T_a)
        else:
            gam_s = np.gradient(np.log(p_a), np.log(rho_a))
            gam_a = np.clip(gam_s, 1.01, gam_f_a + 0.05)
            a_a = np.sqrt(gam_a * p_a / rho_a)
            # Equilibrium recovery temperature Taw(p, h_aw) sampled along the contour (strided for speed, exact at ends/throat)
            n = len(R)
            samp = sorted(set(list(range(0, n, 4)) + [0, max(it - 1, 0), it, min(it + 1, n - 1), n - 1]))
            taw_s = np.empty(len(samp), float)
            for k, idx in enumerate(samp):
                haw = h_a[idx] + r_rec * 0.5 * u_a[idx] * u_a[idx]
                try:
                    g.TPX = min(max(T_a[idx] + r_rec * (self.T0 - T_a[idx]), 300.0), 5900.0), p_a[idx], X_rows[idx]
                    g.HP = haw, p_a[idx]
                    g.equilibrate('HP')
                    taw_s[k] = g.T
                except Exception:  # noqa: BLE001
                    taw_s[k] = T_a[idx] + r_rec * (self.T0 - T_a[idx])
            Taw_a = np.interp(np.arange(n, dtype=float), np.array(samp, float), taw_s)

        M_a = u_a / a_a
        eps = Gt / G_a
        # Subsonic branch indexed by inv_eps = G / Gt = 1 / eps (linear in u near stagnation, exact at inv_eps = 0)
        inv_sub = np.r_[0.0, (G_a[:it + 1] / Gt)]
        inv_sub[-1] = 1.0
        gam_s0 = float(gam_a[0])
        self.sub = dict(
            inv_eps=inv_sub,
            eps=eps[:it + 1][::-1].copy(),
            p=np.r_[self.Pc, p_a[:it + 1]],
            T=np.r_[self.T0, T_a[:it + 1]],
            M=np.r_[0.0, M_a[:it + 1]],
            gam=np.r_[gam_s0, gam_a[:it + 1]],
            u=np.r_[0.0, u_a[:it + 1]],
            Taw=np.r_[self.T0, Taw_a[:it + 1]],
        )
        self.sup = dict(
            eps=eps[it:].copy(), p=p_a[it:].copy(), T=T_a[it:].copy(),
            M=M_a[it:].copy(), gam=gam_a[it:].copy(), u=u_a[it:].copy(),
            Taw=Taw_a[it:].copy(),
        )
        self.sub['eps'][0] = 1.0
        self.sup['eps'][0] = 1.0
        self.eps_max = float(eps[-1])

    def local(self, area_ratio, supersonic):
        e = max(area_ratio, 1.0)
        if supersonic:
            if e > self.eps_max:
                raise SolverError('err_gas_eps', eps=e)
            t = self.sup
            return {k: float(np.interp(e, t['eps'], t[k])) for k in ('p', 'T', 'M', 'gam', 'u', 'Taw')}
        t = self.sub
        inv_e = 1.0 / e
        return {k: float(np.interp(inv_e, t['inv_eps'], t[k])) for k in ('p', 'T', 'M', 'gam', 'u', 'Taw')}

    def Taw(self, L):
        if 'Taw' in L:
            return L['Taw']
        r = self.Pr0 ** (1.0 / 3.0)
        return L['T'] + r * (self.T0 - L['T'])

    def bartz_base(self, area_ratio, Dt, Rc_t, mass_flux, C=1.0):
        """Twg-independent part of Bartz (1957); multiply by sigma(L, Twg) to get h_g."""
        h0 = 0.026 / Dt ** 0.2 * (self.mu0 ** 0.2 * self.cp0 / self.Pr0 ** 0.6) * mass_flux ** 0.8 * \
            (Dt / Rc_t) ** 0.1
        return C * h0 * (1.0 / max(area_ratio, 1.0)) ** 0.9

    def bartz(self, area_ratio, L, Twg, Dt, Rc_t, mass_flux, C=1.0):
        """Bartz (1957) with sigma correction (omega 0.6). SI units. mass_flux = m_dot/A_t (= Pc/c* nominal)."""
        return self.bartz_base(area_ratio, Dt, Rc_t, mass_flux, C) * self.sigma(L, Twg)

    def sigma(self, L, Twg):
        """Bartz property correction (omega 0.6) for a wall at Twg"""
        g = L['gam']; M = L['M']
        f = 1.0 + 0.5 * (g - 1.0) * M * M
        return 1.0 / ((0.5 * Twg / self.T0 * f + 0.5) ** 0.68 * f ** 0.12)

    def ambrok_base(self, r, mdot, J, C=1.0):
        """Twg-independent part of Ambrok (1957); multiply by sigma(L, Twg) to get h_g."""
        G = mdot / (math.pi * r * r)
        St = 0.0287 * self.Pr0 ** -0.4 * r ** 0.25 * self.mu0 ** 0.2 / (mdot * J) ** 0.2
        return C * St * self.cp0 * G

    def ambrok(self, L, Twg, r, mdot, J, C=1.0):
        """Ambrok (1957) integral method for a turbulent boundary layer growing from the injector face, in the
        isothermal-wall form of Kays & Crawford: St = 0.0287 Pr^-0.4 r^0.25 mu^0.2 / (int r^1.25 G ds)^0.2, with
        G = mdot / (pi r^2) and the Bartz property correction sigma. The boundary-layer history (how far it has grown
        along the contour) is in J = int_0^s r^-0.75 / pi ds [m^0.25], so int r^1.25 G ds = mdot J. SI units."""
        return self.ambrok_base(r, mdot, J, C) * self.sigma(L, Twg)

    def velocity(self, L):
        """Local free-stream velocity [m/s] along the isentrope."""
        if 'u' in L:
            return L['u']
        return L['M'] * math.sqrt(L['gam'] * R_U / self.MW0 * L['T'])

    def summary(self):
        return dict(T0=self.T0, cstar=self.cstar, gamma0=self.gam0, MW=self.MW0, cp0=self.cp0, mu0=self.mu0,
                    Pr0=self.Pr0, species=self.chamber_species)
