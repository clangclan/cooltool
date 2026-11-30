import pytest

from cooltool.coolant import get_coolant
from cooltool.errors import InputError, SolverError
from cooltool.gas import HotGas
from cooltool.materials import Material
from cooltool.wallayer import WallFactor


def test_gas_ipa_n2o():
    g = HotGas('IPA', 'N2O', 4.7, 40e5)
    assert 3000 < g.T0 < 3300
    assert 1500 < g.cstar < 1700


def test_ambrok_flat_plate():
    """constant radius: h ~ (growth length)^-0.2, and the textbook flat-plate value St = 0.0287 Pr^-0.4 Re_x^-0.2"""
    import math
    g = HotGas('IPA', 'N2O', 4.7, 40e5)
    L = g.local(4.0, False)
    r, m = 0.02, 0.5
    J = lambda x: x * r ** -0.75 / math.pi  # noqa: E731
    h1, h2 = g.ambrok(L, g.T0, r, m, J(0.01)), g.ambrok(L, g.T0, r, m, J(0.02))
    assert h2 / h1 == pytest.approx(2 ** -0.2, rel=1e-9)
    G = m / (math.pi * r * r)
    St = 0.0287 * g.Pr0 ** -0.4 * (G * 0.01 / g.mu0) ** -0.2
    assert h1 / g.sigma(L, g.T0) == pytest.approx(St * g.cp0 * G, rel=1e-9)


def test_gas_rp1_lox_and_h2():
    assert 3400 < HotGas('RP-1', 'LOX', 2.6, 70e5).T0 < 3800
    assert 2200 < HotGas('Hydrogen', 'LOX', 6.0, 70e5).cstar < 2450


def test_gas_bad_inputs():
    with pytest.raises(InputError):
        HotGas('XYZ', 'LOX', 2.0, 30e5)
    with pytest.raises(InputError):
        HotGas('IPA', 'LOX', 100.0, 30e5)


def test_ipa_properties():
    f = get_coolant('IPA')
    s = f.props_PT(10e5, 300.0)
    assert s.rho == pytest.approx(781, rel=0.02)
    assert f.Tsat(1.01325e5) == pytest.approx(355.4, abs=2.0)
    with pytest.raises(SolverError):
        f.props_PT(f.Pmax * 10, 300.0)


@pytest.mark.parametrize('name,T', [('Water', 300.0), ('Ethanol', 300.0), ('Methane', 150.0)])
def test_coolprop_fluids(name, T):
    f = get_coolant(name)
    s = f.props_PT(50e5, T)
    assert s.rho > 100 and s.mu > 0 and s.k > 0
    assert f.state(50e5, f.h_PT(50e5, T)).T == pytest.approx(T, abs=0.2)


def test_unknown_coolant():
    with pytest.raises(InputError):
        get_coolant('Unobtainium')


def test_material_conductivity():
    m = Material('CuCrZr')
    assert 280 < m.k(300) < 360
    assert Material('x', k_const=20).k(1000) == 20
    with pytest.raises(InputError):
        Material('nope')


def test_wall_layer_factor_limits():
    wf = WallFactor(get_coolant('IPA'))
    assert wf(60e5, 400.0, 400.2, 3e4, 'S') == (1.0, 1.0)            # no temperature difference
    assert wf(60e5, 400.0, 900.0, 3e4, 'TP') == (1.0, 1.0)           # two-phase uses its own correction
    Fh, Ff = wf(60e5, 420.0, 1000.0, 3e4, 'S')
    assert 0.05 <= Fh < 1.0 and 0.05 <= Ff < 1.0                     # strong property drop -> both reduced
    Fh2, _ = wf(60e5, 300.0, 315.0, 3e4, 'L')
    assert 0.85 < Fh2 < 1.3


def test_wall_layer_critical_and_zero_dt_limit():
    ipa = get_coolant('IPA')
    wf = WallFactor(ipa)
    # Supercritical pressures just above Pc must stay on the supercritical branch (no jump at 47.75 bar)
    Fh1, Ff1 = wf(47.74e5, 350.0, 600.0, 2e4, 'S')
    Fh2, Ff2 = wf(47.76e5, 350.0, 600.0, 2e4, 'S')
    assert abs(Fh1 - Fh2) < 0.02 and abs(Ff1 - Ff2) < 0.02
    # Exact cp_b constant-property reference: F_h -> 1 as Tw -> Tb even near the pseudo-critical peak
    Fh_lim, _ = wf(48.0e5, 508.5, 509.1, 3e4, 'S')
    assert 0.95 < Fh_lim < 1.05
    # Native 0.5 K IPA table preserves the sharp 48-bar cp peak
    assert float(wf._tab(48.0e5, 'S')['cp'].max()) > 50000.0


def test_gas_throat_mach_and_velocity():
    g = HotGas('RP-1', 'LOX', 2.6, 70e5)
    Lt = g.local(1.0, False)
    assert Lt['M'] == pytest.approx(1.0, abs=0.015)
    Le = g.local(4.0, True)
    assert g.velocity(Le) == pytest.approx(Le['u'], rel=1e-12) and Le['u'] > 2000.0


@pytest.mark.parametrize('name,Pbar,Tb,Tw', [
    ('Methane', 120.0, 115.0, 500.0),
    ('Methanol', 50.0, 293.0, 420.0),
    ('n-Propane', 100.0, 250.0, 500.0),
    ('Ethanol', 150.0, 293.0, 550.0),
    ('Hydrogen', 300.0, 45.0, 400.0),
])
def test_wall_layer_high_pressure_melting_line(name, Pbar, Tb, Tw):
    """High-pressure CoolProp coolants must respect Tmelt(P) > Tmin when building WallFactor tables."""
    fl = get_coolant(name)
    wf = WallFactor(fl)
    P = Pbar * 1e5
    side = 'S' if P > fl.Pcrit else 'L'
    Fh, Ff = wf(P, Tb, Tw, 5e4, side)
    assert 0.05 <= Fh <= 3.0 and 0.05 <= Ff <= 3.0
    # Frozen state h_PT must raise clean SolverError, not raw ValueError
    if name == 'Methane':
        with pytest.raises(SolverError):
            fl.h_PT(120e5, 91.5)


def test_laminar_duct_aspect_ratio_factors():
    from cooltool.solver import _laminar_duct_factors
    # Circular channel: 64.0 and 4.364
    f_c, nu_c = _laminar_duct_factors(1.0, 1.0, 0.785398)
    assert f_c == pytest.approx(64.0) and nu_c == pytest.approx(4.364)
    # Square rectangular channel: Shah & London 56.92 and 3-sided heated 3.57
    f_sq, nu_sq = _laminar_duct_factors(1.0, 1.0, 1.0)
    assert f_sq == pytest.approx(56.92, abs=0.1) and nu_sq == pytest.approx(3.57, abs=0.05)
    # High-AR 6:1 slot: f*Re ~ 78.8, tall 3-sided Nu ~ 6.41
    f_6, nu_6 = _laminar_duct_factors(0.5, 3.0, 1.5)
    assert f_6 == pytest.approx(78.8, abs=0.2) and nu_6 > 6.2


def test_ipa_rejects_out_of_range_bulk_enthalpy():
    ipa = get_coolant('IPA')
    for P in (50e5, 20e5):
        h_max = ipa.h_PT(P, ipa.Tmax)
        h_min = ipa.h_PT(P, ipa.Tmin)
        with pytest.raises(SolverError):
            ipa.state(P, h_max + 200_000.0)
        with pytest.raises(SolverError):
            ipa.state(P, h_min - 200_000.0)
        # Exact endpoints must still succeed
        s_hi = ipa.state(P, h_max)
        s_lo = ipa.state(P, h_min)
        assert s_hi.T == pytest.approx(ipa.Tmax, abs=1e-3)
        assert s_lo.T == pytest.approx(ipa.Tmin, abs=1e-3)


def test_gas_subsonic_mass_conservation():
    """Subsonic local() interpolation in 1/eps must preserve mass flux rho*u*A/Gt == 1 within 0.1%."""
    g = HotGas('IPA', 'LOX', 1.6, 30e5, eps_limit=5.0)
    can = g.gas
    for eps in (1.0055, 1.05, 1.5, 2.0, 4.0, 6.25, 10.0):
        L = g.local(eps, False)
        can.TP = L['T'], L['p']
        can.equilibrate('TP')
        rel_err = abs(eps * can.density * L['u'] / g.Gt - 1.0)
        assert rel_err < 1e-3, f'eps={eps}: mass flux err={rel_err:.4%}'
