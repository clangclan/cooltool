import os
import sys

import numpy as np
import pytest

from cooltool.coolant import get_coolant
from cooltool.errors import InputError
from cooltool.i18n import LANGS, MSG, tr
from cooltool.solver import Case, solve, solve_models
from cooltool.userio import case_from_user, case_to_user


def test_energy_balance(example_result, example_case):
    S = example_result.summary
    f = get_coolant(example_case.coolant)
    dh = f.h_PT(S['P_out'], S['T_out']) - f.h_PT(S['P_in'], example_case.T_in)
    assert dh * example_case.mdot_c / 1e3 == pytest.approx(S['Q_kW'], rel=0.02)
    assert S['converged']


def test_profiles_physical(example_result):
    a = example_result.arrays
    for k in ('Twg', 'Twc', 'Tb', 'q', 'hc', 'hg', 'P'):
        assert np.all(np.isfinite(a[k])), k
    assert np.all(a['Twg'] >= a['Twc'] - 1e-6)
    assert np.all(a['q'] > 0)
    i = int(np.argmax(a['q']))
    assert abs(a['x'][i] - 95.0) < 15.0                              # peak flux near the throat


def test_chamber_pressure_from_flow(example_result):
    S = example_result.summary
    assert S['Pc'] == pytest.approx(S['mdot_tot'] * S['cstar'] / (S['At_mm2'] * 1e-6), rel=2e-3)


def test_injector_mode(example_geom, example_case):
    d = case_to_user(example_case)
    d.update(p_mode='injector_dp', dP_inj=6.0)
    S = solve(example_geom, case_from_user(d)).summary
    assert S['P_out'] - S['Pc'] == pytest.approx(6e5, rel=5e-3)


def test_ambrok_model(example_geom, example_case, example_result):
    """developing boundary layer: same order as Bartz overall, higher near the injector face, K reported"""
    d = case_to_user(example_case)
    d['gas_model'] = 'ambrok'
    R = solve(example_geom, case_from_user(d))
    B = example_result
    assert 0.6 < R.summary['Q_kW'] / B.summary['Q_kW'] < 1.4
    assert R.arrays['hg'][0] > B.arrays['hg'][0]
    assert R.summary['gas_model'] == 'ambrok' and np.all(np.isfinite(R.arrays['K_acc']))
    assert R.summary['K_max'] == pytest.approx(B.summary['K_max'], rel=0.05)   # gas state differs slightly (fuel heating)


def test_both_models_shown(example_geom, example_case, tmp_path):
    """one run gives Bartz and Ambrok side by side: summary columns, overlaid plots, one CSV per model"""
    from matplotlib.figure import Figure
    from cooltool.plots import PLOT_SETS, export_csv, merged_warnings, plot_result, setup_fonts, summary_table
    setup_fonts()
    R = solve_models(example_geom, example_case)
    assert list(R.models) == ['bartz', 'ambrok'] and R.models['bartz'] is R
    heads, rows = summary_table(R, 'en')
    assert heads == ['Bartz', 'Ambrok'] and all(len(v) == 2 for _, v in rows)
    assert merged_warnings(R, 'ko')
    for which in PLOT_SETS:
        fig = Figure()
        plot_result(fig, R, which, 'ko')
        assert sum(len(ax.lines) for ax in fig.axes) >= 2
    ps = export_csv(R, str(tmp_path / 'r.csv'))
    assert [os.path.basename(p) for p in ps] == ['r_bartz.csv', 'r_ambrok.csv']


def test_exports(example_result, example_geom, tmp_path):
    from cooltool.plots import save_all
    paths = save_all(example_result, example_geom, str(tmp_path), 'en')
    assert all(os.path.getsize(p) > 100 for p in paths)


@pytest.mark.parametrize('kw,key', [
    (dict(mdot_c=-1), 'err_value_range'),
    (dict(mdot_c='abc'), 'err_value_range'),
    (dict(OF=0.0), 'err_value_range'),
    (dict(p_mode='xx'), 'err_choice'),
    (dict(coolant='Water'), 'err_coolant_fuel_mismatch'),
    (dict(material='unobtainium'), 'err_material'),
    (dict(roughness_um=-3), 'err_value_range'),
    (dict(fuel='XYZ'), 'err_fuel'),
    (dict(gas_model='dittus'), 'err_choice'),
])
def test_validation(kw, key):
    with pytest.raises(InputError) as e:
        Case(**kw).validate()
    assert e.value.key == key
    assert e.value.text('ko') and e.value.text('en')


def test_unknown_key():
    with pytest.raises(InputError) as e:
        case_from_user({'mdotc': 1})
    assert e.value.key == 'err_unknown_input'


def test_defaults_valid():
    Case().validate()


def test_single_iter_consistency(example_geom):
    """Non-regenerative fixed-Pc fixed-Pin mode must converge Fh/Ff in-march (energy & dP consistent)."""
    from cooltool.solver import Solver
    c = Case(coolant='IPA', mdot_c=0.14, T_in=293.15, p_mode='inlet', P_in=55e5,
             coolant_is_fuel=False, mdot_fuel=0.14, fuel='IPA', oxidizer='LOX', OF=1.6,
             pc_mode='given', Pc=25e5, material='CuCrZr', roughness_um=20.0)
    R = solve(example_geom, c)
    a, S = R.arrays, R.summary
    f = get_coolant('IPA')
    dh = f.h_PT(S['P_out'], S['T_out']) - f.h_PT(S['P_in'], c.T_in)
    assert dh * c.mdot_c / 1e3 == pytest.approx(S['Q_kW'], rel=0.005)
    # Compare single-march result against a second march using the converged wall-layer factors
    sv = Solver(example_geom, c)
    sv.OF = 1.6; sv.mdot_tot = 0.14 * 2.6
    gas = sv._gas(25e5, 0.0)
    P0, _, Q0, _ = sv._march(55e5, gas)
    P1, _, Q1, _ = sv._march(55e5, gas, warm=True)
    assert Q0 == pytest.approx(Q1, rel=0.005)
    assert (55e5 - P0) == pytest.approx(55e5 - P1, rel=0.01)


def test_rect_roof_excluded_from_fin(example_geom, example_case):
    """Without closeout conduction (t_close=NaN), rectangular roof P=2w+2h must not be counted as sidewall fin;
    with monolithic t_close present, convective-tip closeout lowers Twg cleanly below insulated-tip."""
    g_noclose = example_geom.copy()
    g_noclose.t_close[:] = float('nan')
    g_noclose_no_roof = g_noclose.copy()
    g_noclose_no_roof.P_ch = g_noclose.w + 2.0 * g_noclose.h
    R_nc1 = solve(g_noclose, example_case)
    R_nc2 = solve(g_noclose_no_roof, example_case)
    assert R_nc1.summary['Twg_max'] == pytest.approx(R_nc2.summary['Twg_max'], abs=0.5)
    # Monolithic closeout conducts a real fraction of fin-tip heat into the roof -> cooler than insulated-tip
    R_close = solve(example_geom, example_case)
    assert R_close.summary['Twg_max'] < R_nc1.summary['Twg_max'] - 10.0


def test_near_critical_crossing_smooth(example_geom):
    """Crossing Pcrit from supercritical to subcritical must stay smooth (no abrupt >50 K wall jump)."""
    c = Case(coolant='IPA', mdot_c=0.14, T_in=293.15, p_mode='inlet', P_in=48.2e5,
             coolant_is_fuel=True, fuel='IPA', oxidizer='N2O', OF=4.5, pc_mode='flow',
             eta_cstar=0.95, material='CuCrZr', roughness_um=30.0)
    R = solve(example_geom, c)
    a, S = R.arrays, R.summary
    assert S['P_in'] > 47.6e5 and S['P_out'] < 47.6e5 and S['converged']
    assert float(np.max(np.abs(np.diff(a['Twg'])))) < 40.0


def test_ambrok_uses_full_contour_history(example_geom):
    """Adding uncooled upstream contour ahead of x_cool_a must lengthen Ambrok J and lower h_g as L^-0.2."""
    from cooltool.geometry import Geometry
    from cooltool.solver import Solver
    x_c = np.linspace(20.0, 60.0, 41)
    n = len(x_c)
    r0 = 20.0
    common = dict(x=x_c, r_hot=np.full(n, r0), n_ch=np.full(n, 24), A_ch=np.full(n, 1.0), P_ch=np.full(n, 4.0),
                  Dh=np.full(n, 1.0), w=np.full(n, 1.0), h=np.full(n, 1.0), t_wall=np.full(n, 0.5),
                  t_close=np.full(n, 1.0), w_land=np.full(n, 1.0), beta=np.zeros(n), ds_dx=np.ones(n),
                  r_c=np.full(n, r0 + 1.0), cv_area=np.zeros(n), gap_ratio=np.ones(n), valid=np.ones(n, bool),
                  meta=dict(N=24, x_cool_a=20.0, x_cool_b=60.0, Rc_throat_mm=20.0))
    g_short = Geometry(**common, contour_x=x_c, contour_r=np.full(n, r0))
    x_full = np.linspace(0.0, 60.0, 61)
    g_long = Geometry(**common, contour_x=x_full, contour_r=np.full(len(x_full), r0))
    c_ex = Case(inlet_end='exit')
    c_in = Case(inlet_end='injector')
    s_short = Solver(g_short, c_in).st[0]
    s_long_in = Solver(g_long, c_in).st[0]
    s_long_ex = Solver(g_long, c_ex).st[-1]
    assert s_long_in.J > 10.0 * s_short.J
    assert s_long_in.J == pytest.approx(s_long_ex.J, rel=1e-12)


def test_compressible_fanno_pipe():
    """Adiabatic constant-area ideal-gas march at M=0.30 must match exact Fanno dP within 0.5%."""
    import math
    from cooltool.coolant import State
    from cooltool.geometry import Geometry
    from cooltool.solver import Solver, f_colebrook

    class IdealAir:
        name = 'Air'; Pcrit = 1e9; Pmax = 1e9; Pmin = 1.0; Tmin = 10.0; Tmax = 5000.0
        gam = 1.4; R = 287.0; cp = 1.4 / 0.4 * 287.0; mu = 1.8e-5; k = 0.026
        def Tsat(self, P): return None
        def Tmin_P(self, P): return self.Tmin
        def h_PT(self, P, T): return self.cp * T
        def state(self, P, h):
            T = h / self.cp
            return State(P=P, h=h, T=T, rho=P / (self.R * T), cp=self.cp, mu=self.mu, k=self.k, x=float('nan'), phase='L')

    L, D, N = 2.0, 0.02, 1
    P1, T1, M1 = 2e5, 300.0, 0.30
    air = IdealAir()
    rho1 = P1 / (air.R * T1)
    u1 = M1 * math.sqrt(air.gam * air.R * T1)
    A = 0.25 * math.pi * D * D
    mdot = rho1 * u1 * A
    Re = rho1 * u1 * D / air.mu
    f_d = f_colebrook(Re, 0.0)
    # Exact Fanno exit Mach M2 from f*L/D = F(M1) - F(M2)
    def fanno_F(M):
        g = air.gam
        return (1.0 - M * M) / (g * M * M) + (g + 1.0) / (2.0 * g) * math.log((g + 1.0) * M * M / (2.0 + (g - 1.0) * M * M))
    from scipy.optimize import brentq
    M2 = brentq(lambda M: fanno_F(M1) - fanno_F(M) - f_d * L / D, M1, 0.999)
    P2_exact = P1 * (M1 / M2) * math.sqrt((2.0 + (air.gam - 1.0) * M1 * M1) / (2.0 + (air.gam - 1.0) * M2 * M2))
    dP_exact = P1 - P2_exact
    for nx in (401, 1601, 3201):
        xs = np.linspace(0.0, L * 1e3, nx)
        g = Geometry(x=xs, r_hot=np.full(nx, 20.0), n_ch=np.full(nx, N), A_ch=np.full(nx, A * 1e6),
                     P_ch=np.full(nx, math.pi * D * 1e3), Dh=np.full(nx, D * 1e3), w=np.full(nx, D * 1e3),
                     h=np.full(nx, D * 1e3), t_wall=np.full(nx, 1.0), t_close=np.full(nx, float('nan')),
                     w_land=np.full(nx, 1.0), beta=np.zeros(nx), ds_dx=np.ones(nx), r_c=np.full(nx, 31.0),
                     cv_area=np.zeros(nx), gap_ratio=np.ones(nx), valid=np.ones(nx, bool),
                     meta=dict(N=N, x_cool_a=0.0, x_cool_b=L * 1e3, Rc_throat_mm=20.0))
        c = Case(coolant='Water', mdot_c=mdot, T_in=T1, p_mode='inlet', P_in=P1, coolant_is_fuel=False, mdot_fuel=0.1,
                 pc_mode='given', Pc=10e5, roughness_um=0.0, inlet_end='injector')
        sv = Solver(g, c, _shared=dict(fluid=air, wf=lambda *a, **k: (1.0, 1.0), gas_cache={}))
        sv._wall = lambda s, bulk, P, m_ch, gas: dict(q=0.0, q_gas=0.0, eta=1.0, Twg=bulk.T, Twg_mean=bulk.T,
                                                      hg=0.0, Twc=bulk.T, U_cool=1.0, kw=100.0, hc=1.0,
                                                      Re=(m_ch / s.A) * s.Dh / bulk.mu, Taw=bulk.T, Fh=1.0, Ff=1.0)
        sv._solve_station = lambda s, bulk, P, m_ch, gas, max_it=8: sv._wall(s, bulk, P, m_ch, gas)
        P_out, h_out, _, _ = sv._march(P1, None)
        dP_got = P1 - P_out
        assert abs(dP_got - dP_exact) / dP_exact < 3e-3, f'nx={nx}: dP err={(dP_got-dP_exact)/dP_exact:.4%}'
        st_out = air.state(P_out, h_out)
        ht_in = air.cp * T1 + 0.5 * u1 * u1
        ht_out = h_out + 0.5 * (mdot / (st_out.rho * A)) ** 2
        assert abs(ht_out - ht_in) < 20.0, f'nx={nx}: ht drift={ht_out-ht_in:.2f} J/kg'


def test_vapor_tp_and_subcooled_chf_masked(example_geom):
    """Superheated vapour -> both NaN; TP & subcooled non-boiling liquid -> q/CHF NaN; boiling liquid -> finite."""
    from cooltool.solver import Solver
    c = Case(coolant='Water', mdot_c=0.5, T_in=300.0, p_mode='inlet', P_in=1e5,
             coolant_is_fuel=False, mdot_fuel=0.1, pc_mode='given', Pc=10e5)
    sv = Solver(example_geom, c)
    s = sv.st[0]
    s.gasL = dict(M=0.5, p=10e5)
    w_hot = dict(q=1e6, q_gas=1e6, eta=0.9, Twg=500.0, Twc=450.0, hg=1e3, hc=1e4, Re=1e4, Taw=2000.0, Fh=1.0, Ff=1.0)
    w_sub = dict(w_hot, Twc=330.0)
    bv = sv.fluid.props_PT(1e5, 430.0)   # superheated steam at 1 bar
    row_v = sv._row(s, bv, 1e5, w_hot, 0.5 / sv.N, None)
    assert np.isnan(row_v['Tsat_margin']) and np.isnan(row_v['chf_ratio'])
    btp = sv.fluid.state(1e5, 0.5 * (sv.fluid.h_PT(1e5, 370.0) + sv.fluid.h_PT(1e5, 380.0)))
    row_tp = sv._row(s, btp, 1e5, w_hot, 0.5 / sv.N, None)
    assert np.isfinite(row_tp['Tsat_margin']) and np.isnan(row_tp['chf_ratio'])
    bl = sv.fluid.props_PT(1e5, 300.0)   # subcooled liquid at 1 bar (Tsat ~ 372.8 K)
    row_sub = sv._row(s, bl, 1e5, w_sub, 0.5 / sv.N, None)
    assert row_sub['Tsat_margin'] > 40.0 and np.isnan(row_sub['chf_ratio'])
    row_boil = sv._row(s, bl, 1e5, w_hot, 0.5 / sv.N, None)
    assert row_boil['Tsat_margin'] < 0.0 and np.isfinite(row_boil['chf_ratio']) and row_boil['chf_ratio'] > 0.0


def test_q_ax_projection_and_contour_guard(example_geom, example_result, tmp_path):
    """Active-set q_ax projection obeys lower bound & zero-sum; mismatched contour lengths fall back cleanly;
    export_summary returns the written path."""
    from cooltool.plots import export_summary
    from cooltool.solver import Solver, _project_q_ax
    q = _project_q_ax(np.array([-20.0, 0.0, 20.0]), np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
    assert np.all(q >= -1.0 - 1e-12) and abs(float(np.sum(q))) < 1e-12
    assert np.allclose(q, [-1.0, -1.0, 2.0])
    # Mismatched contour_x/contour_r must not crash with broadcast ValueError
    g_bad = example_geom.copy()
    g_bad.contour_x = np.array([0.0, 10.0, 20.0, 30.0])
    g_bad.contour_r = np.array([25.0, 20.0, 15.0])
    sv = Solver(g_bad, Case())
    assert len(sv.st) > 5
    # export_summary must return path so GUI _guarded sees truthy success
    sp = str(tmp_path / 'sum.txt')
    assert export_summary(example_result, sp, 'en') == sp


def test_cli_readonly_output_returns_2(example_geom, example_case, tmp_path, capsys):
    """Read-only output file must exit with code 2 and clean message, not traceback exit code 3."""
    import stat
    from cooltool import cli
    gp = tmp_path / 'g.json'
    example_geom.save(str(gp))
    out = tmp_path / 'out'
    out.mkdir()
    locked = out / 'result_bartz.csv'
    locked.write_text('x', encoding='utf-8')
    os.chmod(locked, stat.S_IREAD)
    try:
        rc = cli.main([str(gp), '--out', str(out), '--lang', 'en'])
        err = capsys.readouterr().err
        assert rc == 2 and 'Traceback' not in err
    finally:
        os.chmod(locked, stat.S_IWRITE | stat.S_IREAD)


def test_worker_fails_fast_on_early_exit(monkeypatch):
    """If worker exits before connecting, WorkerClient._start must raise RuntimeError quickly instead of hanging."""
    import subprocess
    from cooltool.worker import WorkerClient
    real_popen = subprocess.Popen
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: real_popen([sys.executable, '-c', 'raise SystemExit(1)']))
    wc = WorkerClient()
    with pytest.raises(RuntimeError):
        wc._start()


def test_messages_complete():
    for k, d in MSG.items():
        for L in LANGS:
            assert L in d, (k, L)
    assert tr('err_value_range', 'en', name='P_in', v=0.1, lo=0.1, hi=1e4)
