"""Figures, CSV export and the summary table shared by the GUI and the command line.
matplotlib default style, no titles, one y axis per subplot."""
import csv
import json
import math
import os

import numpy as np

from .i18n import tr, warning_text

PLOT_SETS = ('temps', 'flux', 'cool', 'margin')


def setup_fonts():
    import matplotlib
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ('Malgun Gothic', 'NanumGothic', 'AppleGothic', 'Noto Sans CJK KR', 'Noto Sans KR'):
        if cand in names:
            matplotlib.rcParams['font.family'] = cand
            break
    matplotlib.rcParams['axes.unicode_minus'] = False


def _cooled_span(ax, g):
    xa, xb = sorted((g.meta['x_cool_a'], g.meta['x_cool_b']))
    ax.axvspan(xa, xb, color='0.92', zorder=0)


def plot_geometry(fig, g, lang='ko', layout='grid'):
    """layout 'grid' = 2 x 2 (saved figure), 'column' = 4 x 1 (narrow GUI pane)"""
    fig.clear()
    ax = fig.subplots(*((2, 2) if layout == 'grid' else (4, 1)), sharex=True).ravel()
    v = g.valid
    ax[0].plot(g.contour_x, g.contour_r, 'k-', label=tr('l_contour', lang))
    ax[0].plot(g.x, g.r_c, '-', label=tr('f_r_c', lang))
    _cooled_span(ax[0], g)
    ax[0].set_ylabel(tr('a_r', lang))
    ax[0].legend(loc='best', fontsize=8)
    for k in ('t_wall', 'w', 'h', 'w_land', 'Dh'):
        ax[1].plot(g.x, getattr(g, k), '-', label=tr('f_' + k, lang).split(' [')[0])
    ax[1].set_ylabel(tr('a_len', lang))
    ax[1].legend(loc='best', fontsize=8)
    ax[2].plot(g.x, g.A_ch, '-', label=tr('f_A_ch', lang).split(' [')[0])
    if np.any(~v):
        ax[2].plot(g.x[~v], g.A_ch[~v], 'x', color='C3', label=tr('l_interp', lang))
    ax[2].set_ylabel(tr('a_area', lang))
    ax[2].legend(loc='best', fontsize=8)
    ax[3].plot(g.x, g.beta, '-')
    ax[3].set_ylabel(tr('a_beta', lang))
    for a in ax:
        _cooled_span(a, g)
        a.grid(alpha=0.3)
    for a in (ax[2:] if layout == 'grid' else ax[3:]):
        a.set_xlabel('x [mm]')
    fig.tight_layout()


MODEL_NAMES = {'bartz': 'Bartz', 'ambrok': 'Ambrok'}
MODEL_STYLES = ('-', '--', ':')


def model_results(R):
    """[(model name, Result)] of every gas-side model run with R (just R when it was solved alone)"""
    ms = getattr(R, 'models', None) or {}
    if not ms:
        return [(MODEL_NAMES.get(R.summary.get('gas_model'), ''), R)]
    return [(MODEL_NAMES.get(k, k), r) for k, r in ms.items()]


def plot_result(fig, R, which='temps', lang='ko'):
    """every gas-side model of R in the same axes: first model solid, the next dashed (same colours)"""
    fig.clear()
    runs = model_results(R)
    multi = len(runs) > 1
    S = R.summary

    def lab(text, name):
        if not multi:
            return text
        return f'{text} ({name})' if text else name

    def draw(ax, key, scale=1.0, color=None, text=None, ref=None):
        for (name, r), ls in zip(runs, MODEL_STYLES):
            y = r.arrays[key] * scale if ref is None else ref - r.arrays[key]
            ax.plot(r.arrays['x'], y, ls, color=color, label=lab(text, name) if (text or multi) else None)

    if which == 'temps':
        ax = fig.subplots(1, 1)
        draw(ax, 'Twg', color='C3', text=tr('l_Twg', lang))
        draw(ax, 'Twc', color='C1', text=tr('l_Twc', lang))
        draw(ax, 'Tb', color='C0', text=tr('l_Tb', lang))
        ax.axhline(S['T_allow'], color='k', ls='-.', lw=1, label=tr('l_Tallow', lang))
        ax.set_ylabel(tr('a_T', lang))
        axs = [ax]
    elif which == 'flux':
        axs = fig.subplots(2, 1, sharex=True)
        draw(axs[0], 'q', 1e-6, color='C3')
        axs[0].set_ylabel(tr('a_q', lang))
        draw(axs[1], 'hg', 1e-3, color='C3', text=tr('l_hg', lang))
        draw(axs[1], 'hc', 1e-3, color='C0', text=tr('l_hc', lang))
        axs[1].set_ylabel(tr('a_h', lang))
    elif which == 'cool':
        axs = fig.subplots(3, 1, sharex=True)
        draw(axs[0], 'P', 1e-5, color='C0')
        axs[0].set_ylabel(tr('a_P', lang))
        draw(axs[1], 'vel', color='C0')
        axs[1].set_ylabel(tr('a_vel', lang))
        draw(axs[2], 'Re', color='C0')
        axs[2].set_ylabel(tr('a_Re', lang))
        axs[2].set_yscale('log')
    else:
        axs = fig.subplots(3, 1, sharex=True)
        draw(axs[0], 'Twg', color='C3', ref=S['T_allow'])
        axs[0].axhline(0, color='k', lw=1)
        axs[0].set_ylabel(tr('a_margin', lang))
        draw(axs[1], 'Tsat_margin', color='C0')
        axs[1].axhline(0, color='k', lw=1)
        axs[1].set_ylabel(tr('a_tsat', lang))
        draw(axs[2], 'chf_ratio', color='C1')
        axs[2].axhline(1, color='k', lw=1)
        axs[2].set_ylabel(tr('a_chf', lang))
    for ax in np.atleast_1d(axs):
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', fontsize=8)
    np.atleast_1d(axs)[-1].set_xlabel('x [mm]')
    fig.tight_layout()


SUMMARY_ROWS = (('Twg_max', 1, '{:.0f}'), ('x_Twg_max', 1, '{:.1f}'), ('margin_Twg', 1, '{:+.0f}'),
                ('q_max', 1e-6, '{:.2f}'), ('Q_kW', 1, '{:.2f}'), ('T_out', 1, '{:.1f}'), ('dT_cool', 1, '{:.1f}'),
                ('P_in', 1e-5, '{:.2f}'), ('P_out', 1e-5, '{:.2f}'), ('dP_jacket', 1e-5, '{:.2f}'),
                ('Pc', 1e-5, '{:.2f}'), ('dP_inj', 1e-5, '{:.2f}'), ('OF', 1, '{:.3f}'), ('mdot_tot', 1, '{:.4f}'),
                ('cstar', 1, '{:.0f}'), ('T0', 1, '{:.0f}'), ('At_mm2', 1, '{:.2f}'), ('Rc_throat_mm', 1, '{:.2f}'),
                ('vel_max', 1, '{:.1f}'), ('Tsat_margin_min', 1, '{:.0f}'), ('chf_ratio_max', 1, '{:.2f}'),
                ('N', 1, '{:d}'), ('K_max', 1, '{:.2e}'), ('converged', 1, '{}'))


def summary_rows(R, lang='ko'):
    out = []
    for k, sc, fm in SUMMARY_ROWS:
        v = R.summary.get(k)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            s = '-'
        elif isinstance(v, bool):
            s = ('예' if v else '아니오') if lang == 'ko' else ('yes' if v else 'no')
        elif fm == '{:d}':
            s = str(int(v))
        else:
            s = fm.format(v * sc)
        out.append((tr('s_' + k, lang), s))
    return out


def summary_table(R, lang='ko'):
    """(model names, [(label, [value per model])]) for every gas-side model of R"""
    runs = model_results(R)
    cols = [summary_rows(r, lang) for _, r in runs]
    return [n for n, _ in runs], [(cols[0][i][0], [c[i][1] for c in cols]) for i in range(len(cols[0]))]


def merged_warnings(R, lang='ko'):
    """warning texts of all models; a warning that only some models give is prefixed with their names"""
    runs = model_results(R)
    out, seen = [], []
    for name, r in runs:
        for w in r.warnings or []:
            t = warning_text(w, lang)
            if t not in seen:
                seen.append(t)
    for t in seen:
        who = [n for n, r in runs if t in [warning_text(w, lang) for w in r.warnings or []]]
        out.append(t if len(who) == len(runs) else f"[{', '.join(who)}] {t}")
    return out


CSV_COLS = (('x', 1, 'x_mm'), ('r_hot', 1, 'r_hot_mm'), ('Twg', 1, 'Twg_K'), ('Twc', 1, 'Twc_K'), ('Tb', 1, 'Tb_K'),
            ('q', 1e-6, 'q_MW_m2'), ('hg', 1, 'hg_W_m2K'), ('hc', 1, 'hc_W_m2K'), ('Taw', 1, 'Taw_K'),
            ('P', 1e-5, 'P_bar'), ('rho', 1, 'rho_kg_m3'), ('vel', 1, 'vel_m_s'), ('Re', 1, 'Re'),
            ('eta_fin', 1, 'eta_fin'), ('F_h', 1, 'F_h_wall_layer'), ('Tsat_margin', 1, 'Tsat_margin_K'),
            ('chf_ratio', 1, 'q_over_CHF'), ('phase', 1, 'phase_L0_S1_V2_TP3'), ('M', 1, 'Mach_gas'),
            ('p_gas', 1e-5, 'p_gas_bar'), ('A_ch', 1, 'A_ch_mm2'), ('Dh', 1, 'Dh_mm'), ('t_wall', 1, 't_wall_mm'),
            ('w_land', 1, 'w_land_mm'), ('beta', 1, 'helix_deg'), ('K_acc', 1, 'K_accel'))


def _export_one(r, path):
    a = r.arrays
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow([c[2] for c in CSV_COLS])
        for i in range(len(a['x'])):
            w.writerow([f'{a[k][i] * s:.6g}' for k, s, _ in CSV_COLS])


def export_csv(R, path):
    """one CSV per gas-side model: path itself for a single model, else path_<model>.csv; returns the paths"""
    runs = getattr(R, 'models', None) or {}
    if len(runs) <= 1:
        _export_one(R, path)
        return [path]
    stem, ext = os.path.splitext(path)
    out = []
    for k, r in runs.items():
        p = f'{stem}_{k}{ext or ".csv"}'
        _export_one(r, p)
        out.append(p)
    return out


def export_summary(R, path, lang='ko'):
    heads, rows = summary_table(R, lang)
    with open(path, 'w', encoding='utf-8') as fh:
        if len(heads) > 1:
            fh.write(tr('s_gas_model', lang) + '\t' + '\t'.join(heads) + '\n')
        for lab, vs in rows:
            fh.write(lab + '\t' + '\t'.join(vs) + '\n')
        fh.write('\n' + tr('ui_warnings', lang) + '\n')
        for t in merged_warnings(R, lang):
            fh.write('- ' + t + '\n')
        fh.write('\n' + json.dumps(dict(case=R.case, geometry_meta=R.geometry_meta), ensure_ascii=False, indent=1,
                                   default=str) + '\n')
    return path


def save_all(R, g, outdir, lang='ko', stem='result'):
    """CSV + summary + one PNG per plot set (+ geometry) into outdir; returns the written paths."""
    from matplotlib.figure import Figure
    setup_fonts()
    os.makedirs(outdir, exist_ok=True)
    paths = []
    paths += export_csv(R, os.path.join(outdir, stem + '.csv'))
    p = os.path.join(outdir, stem + '_summary.txt'); export_summary(R, p, lang); paths.append(p)
    for which in PLOT_SETS:
        fig = Figure(figsize=(9, 6))
        plot_result(fig, R, which, lang)
        p = os.path.join(outdir, f'{stem}_{which}.png'); fig.savefig(p, dpi=120); paths.append(p)
    if g is not None:
        fig = Figure(figsize=(10, 7))
        plot_geometry(fig, g, lang)
        p = os.path.join(outdir, f'{stem}_geometry.png'); fig.savefig(p, dpi=120); paths.append(p)
    return paths
