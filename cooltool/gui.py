"""Desktop GUI (tkinter + matplotlib): open a STEP/STL chamber solid, review/edit the recognised channel geometry,
enter operating conditions, run, look at and save the results. Korean/English switch.

Start: python -m cooltool.gui   (or run.bat)"""
import gc
import json
import os
import queue
import sys
import traceback
import webbrowser

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .coolant import COOLANTS  # noqa: E402
from .errors import InputError  # noqa: E402
from .gas import FUELS, OXIDIZERS  # noqa: E402
from .geometry import AXIS_MODES, EDIT_SCALES, Geometry, apply_edits, axis_in_model  # noqa: E402
from .i18n import tr, warning_text  # noqa: E402
from .materials import MATERIALS  # noqa: E402
from .plots import PLOT_SETS, export_csv, export_summary, plot_geometry, plot_result, save_all, setup_fonts, \
    summary_table, merged_warnings  # noqa: E402
from .solver import DEFAULTS  # noqa: E402
from .userio import USER_SCALE, case_from_user, case_to_user  # noqa: E402
from . import view3d  # noqa: E402
from .worker import WorkerClient  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_COMPILED = bool(getattr(sys, 'frozen', False) or '__compiled__' in globals())
ROOT = os.path.dirname(os.path.abspath(sys.executable)) if _COMPILED else os.path.dirname(HERE)


def _doc_path(name):
    for base in (ROOT, os.path.dirname(HERE), HERE, getattr(sys, '_MEIPASS', '')):   # HERE: regular pip install
        if base:
            p = os.path.join(base, 'docs', name)
            if os.path.exists(p):
                return p
    return os.path.join(ROOT, 'docs', name)
CUSTOM = '__custom__'

NUM_FIELDS = ('mdot_c', 'T_in', 'P_in', 'dP_inj', 'CdA_mm2', 'mdot_fuel', 'OF', 'mdot_ox', 'Pc', 'eta_cstar',
              'k_const', 'T_allow', 'roughness_um', 'C_hg', 'q_rad')
OPTIONAL_NUM = ('CdA_mm2', 'mdot_fuel', 'mdot_ox', 'k_const', 'T_allow')
CHOICES = {
    'p_mode': (('inlet', 'c_inlet'), ('injector_dp', 'c_injector_dp'), ('injector_cda', 'c_injector_cda')),
    'of_mode': (('OF', 'c_of_OF'), ('mdot_ox', 'c_of_mdot_ox')),
    'pc_mode': (('flow', 'c_pc_flow'), ('given', 'c_pc_given')),
    'inlet_end': (('exit', 'c_end_exit'), ('injector', 'c_end_injector')),
    'gas_model': (('bartz', 'c_gas_bartz'), ('ambrok', 'c_gas_ambrok')),
}
GROUPS = (('ui_group_cool', ('coolant', 'mdot_c', 'T_in', 'inlet_end')),
          ('ui_group_press', ('p_mode', 'P_in', 'dP_inj', 'CdA_mm2')),
          ('ui_group_prop', ('fuel', 'oxidizer', 'coolant_is_fuel', 'mdot_fuel', 'of_mode', 'OF', 'mdot_ox',
                             'pc_mode', 'Pc', 'eta_cstar')),
          ('ui_group_wall', ('material', 'k_const', 'T_allow', 'roughness_um')),
          ('ui_group_adv', ('C_hg', 'q_rad', 'frozen')))


def _fmt(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.6g}'
    return str(v)


class App:
    def __init__(self, root):
        self.root = root
        self.lang = 'ko'
        self.q = queue.Queue()
        self.busy = False
        self.model_path = None
        self.geom_raw = None     # as recognised (or loaded)
        self.geom = None         # with edits applied
        self.result = None
        self.result_stale = False
        self._loading = False
        self._help_win = None
        self.log_lines = []
        u = case_to_user(DEFAULTS)
        self.v = {}
        for k, val in u.items():
            if isinstance(val, bool):
                self.v[k] = tk.BooleanVar(value=val)
            else:
                self.v[k] = tk.StringVar(value=_fmt(val))
            self.v[k].trace_add('write', self.mark_stale)
        self.gv = {k: tk.StringVar() for k in ('stl_unit', 'dx', 'tol', 'x_a', 'x_b', 'N', 'rc')}
        self.gv['stl_unit'].set('1')
        self.gv['tol'].set('0.01')
        self.gflip = tk.BooleanVar(value=False)
        self.gaxis = tk.StringVar(value='auto')
        self.cut3d = tk.BooleanVar(value=True)
        self.scene = view3d.Scene()   # 3-D view content and camera (kept across language switches)
        self.gpu = view3d.make_gpu(self.log)      # Vulkan renderer or None (CPU renderer)
        self.mesh_key = None     # (path, stl unit, tolerance) the cached mesh was read with
        self.worker = WorkerClient()   # recognition and runs run in this separate process
        root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.scale = max(1.0, root.winfo_fpixels('1i') / 96.0)
        self._setup_style()
        self.sv = {k: tk.StringVar(value='1') for k in EDIT_SCALES}
        self.plot_set = tk.StringVar(value=PLOT_SETS[0])
        self.status = tk.StringVar()
        setup_fonts()
        self.build()
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------------------------------------ layout
    def t(self, key, **kw):
        return tr(key, self.lang, **kw)

    def px(self, n):
        """pixel size scaled for the display DPI (fonts are given in points and scale by themselves)"""
        return int(round(n * self.scale))

    def _setup_style(self):
        fams = set(tkfont.families(self.root))
        fam = next((f for f in ('Malgun Gothic', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans KR', 'AppleGothic')
                    if f in fams), None)
        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkCaptionFont',
                     'TkSmallCaptionFont', 'TkIconFont', 'TkTooltipFont', 'TkFixedFont'):
            try:
                f = tkfont.nametofont(name, self.root)
            except tk.TclError:
                continue
            kw = {'size': 8 if name in ('TkSmallCaptionFont', 'TkTooltipFont') else 9}
            if fam and name != 'TkFixedFont':
                kw['family'] = fam
            f.configure(**kw)
        base = tkfont.nametofont('TkDefaultFont', self.root)
        self.bold = tkfont.Font(self.root, family=base.actual('family'), size=9, weight='bold')
        ttk.Style(self.root).configure('Treeview', rowheight=int(base.metrics('linespace') * 1.35))

    def build(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.root.title(self.t('app_title'))
        # toolbar and status bar first, so the body cannot push them out of the window
        bar = ttk.Frame(self.root, padding=3)
        bar.pack(side=tk.TOP, fill=tk.X)
        sb = ttk.Frame(self.root, relief=tk.SUNKEN)
        sb.pack(side=tk.BOTTOM, fill=tk.X)
        self.pbar = ttk.Progressbar(sb, orient=tk.HORIZONTAL, length=self.px(260), mode='determinate', maximum=100)
        self.pbar.pack(side=tk.RIGHT, padx=4, pady=2)
        ttk.Label(sb, textvariable=self.status, anchor='w', padding=(4, 1)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        if not self.busy:
            self.pbar.pack_forget()
        for key, cmd in (('ui_open', self.open_model), ('ui_recognize', self.recognise), ('ui_run', self.run),
                         ('ui_stop', self.stop_job),
                         (None, None), ('ui_save_csv', self.save_csv), ('ui_save_png', self.save_png),
                         (None, None), ('ui_save_geom', self.save_geom), ('ui_load_geom', self.load_geom),
                         ('ui_save_case', self.save_case), ('ui_load_case', self.load_case), (None, None),
                         ('ui_help', self.open_manual), ('ui_lang', self.switch_lang)):
            if key is None:
                ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)
            else:
                b = ttk.Button(bar, text=self.t(key), command=cmd)
                b.pack(side=tk.LEFT, padx=1)
                if key == 'ui_stop':
                    self.stop_btn = b
                    b.state(['!disabled'] if self.busy else ['disabled'])
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._build_geom_tab()
        self._build_case_tab()
        self._build_result_tab()
        self._build_log_tab()
        if not self.busy:
            self.status.set(self.t('ui_ready'))
        self.refresh_geom()
        self.refresh_result()

    def _build_geom_tab(self):
        f = ttk.Frame(self.nb, padding=4)
        self.nb.add(f, text=self.t('tab_geom'))
        left = ttk.Frame(f, width=self.px(330))
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.file_lbl = ttk.Label(left, text='', wraplength=self.px(320), justify='left')
        ttk.Label(left, text=self.t('ui_file'), font=self.bold).pack(anchor='w')
        self.file_lbl.pack(anchor='w', fill=tk.X)
        lf = ttk.LabelFrame(left, text=self.t('ui_recognize'), padding=4)
        lf.pack(fill=tk.X, pady=4)
        for i, (k, lab) in enumerate((('stl_unit', 'ui_stl_unit'), ('dx', 'ui_dx'), ('tol', 'ui_tol'))):
            ttk.Label(lf, text=self.t(lab)).grid(row=i, column=0, sticky='w')
            ttk.Entry(lf, textvariable=self.gv[k], width=10).grid(row=i, column=1, sticky='e')
        ttk.Label(lf, text=self.t('ui_axis')).grid(row=3, column=0, sticky='w')
        axcb = ttk.Combobox(lf, values=[self.t('c_axis_' + a) for a in AXIS_MODES], state='readonly', width=12)
        axcb.current(AXIS_MODES.index(self.gaxis.get()))
        axcb.bind('<<ComboboxSelected>>', lambda e: self.gaxis.set(AXIS_MODES[axcb.current()]))
        axcb.grid(row=3, column=1, sticky='e')
        ttk.Checkbutton(lf, text=self.t('ui_flip'), variable=self.gflip).grid(row=4, column=0, columnspan=2,
                                                                              sticky='w')
        ttk.Button(lf, text=self.t('ui_recognize'), command=self.recognise).grid(row=5, column=0, columnspan=2,
                                                                                 sticky='ew', pady=2)
        ef = ttk.LabelFrame(left, text=self.t('ui_edit'), padding=4)
        ef.pack(fill=tk.X, pady=4)
        rows = (('x_a', 'ui_x_a'), ('x_b', 'ui_x_b'), ('N', 'ui_N'), ('rc', 'ui_rc'))
        for i, (k, lab) in enumerate(rows):
            ttk.Label(ef, text=self.t(lab)).grid(row=i, column=0, sticky='w')
            ttk.Entry(ef, textvariable=self.gv[k], width=10).grid(row=i, column=1, sticky='e')
        ttk.Label(ef, text=self.t('ui_scale'), font=self.bold).grid(row=len(rows), column=0, columnspan=2,
                                                                         sticky='w', pady=(4, 0))
        for j, k in enumerate(EDIT_SCALES):
            ttk.Label(ef, text=self.t('f_' + k)).grid(row=len(rows) + 1 + j, column=0, sticky='w')
            ttk.Entry(ef, textvariable=self.sv[k], width=10).grid(row=len(rows) + 1 + j, column=1, sticky='e')
        bf = ttk.Frame(ef)
        bf.grid(row=len(rows) + 1 + len(EDIT_SCALES), column=0, columnspan=2, sticky='ew', pady=3)
        ttk.Button(bf, text=self.t('ui_apply'), command=self.apply_geom_edits).pack(side=tk.LEFT, expand=True,
                                                                                    fill=tk.X)
        ttk.Button(bf, text=self.t('ui_reset'), command=self.reset_geom_edits).pack(side=tk.LEFT, expand=True,
                                                                                    fill=tk.X)
        self.geom_info = ttk.Label(left, text='', wraplength=self.px(320), justify='left')
        self.geom_info.pack(anchor='w', fill=tk.X, pady=2)
        ttk.Label(left, text=self.t('ui_warnings'), font=self.bold).pack(anchor='w')
        self.geom_warn = tk.Text(left, width=44, height=12, wrap='word', relief=tk.FLAT, background='#f6f6f6',
                                 font='TkDefaultFont')
        self.geom_warn.pack(fill=tk.BOTH, expand=True)
        # right side: 3-D model view | recognised-geometry graphs, half and half
        pw = ttk.PanedWindow(f, orient=tk.HORIZONTAL)
        pw.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        p3 = ttk.Frame(pw)
        p2 = ttk.Frame(pw)
        pw.add(p3, weight=1)
        pw.add(p2, weight=1)
        # keep the split at half the width when the window is resized (a dragged sash stays until then)
        pw.bind('<Configure>', lambda e, pw=pw: pw.after_idle(lambda: pw.sashpos(0, e.width // 2)))
        top3 = ttk.Frame(p3)
        top3.pack(side=tk.TOP, fill=tk.X)
        ttk.Checkbutton(top3, text=self.t('ui_cut'), variable=self.cut3d,
                        command=self.refresh_3d).pack(side=tk.LEFT)
        ttk.Button(top3, text=self.t('ui_view_reset'), command=self.reset_3d_view).pack(side=tk.LEFT, padx=6)
        ttk.Label(top3, text=self.t('ui_3d_note'), foreground='#666').pack(side=tk.LEFT, padx=6)
        self.viewer = view3d.Viewer(p3, self.scene, self.lang, self.scale, gpu=self.gpu, log=self.log)
        self.viewer.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        ttk.Label(top3, text=self.t('ui_renderer', name=self.viewer.renderer_name()),
                  foreground='#666').pack(side=tk.RIGHT, padx=6)
        self.gfig = Figure(figsize=(5, 6))
        self.gcanvas = FigureCanvasTkAgg(self.gfig, master=p2)
        tb = NavigationToolbar2Tk(self.gcanvas, p2, pack_toolbar=False)
        tb.pack(side=tk.TOP, fill=tk.X)
        self.gcanvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _label_choice(self, k, val):
        if k in CHOICES:
            return self.t(dict(CHOICES[k])[val])
        if k == 'coolant':
            lab = COOLANTS.get(val)
            return f'{val} - ' + ('IPA (이소프로필 알코올)' if self.lang == 'ko' else 'Isopropanol') \
                if lab is None else f'{val} - {lab[0 if self.lang == "ko" else 1]}'
        if k in ('fuel', 'oxidizer'):
            tab = FUELS if k == 'fuel' else OXIDIZERS
            return f'{val} - {tab[val][0 if self.lang == "ko" else 1]}'
        if k == 'material':
            if val == CUSTOM:
                return self.t('ui_custom')
            return f'{val} - {MATERIALS[val][0 if self.lang == "ko" else 1]}'
        return val

    def _options(self, k):
        if k in CHOICES:
            return [c for c, _ in CHOICES[k]]
        return {'coolant': list(COOLANTS), 'fuel': list(FUELS), 'oxidizer': list(OXIDIZERS),
                'material': list(MATERIALS) + [CUSTOM]}[k]

    def _build_case_tab(self):
        f = ttk.Frame(self.nb, padding=6)
        self.nb.add(f, text=self.t('tab_case'))
        self.case_widgets = {}
        cols = [ttk.Frame(f), ttk.Frame(f)]
        for c in cols:
            c.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, anchor='n')
        for gi, (gkey, keys) in enumerate(GROUPS):
            lf = ttk.LabelFrame(cols[0 if gi in (0, 1, 3) else 1], text=self.t(gkey), padding=4)
            lf.pack(fill=tk.X, pady=3, anchor='n')
            for r, k in enumerate(keys):
                var = self.v[k]
                if isinstance(var, tk.BooleanVar):
                    w = ttk.Checkbutton(lf, text=self.t('f_' + k), variable=var, command=self._update_case_state)
                    w.grid(row=r, column=0, columnspan=2, sticky='w')
                else:
                    ttk.Label(lf, text=self.t('f_' + k)).grid(row=r, column=0, sticky='w', padx=(0, 6))
                    if k in CHOICES or k in ('coolant', 'fuel', 'oxidizer', 'material'):
                        opts = self._options(k)
                        labels = [self._label_choice(k, o) for o in opts]
                        cb = ttk.Combobox(lf, values=labels, state='readonly', width=34)
                        cur = var.get() if var.get() in opts else opts[0]
                        if k == 'material' and self.v['k_const'].get().strip() and var.get() not in MATERIALS:
                            cur = CUSTOM
                        cb.current(opts.index(cur))
                        cb.bind('<<ComboboxSelected>>', lambda e, k=k, cb=cb, opts=opts: self._choice(k, cb, opts))
                        w = cb
                    else:
                        w = ttk.Entry(lf, textvariable=var, width=14)
                    w.grid(row=r, column=1, sticky='w', pady=1)
                self.case_widgets[k] = w
        ttk.Button(cols[1], text=self.t('ui_run'), command=self.run).pack(fill=tk.X, pady=8)
        self._update_case_state()

    def _choice(self, k, cb, opts):
        self.v[k].set(opts[cb.current()])
        if k == 'fuel' and self.v['coolant_is_fuel'].get() and self.v[k].get() in COOLANTS:
            self.v['coolant'].set(self.v[k].get())
            w = self.case_widgets['coolant']
            w.current(self._options('coolant').index(self.v[k].get()))
        self._update_case_state()
        self.mark_stale()

    def _update_case_state(self):
        v = {k: x.get() for k, x in self.v.items()}
        on = {'P_in': v['p_mode'] == 'inlet', 'dP_inj': v['p_mode'] == 'injector_dp',
              'CdA_mm2': v['p_mode'] == 'injector_cda', 'mdot_fuel': not v['coolant_is_fuel'],
              'OF': v['of_mode'] == 'OF', 'mdot_ox': v['of_mode'] == 'mdot_ox', 'Pc': v['pc_mode'] == 'given',
              'k_const': v['material'] == CUSTOM}
        for k, en in on.items():
            w = self.case_widgets.get(k)
            if w is not None:
                w.configure(state='normal' if en else 'disabled')

    def _build_result_tab(self):
        f = ttk.Frame(self.nb, padding=4)
        self.nb.add(f, text=self.t('tab_result'))
        left = ttk.Frame(f)
        left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(left, text=self.t('ui_summary'), font=self.bold).pack(anchor='w')
        self.sum_tree = ttk.Treeview(left, columns=('v0', 'v1'), show='tree headings', height=24)
        self.sum_tree.heading('#0', text='')
        self.sum_tree.column('#0', width=self.px(230))
        for c in ('v0', 'v1'):          # one value column per gas-side model (Bartz, Ambrok)
            self.sum_tree.heading(c, text='')
            self.sum_tree.column(c, width=self.px(80), anchor='e')
        self.sum_tree.pack(fill=tk.Y)
        ttk.Label(left, text=self.t('ui_warnings'), font=self.bold).pack(anchor='w', pady=(6, 0))
        self.res_warn = tk.Text(left, width=44, height=10, wrap='word', relief=tk.FLAT, background='#f6f6f6',
                                 font='TkDefaultFont')
        self.res_warn.pack(fill=tk.BOTH, expand=True)
        right = ttk.Frame(f)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        top = ttk.Frame(right)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text=self.t('ui_plot')).pack(side=tk.LEFT)
        labels = [self.t('p_' + p) for p in PLOT_SETS]
        cb = ttk.Combobox(top, values=labels, state='readonly', width=36)
        cb.current(PLOT_SETS.index(self.plot_set.get()))
        cb.bind('<<ComboboxSelected>>', lambda e: (self.plot_set.set(PLOT_SETS[cb.current()]), self.refresh_result()))
        cb.pack(side=tk.LEFT, padx=4)
        self.stale_lbl = ttk.Label(top, text='', foreground='#b00')
        self.stale_lbl.pack(side=tk.LEFT, padx=8)
        self.rfig = Figure(figsize=(8, 6))
        self.rcanvas = FigureCanvasTkAgg(self.rfig, master=right)
        tb = NavigationToolbar2Tk(self.rcanvas, right, pack_toolbar=False)
        tb.pack(side=tk.TOP, fill=tk.X)
        self.rcanvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _build_log_tab(self):
        f = ttk.Frame(self.nb, padding=4)
        self.nb.add(f, text=self.t('tab_log'))
        self.log_txt = tk.Text(f, wrap='none')
        sb = ttk.Scrollbar(f, command=self.log_txt.yview)
        self.log_txt.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_txt.pack(fill=tk.BOTH, expand=True)
        self.log_txt.insert('end', '\n'.join(self.log_lines) + ('\n' if self.log_lines else ''))

    # ------------------------------------------------------------------------------------------------ helpers
    def log(self, s):
        """thread-safe"""
        self.q.put(('log', str(s)))

    def _log_now(self, s):
        self.log_lines.append(s)
        self.log_txt.insert('end', s + '\n')
        self.log_txt.see('end')

    def switch_lang(self):
        self.lang = 'en' if self.lang == 'ko' else 'ko'
        tab = self.nb.index(self.nb.select())
        self.build()
        self.nb.select(tab)
        gc.collect()     # free the old widgets' Tk variables here, not later in a worker thread

    def mark_stale(self, *_):
        if self._loading:
            return
        if self.result is not None:
            self.result_stale = True
            self.stale_lbl.configure(text=self.t('ui_stale'))

    def _fill_warn(self, widget, warnings, texts=None):
        widget.configure(state='normal')
        widget.delete('1.0', 'end')
        ws = texts if texts is not None else [warning_text(w, self.lang) for w in warnings or []]
        widget.insert('end', '\n'.join('• ' + w for w in ws) if ws else self.t('ui_no_warnings'))
        widget.configure(state='disabled')

    def refresh_geom(self):
        self.file_lbl.configure(text=self.model_path or '-')
        g = self.geom
        self.refresh_3d()
        if g is None:
            self.geom_info.configure(text=self.t('ui_no_geom'))
            self._fill_warn(self.geom_warn, [])
            self.gfig.clear()
            self.gcanvas.draw_idle()
            return
        info = self.t('ui_geom_info', N=g.meta.get('N'), a=g.meta['x_cool_a'], b=g.meta['x_cool_b'], rt=g.r_t,
                      xt=g.x_t, n=len(g.cooled()))
        if g.meta.get('edits'):
            info += ' ' + self.t('ui_edited')
        if 'R' in g.meta:
            info += '\n' + self.t('ui_axis_info', ax=axis_in_model(g.meta)[1],
                                   mode=self.t('c_axis_' + g.meta.get('axis_mode', 'auto')))
        self.geom_info.configure(text=info)
        self._fill_warn(self.geom_warn, g.warnings)
        plot_geometry(self.gfig, g, self.lang, layout='column')
        self.gcanvas.draw_idle()

    def refresh_3d(self):
        self.scene.set_geometry(self.geom)
        self.scene.cut = bool(self.cut3d.get())
        self.viewer.lang = self.lang
        self.viewer.redraw()

    def reset_3d_view(self):
        self.viewer.reset()

    def _show_progress(self, frac, key, kw):
        text = self.t(key, **kw)
        if frac is None:
            if str(self.pbar.cget('mode')) != 'indeterminate':
                self.pbar.configure(mode='indeterminate')
                self.pbar.start(15)
            self.status.set(text + ' ...')
        else:
            if str(self.pbar.cget('mode')) != 'determinate':
                self.pbar.stop()
                self.pbar.configure(mode='determinate')
            clamped = max(0.0, min(1.0, frac))
            self.pbar['value'] = 100.0 * clamped
            self.status.set(f'{text}  ({100 * clamped:.0f} %)')

    def refresh_result(self):
        for i in self.sum_tree.get_children():
            self.sum_tree.delete(i)
        R = self.result
        self.stale_lbl.configure(text=self.t('ui_stale') if (R is not None and self.result_stale) else '')
        if R is None:
            self._fill_warn(self.res_warn, [])
            self.rfig.clear()
            self.rcanvas.draw_idle()
            return
        heads, rows = summary_table(R, self.lang)
        for c, h in zip(('v0', 'v1'), heads + [''] * 2):
            self.sum_tree.heading(c, text=h)
        for lab, vals in rows:
            self.sum_tree.insert('', 'end', text=lab, values=tuple(vals))
        self._fill_warn(self.res_warn, None, merged_warnings(R, self.lang))
        plot_result(self.rfig, R, self.plot_set.get(), self.lang)
        self.rcanvas.draw_idle()

    def _start(self, kind, args):
        """hand a job to the worker process; the window stays responsive and the job can be stopped"""
        if self.busy:
            return
        self.busy = True
        self.status.set(self.t('ui_busy'))
        self.pbar.stop()
        self.pbar.configure(mode='determinate', value=0)
        self.pbar.pack(side=tk.RIGHT, padx=4, pady=2)
        self.stop_btn.state(['!disabled'])
        try:
            self.worker.submit(kind, args)
        except Exception as e:  # noqa: BLE001
            self._job_end()
            self._log_now(traceback.format_exc())
            messagebox.showerror(self.t('ui_error'), self.t('ui_unexpected', detail=repr(e)))

    def _job_end(self):
        self.busy = False
        self.pbar.stop()
        self.pbar.pack_forget()
        self.stop_btn.state(['disabled'])

    def stop_job(self):
        if not self.busy:
            return
        self.worker.stop()
        self._job_end()
        self.status.set(self.t('ui_stopped'))
        self._log_now(self.t('ui_stopped'))

    def on_close(self):
        self.worker.close()
        self.root.destroy()

    def _poll(self):
        try:
            msgs = []
            while True:
                try:
                    msgs.append(self.q.get_nowait())
                except queue.Empty:
                    break
            msgs += self.worker.messages()
            for msg in msgs:
                if msg[0] == 'log':
                    self._log_now(msg[1])
                    continue
                if msg[0] == 'mesh':
                    self.mesh_key = msg[1]
                    self.scene.set_parts(msg[2])
                    self.refresh_3d()
                    continue
                if msg[0] == 'prog':
                    if self.busy:
                        self._show_progress(msg[1], msg[2], msg[3])
                    continue
                if not self.busy:
                    continue                 # result of a stopped job
                self._job_end()
                if msg[0] == 'ok':
                    self._done(msg[1], msg[2], msg[3])
                else:
                    ie, tb = msg[2], msg[3]
                    self.status.set(self.t('ui_failed'))
                    if ie is None:
                        self._log_now(tb)
                        messagebox.showerror(self.t('ui_error'), self.t('ui_unexpected', detail=tb.strip().splitlines()[-1]))
                    else:
                        text = InputError(ie[0], **ie[1]).text(self.lang)
                        self._log_now(self.t('ui_error') + ': ' + text)
                        messagebox.showerror(self.t('ui_error'), text)
        except Exception:  # noqa: BLE001   (never stop polling)
            self._log_now(traceback.format_exc())
        self.root.after(50 if self.busy else 100, self._poll)

    def _done(self, kind, payload, dt):
        if kind == 'geom':
            g = payload
            self.geom_raw = g
            self._edits_from_geom(g)
            self.geom = g
            self.result = None
            self.refresh_geom()
            self.refresh_result()
            self.status.set(self.t('ui_done_geom', t=dt))
            self.nb.select(0)
        elif kind == 'run':
            self.result = payload
            self.result_stale = False
            self.refresh_result()
            self.status.set(self.t('ui_done_run', t=dt))
            self.nb.select(2)

    def _edits_from_geom(self, g):
        self.gv['x_a'].set(f"{g.meta['x_cool_a']:.2f}")
        self.gv['x_b'].set(f"{g.meta['x_cool_b']:.2f}")
        self.gv['N'].set(str(g.meta.get('N', '')))
        rc = g.meta.get('Rc_throat_mm') or g.throat_curvature()
        self.gv['rc'].set(f'{rc:.3f}')
        for k in EDIT_SCALES:
            self.sv[k].set('1')

    def _num(self, var, label, optional=False):
        s = var.get().strip().replace(',', '.')
        if s == '':
            if optional:
                return None
            raise InputError('ui_bad_number', label=label)
        try:
            return float(s)
        except ValueError:
            raise InputError('ui_bad_number', label=label)

    # ------------------------------------------------------------------------------------------------ actions
    def open_model(self):
        p = filedialog.askopenfilename(filetypes=[('STEP / STL', '*.stp *.step *.STP *.STEP *.stl *.STL'),
                                                  ('All', '*.*')])
        if p:
            self.model_path = p
            self.mesh_key = None
            self.scene.set_parts(None)
            self.geom_raw = self.geom = self.result = None
            self.refresh_geom()
            self.refresh_result()
            self.recognise()

    def recognise(self):
        if not self.model_path:
            self.open_model()
            return
        try:
            unit = self._num(self.gv['stl_unit'], self.t('ui_stl_unit'))
            dx = self._num(self.gv['dx'], self.t('ui_dx'), optional=True)
            tol = self._num(self.gv['tol'], self.t('ui_tol'))
        except InputError as e:
            messagebox.showerror(self.t('ui_error'), e.text(self.lang))
            return
        path, flip, axis = self.model_path, ('invert' if self.gflip.get() else None), self.gaxis.get()
        if path.lower().endswith('.json'):
            self.open_model()
            return
        key = (path, unit, tol)
        self._start('geom', dict(key=key, path=path, unit=unit, tol=tol, dx=dx, flip=flip, axis=axis,
                                 need_mesh=self.mesh_key != key, preview=self.viewer.gpu is None))

    def apply_geom_edits(self):
        if self.geom_raw is None:
            messagebox.showinfo(self.t('app_title'), self.t('ui_no_geom'))
            return
        try:
            N = self._num(self.gv['N'], self.t('ui_N'), optional=True)
            rc = self._num(self.gv['rc'], self.t('ui_rc'), optional=True)
            rc0 = self.geom_raw.meta.get('Rc_throat_mm') or self.geom_raw.throat_curvature()
            self.geom = apply_edits(
                self.geom_raw, N=None if N is None else int(round(N)),
                x_a=self._num(self.gv['x_a'], self.t('ui_x_a'), optional=True),
                x_b=self._num(self.gv['x_b'], self.t('ui_x_b'), optional=True),
                Rc_throat_mm=None if rc is None or abs(rc - rc0) < 1e-6 else rc,
                scale={k: self._num(self.sv[k], self.t('f_' + k)) for k in EDIT_SCALES})
        except InputError as e:
            messagebox.showerror(self.t('ui_error'), e.text(self.lang))
            return
        self.refresh_geom()
        self.mark_stale()

    def reset_geom_edits(self):
        if self.geom_raw is not None:
            self.geom = self.geom_raw
            self._edits_from_geom(self.geom_raw)
            self.refresh_geom()
            self.mark_stale()

    def _case_dict(self):
        d = {}
        for k in DEFAULTS:
            var = self.v[k]
            if isinstance(var, tk.BooleanVar):
                d[k] = bool(var.get())
            elif k in NUM_FIELDS:
                d[k] = self._num(var, self.t('f_' + k), optional=k in OPTIONAL_NUM or k in USER_SCALE)
            else:
                d[k] = var.get()
        # fields that the current modes do not use are dropped so stale entries cannot fail validation
        if d['material'] == CUSTOM:
            d['material'] = 'custom'
        else:
            d['k_const'] = None
        if d['coolant_is_fuel']:
            d['mdot_fuel'] = None
        if d['of_mode'] == 'OF':
            d['mdot_ox'] = None
        if d['p_mode'] != 'injector_cda':
            d['CdA_mm2'] = None
        for k, need in (('P_in', d['p_mode'] == 'inlet'), ('dP_inj', d['p_mode'] == 'injector_dp'),
                        ('Pc', d['pc_mode'] == 'given')):
            if need and d[k] is None:
                raise InputError('ui_bad_number', label=self.t('f_' + k))
            if d[k] is None:
                d[k] = case_to_user(DEFAULTS)[k]
        if d['q_rad'] is None:
            d['q_rad'] = 0.0
        return d

    def run(self):
        if self.geom is None:
            messagebox.showinfo(self.t('app_title'), self.t('ui_no_geom'))
            return
        try:
            case = case_from_user(self._case_dict())
            case.validate()
        except InputError as e:
            messagebox.showerror(self.t('ui_error'), e.text(self.lang))
            return
        g = self.geom
        self._start('run', dict(geom=g, case=case))

    def _ask_dir(self):
        return filedialog.askdirectory()

    def _guarded(self, fn, *args):
        try:
            return fn(*args)
        except OSError as e:
            messagebox.showerror(self.t('ui_error'),
                                 self.t('err_file', path=e.filename or '', detail=e.strerror or str(e)))
            self.status.set(self.t('ui_error'))
            return None

    def save_csv(self):
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if p:
            ps = self._guarded(export_csv, self.result, p)
            if ps is None:
                return
            if self._guarded(export_summary, self.result, os.path.splitext(p)[0] + '_summary.txt', self.lang) is None:
                return
            self.status.set(self.t('ui_saved', path=', '.join(os.path.basename(q) for q in ps)))

    def save_png(self):
        if self.result is None:
            return
        d = self._ask_dir()
        if d:
            paths = self._guarded(save_all, self.result, self.geom, d, self.lang)
            if paths is None:
                return
            self.status.set(self.t('ui_saved', path=d))
            for p in paths:
                self._log_now(self.t('ui_saved', path=p))

    def save_geom(self):
        if self.geom is None:
            return
        p = filedialog.asksaveasfilename(defaultextension='.json', filetypes=[('JSON', '*.json')])
        if p:
            if self._guarded(lambda: (self.geom.save(p), True)[1]) is None:
                return
            self.status.set(self.t('ui_saved', path=p))

    def load_geom(self):
        p = filedialog.askopenfilename(filetypes=[('JSON', '*.json')])
        if not p:
            return
        try:
            g = Geometry.load(p)
        except (InputError, ValueError, OSError) as e:
            messagebox.showerror(self.t('ui_error'), e.text(self.lang) if isinstance(e, InputError) else str(e))
            return
        self.model_path, self.mesh_key = p, None
        self.scene.set_parts(None)
        self.geom_raw = self.geom = g
        self._edits_from_geom(g)
        self.result = None
        self.refresh_geom()
        self.refresh_result()

    def save_case(self):
        try:
            d = self._case_dict()
        except InputError as e:
            messagebox.showerror(self.t('ui_error'), e.text(self.lang))
            return
        p = filedialog.asksaveasfilename(defaultextension='.json', filetypes=[('JSON', '*.json')])
        if p:
            def _write():
                with open(p, 'w', encoding='utf-8') as fh:
                    json.dump(d, fh, indent=1, ensure_ascii=False)
                return True
            if self._guarded(_write) is None:
                return
            self.status.set(self.t('ui_saved', path=p))

    def load_case(self):
        p = filedialog.askopenfilename(filetypes=[('JSON', '*.json')])
        if not p:
            return
        try:
            with open(p, encoding='utf-8') as fh:
                d = json.load(fh)
            case_from_user(d)        # checks the keys
        except (InputError, ValueError, OSError) as e:
            messagebox.showerror(self.t('ui_error'), e.text(self.lang) if isinstance(e, InputError) else str(e))
            return
        self._loading = True
        try:
            for k, val in d.items():
                if k in self.v:
                    if isinstance(self.v[k], tk.BooleanVar):
                        self.v[k].set(bool(val))
                    else:
                        self.v[k].set(_fmt(val))
            if d.get('k_const') not in (None, '') and d.get('material') not in MATERIALS:
                self.v['material'].set(CUSTOM)
            tab = self.nb.index(self.nb.select())
            self.build()
            self.nb.select(tab)
        finally:
            self._loading = False
        self.mark_stale()

    def _quick_guide_text(self):
        if self.lang == 'ko':
            return (
                "cooltool 빠른 사용법\n"
                "==================================================\n\n"
                "1. 기본 절차\n"
                "  ① [1. 형상] 탭 → [모델 열기]로 연소기 솔리드(STEP .stp/.step 또는 STL .stl) 열기\n"
                "     ※ 벽 재료 솔리드 모델이 필요합니다 (유체 영역 모델 불가).\n"
                "     ※ 3D 미리보기에서 회전축(빨강: 인젝터→노즐), 냉각 구간(파랑), 목(주황)이 맞는지 확인하세요.\n"
                "        방향이 반대면 [축 방향 뒤집기] 후 [형상 인식]을 다시 누르세요.\n"
                "  ② [2. 입력 조건] 탭에서 냉각제·추진제·압력·벽 재료 설정 후 [계산 실행]\n"
                "  ③ [3. 결과] 탭에서 Bartz / Ambrok 요약, 그래프, 경고를 함께 확인하고 CSV·그림 저장\n\n"
                "2. 단위 및 입력 주의사항 (매우 중요)\n"
                "  • 모든 정압(재킷 입구 압력, 연소실 압력, 그래프·요약의 압력)은 절대압 [bar(a)] 기준입니다.\n"
                "    (게이지압 bar(g)이 아닙니다! 대기압 1 bar(a) = 0 bar(g), 차압 ΔP만 [bar] 차이값)\n"
                "  • 모든 온도는 절대온도 [K] 입니다 (293.15 K = 20 °C).\n"
                "  • 유량(냉각제·연료·산화제)은 채널 1개가 아니라 '전체 유로 합계' [kg/s] 입니다.\n"
                "  • 표면 거칠기는 Ra가 아니라 Colebrook 식의 등가 모래 거칠기 ks [µm] 입니다\n"
                "    (적층가공 LPBF의 경우 보통 ks ≈ 1.5~3 × Ra, 기본값 30 µm).\n\n"
                "3. 결과 해석과 한계\n"
                "  • Twg는 대표 피치에서 2D Fourier 보정으로 추정한 고온면 '최고(피크)' 온도입니다.\n"
                "  • Bartz(국소 상관식)와 Ambrok(경계층 발달 적분) 두 모델이 동시에 계산됩니다.\n"
                "  • 가속 파라미터 K > 3e-6 경고 시 노즐 수축부/목의 재층류화로 실제 열유속은 계산보다\n"
                "    낮을 수 있습니다(보수적).\n"
                "  • q/CHF는 아임계 액체(L) 단면의 Zuber 풀비등 참고값이며 강제유동 소진 합격 기준이 아닙니다.\n"
                "  • 분기 유로(N 변화), 막냉각, 탄화수소 코킹, 과도 시동은 반영하지 않습니다.\n\n"
                "4. 면책 고지\n"
                "  본 도구는 초기 설계 탐색·후보 비교용 근사 해석기입니다. 최종 비행 설계·안전 인증은\n"
                "  반드시 3D CHT, 구조/열피로 해석, 연소시험 등 독립 검증으로 확정하세요 (DISCLAIMER.txt 참조).\n"
            )
        return (
            "cooltool Quick Guide\n"
            "==================================================\n\n"
            "1. Workflow\n"
            "  1) [1. Geometry] -> [Open model] to load a chamber solid (STEP .stp/.step or STL .stl).\n"
            "     * Load the solid wall body, not the fluid volume.\n"
            "     * Verify the red axis (injector -> nozzle), blue cooled-range rings and orange throat ring.\n"
            "       If inverted, tick [Flip axis direction] and click [Recognise] again.\n"
            "  2) [2. Inputs] -> set coolant, propellants, pressures and wall material, then click [Run].\n"
            "  3) [3. Results] -> inspect Bartz & Ambrok side by side, check warnings, and save CSV/figures.\n\n"
            "2. Units & Common Pitfalls (Important)\n"
            "  * All static pressures (jacket inlet, chamber Pc, plots & summary) are ABSOLUTE [bar abs].\n"
            "    (Not gauge pressure! 1 bar abs = 0 bar(g); only ΔP fields are differential [bar].)\n"
            "  * All temperatures are in Kelvin [K] (293.15 K = 20 °C).\n"
            "  * Mass flows (coolant, fuel, oxidizer) are TOTAL flow across all channels [kg/s], not per channel.\n"
            "  * Roughness is equivalent sand-grain roughness ks [µm] for Colebrook (not Ra; typically ks ≈ 1.5–3 × Ra).\n\n"
            "3. Interpreting Results & Limitations\n"
            "  * Twg is the estimated 2-D peak hot-wall temperature on the representative pitch.\n"
            "  * Both Bartz (local) and Ambrok (developing boundary layer) are solved together.\n"
            "  * K > 3e-6 warns of acceleration-induced relaminarization (computed heat flux is conservative).\n"
            "  * q/CHF is a Zuber pool-boiling reference on subcritical liquid stations only, not a forced-flow burnout limit.\n"
            "  * Bifurcating channels, film cooling, coking/pyrolysis and start transients are not modelled.\n\n"
            "4. Disclaimer\n"
            "  Approximate exploratory tool only. Do not use alone for flight qualification or safety sign-off;\n"
            "  verify final designs with 3-D CHT, structural analysis and hot-fire testing (see DISCLAIMER.txt).\n"
        )

    def _open_manual_file(self):
        import pathlib
        import subprocess
        p = _doc_path('manual_ko.md' if self.lang == 'ko' else 'manual_en.md')
        if not os.path.exists(p):
            return
        if os.name == 'nt':
            try:
                os.startfile(p)
                return
            except OSError:
                try:
                    subprocess.Popen(['notepad.exe', p])
                    return
                except OSError as e:
                    messagebox.showerror(self.t('ui_error'),
                                         self.t('err_file', path=p, detail=e.strerror or str(e)))
                    return
        webbrowser.open(pathlib.Path(p).as_uri())

    def open_manual(self):
        if self._help_win is not None and self._help_win.winfo_exists():
            self._help_win.destroy()
        win = tk.Toplevel(self.root)
        self._help_win = win
        win.title(self.t('ui_help_title'))
        win.geometry(f'{self.px(760)}x{self.px(600)}')
        win.transient(self.root)
        nb = ttk.Notebook(win)
        nb.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 0))

        def add_text_tab(title, body):
            frm = ttk.Frame(nb, padding=4)
            nb.add(frm, text=title)
            txt = tk.Text(frm, wrap='word', padx=8, pady=8, relief='flat', background='#ffffff')
            sb = ttk.Scrollbar(frm, command=txt.yview)
            txt.configure(yscrollcommand=sb.set)
            sb.pack(side=tk.RIGHT, fill=tk.Y)
            txt.pack(fill=tk.BOTH, expand=True)
            txt.insert('1.0', body)
            txt.configure(state='disabled')

        add_text_tab(self.t('ui_help_quick'), self._quick_guide_text())
        man_path = _doc_path('manual_ko.md' if self.lang == 'ko' else 'manual_en.md')
        if os.path.exists(man_path):
            try:
                with open(man_path, encoding='utf-8') as fh:
                    full_text = fh.read()
            except OSError as e:
                full_text = self.t('err_file', path=man_path, detail=e.strerror or str(e))
            add_text_tab(self.t('ui_help_full'), full_text)

        bar = ttk.Frame(win, padding=6)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text=self.t('ui_help_open_file'), command=self._open_manual_file).pack(side=tk.LEFT)
        ttk.Button(bar, text=self.t('ui_close'), command=win.destroy).pack(side=tk.RIGHT)


def enable_hidpi():
    """Windows: declare the process DPI aware before Tk starts, so text is rendered at the real screen resolution
    instead of being bitmap-stretched (blurry) on 125-200 % display scaling. Tk then scales point sizes itself."""
    if os.name != 'nt':
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)      # system DPI aware (Tk 8.6 has no per-monitor support)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def main():
    from .launch import report
    enable_hidpi()
    root = tk.Tk()
    root.report_callback_exception = lambda *exc: report(''.join(traceback.format_exception(*exc)))
    s = max(1.0, root.winfo_fpixels('1i') / 96.0)
    w = min(int(1400 * s), int(root.winfo_screenwidth() * 0.95))
    h = min(int(860 * s), int(root.winfo_screenheight() * 0.9))
    root.geometry(f'{w}x{h}')
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
