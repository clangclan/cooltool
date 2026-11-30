"""Command line: python -m cooltool MODEL(.stp/.step/.stl/geometry .json) --case case.json [--out DIR]

Without --case the defaults of solver.DEFAULTS are used (user units: bar, MW/m2). --set key=value overrides single
inputs. Writes geometry.json, result.csv, result_summary.txt and PNG figures into --out (default: next to the model)."""
import argparse
import json
import os
import sys
import time
import traceback

from .errors import InputError
from .geometry import Geometry, analyse, apply_edits
from .i18n import tr, warning_text
from .mesh_io import read_model
from .solver import DEFAULTS, solve_models
from .userio import case_from_user, case_to_user


def _value(s):
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return {'true': True, 'false': False, 'none': None}.get(s.lower(), s)


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(errors='replace')
            sys.stderr.reconfigure(errors='replace')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(prog='cooltool', description='Quick regenerative-cooling analysis')
    ap.add_argument('model', help='STEP/STL solid of the cooled chamber, or a geometry .json saved by cooltool')
    ap.add_argument('--case', help='input file (.json; units: kg/s, K, absolute bar(a), mm2, um, MW/m2)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='override one input')
    ap.add_argument('--out', help='output folder')
    ap.add_argument('--lang', default='ko', choices=('ko', 'en'))
    ap.add_argument('--axis', default='auto', choices=('auto', 'x', 'y', 'z'),
                    help='model axis of revolution (default: detect)')
    ap.add_argument('--flip', action='store_true', help='reverse the automatic injector/nozzle end detection')
    ap.add_argument('--dx', type=float, help='slice spacing [mm] (default: length/400)')
    ap.add_argument('--stl-unit', type=float, default=1.0, help='STL length unit in mm (default 1)')
    ap.add_argument('--tol', type=float, default=0.01, help='STEP tessellation tolerance [mm]')
    ap.add_argument('--N', type=int, help='channel count override')
    ap.add_argument('--x-cool', type=float, nargs=2, metavar=('XA', 'XB'), help='cooled range override [mm]')
    ap.add_argument('--rc-throat', type=float, help='throat curvature radius [mm] override')
    ap.add_argument('--print-defaults', action='store_true', help='print a case file with the defaults and exit')
    a = ap.parse_args(argv)
    L = a.lang
    if a.print_defaults:
        print(json.dumps(case_to_user(DEFAULTS), indent=1))
        return 0
    try:
        d = {}
        if a.case:
            with open(a.case, encoding='utf-8') as fh:
                d = json.load(fh)
        for kv in a.set:
            k, _, v = kv.partition('=')
            d[k.strip()] = _value(v.strip())
        case = case_from_user(d)
        case.validate()
        t = time.time()
        if a.model.lower().endswith('.json'):
            g = Geometry.load(a.model)
        else:
            g = analyse(read_model(a.model, stl_unit_mm=a.stl_unit, tol_linear_mm=a.tol), dx=a.dx,
                        flip=('invert' if a.flip else None), log=print, axis=a.axis)
        print(f'geometry: {time.time() - t:.1f} s')
        g = apply_edits(g, N=a.N, x_a=a.x_cool[0] if a.x_cool else None, x_b=a.x_cool[1] if a.x_cool else None,
                        Rc_throat_mm=a.rc_throat)
        for w in g.warnings:
            print('! ' + warning_text(w, L))
        out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.model)), 'cooltool_out')
        os.makedirs(out, exist_ok=True)
        g.save(os.path.join(out, 'geometry.json'))
        R = solve_models(g, case, log=print)
        from .plots import merged_warnings, save_all, summary_table
        heads, rows = summary_table(R, L)
        print(f"{'':32s} " + ' '.join(f'{h:>12s}' for h in heads))
        for lab, vs in rows:
            print(f'{lab:32s} ' + ' '.join(f'{v:>12s}' for v in vs))
        for w in merged_warnings(R, L):
            print('! ' + w)
        for p in save_all(R, g, out, L):
            print(tr('ui_saved', L, path=p))
        return 0
    except InputError as e:
        print(tr('ui_error', L) + ': ' + e.text(L), file=sys.stderr)
        return 2
    except OSError as e:
        print(tr('ui_error', L) + ': ' + tr('err_file', L, path=e.filename or '', detail=e.strerror or str(e)),
              file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(tr('ui_unexpected', L, detail=repr(e)), file=sys.stderr)
        return 3
