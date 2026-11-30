"""Case files in user units (bar, MW/m2; everything else SI as in solver.DEFAULTS) <-> solver.Case."""
import json

from .errors import InputError
from .solver import DEFAULTS, Case

USER_SCALE = {'P_in': 1e5, 'dP_inj': 1e5, 'Pc': 1e5, 'q_rad': 1e6}


def case_from_user(d):
    kw = {}
    for k, v in d.items():
        if k.startswith('_'):
            continue
        if k not in DEFAULTS:
            raise InputError('err_unknown_input', keys=k)
        if v is not None and k in USER_SCALE:
            try:
                v = float(v) * USER_SCALE[k]
            except (TypeError, ValueError):
                raise InputError('err_value_range', name=k, v=v, lo='-', hi='-')
        kw[k] = v
    return Case(**kw)


def case_to_user(case):
    d = case.to_dict() if hasattr(case, 'to_dict') else dict(case)
    return {k: (v / USER_SCALE[k] if (v is not None and k in USER_SCALE) else v) for k, v in d.items()}


def load_case(path):
    with open(path, encoding='utf-8') as fh:
        return case_from_user(json.load(fh))


def save_case(case, path):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(case_to_user(case), fh, indent=1, ensure_ascii=False)
