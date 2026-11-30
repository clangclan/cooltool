import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'examples'))


@pytest.fixture(scope='session')
def example_stl(tmp_path_factory):
    import make_example
    from cooltool.mesh_io import write_stl
    p = tmp_path_factory.mktemp('ex') / 'example.stl'
    V, F = make_example.make(coarse=True)
    write_stl(str(p), V, F)
    return str(p)


@pytest.fixture(scope='session')
def example_geom(example_stl):
    from cooltool.geometry import analyse
    from cooltool.mesh_io import read_model
    return analyse(read_model(example_stl), log=lambda *a, **k: None)


@pytest.fixture(scope='session')
def example_case():
    from cooltool.userio import load_case
    return load_case(os.path.join(ROOT, 'examples', 'example_case.json'))


@pytest.fixture(scope='session')
def example_result(example_geom, example_case):
    from cooltool.solver import solve
    return solve(example_geom, example_case)
