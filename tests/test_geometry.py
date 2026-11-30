import math

import numpy as np
import pytest

import make_example as ME
from cooltool.errors import InputError
from cooltool.geometry import Geometry, analyse, apply_edits
from cooltool.mesh_io import Mesh, read_model, write_stl
from cooltool.slicer import Slicer, poly_area

QUIET = dict(log=lambda *a, **k: None)


def _tube(r_in, r_out, L, M=96, nx=20):
    """closed annular tube (no channels)"""
    xs = np.linspace(0, L, nx)
    V, F = [], []
    off = 0
    for rr, out in ((r_out, True), (r_in, False)):
        v, f = ME._revolve(xs, np.full(nx, rr), M, out)
        V.append(v); F.append(f + off); off += len(v)
    for x, flip in ((0.0, True), (L, False)):
        th = np.linspace(0, 2 * math.pi, M, endpoint=False)
        v = np.array([(x, r_in * math.cos(t), r_in * math.sin(t)) for t in th] +
                     [(x, r_out * math.cos(t), r_out * math.sin(t)) for t in th])
        f = []
        for j in range(M):
            p, q = j, (j + 1) % M
            tri = [(p, M + p, q), (q, M + p, M + q)]
            f += [(t[0], t[2], t[1]) for t in tri] if flip else tri
        V.append(v); F.append(np.array(f) + off); off += len(v)
    return np.vstack(V), np.vstack(F)


def test_slicer_ring_area():
    V, F = _tube(10.0, 15.0, 30.0)
    loops, opens = Slicer(V, F).section(12.3)
    assert not opens
    areas = sorted(abs(poly_area(lp[:, 1:] if lp.shape[1] == 3 else lp)) for lp in loops)
    poly = math.pi * 96 / (2 * math.pi) * math.sin(2 * math.pi / 96)      # inscribed 96-gon / circle
    assert areas[0] == pytest.approx(poly * 10 ** 2, rel=1e-3)
    assert areas[1] == pytest.approx(poly * 15 ** 2, rel=1e-3)


def test_join_open_head_to_head():
    from cooltool.slicer import _join_open
    c1 = np.array([[0.0, 0.0], [1.0, 0.0]])
    c2 = np.array([[0.01, 0.0], [0.0, 1.0]])
    loops, rem = _join_open([c1, c2], tol=0.05)
    assert len(loops) == 0 and len(rem) == 1 and len(rem[0]) == 4


def test_station_count():
    """automatic spacing: L/400 with at most 600 stations; a requested spacing is honoured up to 4000 stations"""
    from cooltool.geometry import slice_stations
    V, F = _tube(10.0, 15.0, 100.0, M=24, nx=4)
    m = Mesh(V, F)
    I, z = np.eye(3), np.zeros(3)
    xs = slice_stations(m, I, z)[0]
    assert np.diff(xs).mean() == pytest.approx(0.25, rel=1e-6)
    xs = slice_stations(m, I, z, dx=0.05)[0]                     # 2000 stations: no longer cut to 600
    assert np.diff(xs).mean() == pytest.approx(0.05, rel=1e-6)
    xs = slice_stations(m, I, z, dx=0.01)[0]                     # would be 10000: capped
    assert len(xs) == 3999


def test_example_recognition(example_geom):
    g = example_geom
    assert g.meta['N'] == ME.N_CH
    assert g.r_t == pytest.approx(ME.R_T, abs=0.05)
    assert g.x_t == pytest.approx(ME.X_T, abs=1.0)
    i = int(np.argmin(np.abs(g.x - 30.0)))
    assert g.beta[i] == pytest.approx(ME.BETA_DEG, abs=0.7)
    assert g.t_wall[i] == pytest.approx(ME.T_WALL, abs=0.05)
    assert g.meta['x_cool_a'] == pytest.approx(ME.X_A, abs=1.5)
    assert g.meta['x_cool_b'] == pytest.approx(ME.X_B, abs=1.5)


def test_flipped_model_recognised(example_stl, tmp_path):
    m = read_model(example_stl)
    V = m.V.copy(); V[:, 0] = 50.0 - V[:, 0]; V[:, 1] = -V[:, 1]       # rotate 180 deg about z: still a solid
    p = tmp_path / 'flip.stl'; write_stl(str(p), V, m.F)
    g = analyse(read_model(str(p)), **QUIET)
    assert g.meta['N'] == ME.N_CH
    assert g.r_t == pytest.approx(ME.R_T, abs=0.05)
    assert g.contour_r[0] > g.contour_r[-1] - 1.0 or g.meta.get('flip') is not None
    gi = analyse(read_model(str(p)), flip='invert', **QUIET)    # the GUI / CLI option reverses the detection
    assert gi.meta['auto_flip'] == g.meta['auto_flip'] and gi.meta['flip'] == (not g.meta['auto_flip'])


def test_geometry_roundtrip_and_edits(example_geom, tmp_path):
    p = tmp_path / 'g.json'
    example_geom.save(str(p))
    g = Geometry.load(str(p))
    assert np.allclose(g.A_ch, example_geom.A_ch)
    e = apply_edits(g, N=30, x_a=10, x_b=120, Rc_throat_mm=15, scale={'t_wall': 1.5})
    assert e.meta['N'] == 30 and e.meta['Rc_throat_mm'] == 15
    assert e.meta['x_cool_a'] == pytest.approx(10)
    assert np.allclose(e.t_wall, 1.5 * g.t_wall)
    assert np.all(e.w_land >= g.w_land)
    with pytest.raises(InputError):
        apply_edits(g, x_a=-1000)
    with pytest.raises(InputError):
        apply_edits(g, scale={'A_ch': 50})


def test_no_channels_rejected(tmp_path):
    V, F = _tube(10.0, 15.0, 60.0)
    p = tmp_path / 'tube.stl'; write_stl(str(p), V, F)
    with pytest.raises(InputError):
        analyse(read_model(str(p)), **QUIET)


def test_box_rejected():
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * 40
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    with pytest.raises(InputError):
        analyse(Mesh(V, F, 'box'), **QUIET)


def test_file_errors(tmp_path):
    with pytest.raises(InputError):
        read_model(str(tmp_path / 'missing.stp'))
    p = tmp_path / 'a.txt'; p.write_text('x')
    with pytest.raises(InputError):
        read_model(str(p))
    p = tmp_path / 'b.stp'; p.write_text('not a step file')
    with pytest.raises(InputError):
        read_model(str(p))
    p = tmp_path / 'c.stl'; p.write_bytes(b'\0' * 50)
    with pytest.raises(InputError):
        read_model(str(p))


def test_axis_choice(example_stl, tmp_path):
    from cooltool.geometry import axis_in_model, frame_to_model
    m = read_model(example_stl)
    mz = Mesh(m.V[:, [1, 2, 0]], m.F)                    # chamber revolved about the model Z axis
    g = analyse(mz, axis='z', **QUIET)
    assert g.meta['N'] == ME.N_CH and g.meta['axis_mode'] == 'z'
    assert axis_in_model(g.meta)[1] == '+Z'
    p = frame_to_model(g.meta, g.x_t, g.r_t, 0.0)       # throat point lies on the hot wall in model coordinates
    assert math.hypot(p[0], p[1]) == pytest.approx(ME.R_T, abs=0.1)
    with pytest.raises(InputError) as e:
        analyse(mz, axis='x', **QUIET)
    assert e.value.key == 'err_no_axis_forced'
    with pytest.raises(InputError):
        analyse(mz, axis='w', **QUIET)


def test_view3d(example_stl, example_geom):
    from cooltool import render3d, view3d
    m = read_model(example_stl)
    V, F = view3d.decimate(m.V, m.F, target=20000)
    assert 1000 < len(F) <= 20000
    sc = view3d.Scene()
    assert sc.empty and sc.image(40, 30).shape == (30, 40, 3)
    sc.set_mesh(m.V, m.F)
    sc.set_geometry(example_geom)
    for cut in (True, False):
        sc.cut = cut
        for fast in (True, False):
            img = sc.image(160, 120, fast=fast)
            assert img.shape == (120, 160, 3) and (img < 250).any()
    items, legend = sc.overlays(160, 120)
    assert len(legend) == 3 and items
    sc.set_parts(None)                          # geometry file only: surface of revolution
    assert not sc.empty and (sc.image(80, 60) < 250).any()
    # z-buffer: a near square hides a far one
    Vq = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    Vt = np.r_[Vq, Vq * 0.5 + [0, 0, 1]]
    Ft = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    v = render3d.View(Vt); v.elev, v.azim = 90.0, 0.0
    x, y, z = v.project(Vt, 50, 50)
    fb, _ = render3d.rasterise(x, y, z, Ft, 50, 50)
    assert set(np.unique(fb[25, 20:30])) == {2, 3} and set(np.unique(fb[25, :5])) <= {0, 1, -1}


def test_gpu_render(example_stl):
    pytest.importorskip('wgpu')
    from cooltool import render_gpu, view3d
    try:
        gr = render_gpu.GpuRenderer()
    except render_gpu.GpuUnavailable as e:
        pytest.skip(str(e))
    m = read_model(example_stl)
    sc = view3d.Scene()
    sc.set_mesh(m.V, m.F)
    img = gr.render(sc.full, sc.view, 200, 150)
    assert img.shape == (150, 200, 4)
    c = img[75, 100, :3].astype(int)
    assert (c < 250).any() and abs(c[0] - c[2]) < 40          # the outside is drawn in the grey front colour
    sc.cut = True
    img2 = gr.render(sc.full, sc.view, 200, 150, sc.cut_plane(sc.view))
    assert (img2[..., :3] != img[..., :3]).any()


def test_worker_process(example_stl):
    import time
    from cooltool.worker import WorkerClient
    w = WorkerClient()
    try:
        key = (example_stl, 1.0, 0.01)
        w.submit('geom', dict(key=key, path=example_stl, unit=1.0, tol=0.01, dx=None, flip=None, axis='auto',
                              need_mesh=True, preview=False))
        got, t0 = {}, time.time()
        while 'ok' not in got and 'err' not in got and time.time() - t0 < 180:
            for m in w.messages():
                got.setdefault(m[0], m)
            time.sleep(0.05)
        assert 'err' not in got, got.get('err')
        assert got['ok'][2].meta['N'] == ME.N_CH
        assert 'mesh' in got and 'prog' in got
        w.submit('geom', dict(key=key, path=example_stl, unit=1.0, tol=0.01, dx=None, flip=None, axis='auto',
                              need_mesh=False))
        w.stop()                                                  # stop a running job: the process ends
        assert not w.alive() and w.messages() == []
    finally:
        w.close()
