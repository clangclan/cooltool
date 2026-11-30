"""3-D view of the loaded model with the recognised axis, cooled range and throat on top.

The model is drawn at full resolution by the software z-buffer renderer in render3d.py (per-pixel hiding, so thin
walls and channels stay intact) and shown on a Tk canvas; the overlays are drawn as canvas lines on top.
Drawn in model coordinates so the user can see which model axis the chamber is revolved about.
Mouse: left drag = rotate, wheel = zoom at the cursor, right or middle drag = pan.
"""
import copy
import math
import threading

import numpy as np

from . import render3d
from .geometry import axis_in_model, frame_to_model
from .i18n import tr

PREVIEW_FACES = 60000        # reduced mesh used while the view is being dragged
SUPERSAMPLE_MAX_PX = 2.5e6   # full render is drawn at 2x and reduced (smooth edges) up to this pixel count
C_AXIS, C_COOL, C_THROAT = '#d62728', '#1f77b4', '#ff7f0e'      # matplotlib C3, C0, C1 (match the graphs)


def decimate(V, F, target=PREVIEW_FACES):
    """Vertex-clustering reduction to about `target` faces (grid cell size found by bisection)."""
    if len(F) <= target:
        return V, F
    lo, hi = V.min(0), V.max(0)
    span = float((hi - lo).max()) or 1.0
    a, b = span / 2000.0, span / 10.0
    best = None
    for _ in range(18):
        h = math.sqrt(a * b)
        key = np.floor((V - lo) / h).astype(np.int64)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        Vn = np.zeros((len(cnt), 3))
        np.add.at(Vn, inv, V)
        Vn /= cnt[:, None]
        Fn = inv[F]
        Fn = Fn[(Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])]
        Fn = Fn[np.unique(np.sort(Fn, 1), axis=0, return_index=True)[1]]
        if len(Fn) > target:
            a = h
        else:
            b = h
            best = (Vn, Fn)
        if best is not None and len(best[1]) > 0.8 * target:
            break
    return best if best is not None else (V, F)


def _revolved(g, n=144):
    """Hot-gas wall as a surface of revolution (used when only a geometry file is loaded)."""
    x = g.contour_x[::max(1, len(g.contour_x) // 300)]
    r = np.interp(x, g.contour_x, g.contour_r)
    th = np.linspace(0, 2 * math.pi, n + 1)
    X, T = np.meshgrid(x, th, indexing='ij')
    Rr = np.repeat(r[:, None], len(th), 1)
    P = frame_to_model(g.meta, X, Rr * np.cos(T), Rr * np.sin(T))
    i, j = np.meshgrid(np.arange(len(x) - 1), np.arange(n), indexing='ij')
    a = (i * (n + 1) + j).ravel(); b = a + 1; c = a + n + 1; d = c + 1
    return P.reshape(-1, 3), np.r_[np.c_[a, c, b], np.c_[b, c, d]]


def _ring(g, x, r, n=96):
    th = np.linspace(0, 2 * math.pi, n + 1)
    return frame_to_model(g.meta, np.full_like(th, x), r * np.cos(th), r * np.sin(th))


class _Part:
    """A mesh prepared for drawing: outward normals and face centres."""

    def __init__(self, V, F):
        self.V, self.F = np.asarray(V, float), np.asarray(F, np.int64)
        self.N = render3d.face_normals(self.V, self.F)
        P = self.V[self.F]
        vol = np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 1], P[:, 2])).sum()
        self.flipped = bool(vol < 0)      # inward wound file: flip so the outside is shaded as the outside
        if self.flipped:
            self.N = -self.N
        self._C = None
        self.edges = None

    @property
    def C(self):
        """face centres (only the CPU renderer's cut-away needs them; made on first use)"""
        if self._C is None:
            self._C = self.V[self.F].mean(1)
        return self._C


def prepare(V, F, preview=True):
    """(full, preview) drawing parts of a model mesh, with the feature-edge table for the GPU renderer; slow for
    big meshes, so it is made in the worker process. preview=False: no reduced mesh (GPU drawing needs none)."""
    from .render_gpu import edge_table
    full = _Part(V, F)
    full.edges = edge_table(full.F, full.N)
    return full, (_Part(*decimate(V, F)) if preview and len(F) > PREVIEW_FACES else full)


class Scene:
    """Model mesh, recognised geometry and camera. No Tk here, so it can be tested and used headless."""

    def __init__(self):
        self.full = self.prev = None
        self.g = None
        self.cut = True
        self.view = None
        self.from_geometry = False

    def set_mesh(self, V, F):
        """Model triangles in model coordinates [mm] (None clears)."""
        self.set_parts(prepare(V, F) if V is not None else None)

    def set_parts(self, parts):
        """parts from prepare() (may be made in a worker thread), or None to clear"""
        self.full, self.prev = parts if parts is not None else (None, None)
        self.from_geometry = False
        if self.full is None and self.g is not None:
            self.set_geometry(self.g)
            return
        self._reset_camera()

    def set_geometry(self, g):
        self.g = g if g is not None and 'R' in g.meta else None
        if self.full is None or self.from_geometry:
            if self.g is not None:
                self.full = self.prev = _Part(*_revolved(self.g))
                self.from_geometry = True
            else:
                self.full = self.prev = None
                self.from_geometry = False
            self._reset_camera()

    def _reset_camera(self):
        old = self.view
        self.view = render3d.View(self.full.V) if self.full is not None else None
        if old is not None and self.view is not None:          # keep the user's angle when the model changes
            self.view.elev, self.view.azim = old.elev, old.azim

    @property
    def empty(self):
        return self.full is None

    def cut_plane(self, view):
        """(point, unit normal) of the cut-away plane through the chamber axis; the half the normal points to (the
        viewer's side) is removed. None when the cut-away is off."""
        if not self.cut:
            return None
        d = view.view_dir()
        if self.g is not None:
            ax = np.asarray(self.g.meta['R'], float)[0]
            p0 = frame_to_model(self.g.meta, 0.0, 0.0, 0.0)
            n = d - (d @ ax) * ax
            if np.linalg.norm(n) < 1e-6:          # looking along the axis: cut across the view instead
                n = d
        else:
            p0, n = view.center, d
        return np.asarray(p0, float), n / np.linalg.norm(n)

    def _keep(self, part, view):
        """face mask for the CPU renderer's cut-away"""
        cp = self.cut_plane(view)
        return None if cp is None else (part.C - cp[0]) @ cp[1] <= 0

    def image(self, W, H, fast=False):
        """RGB uint8 image (H, W, 3). fast: reduced mesh at half resolution, for dragging."""
        if self.empty:
            return np.full((max(H, 1), max(W, 1), 3), 255, np.uint8)
        part = self.prev if fast else self.full
        if fast:
            ss = 0.5
        else:
            ss = 2 if W * H * 4 <= SUPERSAMPLE_MAX_PX else 1
        w, h = max(int(W * ss), 8), max(int(H * ss), 8)
        v = copy.copy(self.view)          # private copy: the GUI may move the camera while this renders
        v.pan = v.pan * ss
        img = render3d.render(part.V, part.F, part.N, v, w, h, keep=self._keep(part, v), lines=True)
        if (w, h) != (W, H):
            from PIL import Image
            im = Image.fromarray(img)
            img = np.asarray(im.resize((W, H), Image.BOX if ss > 1 else Image.BILINEAR))
        return img

    def overlays(self, W, H, lang='ko'):
        """Screen-space overlay items: ('line', xy(n,2), colour, width) and ('text', x, y, str, colour, anchor);
        legend entries: [(colour, label)]."""
        items, legend = [], []
        if self.g is None or self.view is None:
            return items, legend
        g, v = self.g, self.view

        def scr(P):
            x, y, _ = v.project(P, W, H)
            return np.c_[x, y]
        L = float(g.meta.get('x_end', g.contour_x[-1]))
        ends = frame_to_model(g.meta, np.array([-0.08 * L, 1.08 * L]), 0.0, 0.0)
        e = scr(ends)
        items.append(('line', e, C_AXIS, 2))
        items.append(('text', e[0, 0], e[0, 1], tr('l_injector', lang), C_AXIS, 'sw'))
        items.append(('text', e[1, 0], e[1, 1], tr('l_nozzle', lang), C_AXIS, 'sw'))
        legend.append((C_AXIS, tr('l_axis', lang) + ' (' + axis_in_model(g.meta)[1] + ')'))
        xs = (g.meta['x_cool_a'], g.meta['x_cool_b'])
        for xx, rr in zip(xs, np.interp(xs, g.x, g.r_c)):
            items.append(('line', scr(_ring(g, xx, rr)), C_COOL, 2))
        legend.append((C_COOL, tr('l_cooled_ends', lang)))
        items.append(('line', scr(_ring(g, g.x_t, g.r_t)), C_THROAT, 2))
        legend.append((C_THROAT, tr('l_throat', lang)))
        return items, legend

    def triad(self):
        """model X, Y, Z directions on screen: [(label, dx, dy)] with unit length, y down"""
        r, u, _ = self.view.basis() if self.view is not None else render3d.View(np.eye(3)).basis()
        return [(lab, float(e @ r), float(-(e @ u))) for lab, e in zip('XYZ', np.eye(3))]


def make_gpu(log=None):
    """Vulkan renderer, or None (then the CPU renderer is used) with the reason logged"""
    try:
        from .render_gpu import GpuRenderer
        return GpuRenderer()
    except Exception as e:  # noqa: BLE001
        if log:
            log(f'3D: GPU (Vulkan) not used, CPU renderer instead: {e}')
        return None


class Viewer:
    """Tk canvas showing a Scene with mouse rotate / zoom / pan.
    GPU (Vulkan): every frame is the full mesh at full resolution, drawn in the main thread (a few ms).
    CPU fallback: reduced renders while dragging, then the full-resolution render in a background thread."""

    def __init__(self, master, scene, lang='ko', scale=1.0, gpu=None, log=None):
        import tkinter as tk
        self.tk = tk
        self.scene, self.lang, self.scale = scene, lang, scale
        self.gpu, self.log = gpu, log
        self.cv = tk.Canvas(master, background='white', highlightthickness=0)
        self.photo = None
        self.photo_mode = None
        self._drag = None
        self._pending = None
        self._gen = 0
        self.cv.bind('<Configure>', lambda e: self.redraw())
        self.cv.bind('<ButtonPress-1>', lambda e: self._press(e, 'rot'))
        for b in (2, 3):
            self.cv.bind(f'<ButtonPress-{b}>', lambda e: self._press(e, 'pan'))
            self.cv.bind(f'<B{b}-Motion>', self._motion)
            self.cv.bind(f'<ButtonRelease-{b}>', self._release)
        self.cv.bind('<B1-Motion>', self._motion)
        self.cv.bind('<ButtonRelease-1>', self._release)
        self.cv.bind('<MouseWheel>', self._wheel)
        self.cv.bind('<Button-4>', lambda e: self._wheel(e, 120))
        self.cv.bind('<Button-5>', lambda e: self._wheel(e, -120))

    def pack(self, **kw):
        self.cv.pack(**kw)

    # ------------------------------------------------------------------ mouse
    def _press(self, e, mode):
        if self.scene.view is not None:
            self._drag = (mode, e.x, e.y)

    def _motion(self, e):
        if not self._drag or self.scene.view is None:
            return
        mode, x0, y0 = self._drag
        v = self.scene.view
        if mode == 'rot':
            v.azim -= 0.4 * (e.x - x0)
            v.elev = max(-90.0, min(90.0, v.elev + 0.4 * (e.y - y0)))
        else:
            v.pan = v.pan + np.array([e.x - x0, e.y - y0], float)
        self._drag = (mode, e.x, e.y)
        if self._pending is None:
            self._pending = self.cv.after(1 if self.gpu else 15, self._gpu_frame if self.gpu else self._fast)

    def _release(self, e):
        if self._drag:
            self._drag = None
            self.redraw()

    def _wheel(self, e, delta=None):
        v = self.scene.view
        if v is None:
            return
        f = 1.15 ** ((delta if delta is not None else e.delta) / 120.0)
        f = max(0.05 / v.zoom, min(f, 40.0 / v.zoom))
        W, H = self.cv.winfo_width(), self.cv.winfo_height()
        m = np.array([e.x - W / 2, e.y - H / 2], float)
        v.pan = m - f * (m - v.pan)           # keep the point under the cursor in place
        v.zoom *= f
        if self.gpu:
            if self._pending is None:
                self._pending = self.cv.after(1, self._gpu_frame)
            return
        self._fast()
        self.redraw()

    def reset(self):
        if self.scene.view is not None:
            self.scene.view.reset()
        self.redraw()

    # ------------------------------------------------------------------ drawing
    def _size(self):
        return max(self.cv.winfo_width(), 8), max(self.cv.winfo_height(), 8)

    def _fast(self):
        self._pending = None
        W, H = self._size()
        self._show(self.scene.image(W, H, fast=True), W, H)

    def _gpu_frame(self):
        self._pending = None
        W, H = self._size()
        if self.scene.empty:
            self._show(None, W, H)
            return True
        try:
            sc = self.scene
            img = self.gpu.render(sc.full, sc.view, W, H, sc.cut_plane(sc.view))
        except Exception as e:  # noqa: BLE001   (device lost, driver error ...): continue on the CPU
            if self.log:
                self.log(f'3D: GPU render failed, CPU renderer from now on: {e}')
            self.gpu = None
            return False
        self._show(img, W, H)
        return True

    def renderer_name(self):
        return self.gpu.info() if self.gpu else 'CPU'

    def redraw(self):
        """GPU: draw now. CPU: full-resolution render in a background thread; the newest request wins"""
        if self.gpu and self._gpu_frame():
            return
        self._gen += 1
        gen = self._gen
        W, H = self._size()
        if self.scene.empty:
            self._show(None, W, H)
            return
        v = self.scene.view
        snap = (v.elev, v.azim, v.zoom, v.pan.copy())
        out = {}

        def work():
            try:
                out['img'] = self.scene.image(W, H)
            except Exception as ex:          # never take the GUI down because of the picture
                out['err'] = ex

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def check():
            if gen != self._gen:
                return
            if th.is_alive():
                self.cv.after(30, check)
                return
            cur = (v.elev, v.azim, v.zoom, v.pan)
            same = cur[:3] == snap[:3] and np.allclose(cur[3], snap[3])
            if 'img' in out and same and (W, H) == self._size():
                self._show(out['img'], W, H)
            elif not same:
                self.redraw()
        self.cv.after(30, check)

    def _show(self, img, W, H):
        cv = self.cv
        cv.delete('all')
        font = 'TkDefaultFont'
        if img is None:
            cv.create_text(W / 2, H / 2, text=tr('ui_3d_none', self.lang), fill='#666', font=font)
            return
        from PIL import Image, ImageTk
        im = Image.fromarray(img)
        if self.photo is not None and (self.photo.width(), self.photo.height()) == im.size                 and self.photo_mode == im.mode:
            self.photo.paste(im)                 # reuse the Tk image (faster than a new one per frame)
        else:
            self.photo = ImageTk.PhotoImage(im, master=cv)
            self.photo_mode = im.mode
        cv.create_image(0, 0, image=self.photo, anchor='nw')
        s = self.scale
        items, legend = self.scene.overlays(W, H, self.lang)
        for it in items:
            if it[0] == 'line':
                xy = it[1][np.all(np.isfinite(it[1]), 1)]
                if len(xy) > 1:
                    cv.create_line(*xy.ravel().tolist(), fill=it[2], width=it[3] * s, capstyle='round')
            else:
                _, x, y, text, col, anchor = it
                cv.create_text(x + 4 * s, y - 2 * s, text=text, fill=col, anchor=anchor, font=font)
        y = 10 * s
        for col, lab in legend:
            cv.create_line(10 * s, y, 32 * s, y, fill=col, width=2 * s)
            cv.create_text(38 * s, y, text=lab, anchor='w', font=font)
            y += 18 * s
        # model axes triad, bottom left
        cx, cy, Lt = 34 * s, H - 34 * s, 22 * s
        for lab, dx, dy in self.scene.triad():
            col = {'X': '#c00000', 'Y': '#008000', 'Z': '#0040c0'}[lab]
            cv.create_line(cx, cy, cx + Lt * dx, cy + Lt * dy, fill=col, width=2 * s, arrow='last')
            cv.create_text(cx + (Lt + 9 * s) * dx, cy + (Lt + 9 * s) * dy, text=lab, fill=col, font=font)
