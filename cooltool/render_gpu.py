"""GPU renderer for the 3-D model view: Vulkan through wgpu (WebGPU API, Vulkan backend only; NVIDIA, AMD, Intel).

Draws the full mesh every frame (also while rotating or zooming), with 4x/1x MSAA chosen from a memory budget, flat
two-sided shading, inner sides tinted, an exact clip plane for the cut-away, and feature lines (sharp edges, open edges
and the view-dependent outline). The picture is read back and shown on the Tk canvas, so no extra window toolkit is
needed. Everything stays in the main thread. If there is no Vulkan device the caller falls back to render3d (CPU).

Memory: the mesh is uploaded once as float32 positions and uint32 indices (about 16 bytes per triangle); render
targets are sized to the canvas and kept under GPU_TARGET_BUDGET bytes.
"""
import os

import numpy as np

from . import render3d

GPU_TARGET_BUDGET = 128 * 2 ** 20       # bytes for the colour/depth targets (4x MSAA up to ~3.7 MP, else 1x)
LINE_RGBA = (0.20, 0.21, 0.24, 1.0)
CREASE_COS = 0.80

WGSL = """
struct U {
  mvp: mat4x4<f32>,
  cut_p: vec4<f32>,
  cut_n: vec4<f32>,
  light: vec4<f32>,
  front: vec4<f32>,
  back: vec4<f32>,
  line: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: U;
struct VO { @builtin(position) pos: vec4<f32>, @location(0) wp: vec3<f32> };

@vertex fn vs_main(@location(0) p: vec3<f32>) -> VO {
  var o: VO; o.pos = u.mvp * vec4<f32>(p, 1.0); o.wp = p; return o;
}
@vertex fn vs_line(@location(0) p: vec3<f32>) -> VO {
  var o: VO; o.pos = u.mvp * vec4<f32>(p, 1.0); o.pos.z = o.pos.z - u.light.w; o.wp = p; return o;
}
fn clipped(wp: vec3<f32>) -> bool { return u.cut_p.w > 0.5 && dot(wp - u.cut_p.xyz, u.cut_n.xyz) > 0.0; }
@fragment fn fs_main(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  let n = normalize(cross(dpdx(i.wp), dpdy(i.wp)));
  if (clipped(i.wp)) { discard; }
  let lam = 0.30 + 0.70 * abs(dot(n, u.light.xyz));
  var c = u.back.rgb;
  if (ff) { c = u.front.rgb; }
  return vec4<f32>(c * lam, 1.0);
}
@fragment fn fs_line(i: VO) -> @location(0) vec4<f32> {
  if (clipped(i.wp)) { discard; }
  return u.line;
}
"""


class GpuUnavailable(RuntimeError):
    pass


def edge_table(F, N):
    """Edge table for feature lines: per manifold edge its two vertices and two faces; static lines (sharp and open
    edges) as a vertex-pair array."""
    nF = len(F)
    e = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1).astype(np.int64)
    fi = np.repeat(np.arange(nF, dtype=np.int64), 3)
    key = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind='stable')
    ks, e, fi = key[o], e[o], fi[o]
    same = ks[1:] == ks[:-1]
    i = np.nonzero(same)[0]
    pe, pf = e[i].astype(np.uint32), np.c_[fi[i], fi[i + 1]].astype(np.int32)
    single = np.ones(len(ks), bool)
    single[i] = False; single[i + 1] = False
    crease = np.abs(np.einsum('ij,ij->i', N[pf[:, 0]], N[pf[:, 1]])) < CREASE_COS
    static = np.r_[pe[crease], e[single].astype(np.uint32)]
    return pe[~crease], pf[~crease], static


class GpuRenderer:
    """One Vulkan device and the pipelines; `upload(part)` once per model, `render(...)` per frame -> RGBA image."""

    def __init__(self):
        if os.environ.get('COOLTOOL_RENDER', '').lower() == 'cpu':
            raise GpuUnavailable('COOLTOOL_RENDER=cpu')
        try:
            import wgpu
            from wgpu.backends.wgpu_native import extras
            try:
                extras.set_instance_extras(backends=['Vulkan'])
            except Exception:  # noqa: BLE001  (instance already made: adapters are filtered below anyway)
                pass
            ads = [a for a in wgpu.gpu.enumerate_adapters_sync()
                   if a.info.get('backend_type') == 'Vulkan' and a.info.get('adapter_type') != 'CPU']
        except Exception as e:  # noqa: BLE001
            raise GpuUnavailable(f'wgpu / Vulkan not available: {e}')
        want = os.environ.get('COOLTOOL_GPU', '').lower()
        if want:
            ads = [a for a in ads if want in a.info.get('device', '').lower()] or ads
        if not ads:
            raise GpuUnavailable('no Vulkan device')
        rank = {'DiscreteGPU': 0, 'IntegratedGPU': 1}
        ads.sort(key=lambda a: rank.get(a.info.get('adapter_type'), 2))
        self.wgpu = wgpu
        self.adapter = ads[0]
        self.name = self.adapter.info.get('device', '?')
        self.dev = self.adapter.request_device_sync()
        self.shader = self.dev.create_shader_module(code=WGSL)
        self.ubuf = self.dev.create_buffer(size=160, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bgl = self.dev.create_bind_group_layout(entries=[{
            'binding': 0, 'visibility': wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
            'buffer': {'type': wgpu.BufferBindingType.uniform}}])
        self.bg = self.dev.create_bind_group(layout=self.bgl, entries=[{
            'binding': 0, 'resource': {'buffer': self.ubuf, 'offset': 0, 'size': 160}}])
        self.layout = self.dev.create_pipeline_layout(bind_group_layouts=[self.bgl])
        self.pipes = {}
        self.targets = None
        self.part = None
        self.lbuf, self.lcap = None, 0

    # ------------------------------------------------------------------ resources
    def _pipelines(self, samples):
        p = self.pipes.get(samples)
        if p is None:
            w = self.wgpu
            vb = [{'array_stride': 12, 'step_mode': w.VertexStepMode.vertex,
                   'attributes': [{'format': w.VertexFormat.float32x3, 'offset': 0, 'shader_location': 0}]}]
            ds = {'format': w.TextureFormat.depth32float, 'depth_write_enabled': True,
                  'depth_compare': w.CompareFunction.less_equal}
            tgt = [{'format': w.TextureFormat.rgba8unorm}]
            mk = lambda vs, fs, topo, dw: self.dev.create_render_pipeline(  # noqa: E731
                layout=self.layout,
                vertex={'module': self.shader, 'entry_point': vs, 'buffers': vb},
                primitive={'topology': topo, 'cull_mode': w.CullMode.none, 'front_face': w.FrontFace.ccw},
                depth_stencil=dict(ds, depth_write_enabled=dw),
                multisample={'count': samples},
                fragment={'module': self.shader, 'entry_point': fs, 'targets': tgt})
            p = (mk('vs_main', 'fs_main', w.PrimitiveTopology.triangle_list, True),
                 mk('vs_line', 'fs_line', w.PrimitiveTopology.line_list, False))
            self.pipes[samples] = p
        return p

    def _targets(self, W, H):
        if self.targets is not None and self.targets[0] == (W, H):
            return self.targets
        w = self.wgpu
        self.targets = None                              # release the old ones before allocating
        # WebGPU guarantees only [1, 4] samples for Rgba8Unorm / Depth32Float without adapter-specific features
        samples = next((s for s in (4, 1) if W * H * (8 * s + 4) <= GPU_TARGET_BUDGET), 1)
        RA, CS = w.TextureUsage.RENDER_ATTACHMENT, w.TextureUsage.COPY_SRC
        res = self.dev.create_texture(size=(W, H, 1), format=w.TextureFormat.rgba8unorm, usage=RA | CS)
        col = (self.dev.create_texture(size=(W, H, 1), format=w.TextureFormat.rgba8unorm, usage=RA,
                                       sample_count=samples) if samples > 1 else None)
        dep = self.dev.create_texture(size=(W, H, 1), format=w.TextureFormat.depth32float, usage=RA,
                                      sample_count=samples)
        self.targets = ((W, H), samples, res, col, dep)
        return self.targets

    def upload(self, part):
        """mesh of a view3d._Part (outward normals in part.N); kept until another part is uploaded"""
        if part is self.part:
            return
        w = self.wgpu
        self.part = None
        self.vbuf = self.ibuf = None
        F = part.F.astype(np.uint32)
        if part.flipped:                     # make the winding agree with the outward normals
            F = F[:, [0, 2, 1]]
        V = part.V.astype(np.float32)
        self.vbuf = self.dev.create_buffer_with_data(data=V, usage=w.BufferUsage.VERTEX)
        self.ibuf = self.dev.create_buffer_with_data(data=np.ascontiguousarray(F), usage=w.BufferUsage.INDEX)
        self.nidx = F.size
        self.N32 = part.N.astype(np.float32)
        self.pe, self.pf, self.static = part.edges if part.edges is not None else edge_table(part.F, part.N)
        self.part = part

    def _lines(self, d):
        """static feature lines + current outline (edges between a face towards and a face away from the eye)"""
        s = self.N32 @ d.astype(np.float32)
        sil = (s[self.pf[:, 0]] * s[self.pf[:, 1]]) <= 0
        L = np.ascontiguousarray(np.r_[self.static, self.pe[sil]].ravel())
        if L.size == 0:
            return 0
        nbytes = L.nbytes
        if nbytes > self.lcap:
            self.lcap = max(nbytes * 3 // 2, 4096)
            self.lbuf = self.dev.create_buffer(size=self.lcap,
                                               usage=self.wgpu.BufferUsage.INDEX | self.wgpu.BufferUsage.COPY_DST)
        self.dev.queue.write_buffer(self.lbuf, 0, L)
        return L.size

    # ------------------------------------------------------------------ frame
    def render(self, part, view, W, H, cut=None):
        """RGBA uint8 (H, W, 4). cut: (point, normal) of the cut-away plane (the side the normal points to is
        removed) or None."""
        w = self.wgpu
        W, H = max(int(W), 8), max(int(H), 8)
        self.upload(part)
        (_, samples, res, col, dep) = self._targets(W, H)
        r, u, d = view.basis()
        c = view.center
        s = view.scale(W, H)
        Rz = 1.25 * view.radius
        M = np.zeros((4, 4))
        M[0, :3], M[0, 3] = 2 * s / W * r, -2 * s / W * (r @ c) + 2 * view.pan[0] / W
        M[1, :3], M[1, 3] = 2 * s / H * u, -2 * s / H * (u @ c) - 2 * view.pan[1] / H
        M[2, :3], M[2, 3] = -d / (2 * Rz), (d @ c) / (2 * Rz) + 0.5
        M[3, 3] = 1.0
        L = d + np.array([0.25, 0.15, 0.35]) * 0.6
        L /= np.linalg.norm(L)
        if cut is not None:
            cp, cn = np.r_[cut[0], 1.0], np.r_[cut[1], 0.0]
        else:
            cp, cn = np.zeros(4), np.zeros(4)
        U = np.concatenate([M.T.ravel(), cp, cn, np.r_[L, 0.0008],
                            np.r_[render3d.FRONT, 1.0], np.r_[render3d.BACK, 1.0], LINE_RGBA]).astype(np.float32)
        q = self.dev.queue
        q.write_buffer(self.ubuf, 0, U)
        nl = self._lines(d)
        enc = self.dev.create_command_encoder()
        ca = {'view': (col or res).create_view(), 'resolve_target': res.create_view() if col else None,
              'clear_value': (1.0, 1.0, 1.0, 1.0), 'load_op': w.LoadOp.clear, 'store_op': w.StoreOp.store}
        da = {'view': dep.create_view(), 'depth_clear_value': 1.0, 'depth_load_op': w.LoadOp.clear,
              'depth_store_op': w.StoreOp.discard}
        rp = enc.begin_render_pass(color_attachments=[ca], depth_stencil_attachment=da)
        tri, lin = self._pipelines(samples)
        rp.set_bind_group(0, self.bg)
        rp.set_vertex_buffer(0, self.vbuf)
        rp.set_pipeline(tri)
        rp.set_index_buffer(self.ibuf, w.IndexFormat.uint32)
        rp.draw_indexed(self.nidx)
        if nl:
            rp.set_pipeline(lin)
            rp.set_index_buffer(self.lbuf, w.IndexFormat.uint32)
            rp.draw_indexed(nl)
        rp.end()
        q.submit([enc.finish()])
        data = q.read_texture({'texture': res, 'mip_level': 0, 'origin': (0, 0, 0)},
                              {'offset': 0, 'bytes_per_row': W * 4}, (W, H, 1))
        return np.frombuffer(data, np.uint8).reshape(H, W, 4)

    def info(self):
        return f'{self.name} (Vulkan)'
