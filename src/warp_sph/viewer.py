# -*- coding: utf-8 -*-
"""
Interactive viewer for sigmaSPH simulations, on Warp's own OpenGL renderer
(`warp.render.OpenGLRenderer`, which needs the `pyglet` package).

Supports 2D, axisymmetric (with the optional mirror image across the axis y = 0) and 3D
scenes. Particles are coloured by plastic strain, von Mises stress, pressure, velocity
magnitude, temperature, or any scalar entry of the material models that has an output name
(constitutive/registry.py: damage, damage_t, jc_omega, porosity, ...), on a deck whose models
declare it. The colours are computed on the GPU from a 256-entry table
sampled once from a matplotlib colour map, and the positions go to the renderer's
vertex buffer without passing through the host.

Each particle is drawn as an instanced sphere. The renderer's own `render_points` uses
a sphere of 32 x 32 segments, about 2,000 triangles, which at the 850,000 drawn
particles of the mirrored 3D quarter decks is too many for an interactive frame rate.
The viewer therefore builds its point instancer itself, with a coarse sphere, through
`ShapeInstancer` from Warp's render module. That class is not part of Warp's public
API, and was checked against Warp 1.17.

Controls (shown in the window):
    space      pause / resume
    N          one solver step while paused
    F          next colour field
    M          mirror image on / off (axisymmetric scenes)
    T          shell bodies: wireframe only / filled surface as well
    + / -      larger / smaller points
    ] / [      more / fewer solver steps per frame
    V / Shift+V  next / previous view: front (+z), back, top (+y), bottom, left (-x),
               right (+x), and the eight isometric views from the corners of the bounding
               box; a 2D or axisymmetric scene also has its face-on starting view.  A 3D
               scene starts in the isometric view from the +x, +y, +z corner
    mouse      left drag rotates, scroll zooms; W A S D move the camera
    Esc        close
"""
import math
from typing import Callable, Optional, Tuple

import matplotlib as mpl
import numpy as np
import warp as wp
import warp.render

from .solver import WarpSPHSolver

# the fields every deck offers; the deck's output fields of the material models follow them
FIELDS = ("eps_plastic", "von_mises", "pressure", "velocity", "temperature")
_FIELD_ID = {name: i for i, name in enumerate(FIELDS)}
_FIELD_ENTRY = len(FIELDS)          # an output field of the models (solver.output_fields)
_LUT_SIZE = wp.constant(256)
_SPHERE_SEGMENTS = 6

# The views of the V key: name and the direction from the centre of the bounding box to the
# camera, in scene coordinates with +y up.  None is the face-on starting view of a 2D or
# axisymmetric scene (_camera); a 3D scene starts in _VIEW_3D and has no "start" entry.
_VIEWS = (("start", None),
          ("front", (0.0, 0.0, 1.0)), ("back", (0.0, 0.0, -1.0)),
          ("top", (0.0, 1.0, 0.0)), ("bottom", (0.0, -1.0, 0.0)),
          ("left", (-1.0, 0.0, 0.0)), ("right", (1.0, 0.0, 0.0))) + tuple(
    (f"isometric {'+' if sx > 0 else '-'}x {'+' if sy > 0 else '-'}y {'+' if sz > 0 else '-'}z",
     (float(sx), float(sy), float(sz)))
    for sy in (1, -1) for sz in (1, -1) for sx in (1, -1))
_VIEW_3D = "isometric +x +y +z"
# the renderer clamps the pitch of a mouse rotation to +-89 degrees, and its up axis is +y
_MAX_PITCH = 89.0


@wp.kernel
def _field_values(field: int, eps_p: wp.array(dtype=float), von_mises: wp.array(dtype=float),
                  p: wp.array(dtype=float), v: wp.array(dtype=wp.vec3),
                  temp: wp.array(dtype=float), h: wp.array2d(dtype=float), slot: int,
                  mat_mask: wp.array(dtype=int), mat_id: wp.array(dtype=int),
                  out: wp.array(dtype=float)):
    i = wp.tid()
    val = float(0.0)
    if field == 0:
        val = eps_p[i]
    elif field == 1:
        val = von_mises[i]
    elif field == 2:
        val = p[i]
    elif field == 3:
        val = wp.length(v[i])
    elif field == 4:
        val = temp[i]
    elif mat_mask[mat_id[i]] != 0:
        # an entry of the slot array h; 0 in materials that do not declare it
        if slot >= 0:
            val = h[slot, i]
        else:
            # derived orthotropic damage modes: slot encodes -(base * 10 + code), base being
            # the first hsv slot of the ortho_damage vector (the review of 2026-10-28)
            base = (-slot) // 10
            code = (-slot) % 10
            if code == 0:
                val = wp.max(h[base, i], h[base + 1, i])
            elif code == 1:
                val = wp.max(h[base + 2, i], h[base + 3, i])
            elif code == 2:
                val = h[base + 4, i]
            else:
                val = wp.max(h[base + 5, i], wp.max(h[base + 6, i], h[base + 7, i]))
    out[i] = val


@wp.kernel
def _colour_and_place(x: wp.array(dtype=wp.vec3), vals: wp.array(dtype=float),
                      lut: wp.array(dtype=wp.vec3), v_min: float, inv_range: float,
                      radius: float, n: int, mirror: int,
                      colours: wp.array(dtype=wp.vec3), vbo: wp.array(dtype=wp.mat44)):
    # Writes particle i, and with `mirror` its image (x, -y, z) at i + n.  The matrix is
    # the renderer's transposed instance transform: uniform scale, then translation.
    i = wp.tid()
    t = wp.clamp((vals[i] - v_min) * inv_range, 0.0, 1.0)
    c = lut[wp.min(int(t * float(_LUT_SIZE - 1) + 0.5), _LUT_SIZE - 1)]
    q = x[i]
    colours[i] = c
    vbo[i] = wp.mat44(radius, 0.0, 0.0, 0.0,
                      0.0, radius, 0.0, 0.0,
                      0.0, 0.0, radius, 0.0,
                      q[0], q[1], q[2], 1.0)
    if mirror != 0:
        colours[i + n] = c
        vbo[i + n] = wp.mat44(radius, 0.0, 0.0, 0.0,
                              0.0, radius, 0.0, 0.0,
                              0.0, 0.0, radius, 0.0,
                              q[0], -q[1], q[2], 1.0)


class SPHViewer:
    """
    Interactive window for a WarpSPHSolver: it advances the solver a number of steps per
    frame and draws the particles coloured by the chosen field.
    """

    def __init__(
        self,
        solver: WarpSPHSolver,
        field: str = "eps_plastic",
        window_size: Tuple[int, int] = (1280, 720),
        title: str = "sigmaSPH Visualizer",
        substeps_per_frame: int = 10,
        mirror_axis: bool = True,
        point_radius: Optional[float] = None,
        cmap_name: str = "turbo",
        step_callback: Optional[Callable] = None,
        pause_on_finish: bool = False,
    ):
        import pyglet
        import pyglet.shapes
        from warp._src.render.render_opengl import ShapeInstancer

        self._pyglet = pyglet
        self.solver = solver
        self.entry_fields = {f.name: f for f in getattr(solver, "output_fields", ())
                             if f.entry.ncomp == 1 and f.name not in FIELDS}
        # the composite orthotropic damage modes (the review of 2026-10-28), offered on an
        # orthotropic deck; the kernel reads them from the eight hsv columns of ortho_damage
        self.ortho_derived = {}
        if getattr(solver, "ortho_on", False):
            base = solver.layout.find("ortho_damage")
            for code, name in ((0, "d_fibre"), (1, "d_matrix"), (2, "d_delam"), (3, "d_shear")):
                self.ortho_derived[name] = -(base * 10 + code)
        self.fields = FIELDS + tuple(self.entry_fields) + tuple(self.ortho_derived)
        self.field = field if field in self.fields else "eps_plastic"
        self.title = title
        self.substeps_per_frame = max(1, int(substeps_per_frame))
        self.can_mirror = solver.dim_mode == 2
        self.mirror_axis = bool(mirror_axis) and self.can_mirror
        self.point_radius = point_radius if point_radius is not None else float(solver.dx0 * 0.45)
        self.step_callback = step_callback
        self.step_once = False
        self.pause_on_finish = bool(pause_on_finish)
        self.completed = False
        self.device = solver.device
        # A shell that encloses the fluid hides it when drawn filled, so shells start as a
        # wireframe of their element edges; T adds the surface.
        self.shell_filled = False
        self._shell_edges = {}

        cmap = mpl.colormaps.get(cmap_name, mpl.colormaps["turbo"])
        lut = cmap(np.linspace(0.0, 1.0, _LUT_SIZE))[:, :3].astype(np.float32)
        self.lut = wp.array(lut, dtype=wp.vec3, device=self.device)

        n = solver.num_particles
        self.n = n
        self.vals = wp.zeros(n, dtype=float, device=self.device)
        self.colours = wp.zeros(2 * n, dtype=wp.vec3, device=self.device)
        self.range = (0.0, 1.0)

        cam_pos, cam_front, near, far = self._camera(window_size)
        self.renderer = wp.render.OpenGLRenderer(
            title=title, screen_width=window_size[0], screen_height=window_size[1],
            up_axis="Y", camera_pos=cam_pos, camera_front=cam_front, near_plane=near,
            far_plane=far, background_color=(1.0, 1.0, 1.0), draw_grid=False,
            draw_sky=False, draw_axis=False, show_info=False, vsync=False,
            device=self.device)
        self.renderer.enable_backface_culling = False
        self.renderer.register_key_press_callback(self._on_key)
        self.renderer.render_2d_callbacks.append(self._draw_status)
        self.label = pyglet.text.Label("", font_size=11, x=8, y=window_size[1] - 8,
                                       anchor_x="left", anchor_y="top", multiline=True,
                                       width=620, color=(0, 0, 0, 255))
        # a white panel behind the text, so that it stays readable over dark particles
        self.label_bg = pyglet.shapes.Rectangle(0, 0, 1, 1, color=(255, 255, 255, 235))
        self.views = tuple(v for v in _VIEWS if v[1] is not None or solver.dim_mode != 0)
        self.view_index = 0
        if solver.dim_mode == 0:
            self._set_view([v[0] for v in self.views].index(_VIEW_3D))

        # The instancer holds 2n slots so that the mirror can be switched on and off
        # without reallocating; with the mirror off only the first n are drawn.
        self.instancer = ShapeInstancer(self.renderer._shape_shader, self.device)
        verts, idx = self.renderer._create_sphere_mesh(
            1.0, num_latitudes=_SPHERE_SEGMENTS, num_longitudes=_SPHERE_SEGMENTS)
        self.instancer.register_shape(verts, idx, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.instancer.allocate_instances(np.zeros((2 * n, 3), dtype=np.float32))
        self.renderer._shape_instancers["particles"] = self.instancer

        self._update_buffers()

    # ----------------------------------------------------------------------------------
    def _camera(self, window_size):
        """Camera aimed at the centre of the particles' bounding box, far enough for the
        box to fill about three quarters of the window.  A 2D or axisymmetric scene is
        seen from +z, face on; a 3D scene in the isometric view from the +x, +y, +z corner
        (_VIEW_3D), which SPHViewer sets through _set_view."""
        x = self.solver.x.numpy()
        lo, hi = x.min(axis=0), x.max(axis=0)
        mgr = getattr(self.solver, "mesh_contact_mgr", None)
        if mgr is not None and mgr.has_bodies:
            for b in mgr.bodies:
                pts = b.mesh.points.numpy()
                lo = np.minimum(lo, pts.min(axis=0))
                hi = np.maximum(hi, pts.max(axis=0))
        shells = getattr(self.solver, "shell_mgr", None)
        if shells is not None and shells.has_bodies:
            for b in shells.bodies:
                pts = b.pos_wp.numpy()
                lo = np.minimum(lo, pts.min(axis=0))
                hi = np.maximum(hi, pts.max(axis=0))
        if self.can_mirror:
            ymax = max(abs(lo[1]), abs(hi[1]))
            lo[1], hi[1] = -ymax, ymax
        centre = 0.5 * (lo + hi)
        size = np.maximum(hi - lo, 1e-9)
        span = float(np.linalg.norm(size))
        tan_half = math.tan(math.radians(45.0) * 0.5)
        if self.solver.dim_mode == 0:
            back = np.array([1.0, 1.0, 1.0])
            back /= np.linalg.norm(back)
            dist = 1.2 * 0.5 * span / tan_half
        else:
            back = np.array([0.0, 0.0, 1.0])
            aspect = window_size[0] / window_size[1]
            half = 0.5 * max(size[1], size[0] / aspect)
            dist = 1.35 * half / tan_half + 0.5 * size[2]
        if self.solver.dim_mode != 0:
            # the axis-aligned and isometric views of a 2D scene see it from its face size
            dist_any = 1.2 * 0.5 * span / tan_half
        else:
            dist_any = dist
        self._view_centre = centre
        self._view_dist = max(dist, dist_any)
        self._start_view = (centre + dist * back, -back)
        cam_pos = tuple(float(c) for c in centre + dist * back)
        front = tuple(float(c) for c in -back)
        return cam_pos, front, max(dist * 1e-3, 1e-6), dist + 4.0 * span

    def _set_view(self, index: int):
        """Place the camera for view `index` of self.views: at the starting distance from the
        centre of the bounding box, looking at it.  The yaw and pitch of the renderer are set
        to match, so that a mouse drag continues from the new view; the top and bottom views
        therefore look down and up at the renderer's pitch limit, not exactly along y."""
        self.view_index = index % len(self.views)
        name, d = self.views[self.view_index]
        if d is None:
            pos, front = self._start_view
        else:
            back = np.asarray(d, dtype=float)
            back /= np.linalg.norm(back)
            lim = math.sin(math.radians(_MAX_PITCH))
            if abs(back[1]) > lim:
                # a view along y: tilt it to the pitch limit, towards +z
                back = np.array([0.0, math.copysign(lim, back[1]), math.cos(math.radians(_MAX_PITCH))])
            pos = self._view_centre + self._view_dist * back
            front = -back
        r = self.renderer
        r.update_view_matrix(cam_pos=tuple(float(c) for c in pos),
                             cam_front=tuple(float(c) for c in front))
        f = np.asarray(front, dtype=float)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, f[1]))))
        r._pitch = pitch
        r._yaw = math.degrees(math.atan2(f[2], f[0]))

    def _update_buffers(self):
        s = self.solver
        n = self.n
        ef = self.entry_fields.get(self.field)
        dslot = self.ortho_derived.get(self.field)
        if dslot is not None:
            h, slot, fid = s.hsv, dslot, _FIELD_ENTRY
            mask = wp.ones(1, dtype=int, device=self.device)
        elif ef is not None:
            h = s.hsv if ef.array == "hsv" else s.hprop
            slot = ef.slot
            mask = wp.array(np.asarray(ef.mat_mask, dtype=np.int32), dtype=int, device=self.device)
            fid = _FIELD_ENTRY
        else:
            h, slot, fid = s.hsv, 0, _FIELD_ID[self.field]
            mask = wp.zeros(1, dtype=int, device=self.device)
        wp.launch(_field_values, dim=n,
                  inputs=[fid, s.eps_p, s.von_mises, s.p, s.v,
                          getattr(s, "temp", getattr(s, "temperature", None)),
                          h, slot, mask, s.mat_ids],
                  outputs=[self.vals], device=self.device)
        vals = self.vals.numpy()
        vmax = float(vals.max())
        lo, hi = ef.entry.clamp if ef is not None else (None, None)
        if self.field == "eps_plastic":
            v_min, v_max = 0.0, max(vmax, 0.05)
        elif self.field in ("d_fibre", "d_matrix", "d_delam", "d_shear"):
            # a composite orthotropic damage mode: its whole range
            v_min, v_max = 0.0, 1.0
        elif ef is not None and lo == 0.0 and hi is not None:
            # a bounded entry (damage, damage_t): its whole range
            v_min, v_max = 0.0, float(hi)
        elif ef is not None and lo == 0.0:
            # an entry bounded below only (jc_omega, porosity): from 0 to its present maximum
            v_min, v_max = 0.0, max(vmax, 1e-6)
        elif self.field == "von_mises":
            v_min, v_max = 0.0, max(vmax, 0.35)
        elif self.field == "velocity":
            v_min, v_max = 0.0, max(vmax, 1.0)
        elif self.field == "temperature":
            vmin = float(vals.min())
            v_min = min(vmin, 293.0)
            v_max = max(vmax, v_min + 10.0)
        else:
            v_min = float(vals.min())
            v_max = max(vmax, v_min + 1e-6)
        self.range = (v_min, v_max)

        inst = self.instancer
        inst.num_instances = 2 * n if self.mirror_axis else n
        with inst:
            wp.launch(_colour_and_place, dim=n,
                      inputs=[s.x, self.vals, self.lut, v_min, 1.0 / (v_max - v_min),
                              float(self.point_radius), n, int(self.mirror_axis)],
                      outputs=[self.colours, inst.vbo_transforms], device=self.device)
        c = self.colours.numpy()[: inst.num_instances]
        inst.update_colors(c, c)

        mgr = getattr(self.solver, "mesh_contact_mgr", None)
        if mgr is not None and mgr.has_bodies:
            for b in mgr.bodies:
                pts = b.mesh.points.numpy()
                if not getattr(b, "wireframe", False):
                    self.renderer.render_mesh(
                        name=b.name,
                        points=pts,
                        indices=b.indices_np,
                        colors=b.color,
                    )
                if hasattr(b, "edges_np") and len(b.edges_np) > 0:
                    wire_color = tuple(float(c) for c in np.clip(b.color * 0.5, 0.0, 1.0))
                    wire_radius = max(float(self.point_radius * 0.35), 0.003)
                    self.renderer.render_line_list(
                        name=f"{b.name}_edges",
                        vertices=pts,
                        indices=b.edges_np,
                        color=wire_color,
                        radius=wire_radius,
                    )
        self._draw_shells()
        if getattr(self.renderer, "_add_shape_instances", False) and len(getattr(self.renderer, "_instances", [])) > 0:
            self.renderer.allocate_shape_instances()
        if getattr(self.renderer, "_update_shape_instances", False):
            self.renderer.update_shape_instances()

    def _draw_shells(self):
        """Draw the shell FEM bodies at their current node positions: the element edges as
        lines, and with `shell_filled` the triangles as well."""
        mgr = getattr(self.solver, "shell_mgr", None)
        if mgr is None or not mgr.has_bodies:
            return
        for b in mgr.bodies:
            pts = b.pos_wp.numpy()
            col = np.array(b.spec.get("color", [0.85, 0.35, 0.10]), dtype=np.float32)
            if col.max() > 1.0:
                col = col / 255.0
            if self.shell_filled:
                self.renderer.render_mesh(name=b.name, points=pts,
                                          indices=b.active_faces_np.astype(np.int32).ravel(),
                                          colors=col)
            edges = self._shell_edges.get(b.name)
            if edges is None or self._shell_edges.get((b.name, "n")) != len(b.active_faces_np):
                f = b.active_faces_np
                e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
                edges = np.unique(e, axis=0).astype(np.int32).ravel()
                self._shell_edges[b.name] = edges
                self._shell_edges[(b.name, "n")] = len(f)
            wire = tuple(float(c) for c in (col if not self.shell_filled else col * 0.5))
            self.renderer.render_line_list(name=f"{b.name}_shell_edges", vertices=pts,
                                           indices=edges, color=wire,
                                           radius=max(float(self.point_radius * 0.12), 0.003))

    def gl_report(self):
        """(renderer, interop): the GL_RENDERER string, and whether CUDA maps the instance
        buffer directly (False: Warp copies it through host memory every frame)."""
        import ctypes
        gl = self._pyglet.gl
        renderer = ctypes.cast(gl.glGetString(gl.GL_RENDERER), ctypes.c_char_p).value.decode()
        buf = getattr(self.instancer, "_instance_transform_cuda_buffer", None)
        interop = buf is not None and bool(getattr(buf, "resource", None))
        return renderer, interop

    def _on_key(self, symbol, modifiers):
        key = self._pyglet.window.key
        handled = self._pyglet.event.EVENT_HANDLED
        if symbol == key.N:
            self.step_once = True
            return handled
        if symbol == key.F:
            self.field = self.fields[(self.fields.index(self.field) + 1) % len(self.fields)]
        elif symbol == key.M and self.can_mirror:
            self.mirror_axis = not self.mirror_axis
        elif symbol == key.T:
            self.shell_filled = not self.shell_filled
        elif symbol in (key.PLUS, key.EQUAL, key.NUM_ADD):
            self.point_radius *= 1.25
        elif symbol in (key.MINUS, key.NUM_SUBTRACT):
            self.point_radius /= 1.25
        elif symbol == key.BRACKETRIGHT:
            self.substeps_per_frame = min(self.substeps_per_frame * 2, 1000)
        elif symbol == key.BRACKETLEFT:
            self.substeps_per_frame = max(self.substeps_per_frame // 2, 1)
        elif symbol == key.V:
            step = -1 if modifiers & key.MOD_SHIFT else 1
            self._set_view(self.view_index + step)
            return handled
        else:
            return None
        self._update_buffers()
        return handled

    def _draw_status(self):
        s = self.solver
        gl = self._pyglet.gl
        v_min, v_max = self.range
        paused = self.renderer.paused
        if self.completed:
            state_str = "   FINISHED (Esc to close, N steps)"
        elif paused:
            state_str = "   PAUSED (space resumes, N steps)"
        else:
            state_str = ""
        self.label.text = "\n".join([
            self.title,
            f"step {s.step_count:d}   t = {s.time:.5g}   dt = {s.dt:.4g}   N = {s.num_particles:d}",
            f"field: {self.field}   colour range [{v_min:.4g}, {v_max:.4g}]",
            f"steps per frame: {self.substeps_per_frame}   view: {self.views[self.view_index][0]}" + state_str,
            "space pause | N step | F field | M mirror | T shell surface | +/- size | ]/[ steps per frame",
            "V / Shift+V next / previous view",
        ])
        self.label.y = self.renderer.screen_height - 8
        pad = 6
        h = self.label.content_height
        self.label_bg.x = self.label.x - pad
        self.label_bg.y = self.label.y - h - pad
        self.label_bg.width = self.label.content_width + 2 * pad
        self.label_bg.height = h + 2 * pad
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(gl.GL_DEPTH_TEST)
        self.label_bg.draw()
        self.label.draw()
        gl.glEnable(gl.GL_DEPTH_TEST)

    # ----------------------------------------------------------------------------------
    def step(self):
        """Advance the solver by substeps_per_frame steps."""
        for _ in range(self.substeps_per_frame):
            self.solver.step()
            if self.step_callback is not None:
                self.step_callback(self.solver)

    def run(self, max_steps: Optional[int] = None, duration: Optional[float] = None):
        """Step and draw until the window is closed or the run reaches its end."""
        s = self.solver
        target_steps = max_steps if max_steps is not None else s.max_steps
        target_time = s.time + duration if duration is not None else s.duration
        r = self.renderer
        # The frame is driven by renderer.update() rather than begin_frame/end_frame:
        # end_frame waits inside its own loop while paused, where N could not step.
        while r.is_running():
            sim_done = (s.step_count >= target_steps or s.time >= target_time)
            if sim_done:
                if not self.pause_on_finish:
                    break
                if not self.completed:
                    self.completed = True
                    r.paused = True

            if not r.paused:
                if not sim_done:
                    self.step()
                    self._update_buffers()
            elif self.step_once:
                self.step_once = False
                s.step()
                if self.step_callback is not None:
                    self.step_callback(s)
                self._update_buffers()
            if getattr(r, "_add_shape_instances", False) and len(getattr(r, "_instances", [])) > 0:
                r.allocate_shape_instances()
            if getattr(r, "_update_shape_instances", False):
                r.update_shape_instances()
            r.update()
        r.close()
