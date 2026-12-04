# -*- coding: utf-8 -*-
"""
Boundary particles behind a triangle mesh (stages 1 to 4 of
reports/mesh_boundary_investigations_2026-10.md (Part I), TODO item 49).

A wall that gives the particles in front of it no kernel support beyond its surface makes the
contact line read as a free surface: the line crowds and, on the dam break above CFL 0.15,
oscillates in a two-step mode along the face (reports/mesh_boundary_investigations_2026-10.md (Part VIII)). The
remedy planned is the generalised wall condition of Adami, Hu and Adams (2012): particles
sampled behind the surface, moving with the body, with a stress and a velocity extrapolated
from the material in front of it. This module samples them (stage 1, `sample_boundary`) and
holds them with their neighbour list and the extrapolation pass (stage 2, `BoundaryParticles`).
Since stage 3 the neighbour passes of the solver step read them through `solid_step.BndArgs`
(the velocity gradient and lambda, the continuity equation, the forces and the shift), and a
body with `wallModel: "particles"` no longer has the penalty contact. The rules of each pass and
the energy rule are in solid_step.py at the loops marked BND and in CODE_DESCRIPTION 4.6.

Where the particles go.  On the lattice of spacing dx0 through `origin`, a lattice point
belongs to the boundary if it lies behind the surface and within h of it. "Behind" is the
side the face normals point away from, which `wp.mesh_query_point_sign_normal` reports as
sign < 0. The same rule therefore serves a solid body, whose normals point out of it, and an
`inward` container, whose normals point into it. A point is kept if it lies within h of the
surface, which is a superset of the points that can be within h of a material particle,
since the material lies in front of the surface.

`origin` is a site of the material's lattice. On a face that lies half a spacing from the
material's rows, the boundary layers then continue the material's lattice, and the material
with its boundary forms the lattice of an unbounded body (CODE_DESCRIPTION 6.1, "Lattice
placement", states the same rule for the symmetry planes). A face that passes through a
lattice row leaves that row out of the boundary (a site closer to the surface than 1e-3 dx0
is left out, because its side is decided by round-off), and the material row on the face
is then the one that is wrong; the sampler does not check this. On a curved face the band is a
staircase of lattice points.

What each particle records.  Its position, its distance to the surface, and the unit normal
n_b towards the material: the normal of the nearest face where the closest point lies on the
flat of a face, and the direction from the particle to the closest point where that point is
on an edge or a vertex (so that a box corner gets the diagonal). The extrapolation of the
planned step reflects the material's stress across this normal.

In plane strain and in axisymmetry only the layer z = origin_z is sampled. In axisymmetry only
y > 0 is kept: the region y < 0 is the axis images' business.

The neighbour list (stage 2).  Each step, after the material's own list, every material
particle i lists its boundary neighbours b, and the images of b across the axis or the
symmetry planes, with |x_i - M x_b| < h, in CSR form (`bstart`, `bnbr`), with the encoding of the
material's list: b | (image << NB_SHIFT). The boundary particles have their own hash grid,
built at load time and rebuilt after every step in which a body that carries them has moved.

The extrapolation (stage 2, plan section 3.3).  Twice per step, after the neighbour lists (for
the velocity the velocity gradient and the continuity equation read) and after the pressure
(for the stress the forces read), and once more after the first kick when the hourglass damper
refreshes the velocity gradient, every boundary particle b sums over the material within h of it, and the images of the material
across the axis or the symmetry planes:

    S_b      = Sum_f w_f W_bf
    sbar_b   = [Sum_f w_f W_bf sigma_f - ((g - a_w) . Sum_f w_f W_bf rho_f (x_b - x_f)) I] / S_b
    vbar_b   = Sum_f w_f W_bf v_f / S_b,      rho_b = Sum_f w_f W_bf rho_f / S_b

with w_f the quadrature weight (V, or V/r in axisymmetry) and sigma_f the stress the force pass
uses, dev_transmitted(s) - (p + q) I. The second term of sbar is Adami's hydrostatic
correction; for a uniform density and a stress that is linear in position it makes sbar_b the
stress at x_b exactly. If the material is in tension along n_b (n . sbar . n > 0), the normal
part is removed, so that the wall cannot pull. The boundary particle then gets the reflection
across its face, M = I - 2 n n^T:

    sigma_b = M sbar M,      v_b = M (vbar - v_w) + v_w,      rho_b

which passes the normal stress and no shear (a frictionless wall), and the free-slip velocity.
A boundary particle with no material within h gets S_b = 0, sigma_b = 0, v_b = v_w and rho_b = 0.

Moving bodies (stage 4).  The boundary particles of a rigid or kinematic body are sampled once,
in the pose the body has at load time, and kept in the body frame, x_b0 = x_b - X_cm, as the
body keeps its vertices (MeshBody.x_v0), with their normals n_b0. After the body has moved
(MeshContactManager.evaluate_contact), `move` sets

    x_b = X_cm + R x_b0,     n_b = R n_b0,     v_w = V + omega x r,
    a_w = (V - V_old)/dt + ((omega - omega_old)/dt) x r + omega x (omega x r),   r = R x_b0,

and rebuilds their hash grid, so that the next step's lists and extrapolation see the moved
wall. The force pass sums the force of the material on each boundary particle into fb
(the reaction of the pair, reflected back from an image); `reaction` adds it, and its torque
about X_cm, to the body's body_f and body_tau, which the body's integrator (rigid) or its
work counter (kinematic, W_tool) then reads as it reads the penalty reaction. A static body has
v_w = a_w = 0, and its reaction is not summed.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import warp as wp

from .solid_step import (NB_SHIFT, NB_MASK, NB_ROW, BndArgs, dev_transmitted, eye33, kern_W,
                         mir_c, mir_cm, mir_on, nbr_put, qw, zero33)


@wp.kernel
def _classify_kernel(
    mesh: wp.uint64,
    lo: wp.vec3,
    dx0: float,
    nx: int,
    ny: int,
    offset: int,
    h: float,
    keep: wp.array(dtype=int),
    normal: wp.array(dtype=wp.vec3),
    dist: wp.array(dtype=float),
):
    """keep[t] = 1 for a lattice site behind the surface within h of it, with its normal
    towards the material and its distance."""
    t = wp.tid()
    k = offset + t
    ix = k % nx
    iy = (k // nx) % ny
    iz = k // (nx * ny)
    p = lo + dx0 * wp.vec3(float(ix), float(iy), float(iz))
    keep[t] = 0
    q = wp.mesh_query_point_sign_normal(mesh, p, h)
    if q.result and q.sign < 0.0:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        r = cp - p
        d = wp.length(r)
        # a site on the surface within round-off belongs to neither side: the site position
        # here is float32, and the material's is float64
        if d > 1.0e-3 * dx0 and d <= h:
            n = wp.mesh_eval_face_normal(mesh, q.face)
            # on the flat of a face r is along the face normal; off an edge or a vertex the
            # closest point is on that feature and r gives the direction
            if wp.dot(r, n) < 0.9999 * d:
                n = r / d
            keep[t] = 1
            normal[t] = n
            dist[t] = d


@dataclass
class BoundarySample:
    """Boundary particles of one mesh, in the coordinates of the mesh as built."""
    x: np.ndarray        # (n, 3) float64, lattice sites
    normal: np.ndarray   # (n, 3) float32, unit normal towards the material
    dist: np.ndarray     # (n,) float32, distance to the surface
    volume: np.ndarray   # (n,) float64: dx0^3, dx0^2, or dx0^2 y in axisymmetry


def sample_boundary(mesh: wp.Mesh, points: np.ndarray, origin, dx0: float, h: float,
                    dim_mode: int, device=None, chunk: int = 1 << 22) -> BoundarySample:
    """Boundary particles behind `mesh` (whose vertices are `points`) on the lattice of
    spacing dx0 through `origin`, down to a depth of h. dim_mode as in the solver: 0 3D,
    1 plane strain, 2 axisymmetric."""
    origin = np.asarray(origin, dtype=np.float64)
    pmin = np.min(points, axis=0).astype(np.float64) - h
    pmax = np.max(points, axis=0).astype(np.float64) + h
    i0 = np.floor((pmin - origin) / dx0).astype(np.int64)
    i1 = np.ceil((pmax - origin) / dx0).astype(np.int64)
    if dim_mode != 0:
        i0[2] = i1[2] = 0
    if dim_mode == 2:
        # sites at y > 0 only
        i0[1] = max(i0[1], int(np.floor(-origin[1] / dx0)) + 1)
    n_ax = i1 - i0 + 1
    lo = origin + i0 * dx0       # the kernel's site positions, in float32
    total = int(np.prod(n_ax))

    xs, ns, ds = [], [], []
    m = min(chunk, total)
    keep = wp.empty(m, dtype=int, device=device)
    normal = wp.empty(m, dtype=wp.vec3, device=device)
    dist = wp.empty(m, dtype=float, device=device)
    for off in range(0, total, chunk):
        cnt = min(chunk, total - off)
        wp.launch(_classify_kernel, dim=cnt, device=device,
                  inputs=[mesh.id, wp.vec3(*lo.astype(np.float32)), float(dx0),
                          int(n_ax[0]), int(n_ax[1]), off, float(h), keep, normal, dist])
        kp = keep.numpy()[:cnt]
        sel = np.nonzero(kp)[0]
        if len(sel) == 0:
            continue
        k = off + sel.astype(np.int64)
        idx = np.stack([k % n_ax[0], (k // n_ax[0]) % n_ax[1], k // (n_ax[0] * n_ax[1])], axis=1)
        # positions in float64 from the integer site, as lattice_points lays the material
        xs.append(origin + (i0 + idx) * dx0)
        ns.append(normal.numpy()[:cnt][sel])
        ds.append(dist.numpy()[:cnt][sel])

    if xs:
        x = np.concatenate(xs)
        nrm = np.concatenate(ns).astype(np.float32)
        d = np.concatenate(ds).astype(np.float32)
    else:
        x = np.zeros((0, 3))
        nrm = np.zeros((0, 3), dtype=np.float32)
        d = np.zeros(0, dtype=np.float32)
    if dim_mode == 0:
        vol = np.full(len(x), dx0 ** 3)
    elif dim_mode == 1:
        vol = np.full(len(x), dx0 ** 2)
    else:
        vol = dx0 ** 2 * x[:, 1]
    return BoundarySample(x=x, normal=nrm, dist=d, volume=vol)


def _make_bnd_count_kernel(C):
    MMASK = C["MMASK"]
    VARH = C.get("VARH", 0)

    @wp.kernel(enable_backward=False, module="unique")
    def bnd_count_kernel(bgrid: wp.uint64, x: wp.array(dtype=wp.vec3), xb: wp.array(dtype=wp.vec3),
                         h: float, h_p: wp.array(dtype=float), cnt: wp.array(dtype=wp.int64)):
        """Number of boundary entries (b, image) of each material particle.  The boundary
        particles have the one h they are laid at; with VARH the pair is r < (h_i + h)/2."""
        i = wp.tid()
        xi = x[i]
        hb = h
        if wp.static(VARH != 0):
            hb = 0.5 * (h_p[i] + h)
        c = int(0)
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if mir >= 1:
                do_loop = mir_on(xi, mir, MMASK, hb)
                qp = mir_c(xi, mir)
            if do_loop != 0:
                q = wp.hash_grid_query(bgrid, qp, hb)
                b = int(0)
                while wp.hash_grid_query_next(q, b):
                    if wp.length(xi - mir_c(xb[b], mir)) < hb:
                        c += 1
        cnt[i] = wp.int64(c)

    return bnd_count_kernel


def _make_bnd_fill_kernel(C):
    MMASK = C["MMASK"]
    VARH = C.get("VARH", 0)

    @wp.kernel(enable_backward=False, module="unique")
    def bnd_fill_kernel(bgrid: wp.uint64, x: wp.array(dtype=wp.vec3), xb: wp.array(dtype=wp.vec3),
                        h: float, h_p: wp.array(dtype=float), bstart: wp.array(dtype=wp.int64),
                        bnbr: wp.array2d(dtype=int)):
        """The entries themselves, at bstart[i]."""
        i = wp.tid()
        xi = x[i]
        hb = h
        if wp.static(VARH != 0):
            hb = 0.5 * (h_p[i] + h)
        c = bstart[i]
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if mir >= 1:
                do_loop = mir_on(xi, mir, MMASK, hb)
                qp = mir_c(xi, mir)
            if do_loop != 0:
                q = wp.hash_grid_query(bgrid, qp, hb)
                b = int(0)
                while wp.hash_grid_query_next(q, b):
                    if wp.length(xi - mir_c(xb[b], mir)) < hb:
                        nbr_put(bnbr, c, b | (mir << NB_SHIFT))
                        c += wp.int64(1)

    return bnd_fill_kernel


def _make_extrapolate_kernel(C):
    DIM = C["DIM"]
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique")
    def extrapolate_kernel(
        grid: wp.uint64,
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        s: wp.array(dtype=wp.mat33),
        pressure: wp.array(dtype=float),
        q_visc: wp.array(dtype=float),
        damage_t: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        off_dmg: int,
        xb: wp.array(dtype=wp.vec3),
        nb: wp.array(dtype=wp.vec3),
        vw: wp.array(dtype=wp.vec3),
        aw: wp.array(dtype=wp.vec3),
        gravity: wp.vec3,
        h: float,
        r_min: float,
        S_b: wp.array(dtype=float),
        sig_b: wp.array(dtype=wp.mat33),
        v_b: wp.array(dtype=wp.vec3),
        rho_b: wp.array(dtype=float),
    ):
        """The stress, velocity and density of boundary particle b, extrapolated from the
        material within h of it and reflected across its face (module docstring)."""
        b = wp.tid()
        xbb = xb[b]
        S = float(0.0)
        sig = zero33()
        mom = wp.vec3(0.0, 0.0, 0.0)
        vs = wp.vec3(0.0, 0.0, 0.0)
        rs = float(0.0)
        for mir in range(4):
            do_loop = int(1)
            qp = xbb
            if mir >= 1:
                do_loop = mir_on(xbb, mir, MMASK, h)
                qp = mir_c(xbb, mir)
            if do_loop != 0:
                q = wp.hash_grid_query(grid, qp, h)
                f = int(0)
                while wp.hash_grid_query_next(q, f):
                    xf = x[f]
                    yf = xf[1]
                    xf = mir_c(xf, mir)
                    r = xbb - xf
                    d = wp.length(r)
                    if d < h:
                        wW = qw(V[f], yf, DIM, r_min) * kern_W(d, h, DIM)
                        sf = dev_transmitted(s[f], pressure[f], damage_t[f], cm, mat_id[f], off_dmg)
                        sf = sf - (pressure[f] + q_visc[f]) * eye33()
                        rho_f = m[f] / V[f]
                        S = S + wW
                        sig = sig + wW * mir_cm(sf, mir)
                        mom = mom + (wW * rho_f) * r
                        vs = vs + wW * mir_c(v[f], mir)
                        rs = rs + wW * rho_f
        S_b[b] = S
        if S > 0.0:
            sbar = (sig - wp.dot(gravity - aw[b], mom) * eye33()) / S
            n = nb[b]
            snn = wp.dot(n, sbar * n)
            if snn > 0.0:
                # the wall cannot pull: drop the normal part of a tensile normal stress
                sbar = sbar - snn * wp.outer(n, n)
            M = eye33() - 2.0 * wp.outer(n, n)
            sig_b[b] = M * sbar * M
            v_b[b] = M * (vs / S - vw[b]) + vw[b]
            rho_b[b] = rs / S
        else:
            sig_b[b] = zero33()
            v_b[b] = vw[b]
            rho_b[b] = 0.0

    return extrapolate_kernel


@wp.kernel
def _transform_kernel(xb0: wp.array(dtype=wp.vec3), nb0: wp.array(dtype=wp.vec3), off: int,
                      X: wp.vec3, q: wp.quat, V: wp.vec3, w: wp.vec3, A: wp.vec3, alpha: wp.vec3,
                      xb: wp.array(dtype=wp.vec3), nb: wp.array(dtype=wp.vec3),
                      vw: wp.array(dtype=wp.vec3), aw: wp.array(dtype=wp.vec3)):
    """The pose, wall velocity and wall acceleration of the boundary particles of one moving
    body, from its rigid motion (module docstring)."""
    b = off + wp.tid()
    r = wp.quat_rotate(q, xb0[b])
    xb[b] = X + r
    nb[b] = wp.quat_rotate(q, nb0[b])
    vw[b] = V + wp.cross(w, r)
    aw[b] = A + wp.cross(alpha, r) + wp.cross(w, wp.cross(w, r))


@wp.kernel
def _reaction_kernel(fb: wp.array(dtype=wp.vec3), xb: wp.array(dtype=wp.vec3), off: int,
                     X: wp.vec3, dim_mode: int, body_f: wp.array(dtype=wp.vec3),
                     body_tau: wp.array(dtype=wp.vec3)):
    """The force of the material on the boundary particles of one body, and its torque about
    X_cm, added to the body's accumulators as the penalty contact adds its reaction."""
    b = off + wp.tid()
    f = fb[b]
    tau = wp.cross(xb[b] - X, f)
    if dim_mode == 1:
        f = wp.vec3(f[0], f[1], 0.0)
        tau = wp.vec3(0.0, 0.0, tau[2])
    wp.atomic_add(body_f, 0, f)
    wp.atomic_add(body_tau, 0, tau)


@wp.kernel
def _zero_last_kernel(out: wp.array(dtype=int)):
    out[1] = 0


@wp.kernel
def _crossing_kernel(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), m: wp.array(dtype=float),
                     h: float, out: wp.array(dtype=int)):
    """out[0] += 1, out[1] += 1 for a particle behind the surface (within h of it)."""
    i = wp.tid()
    if m[i] <= 0.0:
        return
    q = wp.mesh_query_point_sign_normal(mesh, x[i], h)
    if q.result and q.sign < 0.0:
        wp.atomic_add(out, 0, 1)
        wp.atomic_add(out, 1, 1)


class BoundaryParticles:
    """The boundary particles of all mesh bodies with wallModel "particles", their hash grid,
    the material's list of boundary neighbours and the extrapolated fields (module docstring).
    It lives on the solver as `bnd`, not among the solver's own arrays, so that the re-sort,
    the output and the reductions never see it."""

    def __init__(self, bodies: List, origin, dx0: float, h: float, dim_mode: int, mmask: int,
                 device, var_h: bool = False):
        self.device = device
        self.h = h
        xs, ns, vols, ids = [], [], [], []
        # (body, first index, count) of every body with boundary particles
        self.slices = []
        off = 0
        for k, body in enumerate(bodies):
            if body.wall_model != "particles":
                continue
            o = body.boundary_origin if body.boundary_origin is not None else origin
            smp = sample_boundary(body.mesh, body.points.numpy(), o, dx0, h, dim_mode, device=device)
            xs.append(smp.x)
            ns.append(smp.normal)
            vols.append(smp.volume)
            ids.append(np.full(len(smp.x), k, dtype=np.int32))
            body.num_boundary = len(smp.x)
            self.slices.append((body, off, len(smp.x)))
            off += len(smp.x)
            print(f"warp_sph: mesh body '{body.name}': {len(smp.x)} boundary particles")
        x = np.concatenate(xs) if xs else np.zeros((0, 3))
        self.n = len(x)
        nb = max(self.n, 1)
        self.x_np = x
        self.xb = wp.array(x.astype(np.float32).reshape(-1, 3), dtype=wp.vec3, device=device) if self.n \
            else wp.zeros(1, dtype=wp.vec3, device=device)
        self.nb = wp.array(np.concatenate(ns), dtype=wp.vec3, device=device) if self.n \
            else wp.zeros(1, dtype=wp.vec3, device=device)
        self.Vb = wp.array(np.concatenate(vols).astype(np.float32), dtype=float, device=device) if self.n \
            else wp.zeros(1, dtype=float, device=device)
        self.body = wp.array(np.concatenate(ids), dtype=int, device=device) if self.n \
            else wp.zeros(1, dtype=int, device=device)
        self.vw = wp.zeros(nb, dtype=wp.vec3, device=device)
        self.aw = wp.zeros(nb, dtype=wp.vec3, device=device)
        self.S = wp.zeros(nb, dtype=float, device=device)
        self.sig = wp.zeros(nb, dtype=wp.mat33, device=device)
        self.v = wp.zeros(nb, dtype=wp.vec3, device=device)
        self.rho = wp.zeros(nb, dtype=float, device=device)
        self.fb = wp.zeros(nb, dtype=wp.vec3, device=device)
        # the moving bodies keep their boundary particles in the body frame (module docstring)
        self.moving = [(b, o, c) for (b, o, c) in self.slices if b.is_rigid or b.is_kinematic]
        x0 = x.copy()
        for b, o, c in self.moving:
            x0[o:o + c] -= np.asarray(b.X_cm, dtype=np.float64)
        self.xb0 = wp.array(x0.astype(np.float32).reshape(-1, 3), dtype=wp.vec3, device=device) \
            if self.n else wp.zeros(1, dtype=wp.vec3, device=device)
        self.nb0 = wp.clone(self.nb)
        self._last = {id(b): (np.array(b.V_cm, dtype=np.float64), np.array(b.omega, dtype=np.float64))
                      for b, _, _ in self.moving}
        self.dim_mode = dim_mode

        # built here, and again by `move` after a moving body has moved
        if self.n:
            ext = np.ptp(x, axis=0)
            dims = [min(4096 if dim_mode != 0 else 256,
                        1 << max(4, int(np.ceil(np.log2(2.0 * e / h + 4.0))))) for e in ext]
        else:
            dims = [16, 16, 16]
        if dim_mode != 0:
            dims[2] = 1
        self.grid = wp.HashGrid(dim_x=dims[0], dim_y=dims[1], dim_z=dims[2], device=device)
        self.grid.build(points=self.xb, radius=h)

        C = dict(DIM=dim_mode, MMASK=mmask, VARH=int(var_h))
        self.count_kernel = _make_bnd_count_kernel(C)
        self.fill_kernel = _make_bnd_fill_kernel(C)
        self.extrapolate_kernel = _make_extrapolate_kernel(C)
        self.bcnt = None
        self.bstart = None
        self.bnbr = wp.empty((1, NB_ROW), dtype=int, device=device)
        self._h_dummy = wp.zeros(1, dtype=float, device=device)
        self.meshes = [b.mesh for b in bodies if b.wall_model == "particles"]
        # [0] particles found behind a surface, summed over the steps; [1] in the last step
        self.crossed = wp.zeros(2, dtype=int, device=device)

    def args(self) -> BndArgs:
        """The struct the neighbour passes read (solid_step.BndArgs)."""
        a = BndArgs()
        a.bstart = self.bstart if self.bstart is not None else wp.zeros(1, dtype=wp.int64, device=self.device)
        a.bnbr = self.bnbr
        a.xb = self.xb
        a.Vb = self.Vb
        a.vb = self.v
        a.sigb = self.sig
        a.rhob = self.rho
        a.vwb = self.vw
        a.grid = self.grid.id
        a.fb = self.fb
        return a

    def reaction(self):
        """Add the force of the material on the boundary particles of each moving body, summed
        by the force pass into fb, and its torque about X_cm, to the body's body_f and body_tau."""
        for b, o, c in self.moving:
            wp.launch(_reaction_kernel, dim=c, device=self.device,
                      inputs=[self.fb, self.xb, o, wp.vec3(*b.X_cm), self.dim_mode, b.body_f,
                              b.body_tau])

    def move(self, dt: float):
        """Place the boundary particles of the moving bodies at their bodies' new pose, with
        the wall velocity and acceleration, and rebuild the hash grid (module docstring)."""
        if not self.moving:
            return
        for b, o, c in self.moving:
            V = np.array(b.V_cm, dtype=np.float64)
            w = np.array(b.omega, dtype=np.float64)
            V0, w0 = self._last[id(b)]
            A = (V - V0) / dt
            al = (w - w0) / dt
            self._last[id(b)] = (V, w)
            q = b.q if b.is_rigid else np.array([0.0, 0.0, 0.0, 1.0])
            wp.launch(_transform_kernel, dim=c, device=self.device,
                      inputs=[self.xb0, self.nb0, o, wp.vec3(*b.X_cm), wp.quat(*q), wp.vec3(*V),
                              wp.vec3(*w), wp.vec3(*A), wp.vec3(*al), self.xb, self.nb, self.vw,
                              self.aw])
        self.grid.build(points=self.xb, radius=self.h)

    def count_crossings(self, x: wp.array, m: wp.array):
        """Count the particles that lie behind a surface with boundary particles. Nothing
        pushes them back but the pressure of the boundary, which acts only within h of it
        (plan 3.6: the count decides whether a backstop is needed)."""
        wp.launch(_zero_last_kernel, dim=1, device=self.device, inputs=[self.crossed])
        for mesh in self.meshes:
            wp.launch(_crossing_kernel, dim=x.shape[0], device=self.device,
                      inputs=[mesh.id, x, m, self.h, self.crossed])

    def crossings(self):
        """(particle-steps behind a surface over the run, particles behind it now)."""
        c = self.crossed.numpy()
        return int(c[0]), int(c[1])

    def build_lists(self, x: wp.array, h_p: Optional[wp.array] = None):
        """The material's list of boundary neighbours for the positions x (CSR), with the
        material's smoothing lengths h_p, which the kernels read only when var_h was set."""
        N = x.shape[0]
        if h_p is None:
            h_p = self._h_dummy
        dev = self.device
        if self.bcnt is None or self.bcnt.shape[0] != N:
            self.bcnt = wp.zeros(N + 1, dtype=wp.int64, device=dev)
            self.bstart = wp.zeros(N + 1, dtype=wp.int64, device=dev)
        wp.launch(self.count_kernel, dim=N, device=dev,
                  inputs=[self.grid.id, x, self.xb, self.h, h_p, self.bcnt])
        wp.utils.array_scan(self.bcnt, self.bstart, inclusive=False)
        n_ent = int(self.bstart[N:].numpy()[0]) if N else 0
        # the row-major entry array, as in solid_step: rows of NB_ROW entries, no cap below
        # the 2^31 rows Warp allows
        if n_ent >= self.bnbr.shape[0] * NB_ROW:
            rows = int(1.25 * n_ent) // NB_ROW + 1
            if rows >= (1 << 31):
                raise ValueError(f"{n_ent} boundary entries: beyond the 2^51 entries the "
                                 "row-major list holds; this deck is beyond the solver")
            self.bnbr = wp.empty((rows, NB_ROW), dtype=int, device=dev)
        wp.launch(self.fill_kernel, dim=N, device=dev,
                  inputs=[self.grid.id, x, self.xb, self.h, h_p, self.bstart, self.bnbr])
        return n_ent

    def extrapolate(self, grid_id, x, v, V, m, s, p, q_visc, damage_t, mat_id, cm, off_dmg,
                    gravity, r_min: float):
        """The fields of the boundary particles, from the material state and its hash grid,
        which must have been built on x.  cm is the material table, off_dmg the first column of
        its damage slice (constitutive/registry.py: material_table)."""
        if self.n == 0:
            return
        wp.launch(self.extrapolate_kernel, dim=self.n, device=self.device,
                  inputs=[grid_id, x, v, V, m, s, p, q_visc, damage_t, mat_id, cm, off_dmg, self.xb,
                          self.nb, self.vw, self.aw, gravity, self.h, r_min,
                          self.S, self.sig, self.v, self.rho])
