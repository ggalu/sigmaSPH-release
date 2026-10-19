# -*- coding: utf-8 -*-
"""
Verification: boundary particles sampled behind a triangle mesh (warp_sph.mesh_boundary),
stages 1 to 5 of reports/PLAN_mesh_wall_boundary_2026-10-18.md. Items 1 to 4 below are stage 1;
item 5 is stage 2; item 6 is stage 3; item 7 is stage 4; item 8 is stage 5.

The question.  A wall made of boundary particles has to give the particles in front of it the
kernel support they would have inside an unbounded body, so that the wall does not read as a
free surface (reports/wall_contact_line_2026-10-18.md). Before the solver uses the particles,
this module asks whether the sampler puts them where that support requires, for a material
lattice at rest:

1. Box faces half a spacing off the material's rows (2D and 3D).  The boundary sites must be
   exactly the lattice sites, outside the material, that lie within h of a material particle,
   with no site missing and none extra. Then, at the rows on a face, at a corner and in the
   interior, the Shepard sum Sum_j V_j W_ij, the kernel-gradient residual |h Sum_j V_j grad W_ij|
   and lambda, the smallest eigenvalue of the moment matrix E = Sum_j V_j (x_j - x_i) (x) grad W_ij,
   must take their interior values. The residual is the instrument, because under a uniform
   stress sigma the stress divergence is (2/rho) sigma Sum_j V_j grad W_ij, so the residual is
   the spurious acceleration in units of p/(2 rho h) (CODE_DESCRIPTION 6.1). The same lattice
   without the boundary particles is the control: it shows that the instrument sees the wall.
2. Normals and distances.  On the flat of a face the normal is the face normal towards the
   material and the distance is (k + 1/2) dx0; behind a corner the normal points from the site
   to the corner.
3. Curved faces (the 2D basin of verification_mesh_sloshing, a sphere of radius 0.075 m in 3D).
   With the material on every lattice site in front of the surface, the support is complete to
   round-off, as on the box. With the material laid dx0/2 clear of the surface, which is what the
   penalty contact asks of a deck (CODE_DESCRIPTION 4.6), the band between holds about half a
   row of empty sites on a curved face, and the residual at the first row is of the size it has
   with no wall at all. The test records both, and asserts the second as the known behaviour,
   so that a deck with boundary particles is laid up to the surface.
4. Axisymmetry.  Only sites at y > 0 are sampled, each with the ring volume dx0^2 y.

5. The extrapolation and the list (stage 2, reports/mesh_boundary_stage2_2026-10-18.md).  One
   launch of BoundaryParticles.extrapolate on a prescribed state: a hydrostatic pressure, for
   which Adami's correction makes the boundary pressure exact (the same launch with gravity off is
   the control); a shear stress, whose sign the reflection across the floor changes; a tension,
   whose normal part the wall drops; a uniform velocity, which the wall reflects (free slip); and
   the hydrostatic column in axisymmetry, through the axis images. The material's list of boundary
   neighbours is compared with brute force within 0.9 h, with the axis images.

6. The wall in the step (stage 3, reports/mesh_boundary_stage3_2026-10-18.md).  Water filling a
   mesh box stays at rest with boundary particles, where the penalty contact (the control) sets it
   in motion; and the elastic block of test_verif_walls rebounds from a floor of boundary
   particles as it does from its mirror image under the frictionless body gate.

7. Moving bodies (stage 4, reports/mesh_boundary_stage4_2026-10-18.md).  A kinematic piston
   with boundary particles pushes a block of water: its boundary particles move with it and
   carry its velocity, the momentum the water gains equals the impulse of the reaction summed
   on the piston, and the work of its drive (W_tool) closes the energy balance. A rigid block of
   half the density of water floats at Archimedes' draft (verification_floating_cube).

8. Solids (stage 5, reports/mesh_boundary_stage5_2026-10-18.md).  An elastic block compressed
   between frictionless plates takes a homogeneous state: no lateral stress, straight sides, and
   the axial stress of the material law alone. A plane-strain block is compressed against a
   symmetry plane by a kinematic plate with boundary particles, so that the plate's end can be
   compared with the exact frictionless wall of the symmetry plane; an axisymmetric cylinder is
   compressed between a static floor and a kinematic plate, both with boundary particles.

The sums of items 1 to 4 are formed here with SciPy over the sampled positions and the Wendland C2 kernel, not
by the solver's neighbour passes, which do not see boundary particles yet (stage 2 of the plan).

What it does not establish: anything about a disordered or moving lattice. On a curved face the
boundary is a staircase of lattice sites, so a fluid that has moved off the lattice meets a wall
whose position is known only to within about dx0/2; what that does to a flow along the wall is
for stage 3 to measure.
"""
import os
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testkit  # noqa: E402,F401  (puts src on the path)
import warp as wp  # noqa: E402
from warp_sph.geometry import lattice_points  # noqa: E402
from warp_sph.mesh_boundary import sample_boundary  # noqa: E402
from warp_sph.mesh_contact import MeshBody  # noqa: E402
from warp_sph.solid_step import NB_MASK, NB_SHIFT  # noqa: E402
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

DX0 = 0.02


@wp.kernel
def _sdist_kernel(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), dmax: float,
                  out: wp.array(dtype=float)):
    t = wp.tid()
    out[t] = dmax
    q = wp.mesh_query_point_sign_normal(mesh, x[t], dmax)
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        out[t] = q.sign * wp.length(cp - x[t])


def _sdist(body, x, dmax=1.0):
    """Signed distance to the mesh, positive in front of the surface (the material side)."""
    xa = wp.array(x.astype(np.float32), dtype=wp.vec3)
    out = wp.zeros(len(x), dtype=float)
    wp.launch(_sdist_kernel, dim=len(x), inputs=[body.mesh.id, xa, dmax, out])
    return out.numpy()


def _support(xm, xb, h, dim3):
    """Shepard sum, |h Sum V grad W| and lambda at each material site, over material and
    boundary sites of volume dx0^d."""
    X = np.concatenate([xm, xb])
    V = DX0 ** 3 if dim3 else DX0 ** 2
    alpha = 21.0 / (2.0 * np.pi * h ** 3) if dim3 else 7.0 / (np.pi * h ** 2)
    k = 3 if dim3 else 2
    tree = cKDTree(X)
    S = np.zeros(len(xm))
    R = np.zeros(len(xm))
    lam = np.zeros(len(xm))
    for i, nb in enumerate(tree.query_ball_point(xm, h)):
        r = xm[i] - X[nb]
        d = np.linalg.norm(r, axis=1)
        q = d / h
        W = alpha * (1.0 - q) ** 4 * (4.0 * q + 1.0)
        f = np.where(d > 1e-12, -(20.0 * alpha / h) * q * (1.0 - q) ** 3 / np.maximum(d, 1e-30), 0.0)
        g = f[:, None] * r
        S[i] = V * W.sum()
        R[i] = h * V * np.linalg.norm(g.sum(axis=0))
        E = V * np.einsum('ka,kb->ab', -r, g)
        lam[i] = np.linalg.eigvalsh(0.5 * (E + E.T)[:k, :k]).min()
    return S, R, lam


def _box_body(lo, hi):
    spec = {"name": "tank", "type": "static",
            "geometry": {"primitive": "box", "min": list(lo), "max": list(hi), "inward": True}}
    return MeshBody(spec, wp.get_device())


class TestBox2D(unittest.TestCase):
    """A plane-strain block in an inward box whose faces stand dx0/2 off its rows."""

    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.lower = np.array([0.0, 0.0, 0.0])
        cls.size = np.array([0.4, 0.3, DX0])
        cls.xm = lattice_points(cls.lower, cls.size, DX0, 3).astype(np.float64)
        lo = cls.lower - DX0 / 2
        hi = cls.lower + cls.size - DX0 / 2
        # the top stands 0.2 above the block, beyond h: the block's top is a free surface
        cls.body = _box_body((lo[0], lo[1], -1.0), (hi[0], hi[1] + 0.2, 1.0))
        cls.cases = {}
        for hf in (2, 3):
            h = hf * DX0
            s = sample_boundary(cls.body.mesh, cls.body.points.numpy(), cls.lower, DX0, h, 1)
            cls.cases[hf] = (h, s)

    def test_sites_are_the_missing_lattice(self):
        x0, y0 = self.lower[0], self.lower[1]
        nx = 20
        for hf, (h, s) in self.cases.items():
            # every lattice site behind a face (left, right or below the block; the box reaches
            # 10 rows above it) that lies within h of a material site
            # integer site indices, so that float32 and float64 positions compare equal
            ii, jj = np.meshgrid(np.arange(-6, nx + 6), np.arange(-6, 30), indexing="ij")
            sites = np.stack([ii.ravel(), jj.ravel()], axis=1)
            big = np.zeros((len(sites), 3))
            big[:, 0] = x0 + sites[:, 0] * DX0
            big[:, 1] = y0 + sites[:, 1] * DX0
            behind = (sites[:, 0] < 0) | (sites[:, 0] >= nx) | (sites[:, 1] < 0)
            d, _ = cKDTree(self.xm).query(big)
            want = set(map(tuple, sites[behind & (d < h - 1e-9)]))
            gi = np.rint((s.x[:, :2] - self.lower[:2]) / DX0).astype(int)
            np.testing.assert_allclose(s.x[:, :2], self.lower[:2] + gi * DX0, atol=1e-12)
            got = set(map(tuple, gi))
            self.assertEqual(len(got), len(gi), "duplicate boundary sites")
            self.assertEqual(want - got, set(), f"h = {hf} dx0: lattice sites missing from the boundary")
            # a site beyond these is allowed only where no material site sees it
            extra = np.array([p for p in got if p not in want], dtype=float).reshape(-1, 2)
            if len(extra):
                xe = np.zeros((len(extra), 3))
                xe[:, :2] = self.lower[:2] + extra * DX0
                dmin, _ = cKDTree(self.xm).query(xe)
                self.assertTrue(np.all(dmin >= h - 1e-9), f"h = {hf} dx0: extra sites within h")
            print(f"  2D box h = {hf} dx0: {len(got)} boundary sites, {len(want)} within h of the "
                  f"material, {len(extra)} beyond")

    def test_support_at_the_face_and_corner(self):
        x, y = self.xm[:, 0], self.xm[:, 1]
        floor = (y < 1e-9) & (x > 0.1) & (x < 0.3)
        wall = (x < 1e-9) & (y > 0.1) & (y < 0.2)
        corner = (x < 1e-9) & (y < 1e-9)
        inner = (x > 0.15) & (x < 0.25) & (y > 0.12) & (y < 0.18)
        for hf, (h, s) in self.cases.items():
            S, R, lam = _support(self.xm, s.x, h, False)
            for name, sel in (("floor", floor), ("wall", wall), ("corner", corner)):
                print(f"  2D box h = {hf} dx0, {name}: Shepard {S[sel].mean():.6f} "
                      f"(interior {S[inner].mean():.6f}), residual {R[sel].max():.1e}, "
                      f"lambda {lam[sel].min():.4f} (interior {lam[inner].min():.4f})")
                self.assertAlmostEqual(S[sel].min(), S[inner].mean(), delta=1e-6)
                self.assertAlmostEqual(S[sel].max(), S[inner].mean(), delta=1e-6)
                self.assertLess(R[sel].max(), 1e-5)
                self.assertAlmostEqual(lam[sel].min(), lam[inner].min(), delta=1e-6)
            # the control: the same lattice without the boundary
            S0, R0, lam0 = _support(self.xm, np.zeros((0, 3)), h, False)
            print(f"  control (no boundary) h = {hf} dx0, floor: residual {R0[floor].mean():.3f}, "
                  f"lambda {lam0[floor].mean():.3f}")
            self.assertGreater(R0[floor].mean(), 0.5)
            self.assertLess(lam0[floor].mean(), 0.6)
        h3 = self.cases[3][0]
        self.assertEqual(round(h3 / DX0), 3)
        S, R, lam = _support(self.xm, self.cases[3][1].x, h3, False)
        # CODE_DESCRIPTION 6.1: lambda 0.9974 at h = 3 dx0, in the interior and with images
        self.assertAlmostEqual(lam[inner].min(), 0.9974, delta=5e-5)

    def test_normals_and_distances(self):
        h, s = self.cases[3]
        x, y = s.x[:, 0], s.x[:, 1]
        below = (y < 0) & (x > 0) & (x < 0.38)
        np.testing.assert_allclose(s.normal[below], np.tile([0.0, 1.0, 0.0], (below.sum(), 1)), atol=1e-6)
        k = s.dist[below] / DX0 - 0.5
        np.testing.assert_allclose(k, np.rint(k), atol=1e-4)
        left = (x < 0) & (y > 0) & (y < 0.28)
        np.testing.assert_allclose(s.normal[left], np.tile([1.0, 0.0, 0.0], (left.sum(), 1)), atol=1e-6)
        # behind the corner the normal points at the corner, here at 45 degrees on the diagonal
        diag = (np.abs(x - y) < 1e-9) & (x < 0)
        self.assertGreater(diag.sum(), 0)
        np.testing.assert_allclose(s.normal[diag][:, :2], np.tile([2 ** -0.5, 2 ** -0.5], (diag.sum(), 1)),
                                   atol=1e-6)
        self.assertTrue(np.all(np.abs(np.linalg.norm(s.normal, axis=1) - 1.0) < 1e-6))
        self.assertTrue(np.all(s.x[:, 2] == self.lower[2]))
        np.testing.assert_allclose(s.volume, DX0 ** 2)


class TestBox3D(unittest.TestCase):
    """A 3D block in an inward box, faces dx0/2 off its rows, h = 3 dx0: faces, edges, corners."""

    def test_support(self):
        wp.init()
        lower = np.array([0.0, 0.0, 0.0])
        size = np.array([10, 8, 8]) * DX0
        xm = lattice_points(lower, size, DX0, 3).astype(np.float64)
        body = _box_body(lower - DX0 / 2, lower + size - DX0 / 2)
        h = 3 * DX0
        s = sample_boundary(body.mesh, body.points.numpy(), lower, DX0, h, 0)
        S, R, lam = _support(xm, s.x, h, True)
        # the reference: a site of an unbounded lattice, with its neighbours as the other sites
        g = np.arange(-4, 5) * DX0
        nbr = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
        nbr = nbr[np.linalg.norm(nbr, axis=1) > 0]
        Sr, Rr, lamr = _support(np.zeros((1, 3)), nbr, h, True)
        print(f"  3D box h = 3 dx0: {len(s.x)} boundary sites; Shepard [{S.min():.6f}, {S.max():.6f}] "
              f"(unbounded {Sr[0]:.6f}), residual {R.max():.1e}, lambda {lam.min():.4f} "
              f"(unbounded {lamr[0]:.4f})")
        self.assertLess(np.abs(S - Sr[0]).max(), 1e-6)
        self.assertLess(R.max(), 1e-5)
        self.assertLess(np.abs(lam - lamr[0]).max(), 1e-6)
        np.testing.assert_allclose(s.volume, DX0 ** 3)


class TestCurved(unittest.TestCase):
    """The 2D basin and a 3D sphere: complete with the material up to the surface, a half-row
    gap with the material laid dx0/2 clear."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def _check(self, name, body, xl, origin, h, dim_mode, keep):
        dim3 = dim_mode == 0
        s = sample_boundary(body.mesh, body.points.numpy(), origin, DX0, h, dim_mode)
        d = _sdist(body, xl)
        out = {}
        for label, sel_m in (("up to the surface", d > 0), ("dx0/2 clear", d >= DX0 / 2 - 1e-6)):
            xm = xl[sel_m & keep]
            dm = _sdist(body, xm)
            first = dm < (DX0 if label == "up to the surface" else 1.5 * DX0)
            if dim_mode != 0:
                first &= xm[:, 1] < 0.6 - h        # below the free surface of the basin's layer
            S, R, lam = _support(xm, s.x, h, dim3)
            out[label] = (R[first], lam[first])
            print(f"  {name}, h = {round(h / DX0)} dx0, material {label}: {first.sum()} sites in "
                  f"the first row, residual median {np.median(R[first]):.1e} max {R[first].max():.1e}, "
                  f"lambda min {lam[first].min():.4f}")
        return out

    def test_basin_2d(self):
        spec = {"name": "basin", "type": "static",
                "geometry": {"primitive": "basin", "radius": 1.0, "center": [0, 1, 0], "z_min": -0.1,
                             "z_max": 0.1, "wall_height": 0.6, "num_segments": 64, "inward": True}}
        body = MeshBody(spec, wp.get_device())
        origin = np.array([-0.6, 0.22, -0.01])     # the water block's start in the deck
        base = np.array([-1.1, -0.1, -0.01])
        xl = lattice_points(base, np.array([2.2, 0.9, 0.02]), DX0, 3).astype(np.float64)
        xl = xl + (origin - base) % DX0
        out = self._check("2D basin", body, xl, origin, 3 * DX0, 1, xl[:, 1] < 0.6)
        R, lam = out["up to the surface"]
        self.assertLess(R.max(), 1e-5)
        self.assertGreater(lam.min(), 0.997)
        R, lam = out["dx0/2 clear"]
        self.assertGreater(np.median(R), 0.3)

    def test_sphere_3d(self):
        spec = {"name": "ball", "type": "static",
                "geometry": {"primitive": "sphere", "radius": 0.075, "center": [0, 0, 0]}}
        body = MeshBody(spec, wp.get_device())
        xl = lattice_points(np.array([-0.17] * 3), np.array([0.34] * 3), DX0, 3).astype(np.float64)
        keep = np.ones(len(xl), dtype=bool)
        out = self._check("3D sphere", body, xl, xl[0], 3 * DX0, 0, keep)
        R, lam = out["up to the surface"]
        self.assertLess(R.max(), 1e-5)
        self.assertGreater(lam.min(), 0.997)
        R, lam = out["dx0/2 clear"]
        self.assertGreater(np.median(R), 0.3)


class TestAxisymmetric(unittest.TestCase):

    def test_half_plane_and_ring_volume(self):
        wp.init()
        body = _box_body((-DX0 / 2, -1.0, -1.0), (0.2 - DX0 / 2, 0.2 - DX0 / 2, 1.0))
        origin = np.array([0.0, DX0 / 2, 0.0])
        s = sample_boundary(body.mesh, body.points.numpy(), origin, DX0, 3 * DX0, 2)
        self.assertGreater(len(s.x), 0)
        self.assertGreater(s.x[:, 1].min(), 0.0)
        self.assertAlmostEqual(s.x[:, 1].min(), DX0 / 2, delta=1e-12)
        np.testing.assert_allclose(s.volume, DX0 ** 2 * s.x[:, 1])


RHO0 = 1000.0
G = 9.81


def _tank_solver(dim_mode=1, lower=(0.0, 0.0, 0.0), size=(0.4, 0.3, DX0), gravity=(0.0, -G, 0.0),
                 box=None):
    """A Tait water block at rest in a static inward box with wallModel "particles", faces dx0/2
    off its rows, the top 0.2 above it."""
    lower = np.asarray(lower, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    sd = make_scene_data(lower=tuple(lower), size=tuple(size), dx0=DX0, dim_mode=dim_mode,
                         is_solid=False, density0=RHO0, eos_type="tait", c0=20.0,
                         kernel_correction=False)
    sd.gravity = np.array(gravity, dtype=np.float32)
    lo = lower - DX0 / 2
    hi = lower + size - DX0 / 2
    if box is None:
        box = ([lo[0], lo[1], -1.0 if dim_mode else lo[2]],
               [hi[0], hi[1] + 0.2, 1.0 if dim_mode else hi[2]])
    sd.mesh_bodies = [{"name": "tank", "type": "static", "wallModel": "particles",
                       "geometry": {"primitive": "box", "min": list(box[0]), "max": list(box[1]),
                                    "inward": True}}]
    return WarpSPHSolver(sd)


def _extrapolate(s):
    s.grid.build(points=s.x, radius=s.h)
    s.bnd.extrapolate(s.grid.id, s.x, s.v, s.V, s.m, s.s, s.p, s.q_visc, s.damage_t, s.mat_ids,
                      s.matc, s.gravity, s.axi_r_min)
    return s.bnd.S.numpy()[:s.bnd.n], s.bnd.sig.numpy()[:s.bnd.n], s.bnd.v.numpy()[:s.bnd.n]


class TestStage2Extrapolation(unittest.TestCase):
    """Stage 2: the boundary particles' fields from the material's, on one launch of the pass."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_hydrostatic_pressure(self):
        """A hydrostatic pressure p = rho0 g (H - y) and zero deviator: with Adami's correction
        the extrapolated pressure is rho0 g (H - y_b) at every boundary particle below H that
        sees material, the floor's as well as the side walls'. Without the correction it would be
        the pressure at the weighted mean height of the material it sees."""
        s = _tank_solver()
        y = s.x.numpy()[:, 1].astype(np.float64)
        H = y.max() + DX0
        s.p.assign((RHO0 * G * (H - y)).astype(np.float32))
        S, sig, vb = _extrapolate(s)
        xb = s.bnd.x_np
        # above H the exact pressure is a tension, which the wall drops (the next test)
        seen = (S > 0) & (xb[:, 1] < H)
        p_exact = RHO0 * G * (H - xb[seen, 1])
        p_b = -sig[seen, 0, 0]
        err = np.abs(p_b - p_exact) / (RHO0 * G * H)
        print(f"  hydrostatic: {seen.sum()} of {s.bnd.n} boundary particles see material; "
              f"|p_b - rho g (H - y_b)| / (rho g H) at most {err.max():.1e}")
        self.assertGreater(seen.sum(), 100)
        self.assertLess(err.max(), 1e-5)
        np.testing.assert_allclose(sig[seen, 1, 1], sig[seen, 0, 0], rtol=0, atol=1e-6 * RHO0 * G * H)
        self.assertLess(np.abs(sig[seen, 0, 1]).max(), 1e-6 * RHO0 * G * H)
        np.testing.assert_allclose(vb[seen], 0.0, atol=1e-7)
        # the control: the Shepard average alone is short of the floor's pressure
        floor = seen & (xb[:, 1] < 0) & (xb[:, 0] > 0.1) & (xb[:, 0] < 0.3)
        s.gravity = wp.vec3(0.0, 0.0, 0.0)
        S0, sig0, _ = _extrapolate(s)
        short = (RHO0 * G * (H - xb[floor, 1]) + sig0[floor, 0, 0]) / (RHO0 * G * DX0)
        print(f"  control without the correction: the floor's pressure is short by "
              f"{short.min():.2f} to {short.max():.2f} rho g dx0")
        self.assertGreater(short.min(), 0.5)

    def test_shear_reflected_and_tension_dropped(self):
        """A uniform stress with a shear part: behind the floor (n = e_y) sigma_b = M sigma M
        changes the sign of sigma_xy and keeps the normal stresses; in tension along n the
        normal part is dropped, so that the wall cannot pull."""
        s = _tank_solver(gravity=(0.0, 0.0, 0.0))
        N = s.num_particles
        sxy = 3.0e3
        dev = np.zeros((N, 3, 3), dtype=np.float32)
        dev[:, 0, 1] = dev[:, 1, 0] = sxy
        s.s.assign(dev)
        s.p.assign(np.full(N, 2.0e4, dtype=np.float32))
        S, sig, _ = _extrapolate(s)
        xb = s.bnd.x_np
        floor = (S > 0) & (xb[:, 1] < 0) & (xb[:, 0] > 0.1) & (xb[:, 0] < 0.3)
        np.testing.assert_allclose(sig[floor, 0, 1], -sxy, rtol=1e-5)
        np.testing.assert_allclose(sig[floor, 1, 1], -2.0e4, rtol=1e-5)
        np.testing.assert_allclose(sig[floor, 0, 0], -2.0e4, rtol=1e-5)
        s.p.assign(np.full(N, -2.0e4, dtype=np.float32))
        S, sig, _ = _extrapolate(s)
        np.testing.assert_allclose(sig[floor, 1, 1], 0.0, atol=1e-2)
        np.testing.assert_allclose(sig[floor, 0, 0], 2.0e4, rtol=1e-5)

    def test_free_slip_velocity(self):
        """A uniform velocity (u, w) towards the floor: behind the floor v_b = (u, -w)."""
        s = _tank_solver(gravity=(0.0, 0.0, 0.0))
        s.v.assign(np.tile(np.array([0.3, -0.2, 0.0], dtype=np.float32), (s.num_particles, 1)))
        S, _, vb = _extrapolate(s)
        xb = s.bnd.x_np
        floor = (S > 0) & (xb[:, 1] < 0) & (xb[:, 0] > 0.1) & (xb[:, 0] < 0.3)
        np.testing.assert_allclose(vb[floor], np.tile([0.3, 0.2, 0.0], (floor.sum(), 1)), atol=1e-6)


class TestStage2List(unittest.TestCase):
    """Stage 2: the material's list of boundary neighbours against brute force."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def _check(self, s, codes):
        n_ent = s.bnd.build_lists(s.x)
        x = s.x.numpy().astype(np.float64)
        xb = s.bnd.xb.numpy().astype(np.float64)
        bst = s.bnd.bstart.numpy()
        e = s.bnd.bnbr.numpy()[:n_ent].astype(np.int64)
        got = set()
        for i in range(len(x)):
            for k in e[bst[i]:bst[i + 1]]:
                got.add((i, int(k & NB_MASK), int((k >> NB_SHIFT) & 3)))
        self.assertEqual(len(got), n_ent, "an entry listed twice")
        want = set()
        tree = cKDTree(xb)
        cut = 0.9 * s.h
        for c in codes:
            xr = x.copy()
            if c & 1:
                xr[:, 1] = -xr[:, 1]
            if c & 2:
                xr[:, 2] = -xr[:, 2]
            for i, nb in enumerate(tree.query_ball_point(xr, cut)):
                for b in nb:
                    want.add((i, b, c))
        near = {g for g in got
                if np.linalg.norm(x[g[0]] - xb[g[1]] * np.array([1, -1 if g[2] & 1 else 1,
                                                                 -1 if g[2] & 2 else 1])) < cut}
        self.assertEqual(want - near, set(), "boundary neighbours missing from the list")
        self.assertEqual(near - want, set(), "entries that brute force does not find")
        return n_ent

    def test_plane_strain(self):
        s = _tank_solver()
        n = self._check(s, (0,))
        print(f"  plane strain: {n} boundary entries, as brute force finds them within 0.9 h")

    def test_axisymmetric_images(self):
        """An axisymmetric column on a floor normal to the axis (x = const), with the axis
        images of the boundary particles near y = 0."""
        s = _tank_solver(dim_mode=2, lower=(0.0, DX0 / 2, 0.0), size=(0.2, 0.2, DX0),
                         gravity=(-G, 0.0, 0.0),
                         box=([-DX0 / 2, -1.0, -1.0], [0.4, 0.2, 1.0]))
        n = self._check(s, (0, 1))
        print(f"  axisymmetry: {n} boundary entries with the axis images")
        # the hydrostatic pressure along x, through the axis images of the material
        xx = s.x.numpy()[:, 0].astype(np.float64)
        H = xx.max() + DX0
        s.p.assign((RHO0 * G * (H - xx)).astype(np.float32))
        S, sig, _ = _extrapolate(s)
        xb = s.bnd.x_np
        seen = S > 0
        err = np.abs(-sig[seen, 0, 0] - RHO0 * G * (H - xb[seen, 0])) / (RHO0 * G * H)
        print(f"  axisymmetric hydrostatic: at most {err.max():.1e}")
        self.assertLess(err.max(), 1e-5)


def _block(model=None, twin=False, cfl=0.3):
    """The elastic block of test_verif_walls (0.2 x 0.1 m, E = 1e7 Pa, sub-stepped hourglass
    damper alpha 0.5, Monaghan's viscosity 1, 2), thrown at 1 m/s at a floor face 1.5 dx0
    below its bottom row. With model, the floor is a static mesh box with that wallModel; with
    twin, the floor is replaced by the block's mirror image across the face, thrown at it at
    1 m/s, as a second body under Contact.bodies "frictionless": by symmetry the plane between
    them is a frictionless wall that does not pull."""
    dx0 = 0.01
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.2, 0.1, 0.5 * dx0), dx0=dx0,
                         dim_mode=1, E=1.0e7, nu=0.3, kernel_correction=False, hourglass_alpha=0.5)
    n = sd.num_particles
    floor = float(sd.positions[:, 1].min()) - 1.5 * dx0
    sd.velocities[:, 1] = -1.0
    if twin:
        img = sd.positions.copy()
        img[:, 1] = 2 * floor - img[:, 1]
        vi = sd.velocities.copy()
        vi[:, 1] = 1.0
        sd.positions = np.concatenate([sd.positions, img]).astype(np.float32)
        sd.velocities = np.concatenate([sd.velocities, vi]).astype(np.float32)
        for k in ("masses", "volumes", "densities", "mat_ids", "colors"):
            a = getattr(sd, k)
            setattr(sd, k, np.concatenate([a, a]))
        sd.object_ids = np.concatenate([np.zeros(n, np.int32), np.ones(n, np.int32)])
        sd.body_ids = sd.object_ids.copy()
        sd.contact_bodies = "frictionless"
        sd.num_particles = 2 * n
        sd.domain_start = np.array([-0.1, -0.6, sd.domain_start[2]])
    else:
        sd.mesh_bodies = [{"name": "floor", "type": "static", "wallModel": model,
                           "geometry": {"primitive": "box", "min": [-1.0, floor - 0.5, -1.0],
                                        "max": [1.0, floor, 1.0]}}]
    sd.domain_end = np.array([0.6, 0.6, sd.domain_end[2]])
    sd.hg_sts_mode = "subcycle"
    sd.av_alpha, sd.av_beta = 1.0, 2.0
    sd.cfl = cfl
    s = WarpSPHSolver(sd)
    E0 = sum(s.energy_terms()["stores"].values())
    vy = {}
    for t_mark in (0.010, 0.015):
        while s.time < t_mark:
            s.step()
        v = s.v.numpy()[:, 1]
        y = s.x.numpy()[:, 1]
        vy[t_mark] = float(v[y > floor].mean())
    E1 = sum(s.energy_terms()["stores"].values())
    return s, vy, (E1 - E0) / E0


class TestStage3(unittest.TestCase):
    """Stage 3 (reports/mesh_boundary_stage3_2026-10-18.md): the boundary particles in the
    neighbour passes, in place of the penalty contact."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def _rest(self, model):
        lower = np.array([0.0, 0.0, 0.0])
        size = np.array([0.4, 0.3, DX0])
        sd = make_scene_data(lower=tuple(lower), size=tuple(size), dx0=DX0, dim_mode=1,
                             is_solid=False, density0=RHO0, eos_type="tait", c0=20.0,
                             kernel_correction=False, viscosity=0.01)
        sd.gravity = np.array([0.0, -G, 0.0], dtype=np.float32)
        lo = lower - DX0 / 2
        hi = lower + size - DX0 / 2
        sd.mesh_bodies = [{"name": "tank", "type": "static", "wallModel": model,
                           "geometry": {"primitive": "box", "min": [lo[0], lo[1], -1.0],
                                        "max": [hi[0], hi[1] + 0.2, 1.0], "inward": True}}]
        s = WarpSPHSolver(sd)
        e0 = s.energy_terms()["stores"]
        while s.time < 1.0:
            s.step()
        e1 = s.energy_terms()["stores"]
        vmax = float(np.linalg.norm(s.v.numpy(), axis=1).max())
        return s, vmax, e0, e1

    def test_water_at_rest(self):
        """Water filling a mesh box (Tait, c0 = 20 m/s, 20 x 15 rows, from rest at rho0) for
        1 s at CFL 0.3: with boundary particles it stays at rest (the largest speed 0.010 m/s
        on 2026-10-18) and no particle crosses a face; with the penalty contact, the control,
        the same water reaches 0.72 m/s and the leftover is -470 J/m against a potential
        energy change of -9.8 J/m."""
        s, vmax, e0, e1 = self._rest("particles")
        dE = sum(e1.values()) - sum(e0.values())
        dIE = e1["IE internal"] - e0["IE internal"]
        print(f"  water at rest, boundary particles: largest speed {vmax:.4f} m/s, "
              f"crossings {s.bnd.crossings()}, IE {dIE:+.3f} J/m, balance {dE:+.2e} J/m")
        self.assertLess(vmax, 0.03)
        self.assertEqual(s.bnd.crossings()[0], 0)
        self.assertLess(abs(dE), 0.01 * abs(dIE))
        s, vmax_p, _, _ = self._rest("penalty")
        print(f"  control, penalty contact: largest speed {vmax_p:.4f} m/s")
        self.assertGreater(vmax_p, 0.3)

    def test_block_rebound_against_mirror(self):
        """The block of test_verif_walls on a floor of boundary particles against the same
        block meeting its mirror image (the frictionless body gate): the rebound velocity
        agrees within 10%, it is constant once the block has left (the gate of the boundary
        pair force: before it, the block's own tension pulled it back while it was within h),
        and the balance closes. At CFL 0.3 the velocities were 0.231 and 0.220 m/s with the
        gate that projected the pair force onto the pair direction (stage 3), and 0.261 and
        0.246 m/s with the gate of stage 5, which drops a pulling pair and keeps a pushing one
        whole, in both the boundary pairs and the body gate (2026-10-18)."""
        s, vy, dE = _block("particles")
        st, vyt, dEt = _block(twin=True)
        print(f"  block on boundary particles: v_y {vy[0.010]:+.4f} at 10 ms, {vy[0.015]:+.4f} "
              f"at 15 ms, balance {100 * dE:+.4f}% of E0; mirror control: {vyt[0.015]:+.4f}")
        self.assertGreater(vy[0.015], 0.0)
        self.assertLess(abs(vy[0.015] - vyt[0.015]), 0.1 * vyt[0.015])
        self.assertLess(abs(vy[0.015] - vy[0.010]), 1e-3)
        self.assertLess(abs(dE), 1e-3)
        self.assertEqual(s.bnd.crossings()[0], 0)


class TestStage4(unittest.TestCase):
    """Stage 4 (reports/mesh_boundary_stage4_2026-10-18.md): boundary particles on moving
    bodies."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_kinematic_piston(self):
        """A plane-strain block of Tait water (c0 = 20 m/s, 10 x 5 rows, no gravity, open
        domain), pushed by a kinematic box with boundary particles at 0.5 m/s for 0.04 s, one
        spacing of travel. The piston's boundary particles stand at their sampled positions
        plus the travel and carry its velocity; the water's momentum change equals minus the
        impulse summed on the piston, since nothing else acts on the water; and the balance of
        section 7, with W_tool, closes, because the energy rule gives the work of each boundary
        pair to the material against the wall velocity (CODE_DESCRIPTION 4.6). On 2026-10-18 the
        balance closed to 0.9% of W_tool = 2.82 J/m. KE + IE alone rose by 5.30 J/m, because
        the integrator's leftover of the piston's abrupt start (-LW = -2.51 J/m) is as large as
        W_tool at this dt; the penalty piston, the control, has the same leftover (-2.70 J/m) and
        leaves -1.79 J/m of its 1.95 J/m in the uncounted spring energy."""
        sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.2, 0.1, DX0), dx0=DX0, dim_mode=1,
                             is_solid=False, density0=RHO0, eos_type="tait", c0=20.0,
                             kernel_correction=False)
        V = -0.5
        sd.mesh_bodies = [{"name": "piston", "type": "kinematic", "wallModel": "particles",
                           "velocity": [V, 0.0, 0.0],
                           "geometry": {"primitive": "box", "min": [0.19, -0.2, -1.0],
                                        "max": [0.5, 0.3, 1.0]}}]
        s = WarpSPHSolver(sd)
        body = s.mesh_contact_mgr.bodies[0]
        xb0 = s.bnd.xb.numpy()[:s.bnd.n].copy()
        m = s.m.numpy().astype(np.float64)
        P0 = (m[:, None] * s.v.numpy()).sum(axis=0)
        e0 = s.energy_terms()["stores"]
        J = np.zeros(3)
        while s.time < 0.04:
            t0 = s.time
            s.step()
            J += body.last_force * (s.time - t0)
        P1 = (m[:, None] * s.v.numpy()).sum(axis=0)
        e1 = s.energy_terms()["stores"]
        W = body.work
        dKI = (e1["KE kinetic"] + e1["IE internal"]) - (e0["KE kinetic"] + e0["IE internal"])
        dE = sum(e1.values()) - sum(e0.values())
        shift = s.bnd.xb.numpy()[:s.bnd.n] - xb0
        print(f"  piston: travel {body.travel[0]:+.5f}, boundary shift {shift[:, 0].min():+.5f} "
              f"to {shift[:, 0].max():+.5f}; dP_x {P1[0] - P0[0]:+.5e}, impulse {-J[0]:+.5e}; "
              f"W_tool {W:.5e}, d(KE + IE) {dKI:.5e}, balance {dE:+.3e}, crossings {s.bnd.crossings()}")
        self.assertLess(np.abs(shift - body.travel[None, :]).max(), 1e-6)
        self.assertLess(np.abs(s.bnd.vw.numpy()[:s.bnd.n] - [V, 0.0, 0.0]).max(), 1e-6)
        self.assertGreater(W, 0.0)
        self.assertLess(abs((P1[0] - P0[0]) + J[0]), 1e-3 * abs(J[0]))
        self.assertLess(abs(dE), 0.02 * W)
        self.assertEqual(s.bnd.crossings()[0], 0)

    def test_floating_block_draft(self):
        """verification_floating_cube with the block's wall as boundary particles (its lattice
        offset by dx0/2, so that the block's faces stand half a spacing between the sites): the
        draft, from the water level away from the block to the block's bottom, averaged over
        1.5 to 2 s, is within half a spacing (0.01 m) of Archimedes' 0.100 m (the deck is not
        deterministic, TODO item 41). The draft is five spacings, and the level is known only to
        about one: taken from the top particles of the columns |x| > 0.25 (this test) it gave a
        draft of 0.105 m on 2026-10-18, and taken from the volume of the water for a flat surface
        0.087 m, with the walls of "reflect" as boundary particles (stage 6 record of item 49).
        With the reflecting walls, which lifted the water by 1.6 cm, the test's measure gave
        0.0987 m, and the 2% tolerance it then had did not survive their removal."""
        from warp_sph.scene_loader import load_json_scene
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sd = load_json_scene(os.path.join(root, "data", "scenes", "verification_floating_cube.json"))
        dx0 = sd.dx0
        b = sd.raw_config["MeshBodies"][0]
        b["wallModel"] = "particles"
        b["boundaryOrigin"] = [-0.38 + 0.5 * dx0, 0.02 + 0.5 * dx0, -0.01]
        s = WarpSPHSolver(sd)
        body = s.mesh_contact_mgr.bodies[0]
        drafts = []
        nxt = 1.5
        while s.time < 2.0:
            s.step()
            if s.time >= nxt:
                x = s.x.numpy()
                xs = x[np.abs(x[:, 0]) > 0.25]
                cols = np.round(xs[:, 0] / dx0).astype(int)
                level = np.mean([xs[cols == c, 1].max() for c in np.unique(cols)]) + 0.5 * dx0
                drafts.append(level - (float(body.X_cm[1]) - 0.1))
                nxt += 0.05
        d = float(np.mean(drafts))
        print(f"  floating block: draft {d:.4f} m over 1.5-2 s (Archimedes 0.100 m), "
              f"crossings {s.bnd.crossings()}")
        self.assertLess(abs(d - 0.1), 0.01)


def _uniform_compression(dim, lam_a, E, nu, n=4000):
    """The homogeneous state of the solver's material law (linear EOS p = K (rho/rho0 - 1),
    hypoelastic deviator) under the axial stretch lam_a with free lateral faces: in plane strain
    the out-of-plane stretch is 1, in axisymmetry the two lateral stretches are equal. Returns the
    axial stress and the lateral strain, integrated in n steps of the logarithmic axial strain."""
    from scipy.optimize import brentq
    G_ = E / (2 * (1 + nu))
    K = E / (3 * (1 - 2 * nu))
    s = np.zeros(3)
    la = ll = 1.0
    da = np.log(lam_a) / n
    p = 0.0
    for _ in range(n):
        def lateral(dl):
            D = np.array([da, dl, 0.0 if dim == 1 else dl])
            s_new = s + 2 * G_ * (D - D.sum() / 3)
            J = la * np.exp(da) * (ll * np.exp(dl)) ** (1 if dim == 1 else 2)
            return s_new, K * (1 / J - 1)
        dl = brentq(lambda q: lateral(q)[0][1] - lateral(q)[1], -abs(da), 2 * abs(da))
        s, p = lateral(dl)
        la *= np.exp(da)
        ll *= np.exp(dl)
    return s[0] - p, ll - 1.0


def _compress(mode, dx0, strain=0.05, E=1.0e7, nu=0.3, V=0.05):
    """An elastic block (E = 10 MPa, nu = 0.3, 1000 kg/m^3, hourglass alpha 0.5 sub-stepped,
    Monaghan 1, 2) compressed along its axis to `strain` at V = 0.05 m/s, quasi-statically
    (V/c = 4e-4). mode "psym": a 0.1 x 0.1 m plane-strain block compressed along y against the
    symmetry plane y = 0 by a kinematic plate with boundary particles. mode "axi": a cylinder of
    radius 0.05 m and length 0.1 m on the axis y = 0, compressed along x between a static floor
    and a kinematic plate, both with boundary particles. The faces stand half a spacing off the
    rows. Returns the measures of the end state against the homogeneous state."""
    if mode == "psym":
        sd = make_scene_data(lower=(0.0, 0.5 * dx0, 0.0), size=(0.1, 0.1, 0.5 * dx0), dx0=dx0,
                             dim_mode=1, E=E, nu=nu, kernel_correction=False, hourglass_alpha=0.5)
        sd.sym_y = True
        dim, a, l = 1, 1, 0
    else:
        sd = make_scene_data(lower=(0.0, 0.5 * dx0, 0.0), size=(0.1, 0.05, 0.5 * dx0), dx0=dx0,
                             dim_mode=2, E=E, nu=nu, kernel_correction=False, hourglass_alpha=0.5)
        dim, a, l = 2, 0, 1
    sd.hg_sts_mode = "subcycle"
    sd.av_alpha, sd.av_beta = 1.0, 2.0
    x0 = sd.positions.astype(np.float64).copy()
    amax = x0[:, a].max()
    L0 = amax + (0.5 if mode == "psym" else 1.0) * dx0
    vel = [0.0, 0.0, 0.0]
    vel[a] = -V
    pmin, pmax = [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]
    pmin[a], pmax[a] = amax + 0.5 * dx0, amax + 0.5
    sd.mesh_bodies = [{"name": "plate", "type": "kinematic", "wallModel": "particles",
                       "velocity": vel, "geometry": {"primitive": "box", "min": pmin, "max": pmax}}]
    if mode == "axi":
        sd.mesh_bodies.insert(0, {"name": "floor", "type": "static", "wallModel": "particles",
                                  "geometry": {"primitive": "box", "min": [-0.5, -1.0, -1.0],
                                               "max": [-0.5 * dx0, 1.0, 1.0]}})
    sd.domain_start = np.array([-0.05, 0.0, sd.domain_start[2]])
    sd.domain_end = np.array([0.2, 0.2, sd.domain_end[2]])
    t_end = strain * L0 / V
    s = WarpSPHSolver(sd)
    plate = s.mesh_contact_mgr.bodies[-1]
    e0 = s.energy_terms()["stores"]
    while s.time < t_end:
        s.step()
    e1 = s.energy_terms()["stores"]
    d = s.dump()
    x = d["position"].astype(np.float64)
    sig_ref, elat_ref = _uniform_compression(dim, (L0 - V * s.time) / L0, E, nu)
    rows = np.round((x0[:, a] - x0[:, a].min()) / dx0).astype(int)
    nrow = rows.max() + 1
    if dim == 1:
        w0 = x0[:, l].max() - x0[:, l].min() + dx0
        w = np.array([x[rows == k, l].max() - x[rows == k, l].min() + dx0 for k in range(nrow)])
        lat = np.minimum(x0[:, l] - x0[:, l].min(), x0[:, l].max() - x0[:, l])
    else:
        w0 = x0[:, l].max() + 0.5 * dx0
        w = np.array([x[rows == k, l].max() + 0.5 * dx0 for k in range(nrow)])
        lat = x0[:, l].max() - x0[:, l]
    h = s.h
    interior = (lat > h) & (x0[:, a] > x0[:, a].min() + h) & (x0[:, a] < amax - h)
    first = (lat > h) & (rows == nrow - 1)            # the row next to the plate
    names = ("sigma_xx", "sigma_yy", "sigma_zz") if a == 0 else ("sigma_yy", "sigma_xx", "sigma_zz")
    s_ax, s_l1, s_l2 = (d[k] for k in names)
    return dict(sig_ref=sig_ref, elat_ref=elat_ref, elat=w / w0 - 1,
                s_ax=float(s_ax[interior].mean()), s_l1=float(s_l1[interior].mean()),
                s_l2=float(s_l2[interior].mean()), s_l1_first=float(s_l1[first].mean()),
                sxy_first=float(np.abs(d["sigma_xy"][first]).mean()),
                W=plate.work, dE=sum(e1.values()) - sum(e0.values()), crossed=s.bnd.crossings())


class TestStage5(unittest.TestCase):
    """Stage 5 (reports/mesh_boundary_stage5_2026-10-18.md): solids against boundary particles,
    in plane strain and in axisymmetry."""

    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_plane_strain_compression_against_symmetry_plane(self):
        """The plane-strain block (dx0 = 5 mm, h = 3 dx0) compressed by 5% against the symmetry
        plane. Its interior takes the homogeneous state: the axial stress within 3% of the
        reference (-0.553 against -0.566 MPa on 2026-10-18), no lateral stress, and the lateral
        strain of the middle rows within 3% of the reference (0.0227 against 0.0225). The plate's
        end must match the symmetry plane's: the rows three to five from the plate widen as the
        middle rows do, and the shear stress in the row next to the plate is below 1% of the
        axial stress (0.9 kPa). With the earlier gate, which projected each boundary pair force
        onto the pair direction, the shear stress there was 59 kPa, about 10% of the axial
        stress, and the rows near the plate widened 20% more than the middle (at dx0 = 2.5 mm).
        The two rows next to the plate are still disturbed at the block's free sides: the
        outermost widens 30% more than the middle (0.0297 against 0.0227) and the second 12% less
        (0.0200). That is the corner, where the plate's boundary particles extend beyond the
        block's free side; the symmetry plane's end has no such rows."""
        r = _compress("psym", 0.005)
        e = r["elat"]
        mid = e[len(e) // 2 - 2:len(e) // 2 + 3].mean()
        print(f"  plane strain: axial stress {r['s_ax']:.4e} (reference {r['sig_ref']:.4e}), "
              f"lateral {r['s_l1']:+.3e}; lateral strain middle {mid:.5f}, rows 1-5 at the plate "
              f"{e[:-6:-1].round(5)}, at the symmetry plane {e[:3].round(5)} (reference "
              f"{r['elat_ref']:.5f}); shear in the first row {r['sxy_first']:.3e}; balance "
              f"{r['dE']:+.3e} of W_tool {r['W']:.3e}; crossings {r['crossed']}")
        ref = abs(r["sig_ref"])
        self.assertLess(abs(r["s_ax"] / r["sig_ref"] - 1), 0.03)
        self.assertLess(abs(r["s_l1"]), 0.01 * ref)
        self.assertLess(abs(mid / r["elat_ref"] - 1), 0.03)
        self.assertLess(np.abs(e[-5:-2] / mid - 1).max(), 0.03)
        self.assertLess(np.abs(e[:3] / mid - 1).max(), 0.03)
        self.assertLess(r["sxy_first"], 0.01 * ref)
        self.assertLess(abs(r["dE"]), 1e-3 * r["W"])
        self.assertEqual(r["crossed"][0], 0)

    def test_axisymmetric_compression(self):
        """The cylinder (dx0 = 2.5 mm, h = 3 dx0) compressed by 5% between two plates of
        boundary particles. The interior takes the homogeneous uniaxial state: the axial stress
        within 3% of the reference (-0.505 against -0.514 MPa on 2026-10-18), radial and hoop
        stresses below 1% of it, and the radial strain of the middle rows within 2% of the
        reference (0.01569 against 0.01560); the shear stress and the radial stress in the row
        next to the plate stay below 2% of the axial stress (0.5 kPa and 5 kPa). The balance
        closes, through the plate's work W_tool."""
        r = _compress("axi", 0.0025)
        e = r["elat"]
        mid = e[len(e) // 2 - 2:len(e) // 2 + 3].mean()
        print(f"  axisymmetry: axial stress {r['s_ax']:.4e} (reference {r['sig_ref']:.4e}), "
              f"radial {r['s_l1']:+.3e}, hoop {r['s_l2']:+.3e}; radial strain middle {mid:.5f} "
              f"(reference {r['elat_ref']:.5f}); first row: shear {r['sxy_first']:.3e}, radial "
              f"{r['s_l1_first']:+.3e}; balance {r['dE']:+.3e} of W_tool {r['W']:.3e}; "
              f"crossings {r['crossed']}")
        ref = abs(r["sig_ref"])
        self.assertLess(abs(r["s_ax"] / r["sig_ref"] - 1), 0.03)
        self.assertLess(abs(r["s_l1"]), 0.01 * ref)
        self.assertLess(abs(r["s_l2"]), 0.01 * ref)
        self.assertLess(abs(mid / r["elat_ref"] - 1), 0.02)
        self.assertLess(r["sxy_first"], 0.02 * ref)
        self.assertLess(abs(r["s_l1_first"]), 0.02 * ref)
        self.assertLess(abs(r["dE"]), 1e-3 * r["W"])
        self.assertEqual(r["crossed"][0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
