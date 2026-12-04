# -*- coding: utf-8 -*-
"""
Verification: the solid step with a smoothing length that differs between particles.

The question.  With a per-particle h every pair term is evaluated at h_ij = (h_i + h_j)/2, and
every length that regularises a particle follows the particle (CODE_DESCRIPTION §4.3, §6.1,
plans/PLAN_variable_smoothing_length_2026-10-20.md).  The transcription of the Taichi solver
was checked against that solver on data/scenes/02-03_tensile_axi_dogbone_graded_mesh.json
(reports/variable_h_dogbone_investigations_2026-10/variable_h_dogbone_investigations_2026-10.md (Part III)): the relaxation passes agree to float32
round-off for 100 passes, and 200 steps from the laid positions agree as closely as the
lattice dogbone does.  That comparison needs the master branch, so this module checks, within
this branch, what the formulation must satisfy whatever the reference:

1. A ParticlesFile with `area` is laid as the Taichi solver lays it: h_i = 3 sqrt(A_i) at
   supportRadiusFactor 6, V_i = A_i max(r_i, r_min) in axisymmetry, m_i = rho V_i with the
   file's density, r_min = axisRadiusMin times the smallest spacing; an object id without a
   block is refused.
2. The pair forces conserve linear momentum to round-off on a disordered cloud with h_i drawn
   from [h_0, 4 h_0] and random pressures and deviatoric stresses: the averaged h keeps
   grad W_ij antisymmetric.
3. A uniform pressure p0 on a block at rest gives a spurious acceleration, which this module
   measures in units of p0 / (rho h_i) in the interior (lambda > 0.99).  Without grad-h terms the
   sum Sum_j V_j grad W(r_ij, h_ij) does not vanish where h changes, so it is not zero there.
   Measured on 2026-10-20 (RTX 4050): 9.1e-6 on a uniform lattice, 1.4e-3 on slabs graded by
   2^(1/4) from h_0 to 4 h_0, and 3.1e-2 at a jump of h by 2.  The thresholds are about three
   times these values; they guard against a change of formula, not against round-off.
4. The first timestep is CFL h_min / c_p, set by the finest particle.
5. The initial relaxation lowers the residual h_i^2 |S_i| / dx_i, holds the gripped particles and
   every mass and volume, and leaves x0 at the relaxed positions with no stored shift.

What it does not establish: the accuracy of a run with unequal h against a reference
solution, which the record of the mesh dogbone discusses, or anything about h that changes in
time, which the solver does not implement.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testkit_ops as ops  # noqa: E402
from test_verif_neighbour_list_variable_h import _scene, _slabs  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.scene_loader import load_json_scene  # noqa: E402

P0 = 1.0e5
RNG = np.random.default_rng(20261021)


def _patch(dxs, widths, height):
    """max over the interior of |a_i| / (p0 / (rho_i h_i)) under the uniform pressure p0."""
    pts, h = _slabs(dxs, widths, height, dim=2)
    sd = _scene(pts, h, 1)
    if len(set(np.round(h, 9))) == 1:
        sd.h_particles = None
        sd.h = float(h[0])
        sd.dx0 = float(h[0]) / 3.0
    s = WarpSPHSolver(sd)
    ops.build_neighbours(s)
    lam = ops.lam_and_L(s)
    a = ops.pair_accel(s, np.full(s.num_particles, P0))
    rho = s.m.numpy() / s.V.numpy()
    an = np.linalg.norm(a, axis=1) / (P0 / (rho * s.h_p.numpy()))
    return float(an[lam > 0.99].max()), s


class TestParticlesFile(unittest.TestCase):

    def test_area_sets_h_volume_and_mass(self):
        from netCDF4 import Dataset
        rows, cols = 6, 10
        xs, ys, area = [], [], []
        x = 0.0
        for c in range(cols):
            d = 0.1 * (1.0 + 0.1 * c)            # columns of growing spacing
            for r in range(rows):
                xs.append(x + 0.5 * d)
                ys.append((r + 0.5) * d)
                area.append(d * d)
            x += d
        n = len(xs)
        with tempfile.TemporaryDirectory() as tmp:
            nc = os.path.join(tmp, "p.nc")
            with Dataset(nc, "w") as ds:
                ds.createDimension("particle", n)
                ds.createDimension("spatial_dim", 3)
                ds.createVariable("position", "f4", ("particle", "spatial_dim"))[:] = \
                    np.stack([xs, ys, np.zeros(n)], axis=1)
                ds.createVariable("velocity", "f4", ("particle", "spatial_dim"))[:] = np.zeros((n, 3))
                ds.createVariable("density", "f4", ("particle",))[:] = np.full(n, 7.9e-6)
                ds.createVariable("object_id", "i4", ("particle",))[:] = np.zeros(n, np.int32)
                ds.createVariable("area", "f4", ("particle",))[:] = np.asarray(area)
            deck = os.path.join(tmp, "deck.json")
            with open(deck, "w") as f:
                f.write('{"Domain": {"particleRadius": 0.05, "supportRadiusFactor": 6.0,'
                        ' "axisymmetric": true},'
                        ' "Solver": {"type": "hypoElastic"},'
                        ' "Materials": [{"name": "m", "library": "stainless_steel"}],'
                        ' "ParticlesFile": "p.nc",'
                        ' "SolidBlocks": [{"objectId": 0, "material": "m"}]}')
            sd = load_json_scene(deck)
            a = np.asarray(area)
            np.testing.assert_allclose(sd.h_particles, 3.0 * np.sqrt(a), rtol=1e-6)
            np.testing.assert_allclose(sd.axi_r_min, 0.5 * np.sqrt(a).min(), rtol=1e-6)
            np.testing.assert_allclose(sd.volumes, a * np.maximum(ys, sd.axi_r_min), rtol=1e-6)
            np.testing.assert_allclose(sd.masses, 7.9e-6 * sd.volumes, rtol=1e-6)
            s = WarpSPHSolver(sd)
            self.assertTrue(s.var_h)
            # the first step is set by the finest particle
            self.assertAlmostEqual(s.dt, s.cfl * 3.0 * np.sqrt(a).min() / s.c_signal,
                                   delta=1e-6 * s.dt)
            # an object id without a block is refused
            with open(deck, "w") as f:
                f.write('{"Domain": {"particleRadius": 0.05, "axisymmetric": true},'
                        ' "Materials": [{"name": "m", "library": "stainless_steel"}],'
                        ' "ParticlesFile": "p.nc",'
                        ' "SolidBlocks": [{"objectId": 3, "material": "m"}]}')
            with self.assertRaises(ValueError):
                load_json_scene(deck)


class TestPairForces(unittest.TestCase):

    def test_momentum_conserved_with_unequal_h(self):
        n = 1500
        pts = RNG.uniform(0.0, 1.0, (n, 3))
        pts[:, 2] = 0.0
        h0 = 0.05
        h = RNG.uniform(h0, 4.0 * h0, n)
        s = WarpSPHSolver(_scene(pts, h, 1))
        self.assertTrue(s.var_h)
        self.assertGreater(s.nlev, 1)
        ops.build_neighbours(s)
        p = RNG.uniform(-P0, P0, n)
        dev = RNG.uniform(-P0, P0, (n, 3, 3))
        dev = 0.5 * (dev + np.transpose(dev, (0, 2, 1)))
        dev[:, 2, :] = 0.0
        dev[:, :, 2] = 0.0
        dev -= np.trace(dev, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)[None]
        a = ops.pair_accel(s, p, dev)
        m = s.m.numpy()[:, None]
        net = np.abs((m * a).sum(axis=0)).max()
        scale = (m * np.abs(a)).sum()
        print(f"  unequal h: |Sum m a| / Sum m |a| = {net / scale:.2e}")
        self.assertLess(net / scale, 1e-6)

    def test_uniform_stress_on_graded_blocks(self):
        dx = 0.01
        g = 2.0 ** 0.25
        uni, _ = _patch([dx], [40], 0.3)
        grad, _ = _patch([dx * g ** k for k in range(9)], [8] * 9, 0.4)
        jump, _ = _patch([dx, 2 * dx], [20, 10], 0.3)
        print(f"  uniform stress, |a| / (p0 / (rho h)) in the interior: uniform {uni:.2e}, "
              f"graded 2^(1/4) to 4 {grad:.2e}, jump by 2 {jump:.2e}")
        self.assertLess(uni, 3e-5)
        self.assertLess(grad, 5e-3)
        self.assertLess(jump, 0.1)

    def test_sharp_jump_warning(self):
        import io
        from contextlib import redirect_stdout
        dx = 0.01
        buf = io.StringIO()
        with redirect_stdout(buf):
            _patch([dx, 2.5 * dx], [20, 10], 0.3)
        out = buf.getvalue()
        self.assertIn("warning: sharp jump in smoothing length h", out)
        self.assertIn("ratio 2.50 >= 2.0", out)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            _patch([dx, 1.5 * dx], [20, 10], 0.3)
        out2 = buf2.getvalue()
        self.assertNotIn("warning: sharp jump in smoothing length h", out2)


class TestRelaxation(unittest.TestCase):

    def test_relaxation_lowers_the_residual_and_holds_the_grips(self):
        dx = 0.01
        g = 2.0 ** 0.25
        pts, h = _slabs([dx * g ** k for k in range(5)], [6] * 5, 0.12, dim=2)
        sd = _scene(pts, h, 2)
        # the volumes of an axisymmetric body: the cell dx_i^2 times the radius
        dxp = h / 3.0
        sd.axi_r_min = 0.5 * float(dxp.min())
        sd.volumes = (dxp ** 2 * np.maximum(pts[:, 1], sd.axi_r_min)).astype(np.float32)
        sd.masses = (1000.0 * sd.volumes).astype(np.float32)
        sd.pst_enabled = True
        sd.pst_mode = "colle"
        sd.pst_relax_steps = 200
        sd.pst_relax_tol = 1e-9            # run all the passes
        sd.pst_grip_hold = 2.0
        xmax = pts[:, 0].max()
        sd.constraints = [{"name": "grip", "region": [[xmax - 0.025, -1.0, -1.0], [1.0, 1.0, 1.0]],
                           "components": "xy", "displacement": [0.0, 0.0, 0.0]}]
        s = WarpSPHSolver(sd)
        x_laid = s.dump()["position"].copy()
        m0, V0 = s.m.numpy().copy(), s.V.numpy().copy()
        res = []
        s._relax_initial_configuration(lambda k, r, final=False: res.append(r))
        d = s.dump()
        oid = s.orig_id.numpy()
        grip = np.empty(s.num_particles, dtype=bool)
        grip[oid] = s.bc_flag.numpy() != 0
        self.assertGreater(grip.sum(), 0)
        np.testing.assert_array_equal(d["position"][grip], x_laid[grip])
        self.assertLess(res[-1], 0.5 * res[0])
        self.assertEqual(sorted(s.m.numpy().tolist()), sorted(m0.tolist()))
        self.assertEqual(sorted(s.V.numpy().tolist()), sorted(V0.tolist()))
        np.testing.assert_array_equal(s.x0.numpy(), s.x.numpy())
        self.assertEqual(float(np.abs(s.u.numpy()).max()), 0.0)
        self.assertEqual(float(np.abs(s.pst_shift.numpy()).max()), 0.0)
        print(f"  relaxation of a graded axisymmetric block: residual {res[0]:.3g} -> {res[-1]:.3g} "
              f"in {len(res) - 1} passes, {int(grip.sum())} gripped particles unmoved")


if __name__ == "__main__":
    unittest.main(verbosity=2)
