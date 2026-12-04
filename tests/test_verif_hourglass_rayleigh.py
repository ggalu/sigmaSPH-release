# -*- coding: utf-8 -*-
"""
Verification Test: the hourglass damper of Hourglass.form "rayleigh" is the negative gradient of
its dissipation function.

Principle:
The form (src/warp_sph/hg_rayleigh.py) defines the dissipation function
R(v) = 1/4 sum_i sum_{j in N(i)} K_ij delta_ij(v)^2, where delta_ij is the non-affine part of
the pair velocity along the pair, and it computes the damper force as f = -dR/dv in two parts,
the direct part and the adjoint of the SPH gradient.  The properties the CMAME revision of the
hourglass article relies on follow from f = -dR/dv with R quadratic and non-negative: the power
is sum v . f = -2R <= 0 for any particle arrangement, and the force vanishes for a uniform
translation.  An error in the adjoint part would break f = -dR/dv without changing the direct
part, so the test checks the gradient itself.

Because R is quadratic in v, the central difference [R(v + eps u) - R(v - eps u)] / (2 eps)
equals grad R . u exactly, for any eps, up to rounding; the test uses it with random directions
u.  On this case the measured agreement is about 1e-6 relative (float32 rounding), while the
direct part alone, without the adjoint of the gradient, misses by 1 to 2 %; the tolerance of
1e-4 therefore detects a missing or wrong adjoint part.

The case:
The axisymmetric dogbone of data/scenes/02-00_tensile_axi_dogbone.json at dx0 = 0.2 mm, after
one solver step (so that the neighbour list, the volumes and the axis images exist), with the
particle positions displaced by a random 0.05 dx0 so that the arrangement is disordered.  The
velocities are random.  Both gradients are tested: the uncorrected one and the one corrected
with the inverse moment matrix (Solver.kernelCorrection "full").

This test verifies, for both gradients:
1. -sum_l f_l . u_l agrees with the central difference of R along three random directions u.
2. sum_l v_l . f_l = -2R, and R > 0.
3. The axial force sums to zero (axial momentum per radian is conserved).
4. For a uniform axial translation, R and f vanish.
"""
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.hg_rayleigh import (rl_grad_kernel, rl_group_kernel, rl_lmat_kernel,  # noqa: E402
                                  rl_pass_a_kernel, rl_pass_b_kernel)
from testkit import make_scene_data  # noqa: E402

DECK = scene("02-00_tensile_axi_dogbone.json")


class _Rayleigh:
    """R(v) and f(v) of the form on the solver's current state."""

    def __init__(self, s, use_corr, bgate=0):
        self.s = s
        N = s.num_particles
        dev = s.device
        self.grp = wp.zeros(N, dtype=int, device=dev)
        wp.launch(rl_group_kernel, dim=N, device=dev,
                  inputs=[s.mat_ids, s.body_id, bgate, s.n_body, self.grp])
        self.L = wp.zeros(N, dtype=wp.mat33, device=dev)
        self.G = wp.zeros(N, dtype=wp.mat33, device=dev)
        self.Q = wp.zeros(N, dtype=wp.mat33, device=dev)
        self.fA = wp.zeros(N, dtype=wp.vec3, device=dev)
        self.R4 = wp.zeros(N, dtype=float, device=dev)
        self.a = wp.zeros(N, dtype=wp.vec3, device=dev)
        self.common = (s.h, s.dim_mode, s.mmask, s.axi_r_min)
        wp.launch(rl_lmat_kernel, dim=N, device=dev,
                  inputs=[s.nstart, s.nbr, s.x, s.V, self.grp, *self.common, use_corr,
                          s.corr_tol, self.L])

    def __call__(self, v_np):
        s = self.s
        N, dev = s.num_particles, s.device
        h, dm, mm, rmin = self.common
        v = wp.array(v_np.astype(np.float32), dtype=wp.vec3, device=dev)
        wp.launch(rl_grad_kernel, dim=N, device=dev,
                  inputs=[s.nstart, s.nbr, s.x, v, s.V, self.grp, self.L, h, dm, mm, rmin, self.G])
        wp.launch(rl_pass_a_kernel, dim=N, device=dev,
                  inputs=[s.nstart, s.nbr, s.x, v, s.V, s.m, self.G, s.damage, s.mat_ids, self.grp, s.cm,
                          s.msp, s.temp, h, s.hg_V0, s.hg_w0, dm, mm, rmin, self.fA, self.Q,
                          self.R4])
        wp.launch(rl_pass_b_kernel, dim=N, device=dev,
                  inputs=[s.nstart, s.nbr, s.x, s.V, s.m, self.grp, self.L, self.Q, self.fA,
                          h, dm, mm, rmin, self.a])
        R = float(self.R4.numpy().astype(np.float64).sum())
        f = self.a.numpy().astype(np.float64) * s.m.numpy().astype(np.float64)[:, None]
        self.fA_np = self.fA.numpy().astype(np.float64)
        return R, f


class TestHourglassRayleigh(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.s = WarpSPHSolver(str(DECK), device="cuda:0" if wp.is_cuda_available() else "cpu")
        cls.s.step()
        rng = np.random.default_rng(7)
        x = cls.s.x.numpy()
        x[:, :2] += rng.normal(0.0, 0.05 * cls.s.dx0, size=(len(x), 2))
        x[:, 1] = np.maximum(x[:, 1], 0.25 * cls.s.dx0)
        cls.s.x.assign(x)
        cls.v = np.zeros_like(x)
        cls.v[:, :2] = rng.normal(0.0, 1.0, size=(len(x), 2))
        cls.rng = rng

    def _check(self, use_corr):
        rl = _Rayleigh(self.s, use_corr)
        R, f = rl(self.v)
        self.assertGreater(R, 0.0)
        # 1. f = -grad R along random directions
        for _ in range(3):
            u = np.zeros_like(self.v)
            u[:, :2] = self.rng.normal(0.0, 1.0, size=(len(u), 2))
            eps = 0.5
            Rp, _ = rl(self.v + eps * u)
            Rm, _ = rl(self.v - eps * u)
            fd = (Rp - Rm) / (2 * eps)
            an = -float((f * u).sum())
            self.assertLess(abs(an - fd) / abs(fd), 1e-4, f"use_corr {use_corr}: -f.u {an} vs dR {fd}")
        # 2. power = -2R
        P = float((self.v * f).sum())
        self.assertLess(abs(P + 2 * R) / (2 * R), 1e-6, f"use_corr {use_corr}: v.f {P} vs -2R {-2 * R}")
        # 3. axial force balance
        self.assertLess(abs(f[:, 0].sum()) / np.abs(f[:, 0]).sum(), 1e-5)
        # 4. uniform axial translation
        vt = np.zeros_like(self.v)
        vt[:, 0] = 1.0
        Rt, ft = rl(vt)
        self.assertLess(Rt / R, 1e-8)
        self.assertLess(np.abs(ft).max() / np.abs(f).max(), 1e-4)

    def test_uncorrected_gradient(self):
        self._check(0)

    def test_corrected_gradient(self):
        self._check(1)



class TestHourglassRayleighPlanar(unittest.TestCase):
    """A plane-strain block of two bodies of one material (Contact.bodies "frictionless"), on a
    lattice displaced by a random 0.05 dx0, with random velocities and the corrected gradient.

    5. f = -grad R and v . f = -2R hold with the body gate, as in tests 1 and 2.
    6. With the gate, the force on body 0 vanishes when only body 1 moves: R has no term across
       the bodies and the gradient of a particle uses its own body only.  Without the gate the
       same velocity field does act on body 0, so the check is not empty.
    7. The torque of the damper obeys the identity used in the manuscript,
       omega . sum_l x_l x f_l = -(B w)^T K (B v) = -[R(v + w) - R(v - w)] / 2 with
       w_l = omega x x_l (omega = e_z), and the direct part alone, whose pair forces are central
       and of equal size and opposite sign, has no torque.
    8. For a rigid rotation, no particle carries dissipation, the free surface, the corners and
       the contact plane included.  The corrected gradient reproduces the rotation exactly
       wherever its eigenvalue guard (Solver.lEigTol = 0.1) is inactive, that is where the
       smallest eigenvalue of the moment matrix E is above 2 lEigTol; on this lattice block that
       eigenvalue is at least 0.222 (measured 2026-12-03, at a corner), so the guard acts nowhere,
       and the form exerts no torque on a rigid rotation.  The guard, and with it a torque, can act
       only in thinner neighbourhoods (fragments, isolated particles), which this test does not
       cover.  The assertion also checks that the guard is inactive, so that a change of the
       lattice or of lEigTol that activates it is reported instead of passing silently.
    """

    @classmethod
    def setUpClass(cls):
        wp.init()
        dx0 = 0.005
        sd = make_scene_data(size=(0.2, 0.1, 0.5 * dx0), dx0=dx0, dim_mode=1,
                             kernel_correction=True, hourglass_alpha=4.0)
        x = sd.positions[:, 0]
        sd.object_ids = np.where(x > 0.1, 1, 0).astype(np.int32)
        sd.contact_bodies = "frictionless"
        sd.hourglass_form = "rayleigh"
        sd.hg_sts_mode = "subcycle"
        sd.kernel_correction = "full"
        cls.s = WarpSPHSolver(sd, device="cuda:0" if wp.is_cuda_available() else "cpu")
        cls.s.step()
        rng = np.random.default_rng(11)
        cls.x0 = cls.s.x.numpy().copy()
        x = cls.x0.copy()
        x[:, :2] += rng.normal(0.0, 0.05 * dx0, size=(len(x), 2))
        cls.s.x.assign(x)
        cls.x = x.astype(np.float64)
        cls.body = sd.object_ids
        cls.v = np.zeros_like(x)
        cls.v[:, :2] = rng.normal(0.0, 1.0, size=(len(x), 2))
        cls.rng = rng
        cls.dx0 = dx0

    def test_gradient_and_power(self):
        rl = _Rayleigh(self.s, 1, bgate=1)
        R, f = rl(self.v)
        for _ in range(3):
            u = np.zeros_like(self.v)
            u[:, :2] = self.rng.normal(0.0, 1.0, size=(len(u), 2))
            fd = (rl(self.v + 0.5 * u)[0] - rl(self.v - 0.5 * u)[0]) / 1.0
            an = -float((f * u).sum())
            self.assertLess(abs(an - fd) / abs(fd), 1e-4)
        self.assertLess(abs(float((self.v * f).sum()) + 2 * R) / (2 * R), 1e-6)

    def test_body_gate(self):
        v1 = self.v.copy()
        v1[self.body == 0] = 0.0
        on0 = self.body == 0
        _, fg = _Rayleigh(self.s, 1, bgate=1)(v1)
        _, fn = _Rayleigh(self.s, 1, bgate=0)(v1)
        scale = np.abs(fn).max()
        self.assertLess(np.abs(fg[on0]).max() / scale, 1e-6)
        self.assertGreater(np.abs(fn[on0]).max() / scale, 1e-2)

    def test_torque_identity(self):
        rl = _Rayleigh(self.s, 1, bgate=1)
        R, f = rl(self.v)
        fA = rl.fA_np
        x = self.x
        w = np.zeros_like(self.v)
        w[:, 0], w[:, 1] = -x[:, 1], x[:, 0]
        torque = float((x[:, 0] * f[:, 1] - x[:, 1] * f[:, 0]).sum())
        ident = -(rl(self.v + w)[0] - rl(self.v - w)[0]) / 2.0
        gross = float(np.abs(x[:, 0] * f[:, 1]).sum() + np.abs(x[:, 1] * f[:, 0]).sum())
        self.assertLess(abs(torque - ident) / gross, 1e-5)
        tA = float((x[:, 0] * fA[:, 1] - x[:, 1] * fA[:, 0]).sum())
        grossA = float(np.abs(x[:, 0] * fA[:, 1]).sum() + np.abs(x[:, 1] * fA[:, 0]).sum())
        self.assertLess(abs(tA) / grossA, 1e-5)

    def test_rigid_rotation(self):
        rl = _Rayleigh(self.s, 1, bgate=1)
        L = rl.L.numpy()[:, :2, :2].astype(np.float64)
        e_min = 1.0 / np.linalg.eigvalsh(0.5 * (L + np.transpose(L, (0, 2, 1)))).max(axis=1)
        self.assertGreater(e_min.min(), 2.0 * self.s.corr_tol)
        x = self.x
        w = np.zeros_like(self.v)
        w[:, 0], w[:, 1] = -(x[:, 1] - x[:, 1].mean()), x[:, 0] - x[:, 0].mean()
        rl(w)
        r4_rot = rl.R4.numpy().astype(np.float64)
        rl(self.v)
        r4_rand = rl.R4.numpy().astype(np.float64)
        self.assertLess(r4_rot.max() / r4_rand.mean(), 1e-6)



class TestHourglassRayleighImplicit(unittest.TestCase):
    """Hourglass.superTimeStepping.integrator "implicit": one backward Euler step
    (M + tau A) v+ = M v of the Rayleigh form, solved by preconditioned conjugate gradients
    (SolidStep._rl_implicit), on a plane-strain block displaced by a random 0.05 dx0 with random
    velocities and the corrected gradient.

    9. For tau = 100 times the explicit limit 2/lambda_max of the lattice, the kinetic energy
       falls (backward Euler on a quadratic dissipation function never raises it), the residual
       |M v+ + tau A v+ - M v| is below 1e-4 |M v|, and the momentum is unchanged to round-off.
    """

    def test_backward_euler(self):
        wp.init()
        dx0 = 0.005
        sd = make_scene_data(size=(0.2, 0.1, 0.5 * dx0), dx0=dx0, dim_mode=1,
                             kernel_correction=True, hourglass_alpha=4.0)
        sd.hourglass_form = "rayleigh"
        sd.hg_sts_mode = "subcycle"
        sd.kernel_correction = "full"
        sd.hg_sts_integrator = "implicit"
        sd.hg_cg_tol = 1.0e-6
        s = WarpSPHSolver(sd, device="cuda:0" if wp.is_cuda_available() else "cpu")
        self.assertTrue(s.hg_implicit)
        s.step()
        rng = np.random.default_rng(5)
        x = s.x.numpy()
        x[:, :2] += rng.normal(0.0, 0.05 * dx0, size=(len(x), 2))
        s.x.assign(x)
        v = np.zeros_like(x)
        v[:, :2] = rng.normal(0.0, 1.0, size=(len(x), 2))
        m = s.m.numpy().astype(np.float64)
        N, dev = s.num_particles, s.device
        wp.launch(__import__("warp_sph.hg_rayleigh", fromlist=["x"]).rl_group_kernel, dim=N,
                  device=dev, inputs=[s.mat_ids, s.body_id, 0, s.n_body, s.rl_grp])
        wp.launch(__import__("warp_sph.hg_rayleigh", fromlist=["x"]).rl_lmat_kernel, dim=N,
                  device=dev, inputs=[s.nstart, s.nbr, s.x, s.V, s.rl_grp, s.h, s.dim_mode,
                                      s.mmask, s.axi_r_min, 1, s.corr_tol, s.rl_L])
        tau = 100.0 * 2.0 / (5.95 * 4.0 * float(s.msp.numpy()[0, 3]) / s.h)
        s.hg_yb.assign(v.astype(np.float32))
        s._rl_implicit(tau)
        vp = s.hg_yb.numpy().astype(np.float64)
        self.assertGreater(s.hg_cg_iters, 0)
        ke0 = 0.5 * (m[:, None] * v * v).sum()
        ke1 = 0.5 * (m[:, None] * vp * vp).sum()
        self.assertLess(ke1, ke0)
        s._rl_apply(s.hg_yb)
        a = s.hg_a.numpy().astype(np.float64)
        res = m[:, None] * vp - tau * m[:, None] * a - m[:, None] * v
        self.assertLess(np.linalg.norm(res) / np.linalg.norm(m[:, None] * v), 1e-4)
        dP = np.abs((m[:, None] * (vp - v)).sum(0)).max()
        self.assertLess(dP / np.abs(m[:, None] * v).sum(), 1e-6)


if __name__ == "__main__":
    unittest.main()
