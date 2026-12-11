# -*- coding: utf-8 -*-
"""
Verification tests of Hourglass.form "rate_bounded": the generalized minmod limiter with the
local star-rate factor (reports/hourglass_fast_sign_definite_2026-12-08.md, sections 2 and 3).

The tests evaluate the committed kernels (hg_star_rate_kernel and hg_accel_kernel of
solid_step.py) on blocks in plane strain, in 3D and in axisymmetry, whose lattice positions
are displaced at random, with random velocities.  They check:

1. Linear momentum (the axial component in axisymmetry) and, in plane strain and 3D, angular
   momentum: the pair forces are central and antisymmetric, so both sums vanish to round-off.
2. The power sum_i m_i v_i . a_i is negative, because each pair contributes -K d_lim u <= 0.
3. The kinetic energy does not grow on any explicit sub-step.  The sub-step is taken 50 times
   longer than the step's own (1.6 / hg_rate), so that the star-rate factor lies far below 1
   and is what keeps the step stable; with the step's own length the factor is 1 or near it
   and the test would not exercise it.  40 sub-steps are taken with the velocity gradient
   frozen, as in the step.
4. A rigid rotation produces no force, because the pair velocity u_ij along the line of
   centres is zero for it.
5. The deck key Hourglass.limiter accepts only "gen_minmod"; the van Albada limiters were
   removed on 2026-12-09.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph import deck_keys  # noqa: E402
from testkit import make_scene_data  # noqa: E402

DIM_NAMES = {0: "3D", 1: "plane strain", 2: "axisymmetry"}


def _make_disordered_solver(dim_mode: int, beta: float = 0.5, disorder: float = 0.2,
                            seed: int = 42) -> WarpSPHSolver:
    dx0 = 0.01
    size = (8 * dx0, 6 * dx0, 6 * dx0) if dim_mode == 0 else (12 * dx0, 10 * dx0, dx0)
    sd = make_scene_data(
        size=size,
        dx0=dx0,
        dim_mode=dim_mode,
        kernel_correction=True,
        hourglass_alpha=2.0,
    )
    sd.hourglass_form = "rate_bounded"
    sd.hg_sts_mode = "subcycle"
    sd.hg_sts_split = "start"
    sd.hourglass_limiter_beta = beta
    solver = WarpSPHSolver(sd, device="cuda:0")
    solver.step()
    rng = np.random.default_rng(seed)
    x = solver.x.numpy()
    x += rng.uniform(-disorder * dx0, disorder * dx0, size=x.shape).astype(np.float32)
    if dim_mode != 0:
        x[:, 2] = 0.0
    if dim_mode == 2:
        x[:, 1] = np.maximum(x[:, 1], 0.25 * dx0)
    solver.x.assign(x)
    solver._build_neighbour_list()
    return solver


def _star_rate(solver: WarpSPHSolver) -> None:
    wp.launch(solver.sk.hg_star_rate_kernel, dim=solver.num_particles, device=solver.device,
              inputs=[solver.nstart, solver.nbr, solver.x, solver.V, solver.m,
                      solver.damage, solver.mat_ids, solver.body_id, solver.cm,
                      solver.msp, solver.temp, solver.h, solver.h_p, solver.hg_V0,
                      solver.hg_w0, solver.dim_mode, solver.mmask, solver.axi_r_min,
                      solver.hg_star_rate])


def _grad(solver: WarpSPHSolver, v_np: np.ndarray) -> None:
    solver.hg_yb.assign(v_np.astype(np.float32))
    wp.launch(solver.sk.grad_v_kernel, dim=solver.num_particles, device=solver.device,
              inputs=[solver.nstart, solver.nbr, solver.x, solver.hg_yb, solver.V, solver.h,
                      solver.h_p, solver.dim_mode, solver.mmask, solver.axi_r_min,
                      int(solver.kernel_correction), solver.corr_tol, solver.grad_v,
                      solver.lam_tol, solver.lam, solver.L, solver.bnd_args, solver.mat_ids,
                      solver.body_id, solver.rdiag, solver.rforce, solver.surf_n])


def _accel(solver: WarpSPHSolver, v_np: np.ndarray, sub: float) -> np.ndarray:
    """The damper acceleration for velocity v_np, sub-step `sub`, theta = 1.6 / C as in the step."""
    theta_over_sub = (1.6 / (1.0 + solver.hg_lim_beta)) / sub
    solver.hg_yb.assign(v_np.astype(np.float32))
    wp.launch(solver.sk.hg_accel_kernel, dim=solver.num_particles, device=solver.device,
              inputs=[solver.nstart, solver.nbr, solver.x, solver.hg_yb, solver.V,
                      solver.m, solver.grad_v, solver.damage, solver.mat_ids,
                      solver.body_id, solver.cm, solver.msp, solver.temp, solver.h,
                      solver.h_p, solver.hg_V0, solver.hg_w0, solver.dim_mode, solver.mmask,
                      solver.axi_r_min, int(solver.axi_conservative_x),
                      int(solver.axi_conservative_r), sub, solver.hg_star_rate,
                      solver.hg_lim_beta, theta_over_sub, solver.hg_a])
    return solver.hg_a.numpy().astype(np.float64)


def _random_velocity(solver: WarpSPHSolver, seed: int = 123) -> np.ndarray:
    v = np.random.default_rng(seed).normal(0.0, 5.0, size=(solver.num_particles, 3))
    if solver.dim_mode != 0:
        v[:, 2] = 0.0
    return v


class TestHourglassRateBounded(unittest.TestCase):
    def _check_momentum_and_power(self, dim_mode: int, beta: float = 0.5):
        name = DIM_NAMES[dim_mode]
        solver = _make_disordered_solver(dim_mode, beta=beta)
        _star_rate(solver)
        x = solver.x.numpy().astype(np.float64)
        m = solver.m.numpy().astype(np.float64)
        v = _random_velocity(solver)
        _grad(solver, v)
        a = _accel(solver, v, sub=0.5 * solver.dt)
        f = m[:, None] * a
        f_rms = np.sqrt(np.mean(np.sum(f ** 2, axis=1)))
        self.assertGreater(f_rms, 0.0)

        n = solver.num_particles
        if dim_mode == 2:
            # in axisymmetry only the axial component of momentum is conserved
            lin_err = abs(f[:, 0].sum()) / (f_rms * n)
        else:
            lin_err = np.linalg.norm(f.sum(axis=0)) / (f_rms * n)
        self.assertLess(lin_err, 1.0e-6, f"{name}: linear momentum error {lin_err}")

        if dim_mode != 2:
            torque = np.cross(x, f).sum(axis=0)
            ang_err = np.linalg.norm(torque) / (np.mean(np.linalg.norm(x, axis=1)) * f_rms * n)
            self.assertLess(ang_err, 1.0e-5, f"{name}: angular momentum error {ang_err}")

        power = float(np.sum(v * f))
        self.assertLess(power, 0.0, f"{name}: power {power} >= 0")

        if dim_mode != 2:
            omega = np.array([0.0, 0.0, 10.0]) if dim_mode != 0 else np.array([3.0, -5.0, 7.0])
            v_rot = np.cross(omega, x)
            _grad(solver, v_rot)
            a_rot = _accel(solver, v_rot, sub=0.5 * solver.dt)
            rot_ratio = np.sqrt(np.mean(np.sum((m[:, None] * a_rot) ** 2, axis=1))) / f_rms
            self.assertLess(rot_ratio, 1.0e-5, f"{name}: rigid rotation ratio {rot_ratio}")

    def _check_long_substeps(self, dim_mode: int, beta: float):
        """40 sub-steps, each 50 times the step's own length: no sub-step raises the KE."""
        name = DIM_NAMES[dim_mode]
        solver = _make_disordered_solver(dim_mode, beta=beta)
        _star_rate(solver)
        m = solver.m.numpy().astype(np.float64)
        v = _random_velocity(solver, seed=7)
        _grad(solver, v)  # frozen over the sub-steps, as hg_grad is in the step
        sub = 50.0 * 1.6 / solver.hg_rate
        R = solver.hg_star_rate.numpy().astype(np.float64)
        theta_over_sub = (1.6 / (1.0 + beta)) / sub
        self.assertLess(theta_over_sub / R.max(), 0.1,
                        f"{name}: the star-rate factor is not active at this sub-step")
        ke0 = 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))
        for k in range(40):
            vn = v + sub * _accel(solver, v, sub)
            if dim_mode != 0:
                vn[:, 2] = 0.0
            ke = 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))
            ke_n = 0.5 * float(np.sum(m * np.sum(vn * vn, axis=1)))
            # float32 kernels: allow round-off of 1e-6 of the initial KE
            self.assertLessEqual(ke_n - ke, 1.0e-6 * ke0,
                                 f"{name}, beta {beta}: KE grew on sub-step {k}: {ke} -> {ke_n}")
            v = vn

    def test_momentum_power_rotation_plane_strain(self):
        self._check_momentum_and_power(dim_mode=1)

    def test_momentum_power_rotation_3d(self):
        self._check_momentum_and_power(dim_mode=0)

    def test_momentum_power_axisymmetric(self):
        self._check_momentum_and_power(dim_mode=2)

    def test_long_substeps_plane_strain(self):
        for beta in (0.0, 0.5, 1.0):
            self._check_long_substeps(dim_mode=1, beta=beta)

    def test_long_substeps_3d(self):
        self._check_long_substeps(dim_mode=0, beta=0.5)

    def test_long_substeps_axisymmetric(self):
        self._check_long_substeps(dim_mode=2, beta=0.5)

    def test_limiter_key(self):
        key = next(k for k in deck_keys.KEYS if k.pattern == "Hourglass.limiter")
        self.assertTrue(key.pred("gen_minmod"))
        for removed in ("van_albada", "van_albada_c1", "minmod"):
            self.assertFalse(key.pred(removed), f"Hourglass.limiter accepted '{removed}'")


if __name__ == "__main__":
    unittest.main()
