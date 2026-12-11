# -*- coding: utf-8 -*-
"""
Verification of Hourglass.superTimeStepping.holdConstrained: the sub-stepped hourglass damper
does not change the velocity components that a displacement constraint prescribes
(reports/z2_column_root_failure_2026-12-09.md).

Without the key, the explicit sub-steps advance every particle, the constrained ones included,
and the constraint sets their velocity back only at the end of the step. On the bending column
of Zhang et al. (2025) this gave the clamped base particles up to 2.9 m/s after the damper, and
with the damper between the half kicks it made the booked damper energy, the damper-kick cross
term and the constraint work each larger than the initial kinetic energy, while they cancelled.

The test builds a 3D block whose three lowest layers are clamped in x, y and z, and a plane-strain
block clamped in x and y, gives every particle a random velocity and the clamped components the
prescribed velocity zero, and calls the damper (SolidStep._damper_apply) for the rate_bounded and
the rate form. It checks:

1. With the key, the constrained components are exactly unchanged (zero), and the free particles
   are damped (their kinetic energy falls), so that the test does not pass on a damper that does
   nothing.
2. Without the key, the constrained components change, so that the first check is not passed by a
   configuration in which the damper never reaches the clamped particles.
3. A constraint on one component (z only) holds that component and leaves the others free.
4. A clamped particle that enters the damper with an extra velocity (the half kick of split "kick")
   is presented to the damper at the velocity of the start of the step, so that the free particles
   are damped as if it were at rest, and it leaves the damper with its own velocity unchanged.
5. A grip that moves drags particles at rest through the damper; the damper energy HE still grows,
   because the work of the grip through the damper is booked into HE and into the constraint work,
   and the increments close against the kinetic energy the free particles gain.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver  # noqa: E402
from testkit import make_scene_data  # noqa: E402

DX0 = 0.01


def _make_solver(form: str, hold: bool, components: str = "xyz", dim_mode: int = 0):
    if dim_mode == 0:
        size = (6 * DX0, 6 * DX0, 8 * DX0)
        region = [[-1.0, -1.0, -1.0], [1.0, 1.0, 2.9 * DX0]]
    else:
        size = (8 * DX0, 10 * DX0, DX0)
        region = [[-1.0, -1.0, -1.0], [1.0, 2.9 * DX0, 1.0]]
    sd = make_scene_data(size=size, dx0=DX0, dim_mode=dim_mode, kernel_correction=True,
                         hourglass_alpha=2.0)
    sd.hourglass_form = form
    sd.hg_sts_mode = "subcycle"
    sd.hg_sts_split = "kick"
    sd.constraints = [{"name": "clamp", "region": region, "components": components,
                       "displacement": [0.0, 0.0, 0.0]}]
    sd.hg_hold_constrained = hold
    solver = WarpSPHSolver(sd, device="cuda:0")
    solver.step()
    return solver


def _apply(solver, seed=7):
    """Random velocities, the prescribed zero on the clamped components, one damper call over
    ten time steps. Returns (flag, v before, v after)."""
    flag = solver.bc_flag.numpy()
    rng = np.random.default_rng(seed)
    v = rng.normal(scale=1.0, size=(solver.num_particles, 3)).astype(np.float32)
    if solver.dim_mode != 0:
        v[:, 2] = 0.0
    for d in range(3):
        v[(flag & (1 << d)) != 0, d] = 0.0
    solver.v.assign(v)
    solver._damper_apply(10.0 * solver.dt, solver.grad_v, 0.0, True)
    return flag, v, solver.v.numpy()


class TestHoldConstrained(unittest.TestCase):

    def _check_hold(self, form, dim_mode):
        s = _make_solver(form, True, dim_mode=dim_mode)
        self.assertTrue(s.hg_hold_constrained)
        flag, v0, v1 = _apply(s)
        held = flag != 0
        self.assertGreater(held.sum(), 0)
        self.assertEqual(float(np.abs(v1[held]).max()), 0.0,
                         f"{form}: a clamped particle moved under the damper")
        m = s.m.numpy()
        ke0 = 0.5 * float((m[~held] * (v0[~held] ** 2).sum(1)).sum())
        ke1 = 0.5 * float((m[~held] * (v1[~held] ** 2).sum(1)).sum())
        self.assertLess(ke1, 0.99 * ke0, f"{form}: the damper did not damp the free particles")

    def test_hold_rate_bounded_3d(self):
        self._check_hold("rate_bounded", 0)

    def test_hold_rate_3d(self):
        self._check_hold("rate", 0)

    def test_hold_rate_bounded_plane_strain(self):
        self._check_hold("rate_bounded", 1)

    def test_half_kick_velocity_not_seen(self):
        """With split "kick" a clamped particle enters the damper with the prescribed velocity
        plus the half-kick velocity of its reaction. The damper must see the prescribed velocity
        (the one at the start of the step), so that the free particles are damped exactly as if
        the clamp were at rest, and the clamped particle must leave the damper unchanged."""
        s = _make_solver("rate_bounded", True)
        flag, v0, v1 = _apply(s)
        held = flag != 0
        s2 = _make_solver("rate_bounded", True)
        rng = np.random.default_rng(7)
        v = rng.normal(scale=1.0, size=(s2.num_particles, 3)).astype(np.float32)
        v[held] = 5.0
        s2.v.assign(v)
        s2._damper_apply(10.0 * s2.dt, s2.grad_v, 0.0, True)
        v2 = s2.v.numpy()
        self.assertEqual(float(np.abs(v2[held] - 5.0).max()), 0.0)
        self.assertLess(float(np.abs(v2[~held] - v1[~held]).max()), 1.0e-5)

    def test_moving_grip_energy(self):
        """A grip moving at 2 m/s in x drags free particles at rest through the damper. The free
        particles gain kinetic energy, so the kinetic-energy drop is negative; the damper energy
        must still grow (it is the dissipation), and the increments must close:
        dHE - dW_BC = KE drop of the free particles."""
        s = _make_solver("rate_bounded", True)
        held = s.bc_flag.numpy() != 0
        vg = np.zeros((s.num_particles, 3), dtype=np.float32)
        vg[held, 0] = 2.0
        s.hg_vhold.assign(vg)
        s.v.assign(vg)
        m = s.m.numpy().astype(np.float64)
        he0 = float(s._acc(s.he_acc)[0])
        bc0 = float(s.bc_work.numpy()[0])
        s._damper_apply(10.0 * s.dt, s.grad_v, 0.0, True)
        v1 = s.v.numpy().astype(np.float64)
        ke_gain = 0.5 * float((m[~held] * (v1[~held] ** 2).sum(1)).sum())
        dhe = float(s._acc(s.he_acc)[0]) - he0
        dbc = float(s.bc_work.numpy()[0]) - bc0
        self.assertGreater(ke_gain, 0.0)
        self.assertGreater(dhe, 0.0)
        self.assertAlmostEqual(dhe - dbc, -ke_gain, delta=1.0e-6 * max(dhe, ke_gain))
        self.assertEqual(float(np.abs(v1[held] - vg[held]).max()), 0.0)

    def test_without_key_the_clamp_moves(self):
        s = _make_solver("rate_bounded", False)
        self.assertFalse(s.hg_hold_constrained)
        flag, _v0, v1 = _apply(s)
        self.assertGreater(float(np.abs(v1[flag != 0]).max()), 1.0e-3)

    def test_single_component(self):
        s = _make_solver("rate_bounded", True, components="z")
        flag, _v0, v1 = _apply(s)
        held = flag != 0
        self.assertEqual(float(np.abs(v1[held, 2]).max()), 0.0)
        self.assertGreater(float(np.abs(v1[held, :2]).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
