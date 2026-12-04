# -*- coding: utf-8 -*-
"""
Verification: deltaPlusSPH decks on the solid step, and the stop on a non-finite particle.

The question.  Since 2026-10-12 the specialised fluid step is gone, and a deltaPlusSPH deck
runs on the solid step (CODE_DESCRIPTION §4.1).  Two statements are checked here.

1. A deltaPlusSPH scene runs with the conventions of Taichi's DSPH solver whatever it states:
   the settings that the Taichi solver applies only to a solid deck (deck_keys.SOLID_ONLY:
   the hourglass damper, the bulk and Monaghan viscosities, damping, the kernel correction,
   erosion, damage, the diffusion pair set) take their off values, and the acoustic timestep
   takes the pair estimate over every pair.  A scene that sets all of them on must step to the
   same state, bit for bit, as the same scene with them off.
2. A particle whose velocity is made non-finite stops the run with NonFiniteStateError,
   which names the particle in the scene's order, instead of being carried.  The fluid step
   quarantined such particles; stopping was decided on 2026-10-12.

The one-step and whole-run comparisons of the solid step with the former fluid step are in
reports/one_step_architecture_2026-10.md (Part II); this module does not repeat them.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.solver import NonFiniteStateError  # noqa: E402

DX0 = 0.02


def _water(**solid_only):
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.4, 0.4, 0.5 * DX0), dx0=DX0, dim_mode=1,
                         is_solid=False, eos_type="tait", c0=35.0, boundary="reflect",
                         pst_enabled=True, viscosity=0.04)
    sd.domain_end = np.array([1.0, 1.0, sd.domain_end[2]])
    sd.gravity = np.array([0.0, -9.81, 0.0], np.float32)
    sd.delta_sph = 0.1
    for k, v in solid_only.items():
        setattr(sd, k, v)
    return sd


class TestDsphConventions(unittest.TestCase):

    def test_solid_only_settings_are_off(self):
        a = WarpSPHSolver(_water())
        b = WarpSPHSolver(_water(hourglass_alpha=0.5, hg_sts_mode="subcycle", bulk_q=1.0,
                                 av_alpha=1.0, av_beta=2.0, damping=5.0, kernel_correction=True,
                                 dt_pair_mode="samematerial"))
        for s in (a, b):
            self.assertTrue(s.is_dsph)
            self.assertEqual(s.dt_pair_mode_i, 2)
            self.assertEqual((s.hourglass_alpha, s.bulk_q, s.av_alpha, s.av_beta, s.damping),
                             (0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertFalse(s.kernel_correction)
            for _ in range(200):
                s.step()
        for f in ("position", "velocity", "pressure", "density"):
            np.testing.assert_array_equal(a.dump()[f], b.dump()[f], err_msg=f)

    def test_non_finite_particle_stops_the_run(self):
        s = WarpSPHSolver(_water())
        for _ in range(5):
            s.step()
        v = s.v.numpy()
        oid = s.orig_id.numpy()
        k = 17                                   # current slot
        v[k, 0] = np.nan
        s.v.assign(v)
        with self.assertRaises(NonFiniteStateError) as cm:
            s.step()
        self.assertIn(f"particle {int(oid[k])} ", str(cm.exception))

    def test_viscous_timestep_limit(self):
        # With very high viscosity nu = 100.0, the viscous limit dt <= h^2 / (8 nu)
        # must clamp dt far below the acoustic timestep.
        sd = _water(viscosity=100.0)
        s = WarpSPHSolver(sd)
        dt_visc_expected = (s.h * s.h) / (8.0 * 100.0)
        self.assertAlmostEqual(s.dt, dt_visc_expected, places=5)
        s.step()
        self.assertAlmostEqual(s.dt, dt_visc_expected, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
