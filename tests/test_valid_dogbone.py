# -*- coding: utf-8 -*-
"""
Validation Test 1: Axisymmetric Dogbone Tensile Benchmark.

Physical benchmark:
A 40 mm stainless steel round tensile specimen (Ø10 mm heads, Ø6 mm gauge, 20.36 mm
fillet radius) pulled by smoothstep displacement boundary conditions on both heads
(data/scenes/02-00_tensile_axi_dogbone.json).

Reference solution:
1. Finite Element Reference (tools/dogbone_static_fe.py):
   Solves the continuum linear-elastic axisymmetric quad boundary value problem to mesh
   convergence, yielding K_FE = 400.0 kN/mm.
2. SPH Resolution Benchmark (CODE_DESCRIPTION §8.2):
   On this exact dx0 = 0.2 mm discretisation, the measured SPH elastic stiffness is
   K = 374 kN/mm, reflecting the known ~2.5% dynamic wave inertia from the 0.9 ms ramp
   and the diffuse grip boundary interface.

This test runs the initial elastic wave transits (t ~ 0.038 ms, covering > 5 acoustic
transits across the 40 mm bar at c_p = 5735 mm/ms) in under 3 seconds, extracts the
force-displacement curve from the constraint buffers, and verifies that the measured
structural stiffness K = dF / du agrees with the SPH reference (374 kN/mm) to within 4%,
and with the continuum FE reference (400 kN/mm) to within 8%.
"""
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver


class TestDogboneValidation(unittest.TestCase):
    def test_dogbone_elastic_stiffness_vs_fem(self):
        """Validate axisymmetric dogbone tensile stiffness against FE reference."""
        deck_path = scene("02-00_tensile_axi_dogbone.json")
        self.assertTrue(os.path.exists(deck_path), f"Deck not found at {deck_path}")

        solver = WarpSPHSolver(deck_path, device="cuda:0")

        displacements = []
        pulling_forces = []
        times = []

        # Run 1200 steps (~0.038 ms of physical time, > 5 elastic transits)
        n_steps = 1200
        for _ in range(n_steps):
            solver.step()
            cdata = solver.get_constraint_data()
            # Constraint 0 is 'left', constraint 1 is 'right'
            # Axial pulling force (tension positive) is opposite to grip reaction:
            # F_pull = 0.5 * (F_x_left - F_x_right)
            f_pull = 0.5 * (cdata[0]["force"][0] - cdata[1]["force"][0])
            u_rel = cdata[1]["displacement"][0] - cdata[0]["displacement"][0]

            displacements.append(u_rel)
            pulling_forces.append(f_pull)
            times.append(solver.time)

        u = np.array(displacements)
        F = np.array(pulling_forces)
        t = np.array(times)

        # Verify time reached
        self.assertGreater(t[-1], 0.03, f"Expected simulated time > 0.03 ms, reached {t[-1]:.4f} ms")

        # Fit structural stiffness K over relative displacement window [0.005 mm, 0.025 mm]
        fit_mask = (u >= 0.005) & (u <= 0.025)
        self.assertGreater(np.sum(fit_mask), 50, "Expected sufficient data points in elastic fit range")

        poly = np.polyfit(u[fit_mask], F[fit_mask], 1)
        measured_K = float(poly[0])  # kN/mm

        ref_sph_K = 374.0   # SPH resolution reference at dx0 = 0.2 mm
        ref_fem_K = 400.0   # Continuum FE converged reference

        rel_err_sph = abs(measured_K - ref_sph_K) / ref_sph_K
        rel_err_fem = abs(measured_K - ref_fem_K) / ref_fem_K

        # Check agreement with SPH resolution baseline (< 3%)
        self.assertLess(
            rel_err_sph, 0.03,
            f"Measured dogbone stiffness K = {measured_K:.2f} kN/mm differs from SPH baseline "
            f"{ref_sph_K:.2f} kN/mm by {rel_err_sph*100:.2f}% (tolerance: 3%)"
        )

        # Check agreement with FE continuum baseline (< 8%)
        self.assertLess(
            rel_err_fem, 0.08,
            f"Measured dogbone stiffness K = {measured_K:.2f} kN/mm differs from FE continuum "
            f"{ref_fem_K:.2f} kN/mm by {rel_err_fem*100:.2f}% (tolerance: 8%)"
        )


if __name__ == "__main__":
    unittest.main()
