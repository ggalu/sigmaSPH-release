# -*- coding: utf-8 -*-
"""
Validation Test 3: Hypoelastic Bar Longitudinal Oscillation.

Physical benchmark:
A 1.0 m x 0.12 m hypoelastic bar in plane strain (E = 10 MPa, nu = 0.3, rho = 1000 kg/m^3)
endowed with an initial linear velocity profile v_x(x) = div_vel * (x - x_c) corresponding
to uniform initial strain rate (data/scenes/03-02_oscillation.json).

Analytical reference:
The bar oscillates freely in its fundamental longitudinal acoustic mode.
1. Natural Period:
   For a 1D elastic bar of length L = 1.0 m with wave speed c = sqrt(E / rho) = 100 m/s:
       T_0 = 2 * L / c = 0.0200 s (20.0 ms).
   In plane strain with transverse Poisson inertia, the period slightly elongates to ~20.8 ms.
2. Energy Conversion:
   Kinetic energy KE = 0.5 * Sum m * v^2 oscillates at twice the bar frequency (frequency 2*f_0),
   converting nearly 100% of its energy into elastic strain energy at maximum elongation/compression
   and returning to kinetic energy as it passes through the unstressed configuration.

This test runs 250 steps (~2 full vibration cycles, ~38 ms of physical time) in under 1 second,
identifies the kinetic energy oscillation period, and asserts:
1. The measured oscillation period T_SPH agrees with the continuum elastodynamic period
   (0.0208 s) to within 2%.
2. Peak-to-valley kinetic energy conversion exceeds 95% (reversibility of hypoelasticity).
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


class TestOscillationValidation(unittest.TestCase):
    def test_hypoelastic_bar_oscillation_period_and_energy(self):
        """Validate dynamic longitudinal vibration frequency and reversible energy conversion."""
        deck_path = scene("03-02_oscillation.json")
        self.assertTrue(os.path.exists(deck_path), f"Deck not found at {deck_path}")

        solver = WarpSPHSolver(deck_path, device="cuda:0")

        times = []
        kes = []

        # Run 250 steps (~38.8 ms of physical time, ~1.9 oscillation periods)
        n_steps = 250
        for _ in range(n_steps):
            solver.step()
            times.append(float(solver.time))
            kes.append(float(solver.compute_kinetic_energy()))

        t = np.array(times)
        ke = np.array(kes)

        # 1. Verify Reversible Energy Conversion
        ke_max = float(np.max(ke))
        ke_min = float(np.min(ke))
        conversion_ratio = (ke_max - ke_min) / ke_max

        self.assertGreater(
            conversion_ratio, 0.95,
            f"Expected > 95% conversion between KE and elastic strain energy, got {conversion_ratio*100:.2f}%"
        )

        # 2. Measure Period from kinetic energy valleys (points of maximum strain / zero velocity)
        # Find local minima in KE
        valleys = []
        for i in range(1, len(ke) - 1):
            if ke[i] < ke[i - 1] and ke[i] < ke[i + 1] and ke[i] < 0.1 * ke_max:
                # Local minimum
                valleys.append(i)

        self.assertGreaterEqual(
            len(valleys), 3,
            f"Expected at least 3 strain energy peaks (KE valleys), found {len(valleys)}"
        )

        # Consecutive valleys correspond to half a vibration period (stretch -> compression)
        t_valleys = t[valleys]
        half_periods = np.diff(t_valleys)
        measured_full_period = 2.0 * float(np.mean(half_periods))

        ref_period = 0.02078  # Continuum reference in plane strain [s]
        rel_period_err = abs(measured_full_period - ref_period) / ref_period

        self.assertLess(
            rel_period_err, 0.02,
            f"Measured vibration period {measured_full_period*1000:.2f} ms differs from "
            f"continuum reference {ref_period*1000:.2f} ms by {rel_period_err*100:.2f}% (tolerance: 2%)"
        )


if __name__ == "__main__":
    unittest.main()
