# -*- coding: utf-8 -*-
"""
Verification: Pairwise acoustic Riemann solver (Godunov SPH).

Validates:
1. Load-time schema support for Solver.riemannSolver (opt-in).
2. Rankine-Hugoniot jump pressure capture without artificial viscosity.
3. Linear momentum conservation with Riemann interface pressure.
4. Timestep enhancement compared to standard Monaghan artificial viscosity.
5. The Zhang-Hu-Adams limiter of the Riemann dissipation (Materials[].riemannLimiter, added
   2026-10-25, CODE_DESCRIPTION 6.8) keeps the shock: on the same flyer plate, with the limiter
   in both plate materials, the peak pressure stays within the bounds of item 2 and momentum
   is conserved.  The limiter keeps the full dissipation only for an approach velocity above
   c_p/eta = 6434/3 = 2145 m/s.  The approach velocity of two particles across this shock is
   at most the jump of the particle velocity, 1000 m/s, so the limiter reduces the dissipation
   at the shock front itself, to at most 47% of the full value, and the test shows that the
   shock still forms.  Measured on 2026-10-25 (RTX 4050) after 8 steps: 22.68 GPa = 1.22 p_H
   with the limiter, 23.60 GPa = 1.27 p_H without.  The pairs across the impact plane belong
   to two materials and are not limited.  A deck that sets the key without
   Solver.riemannSolver, or with a negative value, is refused.
"""
import json
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)
import numpy as np

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "src"))
from warp_sph import WarpSPHSolver
from warp_sph import solid_step as ss


class TestRiemannSolver(unittest.TestCase):
    def test_riemann_shock_hugoniot_and_conservation(self):
        scene_path = scene("12-00_shock_1d_planar_flyer_plate.json")
        self.assertTrue(os.path.exists(scene_path), f"Missing scene deck: {scene_path}")

        with open(scene_path, "r") as f:
            cfg = json.load(f)

        # Enable Riemann solver, disable artificial viscosity and bulk viscosity
        cfg["Solver"]["riemannSolver"] = True
        cfg["Solver"]["viscosity"] = 0.0
        cfg["Solver"]["bulkViscosity"]["quadratic"] = 0.0
        cfg["Solver"]["artificialViscosity"]["alpha"] = 0.0
        cfg["Solver"]["artificialViscosity"]["beta"] = 0.0

        solver = self._solver(cfg, "riemann_deck.json")
        self.assertTrue(solver.riemann_solver)

        rho0 = 2.79e-6
        c0 = 5328.0
        s = 1.34
        up = 1000.0
        p_hugoniot = rho0 * (c0 + s * up) * up  # 18.604 GPa

        # Measure initial total momentum
        m = solver.m.numpy()
        d0 = solver.dump()
        v0 = solver.v.numpy()
        P0 = np.sum(m[:, None] * v0, axis=0)

        # Step 8 steps into shock formation
        dt_list = []
        for _ in range(8):
            solver.step()
            dt_list.append(solver.dt)

        d8 = solver.dump()
        p8 = d8["pressure"]
        p_max = float(np.max(p8))
        v8 = solver.v.numpy()
        m8 = solver.m.numpy()
        P8 = np.sum(m8[:, None] * v8, axis=0)

        # Momentum conservation: linear momentum must be preserved to float32 precision
        mom_err = np.linalg.norm(P8 - P0) / (np.linalg.norm(P0) + 1e-12)
        self.assertLess(mom_err, 1e-5, f"Linear momentum drift {mom_err:.3e} exceeds tolerance")

        # Shock pressure capture within Hugoniot bounds
        self.assertGreater(p_max, 0.9 * p_hugoniot, f"Shock pressure {p_max:.2f} GPa too low vs {p_hugoniot:.2f} GPa")
        self.assertLess(p_max, 1.55 * p_hugoniot, f"Shock pressure {p_max:.2f} GPa overshoots Hugoniot by >55%")

        # Timestep must be significantly larger than with Monaghan viscosity (alpha=1, beta=2 yields ~1.8 ns)
        mean_dt = np.mean(dt_list)
        self.assertGreater(mean_dt, 2.5e-6, f"Mean dt {mean_dt*1e6:.3f} us not elevated vs Monaghan limit")

    def _flyer_deck(self, limiter, riemann=True):
        scene_path = scene("12-00_shock_1d_planar_flyer_plate.json")
        with open(scene_path, "r") as f:
            cfg = json.load(f)
        cfg["Solver"]["riemannSolver"] = riemann
        cfg["Solver"]["viscosity"] = 0.0
        cfg["Solver"]["bulkViscosity"]["quadratic"] = 0.0
        cfg["Solver"]["artificialViscosity"]["alpha"] = 0.0
        cfg["Solver"]["artificialViscosity"]["beta"] = 0.0
        for m in cfg["Materials"]:
            m["riemannLimiter"] = limiter
        return cfg

    @staticmethod
    def _solver(cfg, name):
        """The solver of the modified deck, written to a temporary directory and not into
        data/scenes/; the solver reads the deck only while it is built."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_deck = os.path.join(tmp, name)
            with open(tmp_deck, "w") as f:
                json.dump(cfg, f)
            return WarpSPHSolver(tmp_deck)

    def test_limiter_keeps_shock_and_momentum(self):
        solver = self._solver(self._flyer_deck(True), "_tmp_test_riemann_limiter.json")
        self.assertEqual(float(solver.msp.numpy()[0, ss.MSP_RIEMANN_ETA]), 3.0)
        p_hugoniot = 2.79e-6 * (5328.0 + 1.34 * 1000.0) * 1000.0  # 18.604 GPa
        m = solver.m.numpy()
        P0 = np.sum(m[:, None] * solver.v.numpy(), axis=0)
        for _ in range(8):
            solver.step()
        p_max = float(np.max(solver.dump()["pressure"]))
        P8 = np.sum(solver.m.numpy()[:, None] * solver.v.numpy(), axis=0)
        mom_err = np.linalg.norm(P8 - P0) / (np.linalg.norm(P0) + 1e-12)
        print(f"\n  limiter: p_max {p_max:.3f} GPa = {p_max / p_hugoniot:.3f} p_H, momentum drift {mom_err:.2e}")
        self.assertLess(mom_err, 1e-5)
        self.assertGreater(p_max, 0.9 * p_hugoniot)
        self.assertLess(p_max, 1.55 * p_hugoniot)
        self.assertTrue(np.isfinite(solver.dump()["velocity"]).all())

    def test_limiter_refused_without_riemann_solver(self):
        from warp_sph.solver import DeckRefusedError
        with self.assertRaises(DeckRefusedError):
            self._solver(self._flyer_deck(True, riemann=False), "_tmp_test_riemann_limiter_refused.json")
        with self.assertRaises(DeckRefusedError):
            self._solver(self._flyer_deck(-1.0), "_tmp_test_riemann_limiter_negative.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
