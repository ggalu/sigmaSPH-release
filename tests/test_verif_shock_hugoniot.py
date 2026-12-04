# -*- coding: utf-8 -*-
"""
Verification: 1D planar flyer-plate shock Hugoniot pressure jump.

Validates the Rankine-Hugoniot jump relation for planar impact of Al 2017-T4:
    U_s = c0 + s * u_p
    p_H = rho_0 * U_s * u_p = rho_0 * (c0 + s * u_p) * u_p

For symmetric impact at v0 = 2000 m/s (u_p = 1000 m/s), rho0 = 2790 kg/m^3,
c0 = 5328 m/s, s = 1.34:
    p_H = 18.604 GPa.

This 1D planar flyer-plate deck separates numerical artificial viscosity resolution
effects from axisymmetric 2D geometric focusing (TODO Item 19).
"""
import json
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)
import numpy as np

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "src"))
from warp_sph import WarpSPHSolver


class TestShockHugoniot(unittest.TestCase):
    def test_planar_shock_hugoniot_pressure(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scene_path = scene("12-00_shock_1d_planar_flyer_plate.json")
        self.assertTrue(os.path.exists(scene_path), f"Missing scene deck: {scene_path}")

        solver = WarpSPHSolver(scene_path)
        self.assertEqual(solver.num_particles, 1071)

        # Theoretical Hugoniot parameters for Al 2017-T4
        rho0 = 2.79e-6  # kg/mm^3 == 2790 kg/m^3
        c0 = 5328.0     # mm/ms == 5328 m/s
        s = 1.34
        up = 1000.0     # mm/ms == 1000 m/s
        p_hugoniot = rho0 * (c0 + s * up) * up  # 18.604 GPa

        # Step 8 steps (~12-15 ns) into shock formation
        for _ in range(8):
            solver.step()

        dump = solver.dump()
        p = dump["pressure"]
        p_max = float(np.max(p))

        # Peak shock pressure should match Hugoniot jump within artificial viscosity overshoot
        self.assertGreater(p_max, 0.9 * p_hugoniot, f"Shock pressure {p_max:.2f} GPa too low vs {p_hugoniot:.2f} GPa")
        self.assertLess(p_max, 1.35 * p_hugoniot, f"Shock pressure {p_max:.2f} GPa overshoots Hugoniot by >35%")

    def test_planar_shock_hugoniot_pressure_riemann(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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

        tmp_deck = os.path.join(root, "data", "scenes", "_tmp_shock_hugoniot_riemann.json")
        try:
            with open(tmp_deck, "w") as f:
                json.dump(cfg, f)

            solver = WarpSPHSolver(tmp_deck)
            self.assertTrue(solver.riemann_solver)

            rho0 = 2.79e-6
            c0 = 5328.0
            s = 1.34
            up = 1000.0
            p_hugoniot = rho0 * (c0 + s * up) * up  # 18.604 GPa

            # Step 8 steps (~28 ns) into shock formation
            for _ in range(8):
                solver.step()

            dump = solver.dump()
            p = dump["pressure"]
            p_max = float(np.max(p))

            # Peak shock pressure should match Hugoniot jump cleanly under Godunov pair forces
            self.assertGreater(p_max, 0.9 * p_hugoniot, f"Riemann shock pressure {p_max:.2f} GPa too low vs {p_hugoniot:.2f} GPa")
            self.assertLess(p_max, 1.45 * p_hugoniot, f"Riemann shock pressure {p_max:.2f} GPa overshoots Hugoniot by >45%")
        finally:
            if os.path.exists(tmp_deck):
                os.remove(tmp_deck)


if __name__ == "__main__":
    unittest.main(verbosity=2)
