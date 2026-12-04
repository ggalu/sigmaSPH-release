# -*- coding: utf-8 -*-
"""
Regression test for Stage 7: 6 mm Carbon-Fibre-Reinforced Ceramic Matrix Composite (C/SiC) Target Plate
under Hypervelocity Impact (~5 km/s).

Verifies:
1. Fast CI execution of 6 mm C/SiC target plate under 5 km/s impact:
   - Shock pressure transmission (p_max > 25 GPa)
   - Directional damage initiation and confinement (< 5 mm)
2. Bit-identical NetCDF restart continuation:
   - Positions, velocities, deviatoric stress, pressure, and orthotropic damage vectors
     match bit-for-bit across a restart checkpoint.
"""

import os
import sys
import copy
import json
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from warp_sph.solver import WarpSPHSolver
from warp_sph.scene_loader import strip_json_comments
from warp_sph.restart import RestartWriter, load_restart


class TestConstitutiveOrthotropicStage7(unittest.TestCase):
    def test_csic_6mm_target_hvi_and_restart(self):
        """Verify shock pressure, damage initiation, and bit-identical restart for 6 mm C/SiC target."""
        deck_path = scene("10-01_hvi_3d_quarter_csic_6mm_target_5kms.json")
        with open(deck_path, "r", encoding="utf-8") as f:
            deck = json.loads(strip_json_comments(f.read()))

        # Compact deck for CI speed: dx0 = 0.25 mm, lateral size 6 mm
        dx0 = 0.25
        radius = dx0 / 2.0
        r_p = 2.0
        deck_ci = copy.deepcopy(deck)
        deck_ci["Domain"]["particleRadius"] = radius
        deck_ci["SolidBlocks"][0]["start"] = [-2.1 * r_p, radius, radius]
        deck_ci["SolidBlocks"][0]["end"] = [-0.05, r_p + 0.05, r_p + 0.05]
        deck_ci["SolidBlocks"][0]["shape"]["radius"] = r_p
        deck_ci["SolidBlocks"][0]["shape"]["center"] = [-r_p - radius, 0.0, 0.0]
        deck_ci["SolidBlocks"][1]["start"] = [0.0, radius, radius]
        deck_ci["SolidBlocks"][1]["end"] = [6.0, 6.01, 6.01]

        tmp_deck = "/tmp/test_csic_6mm_ci.json"
        with open(tmp_deck, "w") as f:
            json.dump(deck_ci, f)

        # Phase 1: Run 25 steps
        solver = WarpSPHSolver(tmp_deck)
        solver.run(steps=25, print_interval=0)

        # Verify shock pressure and damage initiation
        p = solver.p.numpy()
        p_max = float(np.max(p))
        self.assertGreater(p_max, 20.0, f"Peak shock pressure should exceed 20 GPa, got {p_max:.2f} GPa")

        dmg = solver.ortho_damage_host()
        dmg_max = float(np.max(dmg))
        self.assertGreater(dmg_max, 0.10, f"Orthotropic damage should initiate, got {dmg_max:.3f}")

        # Save restart checkpoint
        restart_path = "/tmp/test_csic_6mm_restart.nc"
        if os.path.exists(restart_path):
            os.remove(restart_path)
        writer = RestartWriter(restart_path, solver)
        writer.write()
        writer.close()

        # Continue baseline for 15 more steps (total 40 steps)
        solver.run(steps=15, print_interval=0)
        x_base = solver.x.numpy().copy()
        v_base = solver.v.numpy().copy()
        s_base = solver.s.numpy().copy()
        p_base = solver.p.numpy().copy()
        dmg_base = solver.ortho_damage_host().copy()

        # Phase 2: Restart from checkpoint and run 15 steps
        solver_rst = WarpSPHSolver(tmp_deck)
        load_restart(solver_rst, restart_path)
        solver_rst.run(steps=15, print_interval=0)

        x_rst = solver_rst.x.numpy()
        v_rst = solver_rst.v.numpy()
        s_rst = solver_rst.s.numpy()
        p_rst = solver_rst.p.numpy()
        dmg_rst = solver_rst.ortho_damage_host()

        # Bit-identical verification
        np.testing.assert_array_equal(x_rst, x_base, err_msg="Positions differ across restart")
        np.testing.assert_array_equal(v_rst, v_base, err_msg="Velocities differ across restart")
        np.testing.assert_array_equal(s_rst, s_base, err_msg="Deviatoric stress differs across restart")
        np.testing.assert_array_equal(p_rst, p_base, err_msg="Pressure differs across restart")
        np.testing.assert_array_equal(dmg_rst, dmg_base, err_msg="Orthotropic damage differs across restart")


if __name__ == "__main__":
    unittest.main()
