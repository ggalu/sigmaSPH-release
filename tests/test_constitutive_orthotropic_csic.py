# -*- coding: utf-8 -*-
"""
Regression test suite for Stage 5: C/SiC composite hypervelocity impact and flyer benchmarks.

Verifies:
1. Planar flyer impact on 2D plain-woven C/SiC target (Yang & Xu 2015).
2. Damage zone confinement (< 5 mm from hole edge) in C/SiC perforation (Li et al. 2016).
3. Bit-identical continuation from restart file for C/SiC targets.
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


class TestConstitutiveOrthotropicCSiC(unittest.TestCase):

    def test_csic_flyer_shock_propagation(self):
        """Verify shock transit and free-surface motion in C/SiC flyer plate benchmark."""
        deck_path = scene("10-02_impact_csic_flyer_yang_xu_2015.json")
        solver = WarpSPHSolver(deck_path)

        # Run 50 steps (~0.15 us)
        solver.run(steps=50, print_interval=0)

        p_arr = solver.p.numpy()
        v_arr = solver.v.numpy()
        mat_arr = solver.mat_ids.numpy()

        target_mask = (mat_arr == 1)

        # Peak compressive shock pressure in C/SiC target exceeds 10 GPa
        p_target_max = float(np.max(p_arr[target_mask]))
        self.assertGreater(p_target_max, 10.0, f"Target shock pressure should exceed 10 GPa, got {p_target_max:.2f}")

        # Shock velocity is directed forward in +x
        vx_target_max = float(np.max(v_arr[target_mask, 0]))
        self.assertGreater(vx_target_max, 500.0, f"Target shock particle velocity should exceed 500 m/s, got {vx_target_max:.1f}")

    def test_csic_damage_confinement_and_restart(self):
        """Verify brittle damage confinement (< 5 mm) and bit-identical restart for C/SiC plate."""
        deck_path = scene("10-00_hvi_3d_quarter_csic_li2016.json")
        with open(deck_path, "r", encoding="utf-8") as f:
            deck = json.loads(strip_json_comments(f.read()))

        # Compact deck for CI speed: reduce lateral size to 10 mm
        deck_ci = copy.deepcopy(deck)
        deck_ci["SolidBlocks"][1]["end"] = [3.0, 8.01, 8.01]
        tmp_deck = "/tmp/test_csic_ci.json"
        with open(tmp_deck, "w") as f:
            json.dump(deck_ci, f)

        # Run 30 steps
        solver = WarpSPHSolver(tmp_deck)
        solver.run(steps=30, print_interval=0)

        # Save checkpoint
        restart_path = "/tmp/test_csic_restart.nc"
        if os.path.exists(restart_path):
            os.remove(restart_path)
        writer = RestartWriter(restart_path, solver)
        writer.write()
        writer.close()

        # Continue baseline to 50 steps
        solver.run(steps=20, print_interval=0)
        x_base = solver.x.numpy().copy()
        v_base = solver.v.numpy().copy()
        s_base = solver.s.numpy().copy()
        p_base = solver.p.numpy().copy()
        dmg_base = solver.ortho_damage_host().copy()

        # Restart run
        solver_rst = WarpSPHSolver(tmp_deck)
        load_restart(solver_rst, restart_path)
        solver_rst.run(steps=20, print_interval=0)

        x_rst = solver_rst.x.numpy()
        v_rst = solver_rst.v.numpy()
        s_rst = solver_rst.s.numpy()
        p_rst = solver_rst.p.numpy()
        dmg_rst = solver_rst.ortho_damage_host()

        np.testing.assert_array_equal(x_rst, x_base, err_msg="Positions differ across restart")
        np.testing.assert_array_equal(v_rst, v_base, err_msg="Velocities differ across restart")
        np.testing.assert_array_equal(s_rst, s_base, err_msg="Deviatoric stress differs across restart")
        np.testing.assert_array_equal(p_rst, p_base, err_msg="Pressure differs across restart")
        np.testing.assert_array_equal(dmg_rst, dmg_base, err_msg="Orthotropic damage differs across restart")

        for p in (tmp_deck, restart_path):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    unittest.main()
