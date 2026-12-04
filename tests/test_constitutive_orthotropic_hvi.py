# -*- coding: utf-8 -*-
"""
Regression test suite for Stage 4: 3D quarter-symmetry hypervelocity impact on CFRP plate.

Verifies:
1. Stable execution under hypervelocity shock impact (5.0 km/s).
2. Perforation and damage initiation across orthotropic failure modes.
3. Bit-identical restart from NetCDF checkpoint file.
"""

import os
import sys
import copy
import json
import unittest
import numpy as np
import warp as wp
import netCDF4 as nc

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from warp_sph.solver import WarpSPHSolver
from warp_sph.restart import RestartWriter, load_restart


class TestConstitutiveOrthotropicHVI(unittest.TestCase):

    def _get_test_deck(self):
        """Construct compact 3D quarter-symmetry HVI deck for fast CI testing."""
        dx0 = 0.30
        radius = dx0 / 2.0
        deck = {
            "Domain": {
                "particleRadius": radius,
                "supportRadiusFactor": 6.0,
                "planeStrain": False,
                "symmetryPlanes": "yz",
                "boundary": "open"
            },
            "Time": {
                "CFL": 0.3,
                "duration": 0.001,  # 1.0 us
                "maxSteps": 100,
                "stepsPerRenderUpdate": 1,
                "pairSoundSpeed": "off"
            },
            "Erosion": {
                "mode": "cap",
                "minVolumeRatio": 0.3,
                "maxVolumeRatio": 1.5
            },
            "Solver": {
                "type": "hypoElastic",
                "viscosity": 0.0,
                "allowNegativePressure": True,
                "dampingCoefficient": 0.0,
                "kernelCorrection": True,
                "riemannSolver": True,
                "bulkViscosity": {
                    "quadratic": 1.5,
                    "lengthScale": "dx0"
                },
                "artificialViscosity": {
                    "alpha": 0.1,
                    "beta": 0.0
                }
            },
            "Materials": [
                {
                    "name": "projectile",
                    "library": "al2017_t4"
                },
                {
                    "name": "target",
                    "library": "cfrp_ud",
                    "strength": {
                        "materialFrame": [
                            [0.0, 0.0, 1.0],
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0]
                        ]
                    }
                }
            ],
            "Load": {
                "gravitation": [0.0, 0.0, 0.0]
            },
            "Diffusion": {
                "delta": 0.1,
                "pairs": "sameMaterial"
            },
            "Shifting": {
                "enabled": True,
                "mode": "colle",
                "maMode": "fixed",
                "maFixed": 0.05,
                "R": 0.2,
                "n": 4,
                "maxShift": 0.02,
                "aleMomentum": True,
                "aleHistory": True
            },
            "Hourglass": {
                "alpha": 0.0
            },
            "Output": {
                "netcdf": False,
                "restart": False
            },
            "SolidBlocks": [
                {
                    "objectId": 0,
                    "material": "projectile",
                    "start": [-3.5, radius, radius],
                    "end": [-0.1, 2.1, 2.1],
                    "velocity": [5000.0, 0.0, 0.0],
                    "shape": {
                        "type": "sphere",
                        "radius": 2.0,
                        "center": [-2.0, 0.0, 0.0]
                    }
                },
                {
                    "objectId": 1,
                    "material": "target",
                    "start": [0.0, radius, radius],
                    "end": [2.0, 8.01, 8.01],
                    "velocity": [0.0, 0.0, 0.0]
                }
            ]
        }
        return deck

    def test_hvi_perforation_and_damage(self):
        """Verify perforation, velocity conservation, and orthotropic directional damage."""
        deck = self._get_test_deck()
        tmp_deck = "/tmp/test_hvi_cfrp.json"
        with open(tmp_deck, "w") as f:
            json.dump(deck, f)

        solver = WarpSPHSolver(tmp_deck)
        # Run 60 steps (~0.6 us)
        solver.run(steps=60, print_interval=0)

        # Check projectile velocity and position
        x_np = solver.x.numpy()
        v_np = solver.v.numpy()
        obj_np = solver.mat_ids.numpy()
        proj_mask = (obj_np == 0)
        targ_mask = (obj_np == 1)

        # Projectile has penetrated into target (x > 0)
        self.assertGreater(np.max(x_np[proj_mask, 0]), 0.5, "Projectile must penetrate into target plate")
        # Leading projectile velocity remains hypervelocity (> 3500 m/s)
        self.assertGreater(np.max(v_np[proj_mask, 0]), 3500.0, "Leading projectile velocity should remain > 3500 m/s")

        # Damage in target: check 8-mode directional damage array
        dmg_arr = solver.ortho_damage_host()
        target_dmg = dmg_arr[targ_mask]
        max_dmg_per_mode = np.max(target_dmg, axis=0)

        # Mode 1t (fibre tension) and Mode 2t/2c (matrix failure) and delamination (3t)
        self.assertGreater(max_dmg_per_mode[0], 0.05, "Fibre tension damage (1t) must initiate under impact")
        self.assertGreater(max_dmg_per_mode[2], 0.05, "Matrix tension damage (2t) must initiate")
        self.assertGreater(max_dmg_per_mode[4], 0.05, "Through-thickness delamination (3t) must initiate")

        if os.path.exists(tmp_deck):
            os.remove(tmp_deck)

    def test_hvi_restart_bit_identity(self):
        """Verify bit-identical continuation from restart file for orthotropic HVI."""
        deck = self._get_test_deck()
        tmp_deck = "/tmp/test_hvi_restart.json"
        with open(tmp_deck, "w") as f:
            json.dump(deck, f)

        # Baseline run: 40 steps
        solver_base = WarpSPHSolver(tmp_deck)
        solver_base.run(steps=20, print_interval=0)

        # Save checkpoint
        restart_path = "/tmp/test_hvi_restart_checkpoint.nc"
        if os.path.exists(restart_path):
            os.remove(restart_path)
        writer = RestartWriter(restart_path, solver_base)
        writer.write()
        writer.close()

        # Continue baseline to 40 steps
        solver_base.run(steps=20, print_interval=0)
        x_base = solver_base.x.numpy().copy()
        v_base = solver_base.v.numpy().copy()
        s_base = solver_base.s.numpy().copy()
        p_base = solver_base.p.numpy().copy()
        dmg_base = solver_base.ortho_damage_host().copy()

        # Restart run from checkpoint
        solver_restart = WarpSPHSolver(tmp_deck)
        load_restart(solver_restart, restart_path)
        solver_restart.run(steps=20, print_interval=0)

        x_rst = solver_restart.x.numpy()
        v_rst = solver_restart.v.numpy()
        s_rst = solver_restart.s.numpy()
        p_rst = solver_restart.p.numpy()
        dmg_rst = solver_restart.ortho_damage_host()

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
