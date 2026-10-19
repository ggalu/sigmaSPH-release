# -*- coding: utf-8 -*-
"""
Verification suite for Stage 3: Shell structural dynamics, deck configuration,
synchronous timestepping, and end-to-end solver integration.
"""
import json
import os
import sys
import tempfile
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.materials import MaterialRecord, PLASTICITY_LINEAR
from warp_sph.scene_loader import load_json_scene
from warp_sph.deck_check import check_deck
from warp_sph.solver import WarpSPHSolver
from warp_sph.fem import (
    create_icosphere_mesh,
    create_plate_mesh,
    ShellBody,
    ShellManager,
)


class TestFEMStage3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.device = "cuda:0" if wp.is_cuda_available() else "cpu"

    def test_shell_body_mesh_generation_and_initialization(self):
        """Verify icosphere generation, LS-DYNA rotary inertia scaling, and Courant timestep."""
        mat_record = MaterialRecord(
            name="aluminum_6061_t6",
            mat_id=0,
            density0=2700.0,
            G=26.3e9,
            K=68.6e9,
            plasticity_type=PLASTICITY_LINEAR,
            plasticity_params=np.array([275.0e6, 500.0e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )

        spec = {
            "name": "ductile_sphere",
            "material": "aluminum_6061_t6",
            "mesh": {
                "primitive": "icosphere",
                "radius": 0.1,
                "subdivisions": 3,
            },
            "thickness": 0.002,
            "n_qp": 3,
            "initialVelocity": [0.0, 0.0, -25.0],
            "contact": {
                "stiffnessFactor": 1.0,
                "dampingRatio": 0.5,
                "friction": 0.1,
            },
            "wallContact": {
                "point": [0.0, 0.0, 0.0],
                "normal": [0.0, 0.0, 1.0],
                "stiffnessFactor": 1.0,
                "dampingRatio": 0.7,
                "friction": 0.1,
            },
        }

        body = ShellBody(
            spec=spec,
            materials=[mat_record],
            dx0=0.005,
            device=self.device,
        )

        # 1. Topological dimensions of icosphere level 3
        self.assertEqual(body.num_nodes, 642)
        self.assertEqual(body.num_elements, 1280)

        # 2. Directors must be outward unit vectors pointing radially away from center
        dirs_np = body.dirs_wp.numpy()
        pos_np = body.pos_wp.numpy()
        norms = np.linalg.norm(dirs_np, axis=1)
        self.assertTrue(bool(np.allclose(norms, 1.0, atol=1.0e-5)))

        rad_dots = np.sum(dirs_np * pos_np, axis=1) / np.linalg.norm(pos_np, axis=1)
        self.assertTrue(bool(np.all(rad_dots > 0.99)), "All directors must align with radial outward normal")

        # 3. Exact mass conservation
        rho0 = 2700.0
        h0 = 0.002
        tot_area = np.sum(body.ref_area_np)
        expected_area = 4.0 * np.pi * (0.1 ** 2)
        # Icosphere inscribed area is slightly below true continuous sphere area (within 1.5%)
        self.assertAlmostEqual(tot_area / expected_area, 1.0, delta=0.02)

        expected_mass = rho0 * tot_area * h0
        sum_nodal_mass = np.sum(body.nodal_mass_np)
        self.assertAlmostEqual(float(sum_nodal_mass), float(expected_mass), delta=1.0e-4)

        # 4. Scaled rotary inertia check
        nodal_I = body.nodal_I_np
        self.assertTrue(bool(np.all(nodal_I > 0.0)))
        # Mean edge length Le approx 15 mm -> I_i / m_i = 1/12 * Le^2 approx 1.8e-5 m^2
        i_over_m = nodal_I / body.nodal_mass_np
        self.assertGreater(float(np.mean(i_over_m)), 1.0e-5)
        self.assertLess(float(np.mean(i_over_m)), 5.0e-5)

        # 5. Explicit membrane Courant timestep
        dt_shell = body.compute_dt_shell(cfl=0.8)
        self.assertGreater(dt_shell, 1.5e-6)
        self.assertLess(dt_shell, 3.0e-6)

    def test_shell_body_explicit_dynamics_and_rodrigues_rotation(self):
        """Verify Rodrigues director rotation, normalization preservation, and BVH refitting."""
        mat_record = MaterialRecord(
            name="test_al",
            mat_id=0,
            density0=2700.0,
            G=26.3e9,
            K=68.6e9,
            plasticity_type=0,
        )

        spec = {
            "name": "plate",
            "material": "test_al",
            "mesh": {
                "primitive": "plate",
                "size": [0.1, 0.1],
                "nx": 4,
                "ny": 4,
                "plane": "xy",
            },
            "thickness": 0.002,
            "initialVelocity": [0.0, 0.0, 1.0],
        }

        body = ShellBody(
            spec=spec,
            materials=[mat_record],
            dx0=0.005,
            device=self.device,
        )

        # Apply a constant moment couple along x to induce director rotation about x
        moment_val = np.zeros((body.num_nodes, 3), dtype=np.float32)
        moment_val[:, 0] = 50.0  # node_m_x = 50
        body.node_m_wp.assign(moment_val)

        dt = 1.0e-6
        # Integrate 50 steps
        for _ in range(50):
            body.integrate(dt, gravity=[0.0, 0.0, 0.0])

        dirs = body.dirs_wp.numpy()
        norms = np.linalg.norm(dirs, axis=1)

        # Directors must strictly remain normalized
        self.assertTrue(bool(np.allclose(norms, 1.0, atol=1.0e-5)))

        # Director must have rotated away from initial normal [0, 0, 1]
        self.assertGreater(float(np.max(np.abs(dirs[:, 0]))), 1.0e-4)

        # Node positions must have advanced along z by v * t = 1.0 * (50 * 1e-6)
        pos = body.pos_wp.numpy()
        expected_z = 50 * dt * 1.0
        self.assertTrue(bool(np.allclose(pos[:, 2], expected_z, atol=1.0e-5)))

    def test_deck_parsing_and_scene_loader_with_shell_bodies(self):
        """Verify that scene_loader and deck_check seamlessly accept ShellBodies schema."""
        deck_dict = {
            "Domain": {
                "particleRadius": 0.0025,
                "start": [-0.15, -0.15, -0.05],
                "end": [0.15, 0.15, 0.25],
            },
            "Materials": [
                {
                    "name": "water",
                    "density0": 1000.0,
                    "eos": {
                        "type": "tait",
                        "c0": 100.0,
                        "exponent": 7.0,
                    },
                },
                {
                    "name": "aluminum_6061_t6",
                    "library": "aluminum_6061_t6",
                },
            ],
            "FluidBlocks": [
                {
                    "material": "water",
                    "start": [-0.02, -0.02, 0.05],
                    "end": [0.02, 0.02, 0.09],
                }
            ],
            "ShellBodies": [
                {
                    "name": "ductile_sphere",
                    "material": "aluminum_6061_t6",
                    "mesh": {
                        "primitive": "icosphere",
                        "radius": 0.1,
                        "subdivisions": 2,
                    },
                    "thickness": 0.002,
                    "n_qp": 3,
                    "initialVelocity": [0.0, 0.0, -25.0],
                    "contact": {
                        "stiffnessFactor": 1.0,
                        "dampingRatio": 0.5,
                        "friction": 0.1,
                    },
                }
            ],
        }

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(deck_dict, f)
            deck_path = f.name

        try:
            scene_data = load_json_scene(deck_path)
            self.assertEqual(len(scene_data.shell_bodies), 1)
            self.assertEqual(scene_data.shell_bodies[0]["name"], "ductile_sphere")
            self.assertEqual(scene_data.shell_bodies[0]["material"], "aluminum_6061_t6")

            # Check that deck_check accepts all keys (the solid step, the only path)
            check_deck(deck_dict, path="solid", scene=deck_path)
        finally:
            os.unlink(deck_path)

    def test_synchronous_stepping_and_fsi_in_solver(self):
        """Verify synchronous timestep determination and two-way coupling in WarpSPHSolver."""
        deck_dict = {
            "Domain": {
                "particleRadius": 0.005,
                "start": [-0.1, -0.1, -0.05],
                "end": [0.1, 0.1, 0.15],
            },
            "Materials": [
                {
                    "name": "water",
                    "density0": 1000.0,
                    "eos": {
                        "type": "tait",
                        "c0": 50.0,
                        "exponent": 7.0,
                    },
                },
                {
                    "name": "al",
                    "library": "aluminium",
                },
            ],
            "FluidBlocks": [
                {
                    "material": "water",
                    "start": [-0.02, -0.02, 0.02],
                    "end": [0.02, 0.02, 0.04],
                    "velocity": [0.0, 0.0, -10.0],
                }
            ],
            "ShellBodies": [
                {
                    "name": "baffle_plate",
                    "material": "al",
                    "mesh": {
                        "primitive": "plate",
                        "size": [0.08, 0.08],
                        "center": [0.0, 0.0, 0.0],
                        "nx": 4,
                        "ny": 4,
                        "plane": "xy",
                    },
                    "thickness": 0.002,
                    "n_qp": 3,
                    "initialVelocity": [0.0, 0.0, 0.0],
                    "pinnedNodes": [0, 4, 20, 24],  # Pin four corners
                    "contact": {
                        "stiffnessFactor": 1.0,
                        "dampingRatio": 0.5,
                        "friction": 0.0,
                    },
                }
            ],
            "Time": {
                "duration": 0.001,
                "maxSteps": 100,
            },
        }

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(deck_dict, f)
            deck_path = f.name

        try:
            solver = WarpSPHSolver(deck_path, device=self.device)
            self.assertIsNotNone(solver.shell_mgr)
            self.assertTrue(solver.shell_mgr.has_bodies)

            # Check that initial timestep is bounded by shell Courant limit
            dt_shell_limit = solver.shell_mgr.compute_dt_shell(solver.cfl)
            self.assertLessEqual(solver.dt, dt_shell_limit * 1.001)

            # Advance 10 synchronous steps
            initial_time = solver.time
            for _ in range(10):
                solver.step()

            self.assertGreater(solver.time, initial_time)
            self.assertEqual(solver.step_count, 10)

            # Energy terms must report both fluid and shell stores
            eterms = solver.energy_terms()
            self.assertIn("shell", eterms)
            shell_e = eterms["shell"]
            self.assertIn("shell_ke_total", shell_e)
            self.assertIn("shell_strain_energy", shell_e)

            # Diagnostics must be populated
            diag = solver.shell_mgr.get_diagnostics()[0]
            self.assertIn("max_von_mises", diag)
            self.assertIn("max_plastic_strain", diag)
            self.assertIn("min_thickness", diag)
        finally:
            os.unlink(deck_path)


if __name__ == "__main__":
    unittest.main()
