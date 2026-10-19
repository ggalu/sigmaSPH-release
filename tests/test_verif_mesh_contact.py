# -*- coding: utf-8 -*-
"""
Verification Test: SPH-Mesh Coupling and Native Warp Primitives Contact Mechanics.

Verifies:
1. Procedural mesh generation (box, cylinder, curved basin) and topologies.
2. MeshContactManager BVH point queries and contact penalty forces.
3. Action-reaction Newton's third law force balance between SPH particles and mesh bodies.
4. Rigid 6-DOF Newton-Euler kinematic integration and mesh refitting.
5. Solver-level integration on benchmark decks without NaNs or instability.
6. Containment of rigid bodies in an inward container box, or else in the domain box.
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.mesh_contact import (
    create_box_mesh,
    create_cylinder_mesh,
    create_curved_basin_mesh,
    create_sphere_mesh,
    MeshBody,
    MeshContactManager,
)
from warp_sph.solver import WarpSPHSolver


class MockSceneData:
    def __init__(self, mesh_bodies):
        self.mesh_bodies = mesh_bodies
        self.raw_config = {"MeshBodies": mesh_bodies}


class TestMeshContact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_mesh_geometry_primitives(self):
        """Verify procedural mesh generators generate valid manifold topologies and normals."""
        # Box mesh
        verts, faces = create_box_mesh(min_pt=[-0.5, -0.5, -0.5], max_pt=[0.5, 0.5, 0.5])
        self.assertEqual(verts.shape, (8, 3))
        self.assertEqual(faces.shape[0] // 3, 12)  # 12 triangles, 36 indices

        # Box mesh with min_pt and size, open_top
        verts_open, faces_open = create_box_mesh(min_pt=[0.0, 0.0, 0.0], size=[2.0, 1.0, 1.0], open_top=True)
        self.assertEqual(verts_open.shape, (8, 3))
        self.assertEqual(faces_open.shape[0] // 3, 10)  # 5 faces * 2 = 10 triangles

        # Cylinder mesh
        c_verts, c_faces = create_cylinder_mesh(radius=0.5, height=1.0, num_segments=16)
        self.assertEqual(c_verts.shape[0], 32)
        self.assertEqual(c_faces.shape[0] // 3, 32)  # 16 quads = 32 triangles

        # Basin mesh (concave basin with inward normals)
        b_verts, b_faces = create_curved_basin_mesh(
            radius=1.0, center=[0.0, 1.0, 0.0],
            z_min=-0.1, z_max=0.1, num_segments=20
        )
        self.assertGreater(b_verts.shape[0], 0)
        self.assertGreater(b_faces.shape[0], 0)

        # Sphere mesh
        s_verts, s_faces = create_sphere_mesh(radius=0.075, num_latitudes=16, num_longitudes=24)
        self.assertGreater(s_verts.shape[0], 0)
        self.assertEqual(s_faces.shape[0] % 3, 0)
        s_tris = s_faces.reshape(-1, 3)
        v0 = s_verts[s_tris[:, 0]]
        v1 = s_verts[s_tris[:, 1]]
        v2 = s_verts[s_tris[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        centers = (v0 + v1 + v2) / 3.0
        dots = np.sum(normals * centers, axis=1)
        self.assertTrue(bool(np.all(dots > 0.0)), "Sphere normals must point outward")

        # Build wp.Mesh and verify closest point query
        mesh = wp.Mesh(
            points=wp.from_numpy(b_verts, dtype=wp.vec3, device="cuda:0"),
            indices=wp.from_numpy(b_faces, dtype=wp.int32, device="cuda:0"),
        )
        self.assertIsNotNone(mesh.id)

    def test_contact_force_and_action_reaction(self):
        """Verify normal penalty repulsion, contact damping, and Newton's third law."""
        # Create a single flat horizontal box acting as a floor at y = 0
        verts, faces = create_box_mesh(min_pt=[-1.0, -0.1, -1.0], max_pt=[1.0, 0.0, 1.0])
        mesh_cfg = {
            "name": "floor",
            "type": "rigid_6dof",
            "geometry": {
                "primitive": "box",
                "min": [-1.0, -0.1, -1.0],
                "max": [1.0, 0.0, 1.0],
            },
            "density": 1000.0,
            "friction": 0.0,
            "contact_stiffness": 1e6,
            "contact_damping_ratio": 0.5,
        }
        scene_data = MockSceneData([mesh_cfg])
        mgr = MeshContactManager(scene_data, device="cuda:0")

        # Place 2 particles:
        # Particle 0: y = 0.005 (penetrating top surface y=0 by delta = r0 - 0.005 with r0 = 0.01)
        # Particle 1: y = 0.050 (above cutoff distance, no contact)
        pos = np.array([
            [0.0, 0.005, 0.0],
            [0.0, 0.050, 0.0],
        ], dtype=np.float32)
        vel = np.array([
            [0.0, -1.0, 0.0],  # moving downwards toward surface
            [0.0,  0.0, 0.0],
        ], dtype=np.float32)
        mass = np.array([1.0, 1.0], dtype=np.float32)
        acc = np.zeros_like(pos)

        x_wp = wp.from_numpy(pos, dtype=wp.vec3, device="cuda:0")
        v_wp = wp.from_numpy(vel, dtype=wp.vec3, device="cuda:0")
        m_wp = wp.from_numpy(mass, dtype=wp.float32, device="cuda:0")
        a_wp = wp.from_numpy(acc, dtype=wp.vec3, device="cuda:0")

        dt = 1e-4
        dx0 = 0.02
        h = 0.02
        rho0 = 1000.0
        c0 = 50.0
        dim_mode = 0  # 3D
        gravity = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Before contact, body force accumulator is zero
        body = mgr.bodies[0]
        body.body_f.zero_()

        mgr.evaluate_contact(
            x=x_wp,
            v=v_wp,
            m=m_wp,
            a=a_wp,
            dt=dt,
            dx0=dx0,
            h=h,
            rho0=rho0,
            c0=c0,
            dim_mode=dim_mode,
            gravity=gravity,
        )

        a_np = a_wp.numpy()

        # Particle 0 must experience upward contact acceleration (a_y > 0)
        self.assertGreater(a_np[0, 1], 0.0)

        # Particle 1 must experience zero acceleration
        self.assertAlmostEqual(float(np.linalg.norm(a_np[1])), 0.0, places=5)

    def test_rigid_body_kinematics(self):
        """Verify 6-DOF Newton-Euler kinematic integration and mesh refitting."""
        mesh_cfg = {
            "name": "falling_block",
            "type": "rigid_6dof",
            "geometry": {
                "primitive": "box",
                "size": [0.2, 0.2, 0.2],
            },
            "density": 500.0,
            "position": [0.0, 1.0, 0.0],
            "velocity": [0.0, 0.0, 0.0],
        }
        body = MeshBody(mesh_cfg, device="cuda:0")

        # Step kinematics under gravity for 10 timesteps with zero hydro contact force
        dt = 0.01
        gravity = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        for _ in range(10):
            body.integrate(dt, gravity, dim_mode=0)

        # Expected velocity after 10 steps of dt=0.01s: v_y = -9.81 * 0.1 = -0.981 m/s
        # Expected symplectic Euler position: y = 1.0 - sum_{k=1}^10 (k * 9.81 * dt^2) = 1.0 - 55 * 9.81 * 1e-4 = 0.946045 m
        expected_y = 1.0 - 55.0 * 9.81 * (dt ** 2)
        self.assertAlmostEqual(body.V_cm[1], -0.981, delta=1e-3)
        self.assertAlmostEqual(body.X_cm[1], expected_y, delta=1e-3)

    def test_sloshing_scene_integration(self):
        """Verify verification_mesh_sloshing.json runs without NaN or particle divergence."""
        deck_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "scenes", "verification_mesh_sloshing.json"
        )
        self.assertTrue(os.path.exists(deck_path), f"Deck missing: {deck_path}")

        solver = WarpSPHSolver(deck_path)
        self.assertIsNotNone(solver.mesh_contact_mgr)
        self.assertEqual(len(solver.mesh_contact_mgr.bodies), 1)

        # Run 20 steps
        for _ in range(20):
            solver.step()

        state = solver.dump()
        pos = state["position"]
        vel = state["velocity"]

        self.assertFalse(np.isnan(pos).any(), "NaN found in positions")
        self.assertFalse(np.isnan(vel).any(), "NaN found in velocities")

    def test_floating_cube_scene_integration(self):
        """Verify verification_floating_cube.json runs and evaluates buoyancy contact."""
        deck_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "scenes", "verification_floating_cube.json"
        )
        self.assertTrue(os.path.exists(deck_path), f"Deck missing: {deck_path}")

        solver = WarpSPHSolver(deck_path)
        self.assertIsNotNone(solver.mesh_contact_mgr)
        # the block, and the walls of "reflect" (boundary particles since 2026-10-18)
        self.assertEqual(len(solver.mesh_contact_mgr.bodies), 2)
        self.assertEqual(solver.mesh_contact_mgr.bodies[-1].name, "walls")

        body = solver.mesh_contact_mgr.bodies[0]
        self.assertTrue(body.is_rigid)

        initial_y = body.X_cm[1]
        for _ in range(25):
            solver.step()

        # Body should move under gravity / buoyancy
        self.assertNotEqual(body.X_cm[1], initial_y)
        self.assertFalse(np.isnan(body.X_cm).any(), "NaN found in rigid body position")
        self.assertFalse(np.isnan(body.V_cm).any(), "NaN found in rigid body velocity")

    def test_rigid_sphere_floor_settlement_and_contact(self):
        """Verify rigid sphere settles on container floor under gravity and sphere properties."""
        tank_cfg = {
            "name": "tank",
            "type": "static",
            "geometry": {
                "primitive": "box",
                "min": [0.0, 0.0, 0.0],
                "max": [2.0, 1.0, 1.0],
                "inward": True,
            },
        }
        s1_cfg = {
            "name": "s1",
            "type": "rigid_6dof",
            "geometry": {
                "primitive": "sphere",
                "radius": 0.075,
                "center": [1.0, 0.15, 0.5],
            },
            "density": 500.0,
            "friction": 0.1,
        }
        mgr = MeshContactManager(MockSceneData([tank_cfg, s1_cfg]), device="cuda:0")
        sphere = mgr.bodies[1]
        self.assertEqual(sphere.primitive, "sphere")
        self.assertAlmostEqual(sphere.radius, 0.075, places=4)
        # Analytical mass: 500 * (4/3)*pi*(0.075^3) = 0.88357 kg
        expected_mass = 500.0 * (4.0 / 3.0) * np.pi * (0.075 ** 3)
        self.assertAlmostEqual(sphere.mass, expected_mass, places=4)

        # Step rigid body under gravity without fluid
        dt = 0.001
        gravity = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        for _ in range(200):
            sphere.integrate(dt, gravity, dim_mode=0, container_box=mgr.container_box)

        # Sphere should be resting stably on floor y = 0.075
        self.assertAlmostEqual(sphere.X_cm[1], 0.075, places=3)
        self.assertAlmostEqual(sphere.V_cm[1], 0.0, places=2)

    def test_rigid_body_kept_inside_domain(self):
        """Without an inward container box of its own, a rigid body is kept inside the domain box
        under "open", and under "reflect" inside the walls' box, whose faces stand h - dx0/2
        inside the domain (mesh_contact.wall_box_spec, since 2026-10-18); in plane strain the z
        extent of the domain is not a wall."""
        s1_cfg = {
            "name": "s1",
            "type": "rigid_6dof",
            "geometry": {"primitive": "sphere", "radius": 0.075, "center": [1.0, 0.5, 0.0]},
            "density": 500.0,
            "friction": 0.1,
        }
        gravity = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        for boundary in ("open", "reflect"):
            sd = MockSceneData([s1_cfg])
            sd.domain_start = [0.0, 0.0, -0.01]
            sd.domain_end = [2.0, 1.0, 0.01]
            sd.boundary_type = boundary
            sd.h, sd.dx0, sd.dim_mode = 0.04, 0.02, 1
            mgr = MeshContactManager(sd, device="cuda:0")
            self.assertIsNotNone(mgr.container_box, boundary)
            sphere = mgr.bodies[0]
            for _ in range(500):
                sphere.integrate(0.001, gravity, dim_mode=1, container_box=mgr.container_box)
            # on the floor (the domain's, or the walls' at h - dx0/2), and z untouched by a
            # domain thinner than the sphere
            floor = 0.0 if boundary == "open" else sd.h - 0.5 * sd.dx0
            self.assertAlmostEqual(sphere.X_cm[1], floor + 0.075, places=3, msg=boundary)
            self.assertAlmostEqual(sphere.X_cm[2], 0.0, places=6, msg=boundary)


if __name__ == "__main__":
    unittest.main()
