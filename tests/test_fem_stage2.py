# -*- coding: utf-8 -*-
"""
Verification tests for Stage 2 of the sigmaSPH FEM shell implementation:
  1. Two-way SPH-shell FSI interaction with exact action-reaction and momentum conservation.
  2. Two-sided contact kinematics (repulsion on both positive and negative normal faces).
  3. Rigid planar wall penalty contact with half-thickness offset.
  4. Dynamic GPU BVH refitting (wp.Mesh.refit) under large nodal deformation.
"""
from __future__ import annotations

import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.fem import ShellFSICoupling, RigidWallContact


class TestFEMStage2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.device = "cuda:0" if wp.is_cuda_available() else "cpu"

    def test_fsi_action_reaction_and_momentum_conservation(self):
        """Verify that FSI contact strictly conserves linear and angular momentum."""
        # Single horizontal triangle facet in XY plane at z = 0
        verts_np = np.array([
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
        ], dtype=np.float32)
        faces_np = np.array([0, 1, 2], dtype=np.int32)

        mesh = wp.Mesh(
            points=wp.from_numpy(verts_np, dtype=wp.vec3, device=self.device),
            indices=wp.from_numpy(faces_np, dtype=int, device=self.device),
        )

        h_shell = 0.002
        coupling = ShellFSICoupling(
            shell_mesh=mesh,
            elem_nodes=faces_np.reshape(1, 3),
            shell_thickness=h_shell,
            stiffness_factor=1.0,
            damping_ratio=0.5,
            friction=0.0,
            device=self.device,
        )

        # Place SPH particle above triangle centroid: x=0.03, y=0.03, z=0.0015
        # Clearance radius r0 = 0.5 * dx0 + 0.5 * h_shell = 0.5*0.004 + 0.001 = 0.003
        dx0 = 0.004
        part_pos = np.array([[0.03, 0.03, 0.0015]], dtype=np.float32)
        part_vel = np.array([[0.0, 0.0, -2.0]], dtype=np.float32)
        part_mass = np.array([0.05], dtype=np.float32)

        part_x_wp = wp.from_numpy(part_pos, dtype=wp.vec3, device=self.device)
        part_v_wp = wp.from_numpy(part_vel, dtype=wp.vec3, device=self.device)
        part_m_wp = wp.from_numpy(part_mass, dtype=float, device=self.device)
        part_a_wp = wp.zeros(1, dtype=wp.vec3, device=self.device)
        shell_node_f = wp.zeros(3, dtype=wp.vec3, device=self.device)

        coupling.evaluate(
            particle_x=part_x_wp,
            particle_v=part_v_wp,
            particle_m=part_m_wp,
            particle_a=part_a_wp,
            shell_node_force=shell_node_f,
            dx0=dx0,
            h_sph=0.006,
            rho0=1000.0,
            c0=50.0,
            dim_mode=0,
        )

        a_np = part_a_wp.numpy()[0]
        f_nodes_np = shell_node_f.numpy()

        # 1. Contact must activate
        diag = coupling.get_diagnostics()
        self.assertEqual(diag["contact_count"], 1)

        # 2. Particle must accelerate upward (+z) away from the facet
        self.assertGreater(float(a_np[2]), 0.0)

        # 3. Total force on particle
        F_particle = part_mass[0] * a_np

        # 4. Total reaction force on shell vertices
        F_shell_sum = np.sum(f_nodes_np, axis=0)

        # Newton's Third Law: F_particle + F_shell_sum == 0
        diff_linear = np.linalg.norm(F_particle + F_shell_sum)
        self.assertAlmostEqual(float(diff_linear), 0.0, places=4)

        # 5. Angular momentum balance about the origin
        torque_particle = np.cross(part_pos[0], F_particle)
        torque_shell = np.zeros(3)
        for i in range(3):
            torque_shell += np.cross(verts_np[i], f_nodes_np[i])

        # Because contact occurs at contact point cp = [0.03, 0.03, 0.0],
        # torque on shell matches cp x F_shell.
        cp = np.array([0.03, 0.03, 0.0])
        diff_torque = np.linalg.norm(torque_shell + np.cross(cp, F_particle))
        self.assertAlmostEqual(float(diff_torque), 0.0, places=4)

    def test_two_sided_contact_kinematics(self):
        """Verify that SPH particles on both +z and -z faces repel outward correctly."""
        verts_np = np.array([
            [-0.1, -0.1, 0.0],
            [ 0.1, -0.1, 0.0],
            [ 0.0,  0.1, 0.0],
        ], dtype=np.float32)
        faces_np = np.array([0, 1, 2], dtype=np.int32)

        mesh = wp.Mesh(
            points=wp.from_numpy(verts_np, dtype=wp.vec3, device=self.device),
            indices=wp.from_numpy(faces_np, dtype=int, device=self.device),
        )

        coupling = ShellFSICoupling(
            shell_mesh=mesh,
            elem_nodes=faces_np.reshape(1, 3),
            shell_thickness=0.002,
            stiffness_factor=1.0,
            damping_ratio=0.5,
            device=self.device,
        )

        # Particle 0 on +z side approaching downward
        # Particle 1 on -z side approaching upward
        part_pos = np.array([
            [0.0, 0.0,  0.0015],
            [0.0, 0.0, -0.0015],
        ], dtype=np.float32)
        part_vel = np.array([
            [0.0, 0.0, -1.0],
            [0.0, 0.0,  1.0],
        ], dtype=np.float32)
        part_mass = np.array([0.01, 0.01], dtype=np.float32)

        part_x_wp = wp.from_numpy(part_pos, dtype=wp.vec3, device=self.device)
        part_v_wp = wp.from_numpy(part_vel, dtype=wp.vec3, device=self.device)
        part_m_wp = wp.from_numpy(part_mass, dtype=float, device=self.device)
        part_a_wp = wp.zeros(2, dtype=wp.vec3, device=self.device)
        shell_node_f = wp.zeros(3, dtype=wp.vec3, device=self.device)

        coupling.evaluate(
            particle_x=part_x_wp,
            particle_v=part_v_wp,
            particle_m=part_m_wp,
            particle_a=part_a_wp,
            shell_node_force=shell_node_f,
            dx0=0.004,
            h_sph=0.006,
            rho0=1000.0,
            c0=50.0,
        )

        a_np = part_a_wp.numpy()

        # Particle 0 on +z face must accelerate in +z
        self.assertGreater(float(a_np[0, 2]), 0.0)

        # Particle 1 on -z face must accelerate in -z
        self.assertLess(float(a_np[1, 2]), 0.0)

    def test_rigid_wall_contact_with_half_thickness(self):
        """Verify rigid wall penalty contact with half-thickness offset."""
        wall = RigidWallContact(
            point=[0.0, 0.0, 0.0],
            normal=[0.0, 0.0, 1.0],
            stiffness=1.0e6,
            damping_ratio=0.5,
            friction=0.0,
            device=self.device,
        )

        h_val = 0.002
        # Node 0: penetrating (z = 0.0004, outer surface at z - h/2 = -0.0006)
        # Node 1: clear (z = 0.005, outer surface at z - h/2 = 0.004)
        pos_np = np.array([
            [0.0, 0.0, 0.0004],
            [0.0, 0.0, 0.0050],
        ], dtype=np.float32)
        vel_np = np.array([
            [0.0, 0.0, -1.0],
            [0.0, 0.0,  0.0],
        ], dtype=np.float32)
        mass_np = np.array([0.1, 0.1], dtype=np.float32)
        thick_np = np.array([h_val, h_val], dtype=np.float32)

        pos_wp = wp.from_numpy(pos_np, dtype=wp.vec3, device=self.device)
        vel_wp = wp.from_numpy(vel_np, dtype=wp.vec3, device=self.device)
        mass_wp = wp.from_numpy(mass_np, dtype=float, device=self.device)
        thick_wp = wp.from_numpy(thick_np, dtype=float, device=self.device)
        force_wp = wp.zeros(2, dtype=wp.vec3, device=self.device)

        wall.evaluate(pos_wp, vel_wp, mass_wp, thick_wp, force_wp)

        f_np = force_wp.numpy()
        diag = wall.get_diagnostics()

        # Node 0 must experience upward normal repulsion (+z)
        self.assertGreater(float(f_np[0, 2]), 0.0)
        self.assertAlmostEqual(diag["max_penetration"], 0.0006, places=5)

        # Node 1 must experience zero force
        self.assertAlmostEqual(float(np.linalg.norm(f_np[1])), 0.0, places=6)

    def test_dynamic_bvh_refitting(self):
        """Verify that wp.Mesh.refit correctly updates collision queries after deformation."""
        verts_np = np.array([
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
        ], dtype=np.float32)
        faces_np = np.array([0, 1, 2], dtype=np.int32)

        pts_wp = wp.from_numpy(verts_np, dtype=wp.vec3, device=self.device)
        mesh = wp.Mesh(
            points=pts_wp,
            indices=wp.from_numpy(faces_np, dtype=int, device=self.device),
        )

        coupling = ShellFSICoupling(
            shell_mesh=mesh,
            elem_nodes=faces_np.reshape(1, 3),
            shell_thickness=0.002,
            stiffness_factor=1.0,
            damping_ratio=0.5,
            device=self.device,
        )

        # Particle placed at z = 0.05 (too far to contact initially at z=0)
        part_pos = np.array([[0.03, 0.03, 0.05]], dtype=np.float32)
        part_x_wp = wp.from_numpy(part_pos, dtype=wp.vec3, device=self.device)
        part_v_wp = wp.zeros(1, dtype=wp.vec3, device=self.device)
        part_m_wp = wp.from_numpy(np.array([0.01], dtype=np.float32), dtype=float, device=self.device)
        part_a_wp = wp.zeros(1, dtype=wp.vec3, device=self.device)
        shell_node_f = wp.zeros(3, dtype=wp.vec3, device=self.device)

        # Query before deformation -> no contact
        coupling.evaluate(part_x_wp, part_v_wp, part_m_wp, part_a_wp, shell_node_f, dx0=0.004, h_sph=0.006, rho0=1000.0, c0=50.0)
        self.assertEqual(coupling.get_diagnostics()["contact_count"], 0)

        # Deform mesh upward so that midsurface is at z = 0.049
        deformed_verts = verts_np.copy()
        deformed_verts[:, 2] = 0.049
        pts_wp.assign(deformed_verts)

        # Refit GPU BVH
        mesh.refit()

        # Query after deformation -> contact must now activate!
        part_a_wp.zero_()
        shell_node_f.zero_()
        coupling.evaluate(part_x_wp, part_v_wp, part_m_wp, part_a_wp, shell_node_f, dx0=0.004, h_sph=0.006, rho0=1000.0, c0=50.0)
        self.assertEqual(coupling.get_diagnostics()["contact_count"], 1)
        self.assertGreater(float(part_a_wp.numpy()[0, 2]), 0.0)


    def test_one_sided_contact_returns_crossed_particle(self):
        """A particle found outside a closed shell that contains the fluid is put back on the
        contact surface, its velocity into the shell is removed, the displacement is carried
        by u (the integrator rebuilds x = x0 + u), and the shell receives the opposite impulse."""
        verts_np = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                            dtype=np.float32)
        faces_np = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                             [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int32)
        mesh = wp.Mesh(points=wp.from_numpy(verts_np, dtype=wp.vec3, device=self.device),
                       indices=wp.from_numpy(faces_np.flatten(), dtype=int, device=self.device))
        coupling = ShellFSICoupling(shell_mesh=mesh, elem_nodes=faces_np, shell_thickness=0.02,
                                    one_sided=True, device=self.device)
        dx0, mass, dt = 0.05, 2.0, 1.0e-3
        x_start = np.array([[0.4, 0.4, 0.4]], dtype=np.float32)    # x + y + z = 1.2: outside
        v_start = np.array([[50.0, 50.0, 50.0]], dtype=np.float32)  # moving outward, fast
        x = wp.from_numpy(x_start, dtype=wp.vec3, device=self.device)
        v = wp.from_numpy(v_start, dtype=wp.vec3, device=self.device)
        u = wp.zeros(1, dtype=wp.vec3, device=self.device)
        m = wp.from_numpy(np.array([mass], dtype=np.float32), dtype=float, device=self.device)
        a = wp.zeros(1, dtype=wp.vec3, device=self.device)
        f = wp.zeros(len(verts_np), dtype=wp.vec3, device=self.device)
        coupling.evaluate(particle_x=x, particle_v=v, particle_m=m, particle_a=a,
                          shell_node_force=f, dx0=dx0, rho0=1.0, c0=10.0, dt=dt, particle_u=u)

        n_out = np.ones(3) / np.sqrt(3.0)
        xn, vn, un = x.numpy()[0], v.numpy()[0], u.numpy()[0]
        self.assertEqual(coupling.get_diagnostics()["crossed_count"], 1)
        self.assertLess(float(np.dot(xn, n_out)), 1.0 / np.sqrt(3.0), "particle not back inside")
        np.testing.assert_allclose(un, xn - x_start[0], atol=1e-6)
        self.assertAlmostEqual(float(np.dot(vn, n_out)), 0.0, places=4)
        # momentum: the shell receives what the particle lost
        np.testing.assert_allclose(f.numpy().sum(axis=0), -mass * (vn - v_start[0]) / dt, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
