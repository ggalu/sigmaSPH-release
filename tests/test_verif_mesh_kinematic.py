# -*- coding: utf-8 -*-
"""
Verification test: kinematic mesh bodies, the contact at a convex edge, and the shift hold.

A kinematic mesh body (CODE_DESCRIPTION §4.6) translates at its constant `velocity`; the
force the particles exert on it is recorded each step, with the work its drive puts in. The
test checks the following.

1. The vertices of a kinematic box advance by V t, their velocities equal V, and the
   translation is summed in float64.
2. The recorded force is minus the sum of the contact forces on the particles, and the work
   is -F . V dt.
3. A static body does not move.
4. At a convex edge (the cutting edge of the tool of data/models/cutting_tool_2d.obj) the
   contact acts along the direction from the edge to the particle, at the true distance: a
   particle beside the edge farther than r0 gets no force, and one nearer than r0 is pushed
   straight away from the edge. Before 2026-10-17 the distance was taken along the normal of
   the face returned, which is negative there, and both particles were pushed toward the tool.
5. With shiftInContact false, the particles in contact, and only those, are flagged.
6. A missing mesh_file raises FileNotFoundError instead of falling back to a box.
7. The cutting deck constructs, takes a few steps with its tool translated, and lists W_tool
   in its energy balance.
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from warp_sph.mesh_contact import MeshBody, MeshContactManager  # noqa: E402

DEV = "cuda:0"
TOOL_OBJ = os.path.join(ROOT, "data", "models", "cutting_tool_2d.obj")
GAMMA = np.radians(10.0)
N_RAKE = np.array([-np.cos(GAMMA), np.sin(GAMMA), 0.0])
# 0.002 in front of the flat of the rake face, at height 0.3
P_RAKE = (np.array([0.3 * np.tan(GAMMA), 0.3, 0.0]) + 0.002 * N_RAKE).tolist()


class MockSceneData:
    def __init__(self, mesh_bodies):
        self.mesh_bodies = mesh_bodies
        self.raw_config = {"MeshBodies": mesh_bodies}


def contact(mgr, pos, vel, dt=1.0e-4, dx0=0.01, h=0.03, dim_mode=1):
    """One contact pass on particles of unit mass; returns the accelerations it added."""
    n = len(pos)
    x = wp.array(np.asarray(pos, dtype=np.float32), dtype=wp.vec3, device=DEV)
    v = wp.array(np.asarray(vel, dtype=np.float32), dtype=wp.vec3, device=DEV)
    m = wp.array(np.ones(n, dtype=np.float32), dtype=float, device=DEV)
    a = wp.zeros(n, dtype=wp.vec3, device=DEV)
    mgr.evaluate_contact(x, v, m, a, dt, dx0, h, 1.0, 1.0, dim_mode,
                         np.zeros(3, dtype=np.float32))
    return a.numpy().astype(np.float64)


class TestKinematicMesh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_translation(self):
        V = np.array([-10.0, 0.5, 0.0])
        mgr = MeshContactManager(MockSceneData([{
            "name": "slider", "type": "kinematic",
            "geometry": {"primitive": "box", "min": [0.0, 0.0, -0.5], "max": [1.0, 1.0, 0.5]},
            "position": [2.0, 0.0, 0.0], "velocity": V.tolist()}]), DEV)
        b = mgr.bodies[0]
        p0 = b.mesh.points.numpy().astype(np.float64)
        np.testing.assert_allclose(b.mesh.velocities.numpy(), np.tile(V, (8, 1)), rtol=0, atol=0)
        self.assertAlmostEqual(float(p0[:, 0].min()), 2.0, places=6)
        dt, n = 1.0e-3, 50
        for _ in range(n):
            contact(mgr, [[-5.0, -5.0, 0.0]], [[0.0, 0.0, 0.0]], dt=dt)
        np.testing.assert_allclose(b.travel, V * n * dt, rtol=1e-12)
        np.testing.assert_allclose(b.mesh.points.numpy(), p0 + V * n * dt, atol=2e-6)
        np.testing.assert_allclose(b.mesh.velocities.numpy(), np.tile(V, (8, 1)), atol=0)

    def test_force_and_work(self):
        V = np.array([-1.0, 0.0, 0.0])
        mgr = MeshContactManager(MockSceneData([{
            "name": "pusher", "type": "kinematic",
            "geometry": {"primitive": "box", "min": [0.0, 0.0, -0.5], "max": [1.0, 1.0, 0.5]},
            "velocity": V.tolist(), "contact_stiffness": 100.0}]), DEV)
        b = mgr.bodies[0]
        # three particles in front of the face x = 0, two inside the envelope r0 = 0.005
        pos = [[-0.002, 0.3, 0.0], [-0.004, 0.6, 0.0], [-0.02, 0.5, 0.0]]
        dt = 1.0e-4
        a = contact(mgr, pos, np.zeros((3, 3)), dt=dt)
        self.assertGreater(-a[0, 0], 0.0)
        self.assertGreater(-a[1, 0], 0.0)
        self.assertEqual(float(np.abs(a[2]).max()), 0.0)
        np.testing.assert_allclose(b.last_force, -a.sum(axis=0), rtol=1e-6)
        self.assertAlmostEqual(b.work, -float(np.dot(b.last_force, V)) * dt, delta=1e-12)
        self.assertGreater(b.work, 0.0)

    def test_static_does_not_move(self):
        mgr = MeshContactManager(MockSceneData([{
            "name": "wall", "type": "static",
            "geometry": {"primitive": "box", "min": [0.0, 0.0, -0.5], "max": [1.0, 1.0, 0.5]},
            "velocity": [3.0, 0.0, 0.0]}]), DEV)
        b = mgr.bodies[0]
        p0 = b.mesh.points.numpy().copy()
        for _ in range(5):
            contact(mgr, [[-0.002, 0.5, 0.0]], [[0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(b.mesh.points.numpy(), p0)
        self.assertFalse(b.is_kinematic)

    def test_convex_edge(self):
        mgr = MeshContactManager(MockSceneData([{
            "name": "tool", "type": "static", "mesh_file": TOOL_OBJ,
            "contact_stiffness": 100.0, "contact_damping_ratio": 0.0}]), DEV)
        # r0 = dx0/2 = 0.005; the edge is at the origin, the rake face rises from it at 10 deg
        # from the vertical, the clearance face at 7 deg above the horizontal
        a = contact(mgr, [[-0.008, 0.0, 0.0], [-0.004, 0.0, 0.0], P_RAKE], np.zeros((3, 3)))
        self.assertEqual(float(np.abs(a[0]).max()), 0.0, "beside the edge beyond r0: no force")
        self.assertLess(a[1, 0], 0.0)
        self.assertAlmostEqual(a[1, 1] / a[1, 0], 0.0, places=3)     # straight away from the edge
        self.assertAlmostEqual(-a[1, 0], 100.0 * (0.005 - 0.004), delta=1e-4)
        f = a[2, :2] / np.linalg.norm(a[2, :2])
        np.testing.assert_allclose(f, N_RAKE[:2], atol=1e-5)           # flat of the rake face

    def test_shift_hold_flag(self):
        mgr = MeshContactManager(MockSceneData([{
            "name": "tool", "type": "kinematic", "mesh_file": TOOL_OBJ,
            "velocity": [-1.0, 0.0, 0.0], "shiftInContact": False}]), DEV)
        self.assertTrue(mgr.blocks_shift)
        contact(mgr, [[-0.004, 0.0, 0.0], [-0.02, 0.0, 0.0], P_RAKE], np.zeros((3, 3)))
        np.testing.assert_array_equal(mgr.contact_flag.numpy(), [1, 0, 1])
        default = MeshContactManager(MockSceneData([{"name": "t", "mesh_file": TOOL_OBJ}]), DEV)
        self.assertFalse(default.blocks_shift)

    def test_missing_mesh_file(self):
        with self.assertRaises(FileNotFoundError):
            MeshBody({"name": "gone", "type": "static", "mesh_file": "no/such/tool.obj"}, DEV)

    def test_cutting_deck(self):
        from warp_sph import WarpSPHSolver
        cwd = os.getcwd()
        os.chdir(ROOT)                  # the deck names its mesh file from the repository root
        try:
            s = WarpSPHSolver("data/scenes/orthogonal_cutting_2d_stainless.json")
        finally:
            os.chdir(cwd)
        b = s.mesh_contact_mgr.kinematic_bodies[0]
        for _ in range(20):
            s.step()
        self.assertAlmostEqual(b.travel[0], -10.0 * s.time, delta=1e-9)
        self.assertIn("-W_tool work of the kinematic mesh bodies", s.energy_terms()["stores"])


if __name__ == "__main__":
    unittest.main()
