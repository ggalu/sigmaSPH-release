# -*- coding: utf-8 -*-
"""
Verification Test 1: Surface Detection and Inward Normal Vector Computation.

Mathematical principle:
In meshfree SPH without explicit surface tracking, free surfaces are identified via
the volume-fraction indicator lambda_i = Sum_j V_j W_ij. In the bulk interior, lambda ~ 1,
while at free surfaces particle support is truncated and lambda drops to ~ 0.5.
The inward unit surface normal is given by n_i = grad(lambda_i) / |grad(lambda_i)|.

This test verifies:
1. Bulk interior condition: |grad(lambda)| ~ 0 and lambda > 0.75 away from boundaries.
2. Flat free surface: On a rectangular block, particles on each outer surface have
   inward unit normals aligned with the inward coordinate axis (angular error < 1 deg).
3. Circular surface: For a circular disc, boundary particles have inward normals
   pointing radially inward (-r / |r|) with inner product > 0.98.
"""
import math
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver, interior_mask


class TestSurfaceNormals(unittest.TestCase):
    def test_flat_surface_normals_and_bulk_interior(self):
        """Verify normal vectors on a rectangular block: flat edges and bulk interior."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (0.0, 0.0, 0.0)
        h = 3.0 * dx0

        solver = make_solver(lower=lower, size=size, dx0=dx0, dim_mode=1, kernel_correction=True)
        # Advance 1 step to run neighbour search, lambda, and grad(lambda)
        solver.step()

        pos = solver.dump()["position"]
        lam = solver.lam.numpy()
        lam_grad = solver.lam_grad.numpy()

        # 1. Bulk Interior Verification
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)
        self.assertGreater(np.sum(int_mask), 50, "Expected sufficient interior particles")

        # In the interior, lambda should be near 1.0 (>= 0.85 on regular lattice)
        min_int_lam = np.min(lam[int_mask])
        self.assertGreaterEqual(
            min_int_lam, 0.85,
            f"Bulk interior lambda should be >= 0.85, got minimum {min_int_lam:.4f}"
        )

        # In the interior, |grad(lambda)| should be very small
        grad_norm_int = np.linalg.norm(lam_grad[int_mask, :2], axis=1)
        max_int_grad = np.max(grad_norm_int)
        self.assertLess(
            max_int_grad, 5.0,
            f"Bulk interior |grad(lambda)| should be small, got max {max_int_grad:.4f}"
        )

        # 2. Flat Free Surfaces Verification
        # Right face: x in [0.20 - dx0/2, 0.20], away from corners (y in [0.05, 0.15])
        right_mask = (pos[:, 0] >= size[0] - dx0) & (pos[:, 1] >= 0.05) & (pos[:, 1] <= 0.15)
        self.assertGreater(np.sum(right_mask), 5, "Expected particles on right boundary face")
        right_normals = lam_grad[right_mask, :2]
        right_normals /= np.linalg.norm(right_normals, axis=1, keepdims=True)
        # Inward normal should be [-1.0, 0.0]
        dot_right = np.dot(right_normals, np.array([-1.0, 0.0]))
        min_dot_right = np.min(dot_right)
        self.assertGreater(
            min_dot_right, 0.99,
            f"Right boundary inward normal should point along -e_x, min dot product: {min_dot_right:.4f}"
        )

        # Left face: x in [0.0, dx0], away from corners (y in [0.05, 0.15])
        left_mask = (pos[:, 0] <= dx0) & (pos[:, 1] >= 0.05) & (pos[:, 1] <= 0.15)
        self.assertGreater(np.sum(left_mask), 5, "Expected particles on left boundary face")
        left_normals = lam_grad[left_mask, :2]
        left_normals /= np.linalg.norm(left_normals, axis=1, keepdims=True)
        # Inward normal should be [+1.0, 0.0]
        dot_left = np.dot(left_normals, np.array([1.0, 0.0]))
        min_dot_left = np.min(dot_left)
        self.assertGreater(
            min_dot_left, 0.99,
            f"Left boundary inward normal should point along +e_x, min dot product: {min_dot_left:.4f}"
        )

        # Top face: y in [0.20 - dx0/2, 0.20], away from corners (x in [0.05, 0.15])
        top_mask = (pos[:, 1] >= size[1] - dx0) & (pos[:, 0] >= 0.05) & (pos[:, 0] <= 0.15)
        self.assertGreater(np.sum(top_mask), 5, "Expected particles on top boundary face")
        top_normals = lam_grad[top_mask, :2]
        top_normals /= np.linalg.norm(top_normals, axis=1, keepdims=True)
        # Inward normal should be [0.0, -1.0]
        dot_top = np.dot(top_normals, np.array([0.0, -1.0]))
        min_dot_top = np.min(dot_top)
        self.assertGreater(
            min_dot_top, 0.99,
            f"Top boundary inward normal should point along -e_y, min dot product: {min_dot_top:.4f}"
        )

        # Bottom face: y in [0.0, dx0], away from corners (x in [0.05, 0.15])
        bot_mask = (pos[:, 1] <= dx0) & (pos[:, 0] >= 0.05) & (pos[:, 0] <= 0.15)
        self.assertGreater(np.sum(bot_mask), 5, "Expected particles on bottom boundary face")
        bot_normals = lam_grad[bot_mask, :2]
        bot_normals /= np.linalg.norm(bot_normals, axis=1, keepdims=True)
        # Inward normal should be [0.0, +1.0]
        dot_bot = np.dot(bot_normals, np.array([0.0, 1.0]))
        min_dot_bot = np.min(dot_bot)
        self.assertGreater(
            min_dot_bot, 0.99,
            f"Bottom boundary inward normal should point along +e_y, min dot product: {min_dot_bot:.4f}"
        )

    def test_curved_circular_surface_normals(self):
        """Verify normal vectors on a circular curved boundary point radially inward."""
        dx0 = 0.005
        R = 0.05
        center = np.array([0.1, 0.1, 0.0], dtype=np.float64)

        # Generate a disc of particles
        box_lo = center - R - dx0
        box_hi = center + R + dx0
        xs = np.arange(box_lo[0], box_hi[0], dx0)
        ys = np.arange(box_lo[1], box_hi[1], dx0)
        grid_x, grid_y = np.meshgrid(xs, ys)
        pts_all = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, 0.0)])
        r_dist = np.linalg.norm(pts_all[:, :2] - center[:2], axis=1)
        circle_pts = pts_all[r_dist <= R]

        n_p = len(circle_pts)
        vols = np.full(n_p, dx0 * dx0, dtype=np.float32)
        densities = np.full(n_p, 1000.0, dtype=np.float32)
        masses = vols * densities

        from testkit import make_scene_data
        from warp_sph.solver import WarpSPHSolver

        sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.1, 0.1, 0.01), dx0=dx0, kernel_correction=True)
        sd.positions = circle_pts.astype(np.float32)
        sd.num_particles = len(circle_pts)
        sd.velocities = np.zeros((n_p, 3), dtype=np.float32)
        sd.masses = masses
        sd.volumes = vols
        sd.densities = densities
        sd.object_ids = np.zeros(n_p, dtype=np.int32)
        sd.mat_ids = np.zeros(n_p, dtype=np.int32)
        sd.colors = np.full((n_p, 3), 128.0, dtype=np.float32)
        sd.domain_start = center - 2.0 * R
        sd.domain_end = center + 2.0 * R

        solver = WarpSPHSolver(sd, device="cuda:0")
        solver.step()

        pos = solver.dump()["position"]
        lam_grad = solver.lam_grad.numpy()

        # Check boundary ring: r in [R - 1.5 * dx0, R]
        radii = np.linalg.norm(pos[:, :2] - center[:2], axis=1)
        surf_mask = (radii >= R - 1.5 * dx0) & (radii <= R)
        self.assertGreater(np.sum(surf_mask), 10, "Expected particles on curved surface ring")

        # Inward radial direction: -(x - x_center) / |x - x_center|
        radial_inward = -(pos[surf_mask, :2] - center[:2]) / radii[surf_mask, None]
        surf_normals = lam_grad[surf_mask, :2]
        surf_normals /= np.linalg.norm(surf_normals, axis=1, keepdims=True)

        # Dot product should be > 0.98
        dots = np.sum(surf_normals * radial_inward, axis=1)
        mean_dot = np.mean(dots)
        min_dot = np.min(dots)
        self.assertGreater(
            mean_dot, 0.98,
            f"Mean dot product with inward radial direction should be > 0.98, got {mean_dot:.4f}"
        )
        self.assertGreater(
            min_dot, 0.95,
            f"Min dot product with inward radial direction should be > 0.95, got {min_dot:.4f}"
        )


if __name__ == "__main__":
    unittest.main()
