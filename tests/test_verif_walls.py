# -*- coding: utf-8 -*-
"""
Verification: the walls of `Domain.boundary: "reflect"`, which since 2026-10-18 are boundary
particles behind an inward mesh box (CODE_DESCRIPTION §6.16, §4.6).

The question.  Until 2026-10-18 the walls were planes one support radius inside each face of the
domain, enforced by `solid_step.wall_kernel` as in the Taichi solver: a particle past a plane was
placed back on it, and its outward normal velocity was reversed and scaled by a restitution c.
Placing the particle moved it without work, and a row held against a wall by the material behind
it was kicked into the wall at every step and bounced, so that a share c^2 of the integrator's
leftover returned to the body as real energy. The elastic block of the stage below rebounded at
0.697, 0.612, 0.574 and 0.555 m/s at CFL 0.3, 0.15, 0.075 and 0.0375 with c = 0.5, and the dam
break at c = 0 broke down at CFL 0.3 (reports/cutting_contact_investigations_2026-10.md (Part III), TODO item 49).
The walls are now an inward static box built by `mesh_contact.wall_box_spec`, with
`wallModel: "particles"`: its faces stand half a spacing outside the old planes, so that the
particle centres stop where the old walls held them. This module checks three statements.

1. The box.  Its faces stand at start + h - dx0/2 and end - h + dx0/2; in plane strain and
   axisymmetry its z faces lie far beyond the particle layer; in axisymmetry the axis is not a
   wall, and with a y symmetry plane neither is that plane. A deck with `"reflect"` gets the box
   as its last mesh body, with boundary particles, and a deck that still sets
   `Domain.restitution` is refused.
2. The elastic block of the earlier version of this test (0.2 x 0.1 m, E = 10 MPa, hourglass
   alpha 0.5 sub-stepped, Monaghan 1, 2), thrown at the floor at 1 m/s, rebounds at a speed that
   does not depend on dt (CFL 0.3 and 0.15 within 3%), keeps that speed once it has left, closes
   the energy balance, and no particle crosses the floor. The floor stands 1.5 dx0 below the
   block's bottom row, as in the block test of test_verif_mesh_boundary.
3. Tait water filling the walls stays at rest for 1 s: no heating, no crossing.

What it does not establish: agreement with the Taichi solver, whose walls are the removed planes;
the comparison of every deck with walls before and after the change is in
reports/mesh_boundary_investigations_2026-10.md (Part VII).
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.deck_check import DeckKeyError, check_deck  # noqa: E402
from warp_sph.mesh_contact import wall_box_spec  # noqa: E402


class _Scene:
    """The attributes of SceneData that wall_box_spec reads."""

    def __init__(self, dim_mode, sym_y=False, sym_z=False):
        self.domain_start = np.array([0.0, 0.0, 0.0])
        self.domain_end = np.array([1.0, 2.0, 0.5])
        self.h, self.dx0, self.dim_mode = 0.06, 0.02, dim_mode
        self.sym_y, self.sym_z = sym_y, sym_z


class TestBox(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_faces(self):
        lo_w, hi_w = 0.06 - 0.01, np.array([1.0, 2.0, 0.5]) - 0.06 + 0.01
        g = wall_box_spec(_Scene(0))["geometry"]
        np.testing.assert_allclose(g["min"], [lo_w] * 3)
        np.testing.assert_allclose(g["max"], hi_w)
        self.assertTrue(g["inward"])
        # plane strain: the z faces far beyond the layer
        g = wall_box_spec(_Scene(1))["geometry"]
        np.testing.assert_allclose(g["min"][:2], [lo_w] * 2)
        self.assertLess(g["min"][2], -10.0)
        self.assertGreater(g["max"][2], 10.0)
        # axisymmetry: no wall at the axis
        g = wall_box_spec(_Scene(2))["geometry"]
        self.assertLess(g["min"][1], -10.0)
        self.assertAlmostEqual(g["max"][1], hi_w[1])
        # 3D with symmetry planes y and z: no wall there
        g = wall_box_spec(_Scene(0, sym_y=True, sym_z=True))["geometry"]
        self.assertAlmostEqual(g["min"][0], lo_w)
        self.assertLess(g["min"][1], -10.0)
        self.assertLess(g["min"][2], -10.0)

    def test_deck_gets_boundary_particles(self):
        s = _water()
        walls = s.mesh_contact_mgr.bodies[-1]
        self.assertEqual(walls.name, "walls")
        self.assertEqual(walls.wall_model, "particles")
        self.assertIsNotNone(s.bnd)
        self.assertGreater(s.bnd.n, 0)
        # axisymmetric: every boundary particle at y > 0
        sd = make_scene_data(lower=(0.0, 0.01, 0.0), size=(0.2, 0.2, 0.02), dx0=0.02, dim_mode=2,
                             boundary="reflect")
        s = WarpSPHSolver(sd)
        self.assertGreater(s.bnd.x_np[:, 1].min(), 0.0)

    def test_restitution_refused(self):
        cfg = {"Domain": {"boundary": "reflect", "restitution": 0.5}}
        with self.assertRaises(DeckKeyError) as cm:
            check_deck(cfg, "solid")
        self.assertIn("restitution", str(cm.exception))


def _block(cfl):
    """The elastic block thrown at the floor; the mean v_y at 10 and 15 ms, the balance."""
    dx0 = 0.01
    # make_scene_data puts the domain 4 dx0 outside the block and h = 3 dx0, so the old wall
    # plane stood 1 dx0 below the bottom row and the box's floor stands 1.5 dx0 below it
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.2, 0.1, 0.5 * dx0), dx0=dx0,
                         dim_mode=1, E=1.0e7, nu=0.3, kernel_correction=False,
                         boundary="reflect", hourglass_alpha=0.5)
    sd.domain_end = np.array([0.6, 0.6, sd.domain_end[2]])
    sd.hg_sts_mode = "subcycle"
    sd.av_alpha, sd.av_beta = 1.0, 2.0
    sd.cfl = cfl
    sd.velocities[:, 1] = -1.0
    s = WarpSPHSolver(sd)
    E0 = sum(s.energy_terms()["stores"].values())
    vy = {}
    for t_mark in (0.010, 0.015):
        while s.time < t_mark:
            s.step()
        vy[t_mark] = float(s.v.numpy()[:, 1].mean())
    E1 = sum(s.energy_terms()["stores"].values())
    return s, vy, (E1 - E0) / E0


def _water():
    """Tait water (c0 = 20 m/s, 20 x 15 rows) filling the bottom of the walls, from rest at
    rho0; the walls stand half a spacing off its outer rows."""
    dx0 = 0.02
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.4, 0.3, dx0), dx0=dx0, dim_mode=1,
                         is_solid=False, density0=1000.0, eos_type="tait", c0=20.0,
                         kernel_correction=False, viscosity=0.01, boundary="reflect")
    # the domain one support radius (h = 3 dx0) outside the old wall planes through the outer
    # rows, so that the box's faces stand half a spacing off them
    h = sd.h
    sd.domain_start = np.array([-h, -h, sd.domain_start[2]])
    sd.domain_end = np.array([0.4 - dx0 + h, 0.6, sd.domain_end[2]])
    sd.gravity = np.array([0.0, -9.81, 0.0], dtype=np.float32)
    return WarpSPHSolver(sd)


class TestWalls(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_block_rebound_independent_of_dt(self):
        """The rebound at CFL 0.3 and 0.15 (on 2026-10-18: 0.2530 and 0.2486 m/s, the mean over
        the block), against 0.697 and 0.612 m/s for the removed reflecting walls with c = 0.5."""
        out = {}
        for cfl in (0.3, 0.15):
            s, vy, dE = _block(cfl)
            out[cfl] = vy[0.015]
            print(f"\n  CFL {cfl}: v_y {vy[0.010]:+.4f} at 10 ms, {vy[0.015]:+.4f} at 15 ms; "
                  f"balance {100 * dE:+.4f}% of E0; crossings {s.bnd.crossings()}")
            self.assertGreater(vy[0.015], 0.0)
            self.assertLess(abs(vy[0.015] - vy[0.010]), 1e-3)
            self.assertLess(abs(dE), 1e-3)
            self.assertEqual(s.bnd.crossings()[0], 0)
        self.assertLess(abs(out[0.3] / out[0.15] - 1), 0.03)

    def test_water_at_rest(self):
        """1 s from rest at CFL 0.3: the largest speed stays below 0.03 m/s, the balance closes
        to 1% of the compression energy that IE takes up, and nothing crosses."""
        s = _water()
        e0 = s.energy_terms()["stores"]
        while s.time < 1.0:
            s.step()
        e1 = s.energy_terms()["stores"]
        vmax = float(np.linalg.norm(s.v.numpy(), axis=1).max())
        dE = sum(e1.values()) - sum(e0.values())
        dIE = e1["IE internal"] - e0["IE internal"]
        print(f"\n  water at rest: largest speed {vmax:.4f} m/s, IE {dIE:+.3f} J/m, balance "
              f"{dE:+.2e} J/m, crossings {s.bnd.crossings()}")
        self.assertLess(vmax, 0.03)
        self.assertLess(abs(dE), 0.01 * abs(dIE))
        self.assertEqual(s.bnd.crossings()[0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
