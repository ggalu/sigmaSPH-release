# -*- coding: utf-8 -*-
"""
Verification: the neighbour list with a smoothing length that differs between particles.

The question.  With a per-particle h, a pair (i, j, image) belongs in the list exactly when
|x_i - M x_j| < h_ij = (h_i + h_j)/2, the averaged-h rule of the Taichi solver
(plans/PLAN_variable_smoothing_length_2026-10-20.md §2.0).  The solid step finds these pairs
with one hash grid per level of h, each of cell width the largest h on its level, and queries
the grid of level L with the radius (h_i + lev_h[L])/2, skipping a level whose bounding box
the query cannot reach (CODE_DESCRIPTION §4.3).  This module
checks that the search finds exactly the pairs of the rule, on decks built so that every way of
missing a pair is exercised:

1. two plane-strain blocks of h and 2h that touch, so that pairs cross the jump of h;
2. a plane-strain block graded in five slabs from h_0 to 16 h_0, whose coarsest particles reach
   across the finer slabs;
3. a 3D random cloud with h_i drawn uniformly from [h_0, 4 h_0], with levels of ratio 2 and of
   ratio sqrt(2);
4. a 3D block graded from h_0 to 4 h_0 against the symmetry planes y = 0 and z = 0, and a block
   graded from h_0 to 16 h_0 against the axis of an axisymmetric deck, so that the images of a
   coarse neighbour are needed by a fine particle that lies further than its own h from the plane;
5. a block whose h varies by a factor 1.6 within one level (octave bands; with the default
   bands of sqrt(2) the same block has two levels), as the preprocessor's mesh files do;
6. the boundary particles of a static mesh box around a block graded from h to 2h.

For each, the list is compared with a brute-force enumeration in float64 on the host over all
particles and all images that the deck's planes admit.  Three things are checked: no pair of the
rule is missing, no pair is present that the rule excludes, and the list is symmetric, which
the pair forces need so that they conserve linear momentum.  A pair whose distance lies within
a relative 1e-5 of h_ij is left out of the first two checks, because float32 and float64 decide
such ties differently; the symmetry check includes it, because both rows evaluate the same
float32 expression.  The same comparison is repeated after a re-sort of the particles, and
after the positions have been perturbed, because the per-level grids are built on slices of x
that the re-sort must keep contiguous.

The module also checks that a deck with unequal h is refused with boundary particles, which
the per-particle h has not been carried into, and that `neighbour_list_only=True` builds a deck
but refuses to step.

What it does not establish: anything about the cost of the search (Stage 3 of the plan), or
about any formula that uses h_ij, which no pass reads yet.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
import testkit_ops as ops  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.solid_step import SolidStep  # noqa: E402
from warp_sph.solver import DeckRefusedError  # noqa: E402

TIE = 1.0e-5
RNG = np.random.default_rng(20261020)


def _scene(pts, h, dim_mode, sym_y=False, sym_z=False, mesh_box=None):
    """A SceneData of the points pts with smoothing lengths h (one material, at rest)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if dim_mode != 0:
        pts[:, 2] = 0.0
    dx0 = float(np.min(h)) / 3.0
    sd = make_scene_data(size=(4 * dx0, 4 * dx0, 4 * dx0 if dim_mode == 0 else dx0), dx0=dx0,
                         dim_mode=dim_mode)
    n = len(pts)
    sd.num_particles = n
    sd.positions = pts.astype(np.float32)
    sd.velocities = np.zeros((n, 3), dtype=np.float32)
    sd.volumes = np.full(n, dx0 ** (2 if dim_mode else 3), dtype=np.float32)
    sd.masses = sd.volumes * 1000.0
    sd.densities = np.full(n, 1000.0, dtype=np.float32)
    sd.object_ids = np.zeros(n, dtype=np.int32)
    sd.mat_ids = np.zeros(n, dtype=np.int32)
    sd.colors = np.full((n, 3), 128.0, dtype=np.float32)
    sd.h_particles = np.asarray(h, dtype=np.float32)
    sd.domain_start = pts.min(axis=0) - 2.0 * float(np.max(h))
    sd.domain_end = pts.max(axis=0) + 2.0 * float(np.max(h))
    if sym_y or sym_z:
        sd.domain_start[1] = 0.0 if sym_y else sd.domain_start[1]
        sd.domain_start[2] = 0.0 if sym_z else sd.domain_start[2]
    sd.sym_y, sd.sym_z = sym_y, sym_z
    if mesh_box is not None:
        sd.mesh_bodies = [{"name": "tank", "type": "static", "wallModel": "particles",
                           "geometry": {"primitive": "box", "min": list(mesh_box[0]),
                                        "max": list(mesh_box[1]), "inward": True}}]
    return sd


def _solver(sd, level_ratio=None):
    old = SolidStep.level_ratio
    if level_ratio is not None:
        SolidStep.level_ratio = level_ratio
    try:
        return WarpSPHSolver(sd, neighbour_list_only=True)
    finally:
        SolidStep.level_ratio = old


def _slabs(dx_list, width_cells, height, dim, y0=0.0, factor=3.0):
    """Slabs along x, slab k of spacing dx_list[k], width_cells[k] columns and the given height
    (and depth in 3D), laid from dx_k/2 above y0 (and above z = 0 in 3D); h = factor dx."""
    pts, hs, x = [], [], 0.0
    for dx, nc in zip(dx_list, width_cells):
        ny = int(round(height / dx))
        xs = x + dx * (np.arange(nc) + 0.5)
        ys = y0 + dx * (np.arange(ny) + 0.5)
        zs = dx * (np.arange(ny) + 0.5) if dim == 3 else np.array([0.0])
        g = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
        pts.append(g)
        hs.append(np.full(len(g), factor * dx))
        x += nc * dx
    return np.concatenate(pts), np.concatenate(hs)


def _images(mmask):
    return [c for c in range(4) if (c & mmask) == c]


def _reflect(x, code):
    y = x.copy()
    if code & 1:
        y[:, 1] = -y[:, 1]
    if code & 2:
        y[:, 2] = -y[:, 2]
    return y


def _brute(x, h, mmask):
    """(sure, ties): the sets of (i, j, code) with r < h_ij by a margin, and those within TIE."""
    x = x.astype(np.float64)
    h = h.astype(np.float64)
    n = len(x)
    sure, ties = set(), set()
    for code in _images(mmask):
        xm = _reflect(x, code)
        for i0 in range(0, n, 512):
            i1 = min(n, i0 + 512)
            d = np.linalg.norm(x[i0:i1, None, :] - xm[None, :, :], axis=2)
            hij = 0.5 * (h[i0:i1, None] + h[None, :])
            rel = (d - hij) / hij
            if code == 0:
                rel[np.arange(i1 - i0), np.arange(i0, i1)] = 1.0
            for a, b in zip(*np.nonzero(rel < -TIE)):
                sure.add((i0 + int(a), int(b), code))
            for a, b in zip(*np.nonzero(np.abs(rel) <= TIE)):
                ties.add((i0 + int(a), int(b), code))
    return sure, ties


def _listed(s):
    nstart, j, code = ops.build_neighbours(s)
    n = s.num_particles
    rows = np.repeat(np.arange(n), np.diff(nstart[:n + 1]))
    trip = list(zip(rows.tolist(), j.tolist(), code.tolist()))
    return trip


class _Base(unittest.TestCase):

    def check(self, s, label):
        trip = _listed(s)
        got = set(trip)
        self.assertEqual(len(got), len(trip), f"{label}: an entry appears twice in a row")
        x, h = s.x.numpy(), s.h_p.numpy()
        sure, ties = _brute(x, h, s.mmask)
        missing = sure - got
        extra = got - sure - ties
        asym = {(i, j, c) for (i, j, c) in got if (j, i, c) not in got}
        self.assertFalse(missing, f"{label}: {len(missing)} pairs missing, e.g. {sorted(missing)[:3]}")
        self.assertFalse(extra, f"{label}: {len(extra)} pairs that fail the rule, e.g. {sorted(extra)[:3]}")
        self.assertFalse(asym, f"{label}: {len(asym)} entries without their partner")
        # the levels are contiguous and ordered, and lev_h bounds each level's h
        lev = s.lev_p.numpy()
        self.assertTrue(np.all(np.diff(lev) >= 0), f"{label}: levels not contiguous")
        for L in range(s.nlev):
            self.assertLessEqual(float(h[lev == L].max()), float(s.lev_h_host[L]))
        return len(trip), len(ties)

    def run_case(self, sd, label, level_ratio=None, perturb=0.3):
        s = _solver(sd, level_ratio)
        n_e, n_t = self.check(s, label)
        # perturb the positions by up to `perturb` of the smallest h, re-sort, and check again
        x = s.x.numpy()
        hmin = float(s.h_p.numpy().min())
        x = x + RNG.uniform(-perturb, perturb, x.shape) * hmin
        if s.dim_mode != 0:
            x[:, 2] = 0.0
        if s.mmask & 1:
            x[:, 1] = np.abs(x[:, 1])
        if s.mmask & 2:
            x[:, 2] = np.abs(x[:, 2])
        s.x.assign(x.astype(np.float32))
        s._resort()
        self.check(s, label + ", perturbed and re-sorted")
        print(f"  {label}: N = {s.num_particles}, {s.nlev} levels, {n_e} entries "
              f"({n_e / s.num_particles:.1f} per particle), {n_t} ties left out")
        return s


class TestPairsAcrossLevels(_Base):

    def test_two_blocks_ratio_2(self):
        dx = 0.01
        pts, h = _slabs([dx, 2 * dx], [20, 10], 0.2, dim=2)
        self.run_case(_scene(pts, h, 1), "plane strain, h and 2h touching")

    def test_graded_ratio_16(self):
        dx = 0.002
        pts, h = _slabs([dx * 2 ** k for k in range(5)], [8] * 5, 96 * dx, dim=2)
        self.run_case(_scene(pts, h, 1), "plane strain, graded h_0 to 16 h_0")

    def test_random_cloud_3d(self):
        n = 3000
        pts = RNG.uniform(0.0, 1.0, (n, 3))
        h0 = 0.1
        h = RNG.uniform(h0, 4.0 * h0, n)
        self.run_case(_scene(pts, h, 0), "3D random cloud, h in [h_0, 4 h_0], octave levels",
                      level_ratio=2.0)
        self.run_case(_scene(pts, h, 0), "3D random cloud, levels of ratio sqrt(2)",
                      level_ratio=2.0 ** 0.5)

    def test_one_level_unequal_h(self):
        dx = 0.01
        pts, h = _slabs([dx], [30], 0.3, dim=2)
        h = h * (1.0 + 0.6 * pts[:, 0] / pts[:, 0].max())
        s = self.run_case(_scene(pts, h, 1), "plane strain, h varying by 1.6 within one level",
                          level_ratio=2.0)
        self.assertEqual(s.nlev, 1)


class TestImages(_Base):

    def test_symmetry_planes_3d(self):
        dx = 0.01
        pts, h = _slabs([dx, 2 * dx, 4 * dx], [6, 4, 3], 16 * dx, dim=3)
        s = self.run_case(_scene(pts, h, 0, sym_y=True, sym_z=True),
                          "3D, graded h_0 to 4 h_0, symmetry planes y and z")
        self.assertEqual(s.mmask, 3)

    def test_axis_graded_ratio_16(self):
        dx = 0.002
        pts, h = _slabs([dx * 2 ** k for k in range(5)], [8] * 5, 96 * dx, dim=2)
        s = self.run_case(_scene(pts, h, 2), "axisymmetric, graded h_0 to 16 h_0 on the axis")
        self.assertEqual(s.mmask, 1)


class TestBoundaryParticles(unittest.TestCase):
    """The boundary list: material particle i and boundary particle b (of the one h at which the
    boundary particles are laid) are a pair when r < (h_i + h)/2."""

    def test_mesh_box(self):
        dx = 0.01
        pts, h = _slabs([dx, 2 * dx], [10, 5], 0.2, dim=2)
        pts[:, 0] += 0.01
        pts[:, 1] += 0.01
        sd = _scene(pts, h, 1, mesh_box=([0.01, 0.01, -1.0], [0.21, 0.4, 1.0]))
        s = _solver(sd)
        self.assertIsNotNone(s.bnd)
        s._build_neighbour_list()
        n = s.num_particles
        n_ent = s.bnd.build_lists(s.x, s.h_p)
        bstart = s.bnd.bstart.numpy()[:n + 1]
        e = s.bnd.bnbr.numpy().reshape(-1)[:n_ent]
        rows = np.repeat(np.arange(n), np.diff(bstart))
        got = set(zip(rows.tolist(), (e & ops.NB_MASK).tolist(), ((e >> ops.NB_SHIFT) & 3).tolist()))
        x = s.x.numpy().astype(np.float64)
        hp = s.h_p.numpy().astype(np.float64)
        xb = s.bnd.xb.numpy()[:s.bnd.n].astype(np.float64)
        hb = float(s.h)
        d = np.linalg.norm(x[:, None, :] - xb[None, :, :], axis=2)
        hij = 0.5 * (hp[:, None] + hb)
        rel = (d - hij) / hij
        sure = set(zip(*[a.tolist() for a in np.nonzero(rel < -TIE)]))
        ties = set(zip(*[a.tolist() for a in np.nonzero(np.abs(rel) <= TIE)]))
        got0 = {(i, b) for (i, b, c) in got if c == 0}
        self.assertFalse(sure - got0, f"{len(sure - got0)} boundary pairs missing")
        self.assertFalse(got0 - sure - ties, f"{len(got0 - sure - ties)} boundary pairs that fail the rule")
        print(f"  boundary box, h and 2h: {len(got0)} boundary entries, "
              f"{len(ties)} ties left out")


class TestRefusal(unittest.TestCase):

    def test_refused_where_not_implemented(self):
        # a deck with unequal h runs (since stage 5 of the plan), but not with boundary
        # particles behind a mesh, whose extrapolation is written for one h; the solver built
        # with neighbour_list_only builds the list and refuses to step
        dx = 0.01
        pts, h = _slabs([dx, 2 * dx], [6, 3], 0.06, dim=2)
        s = WarpSPHSolver(_scene(pts, h, 1))
        s.step()
        with self.assertRaises(DeckRefusedError):
            WarpSPHSolver(_scene(pts + 0.01, h, 1, mesh_box=([0.0, 0.0, -1.0], [0.2, 0.2, 1.0])))
        s = WarpSPHSolver(_scene(pts, h, 1), neighbour_list_only=True)
        with self.assertRaises(RuntimeError):
            s.step()

    def test_equal_h_is_one_uniform_level(self):
        dx = 0.01
        pts, h = _slabs([dx], [6], 0.06, dim=2)
        s = WarpSPHSolver(_scene(pts, h, 1))
        self.assertEqual(s.nlev, 1)
        self.assertFalse(s.var_h)


if __name__ == "__main__":
    unittest.main(verbosity=2)
