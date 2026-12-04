# -*- coding: utf-8 -*-
"""
Verification Tests: the two length options of the Grady-Kipp card (DAM003, CODE_DESCRIPTION 6.7).

The Grady-Kipp card has no length of its own: the crack-growth radius R_s is the particle radius
dx0/2, and the Benz-Asphaug draw gives each particle its own flaws, so that both change with the
spacing. Two optional keys of Materials[].damage.tension fix them: crackGrowthLength, a fixed R_s in deck
units, and flawCellSize, flaws on a fixed grid of cubic cells. This module checks:

1. Without the keys, the card is derived as before (crackGrowthLength 0, flawCellSize 0), the
   slot GK_RS of the material table is 0, and udamage_hjc then grows D_t with the rs it is given.
   The bit-identity of a whole run without the keys, against the commit before the change, is
   a run comparison and is not repeated here.
2. With GK_RS > 0, udamage_hjc ignores the rs argument and, under a constant tension above every
   flaw's threshold, gives the analytic D_t(t) = min(1, (n^(1/3) c_g t / R_s)^3).
3. The grid flaws do not depend on the spacing: a block sampled at dx0 = l_c and at l_c/2 gives
   identical per-cell flaw sets, and so does a block from which half the cells are removed; the
   weakest flaw of a cell follows P(eps_min <= e) = 1 - exp(-k l_c^3 e^m) (Kolmogorov-Smirnov
   test at the 1% level).
4. At dx0 = l_c, the grid flaws reproduce the Benz-Asphaug draw in the mean: the mean count per
   particle is ln N + gamma within 2% (the Benz-Asphaug draw reaches the same value only on
   average over seeds, because its stopping point has a Gumbel spread of 1.28 flaws per
   particle), and the mean of log eps_min agrees within 1%.
5. The deck keys are validated: they must be positive, flawsPerCell needs flawCellSize.
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(_REPO_ROOT, "src"), os.path.join(_REPO_ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from warp_sph.constitutive import udamage_hjc, registry
from warp_sph.constitutive.common import HSV_DAMAGE_T
from warp_sph.material_cards import derive_grady_kipp, assign_flaws, assign_flaws_grid

DEV = "cuda:0" if wp.is_cuda_available() else "cpu"
M, K_FL = 8.0, 1.0e20          # Weibull modulus and k (per mm^3): eps ~ 1e-3 at 1 mm^3


@wp.kernel
def _hjc_steps(cm: wp.array2d(dtype=float), off: int, rs: float, dt: float, steps: int,
               sxx: float, e0: float, e1: float, n: float, hsv: wp.array2d(dtype=float),
               out: wp.array(dtype=float)):
    s = wp.mat33(0.0)
    for k in range(steps):
        r = udamage_hjc(dt, -sxx, s, 0.0, 300.0, wp.mat33(0.0), 1.0, rs, wp.identity(n=3, dtype=float),
                        1.0, e0, e1, n, cm, 0, off, hsv, 0, 0, 1.0, 1.0)
        out[k] = r[3]


class TestGradyKippLength(unittest.TestCase):

    def _table(self, gk, rs_slot):
        off, width = registry.table_offsets()
        doff = off["damage"]
        cm = np.zeros((1, width), np.float32)
        ix = lambda name: doff + registry.constant_index("damage", 2, name)
        cm[0, registry.HEADER.index("k_damage")] = 3.0
        cm[0, ix("HJC_MUC")] = 1.0      # no plastic compaction: mu_p = 0
        cm[0, ix("HJC_FC")] = 1.0
        cm[0, ix("HJC_T")] = 1.0
        cm[0, ix("EFMIN")] = 1.0
        cm[0, ix("GK_ON")] = 1.0
        cm[0, ix("GK_M")] = gk["m"]
        cm[0, ix("GK_E")] = gk["E"]
        cm[0, ix("GK_CG")] = gk["c_g"]
        cm[0, ix("GK_CAP")] = 0.0
        cm[0, ix("GK_RS")] = rs_slot
        return wp.array(cm, dtype=float, device=DEV), doff

    def _card(self, **extra):
        e = {"model": "gradyKipp", "m": M, "referenceStrength": 0.01, "referenceVolume": 1.0}
        e.update(extra)
        return derive_grady_kipp(e, K=10.0, G=6.0, rho0=1.0e-6, T_default=0.01)

    def _run(self, gk, rs_slot, rs_arg, steps=400, dt=1.0e-6, n=8.0):
        cm, doff = self._table(gk, rs_slot)
        hsv = wp.zeros((max(HSV_DAMAGE_T + 1, 8), 1), dtype=float, device=DEV)
        out = wp.zeros(steps, dtype=float, device=DEV)
        wp.launch(_hjc_steps, dim=1, inputs=[cm, doff, rs_arg, dt, steps, 0.05, 1.0e-6, 2.0e-6, n, hsv, out],
                  device=DEV)
        t = dt * np.arange(1, steps + 1)
        return t, out.numpy()

    def test_1_without_keys_unchanged(self):
        gk = self._card()
        self.assertEqual(gk["crackGrowthLength"], 0.0)
        self.assertEqual(gk["flawCellSize"], 0.0)
        self.assertIsNone(gk["flawsPerCell"])
        rs = 0.0625
        t, D = self._run(gk, 0.0, rs)
        ref = np.minimum(1.0, (8.0 ** (1 / 3) * gk["c_g"] * t / rs) ** 3)
        np.testing.assert_allclose(D, ref, rtol=2e-4, atol=1e-6)

    def test_2_fixed_rs_analytic(self):
        R = 0.5
        gk = self._card(crackGrowthLength=R)
        self.assertEqual(gk["crackGrowthLength"], R)
        # the rs argument (the particle's own dx0/2 scaled with h) must be ignored
        t, D = self._run(gk, R, 0.0625)
        ref = np.minimum(1.0, (8.0 ** (1 / 3) * gk["c_g"] * t / R) ** 3)
        np.testing.assert_allclose(D, ref, rtol=2e-4, atol=1e-6)
        self.assertGreater(D[-1], 0.2)
        self.assertLess(D[50], 1.0)

    @staticmethod
    def _block(dx, n_side, origin=(0.0, 0.0, 0.0)):
        g = (np.arange(n_side) + 0.5) * dx
        x = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + np.asarray(origin)
        return x, np.full(len(x), dx ** 3)

    def test_3_grid_independent_of_spacing(self):
        from scipy.stats import kstest
        lc = 0.125
        # a block of 24^3 cells, offset so that negative cell indices occur
        o = (-1.5, -0.75, 0.25)
        xa, Va = self._block(lc, 24, o)
        xb, Vb = self._block(lc / 2, 48, o)
        ra = assign_flaws_grid(xa, Va, K_FL, M, 42, lc, return_cells=True)
        rb = assign_flaws_grid(xb, Vb, K_FL, M, 42, lc, return_cells=True)
        self.assertAlmostEqual(ra[-1], rb[-1], places=9)            # the same mu
        np.testing.assert_array_equal(ra[3], rb[3])                 # the same cells
        for j in (4, 5, 6):
            np.testing.assert_array_equal(ra[j], rb[j])             # the same flaws, bit for bit
        # each particle of the fine block holds the flaws of its cell
        ijk = np.floor(xb / lc).astype(np.int64)
        pos = {tuple(c): i for i, c in enumerate(ra[3])}
        idx = np.array([pos[tuple(c)] for c in ijk])
        np.testing.assert_array_equal(rb[0], ra[4][idx])
        np.testing.assert_array_equal(rb[2], ra[6][idx])
        # a cell's flaws do not depend on which other cells are occupied (same mu given)
        half = xa[:, 0] < o[0] + 12 * lc
        rh = assign_flaws_grid(xa[half], Va[half], K_FL, M, 42, lc, per_cell=ra[-1], return_cells=True)
        pos_h = np.array([pos[tuple(c)] for c in rh[3]])
        np.testing.assert_array_equal(rh[4], ra[4][pos_h])
        np.testing.assert_array_equal(rh[6], ra[6][pos_h])
        # another seed gives another field
        self.assertFalse(np.array_equal(assign_flaws_grid(xa, Va, K_FL, M, 43, lc)[0], ra[0]))
        # the weakest flaw of a cell: P(eps_min <= e) = 1 - exp(-k lc^3 e^m)
        kv = K_FL * lc ** 3
        p = kstest(ra[4], lambda e: 1.0 - np.exp(-kv * e ** M)).pvalue
        self.assertGreater(p, 0.01, f"KS p = {p:.3g}")
        # n: at least one, Poisson with mean mu otherwise
        self.assertGreaterEqual(ra[6].min(), 1.0)
        self.assertLess(abs(ra[6].mean() - ra[-1]) / ra[-1], 0.02)

    def test_4_matches_benz_asphaug_at_dx0_lc(self):
        # The Benz-Asphaug draw stops at the flaw that covers the last particle, so that its total
        # is the coupon-collector time: mean N (ln N + gamma), with a Gumbel spread of standard
        # deviation N pi / sqrt(6) (1.28 flaws per particle) from seed to seed.  The grid fixes the
        # truncation at mu = ln N_c + gamma and has no such spread.  So the grid's mean count is
        # compared with ln N + gamma (2%), and the mean of five Benz-Asphaug seeds with the same
        # value within three of its standard errors.
        lc = 0.125
        x, V = self._block(lc, 30)
        N = len(V)
        H = math.log(N) + 0.5772156649015329
        g0, g1, gn = assign_flaws_grid(x, V, K_FL, M, 7, lc)
        self.assertLess(abs(gn.mean() - H) / H, 0.02, f"mean n: grid {gn.mean():.3f}, ln N + gamma {H:.3f}")
        draws = [assign_flaws(V, K_FL, M, s) for s in range(5)]
        bn = np.array([d[2].mean() for d in draws])
        se = math.pi / math.sqrt(6.0) / math.sqrt(len(bn))
        self.assertLess(abs(bn.mean() - H), 3.0 * se, f"mean n: Benz-Asphaug {bn}, ln N + gamma {H:.3f}")
        # the weakest flaw of a particle (cell) has the same law in both: compare the mean of its log
        lg = np.log(g0).mean()
        lb = np.mean([np.log(d[0]).mean() for d in draws])
        self.assertLess(abs(lg - lb) / abs(lb), 0.01, f"mean log eps_min: grid {lg:.4f}, BA {lb:.4f}")

    def test_5_key_validation(self):
        for bad in ({"crackGrowthLength": 0.0}, {"flawCellSize": -1.0}, {"flawsPerCell": 5.0},
                    {"flawCellSize": 0.1, "flawsPerCell": 0.0}, {"crackGrowthLength": "a"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self._card(**bad)
        gk = self._card(flawCellSize=0.125, flawsPerCell=10.0, crackGrowthLength=0.0625)
        self.assertEqual((gk["flawCellSize"], gk["flawsPerCell"], gk["crackGrowthLength"]), (0.125, 10.0, 0.0625))


if __name__ == "__main__":
    unittest.main()
