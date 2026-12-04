# -*- coding: utf-8 -*-
"""
Verification: the failure-strain scatter of the Johnson-Cook damage card (`damage.scatter`,
CODE_DESCRIPTION §6.7) draws the field it states and scales the failure strain by it.

The question.  Mott's statistical theory of fragmentation needs a fracture strain that differs
from site to site with an exponential hazard C exp(gamma eps); with one failure strain per
material every particle of a uniformly stretched ring reaches it in the same step, and the
lattice chooses where the ring breaks (reports/fragmentation_scatter_investigations_2026-10/fragmentation_scatter_investigations_2026-10.md (Part III)).  The
card gives every particle a multiplier g of mean one and coefficient of variation cv, read from a
Gaussian random field of correlation exp(-r^2 / 2 l^2) through a Gaussian copula
(src/warp_sph/random_field.py), and the damage step uses eps_f,i = max(g_i eps_f, EFMIN, 1e-6).
Four properties are checked.

Test 1, the marginals.  Over 200,000 random points in an 80 x 80 square with l = 0.5 (about
8,000 independent correlation areas), each distribution at cv = 0.1 has mean 1 and standard
deviation 0.1 to within 0.005.  The map itself is checked on 2,000,000 independent standard
normal deviates, so that the field's sampling error does not enter: the Gumbel multiplier has
the skewness of the Gumbel minimum (-1.1395) to within 0.02, and the slope of
ln(-ln(1 - F)) against eps = D1 g, which is the rate gamma of the exponential hazard, is
pi / (sqrt(6) cv D1) to within 1% at cv = 0.1 and 0.3 (measured on 2026-10-21: 0.10% and
0.13%).  The Weibull and lognormal skewnesses are those of their distributions at cv = 0.1
(-0.7155 and 0.3010) to within 0.02.

Test 2, independence of the sampling and of the flow-stress field.  The value at a point
depends on the seed, l and the point only: a subset of the points gives the same values, and
the tiled grid build (forced here with a tile of 16 nodes) gives the untiled values to 1e-12.
Stream 0 is the flow-stress field, unchanged.  The failure-strain field (stream 1) and the
flow-stress field of the same seed are uncorrelated: |rho| < 0.05 over the 80 x 80 square, where
the sampling error of a correlation is about 0.011 (four seeds gave -0.021 to 0.016).

Test 3, the solver reads it.  A plane-strain block with Johnson-Cook damage and the card: the
solver's `ef_scale` is the multiplier at the particles' initial positions, and `dump()` writes
it.  Without the card `ef_scale` has one entry and the kernel's flag is off.  A card on a
material without Johnson-Cook damage, and a card with an unknown distribution, are refused at
load.  That the results without the card are bit-identical to the code before the change is a
matter of the dump comparison of CLAUDE.md, run on 2026-10-21 (CODE_DESCRIPTION §6.7).

Test 4, the damage step uses it.  The damage kernel (`pressure_damage_kernel`, built per deck in `s.sk`) is launched
directly, with zero deviatoric stress and the same plastic strain increment de = 1e-3 at every
particle in every launch, and D1 = 0.1 with D2 to D5 zero.  Each particle's accumulator omega
reaches 1 at the accumulated strain g_i D1 to within one increment, its damage is zero before
and positive after, so the particles fail in the order of their multipliers.  The material has
linear plasticity, whose table leaves eps0_dot at 0: until 2026-10-21 the rate ratio was then
infinite, D4 ln(inf) was NaN even with D4 = 0, and every particle failed at its first plastic
increment, so this test also guards the rate guard of the damage branch.

What this module does not establish: the effect on fragmentation, which is the Mott ring
benchmark of the plan's §5.
"""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import warp as wp
from scipy.stats import skew

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testkit  # noqa: E402,F401  (puts src/ on the path)
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph import solid_step as ss  # noqa: E402
from warp_sph.random_field import (failure_strain_multiplier, flow_stress_multiplier,  # noqa: E402
                                   gaussian_field, marginal_multiplier)
from warp_sph.solver import DeckRefusedError  # noqa: E402

CARD = {"distribution": "gumbel", "cv": 0.2, "correlationLength": 0.02, "seed": 7}
D1 = 0.1


def _deck(card, damage=True):
    m = {"name": "A", "density0": 1000.0, "eos": {"type": "linear"},
         "strength": {"type": "hypoElastic", "youngsModulus": 1.0e7, "poissonRatio": 0.3,
                      "plasticity": {"model": "linear", "yieldStress": 1.0e5,
                                     "hardeningModulus": 0.0}}}
    if damage:
        m["damage"] = {"model": "johnson_cook", "D1": D1, "D2": 0.0, "D3": 0.0, "D4": 0.0,
                       "D5": 0.0, "failureDisplacement": 0.01}
    if card is not None:
        m.setdefault("damage", {})["scatter"] = dict(card)
    return {
        "Domain": {"start": [-0.1, -0.1, 0.0], "end": [0.3, 0.3, 0.1], "particleRadius": 0.0025,
                   "supportRadiusFactor": 6.0, "planeStrain": True, "boundary": "open"},
        "Time": {"CFL": 0.3, "duration": 1.0, "maxSteps": 100},
        "Solver": {"type": "hypoElastic", "viscosity": 0.0, "allowNegativePressure": True,
                   "kernelCorrection": False},
        "Materials": [m],
        "Load": {"gravitation": [0.0, 0.0, 0.0]},
        "Hourglass": {"alpha": 0.0},
        "Diffusion": {"delta": 0.0},
        "Output": {"txt": False, "ply": False, "obj": False, "frame": False},
        "SolidBlocks": [{"objectId": 0, "material": "A", "start": [0.0, 0.0, 0.05],
                         "end": [0.2, 0.2, 0.0501], "velocity": [0.0, 0.0, 0.0],
                         "density": 1000.0}],
    }


def _solver(deck):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(deck, f)
    try:
        return WarpSPHSolver(path)
    finally:
        os.remove(path)


def _damage_launch(s, dt):
    wp.launch(s.sk.pressure_damage_kernel, dim=s.num_particles, device=s.device,
              inputs=[s.V, s.m, s.s, s.d_eps_prod, s.temp, s.mat_ids, s.cm, dt, s.l_c,
                      int(s.allow_negative_pressure), int(s.has_damage), s.e_int, s.grad_v,
                      0.0, s.porosity, s.sigma_h_peak, s.mu_max, s.damage_t, s.flaw_eps_min,
                      s.flaw_eps_max, s.flaw_n, s.gk_rs, s.omega, s.damage, s.p, s.q_visc,
                      s.de_int, s.de_visc, s.burn_f, s.h_p, s.h, int(s.var_h), s.ef_scale,
                      int(s.efs_on), s.p_c, s.hsv, s.msp])


class TestFailureScatter(unittest.TestCase):

    def test_marginals(self):
        x = np.random.default_rng(0).uniform(-40.0, 40.0, (200000, 3))
        print()
        for dist in ("gumbel", "weibull", "lognormal"):
            g, _ = failure_strain_multiplier(x, dist, 0.1, 0.5, 3, 2)
            print(f"  field, {dist:9s}: mean {g.mean():.4f}, std {g.std():.4f}")
            self.assertLess(abs(g.mean() - 1.0), 0.005)
            self.assertLess(abs(g.std() - 0.1), 0.005)
        z = np.random.default_rng(1).standard_normal(2_000_000)
        for dist, ref in (("gumbel", -1.1395), ("weibull", -0.7155), ("lognormal", 0.3010)):
            g, _ = marginal_multiplier(z, dist, 0.1)
            sk = float(skew(g))
            print(f"  map, {dist:9s}: mean {g.mean():.5f}, std {g.std():.5f}, skewness {sk:+.4f} "
                  f"({ref:+.4f})")
            self.assertLess(abs(sk - ref), 0.02)
        for cv in (0.1, 0.3):
            g, n_low = marginal_multiplier(z, "gumbel", cv)
            eps = np.sort(D1 * g)
            F = (np.arange(1, len(eps) + 1) - 0.5) / len(eps)
            sel = (F > 1.0e-3) & (F < 0.99) & (eps > 1.02 * 0.05 * D1)
            rate = np.polyfit(eps[sel], np.log(-np.log1p(-F[sel])), 1)[0]
            ref = math.pi / (math.sqrt(6.0) * cv * D1)
            print(f"  Gumbel hazard at cv {cv}: gamma {rate:.3f}, pi/(sqrt(6) cv D1) {ref:.3f}, "
                  f"{n_low} of {len(z)} floored")
            self.assertLess(abs(rate / ref - 1.0), 0.01)

    def test_sampling_and_streams(self):
        x = np.random.default_rng(2).uniform(-5.0, 5.0, (20000, 3))
        for nd in (2, 3):
            z = gaussian_field(x, 0.5, 3, nd, stream=1)
            inner = np.all(np.abs(x[:, :nd]) < 1.0, axis=1)
            self.assertLess(np.abs(gaussian_field(x[inner], 0.5, 3, nd, stream=1)
                                   - z[inner]).max(), 1.0e-10)
            tiled = gaussian_field(x, 0.5, 3, nd, stream=1, max_nodes=0, tile=16)
            self.assertLess(np.abs(tiled - z).max(), 1.0e-12)
        s2 = math.log1p(0.1 ** 2)
        flow = flow_stress_multiplier(x, 0.1, 0.5, 3, 2)
        self.assertTrue(np.array_equal(
            flow, np.exp(math.sqrt(s2) * gaussian_field(x, 0.5, 3, 2) - 0.5 * s2)))
        xl = np.random.default_rng(0).uniform(-40.0, 40.0, (200000, 3))
        rho = float(np.corrcoef(gaussian_field(xl, 0.5, 3, 2),
                                gaussian_field(xl, 0.5, 3, 2, stream=1))[0, 1])
        print(f"\n  correlation of the flow-stress and failure-strain fields, seed 3: {rho:+.4f}")
        self.assertLess(abs(rho), 0.05)

    def test_solver_reads_card(self):
        s = _solver(_deck(CARD))
        self.assertTrue(s.efs_on)
        g = s.ef_scale.numpy()
        x0 = np.asarray(s.scene_data.positions, np.float64)
        ref, _ = failure_strain_multiplier(x0, CARD["distribution"], CARD["cv"],
                                           CARD["correlationLength"], CARD["seed"], 2)
        self.assertLess(np.abs(g - ref).max(), 1.0e-6)
        self.assertGreater(g.std(), 0.1)
        self.assertLess(np.abs(s.dump()["ef_scale"] - ref).max(), 1.0e-6)
        s0 = _solver(_deck(None))
        self.assertFalse(s0.efs_on)
        self.assertEqual(s0.ef_scale.shape[0], 1)
        self.assertNotIn("ef_scale", s0.dump())
        with self.assertRaises(DeckRefusedError):
            _solver(_deck(CARD, damage=False))
        with self.assertRaises(DeckRefusedError):
            _solver(_deck(dict(CARD, distribution="normal")))

    def test_damage_step_uses_multiplier(self):
        s = _solver(_deck(CARD))
        N = s.num_particles
        g = s.ef_scale.numpy().astype(np.float64)
        de = 1.0e-3
        s.s.zero_()
        s.omega.zero_()
        s.damage.zero_()
        s.d_eps_prod.fill_(de)
        cross = np.full(N, -1)
        d_before = np.zeros(N)
        for k in range(1, int(math.ceil(g.max() * D1 / de)) + 3):
            d_prev = s.damage.numpy().copy()
            _damage_launch(s, 1.0e-4)
            om = s.omega.numpy()
            new = (om >= 1.0) & (cross < 0)
            cross[new] = k
            d_before[new] = d_prev[new]
        self.assertTrue(np.all(cross > 0))
        eps_at = cross * de
        err = (eps_at - g * D1) / de
        print(f"\n  omega = 1 at k de - g D1 in [{err.min():.3f}, {err.max():.3f}] increments, "
              f"g in [{g.min():.3f}, {g.max():.3f}]")
        # within one increment, with float32 round-off in the accumulated omega
        self.assertTrue(np.all(err > -1.0e-3) and np.all(err < 1.0 + 1.0e-3))
        self.assertEqual(float(np.abs(d_before).max()), 0.0)
        self.assertTrue(np.all(s.damage.numpy() > 0.0))


if __name__ == "__main__":
    unittest.main()
