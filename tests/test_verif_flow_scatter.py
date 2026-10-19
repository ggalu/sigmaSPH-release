# -*- coding: utf-8 -*-
"""
Verification: the flow-stress scatter of the plasticity card (`strength.plasticity.scatter`,
CODE_DESCRIPTION §6.6) draws the field it states and scales the yield surface by it.

The question.  A stretched ductile ring or sheet parts through necks, and on a uniform lattice the
lattice alone chooses where they form (reports/petalling_predictability_2026-10-07.md §4).  The
scatter card gives every particle a multiplier g of the linear or Johnson-Cook flow stress,
lognormal of mean one and coefficient of variation cv, read from a Gaussian random field of
correlation exp(-r^2 / 2 l^2) (src/warp_sph/random_field.py).  Four properties are checked.

Test 1, the field's statistics.  Over 200,000 random points in a 40 x 40 square, with l = 0.5:
the mean of Z is 0 and its standard deviation 1 to within the sampling error of about 6,400
independent correlation areas; the correlation of Z with Z shifted by r follows exp(-r^2 / 2 l^2)
at r = 0.5 and 1.0 to within 0.04; the lognormal multiplier at cv = 0.1 has mean 1 and cv 0.1 to
within 0.01.

Test 2, independence of the sampling.  The value at a point depends on the seed, l and the
point only: evaluating the field on a subset of the points gives the same values to round-off
(the auxiliary grid is anchored at the origin and its noise is a hash of the node's indices), so
a refinement of dx0, or a different extent of the material, does not redraw the field.  The same
seed gives the same field, a different seed a field uncorrelated with it.

Test 3, the solver reads it.  A plane-strain block with linear plasticity and the card: the
solver's per-particle `sy_scale` is the multiplier at the particles' initial positions; without
the card it is one everywhere.

Test 4, the return map uses it.  In the same block, the stress update is given a deviatoric
trial stress three times the nominal yield stress at every particle, with no hardening: after the
return each particle's von Mises stress is g times the nominal yield stress to 1e-5.

What this module does not establish: the field's effect on necking, which is a matter of the
ring benchmark (tools/ring_fragmentation.py), and the Johnson-Cook branch, which the kernel scales
by the same factor at the same place.
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph import solid_step as ss  # noqa: E402
from warp_sph.random_field import flow_stress_multiplier, gaussian_field  # noqa: E402

SY = 1.0e5
CARD = {"cv": 0.2, "correlationLength": 0.02, "seed": 7}


def _block(card):
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.2, 0.2, 0.0025), dx0=0.005, dim_mode=1,
                         E=1.0e7, nu=0.3, density0=1000.0, kernel_correction=False,
                         hourglass_alpha=0.5, plasticity_model="linear", yield_stress=SY,
                         hardening_modulus=0.0)
    if card is not None:
        sd.materials[0].raw_cfg = {"strength": {"plasticity": {"scatter": dict(card)}}}
    s = WarpSPHSolver(sd)
    assert s.resort_every == 0
    return sd, s


class TestFlowScatter(unittest.TestCase):

    def test_field_statistics(self):
        x = np.random.default_rng(0).uniform(-20.0, 20.0, (200000, 3))
        ell = 0.5
        z = gaussian_field(x, ell, 3, 2)
        print(f"\n  Z: mean {z.mean():+.4f}, std {z.std():.4f}")
        self.assertLess(abs(z.mean()), 0.05)
        self.assertLess(abs(z.std() - 1.0), 0.05)
        for r in (0.5, 1.0):
            c = float(np.mean(z * gaussian_field(x + np.array([r, 0.0, 0.0]), ell, 3, 2)))
            ref = float(np.exp(-r * r / (2.0 * ell * ell)))
            print(f"  correlation at r = {r}: {c:.3f} (exp(-r^2/2l^2) = {ref:.3f})")
            self.assertLess(abs(c - ref), 0.04)
        g = flow_stress_multiplier(x, 0.1, ell, 3, 2)
        print(f"  multiplier at cv 0.1: mean {g.mean():.4f}, cv {g.std() / g.mean():.4f}")
        self.assertLess(abs(g.mean() - 1.0), 0.01)
        self.assertLess(abs(g.std() / g.mean() - 0.1), 0.01)

    def test_field_independent_of_sampling(self):
        x = np.random.default_rng(1).uniform(-5.0, 5.0, (20000, 3))
        z = gaussian_field(x, 0.5, 3, 3)
        sub = x[np.all(np.abs(x) < 1.0, axis=1)]
        z_sub = gaussian_field(sub, 0.5, 3, 3)
        z_ref = z[np.all(np.abs(x) < 1.0, axis=1)]
        self.assertLess(np.abs(z_sub - z_ref).max(), 1.0e-10)
        self.assertTrue(np.array_equal(z, gaussian_field(x, 0.5, 3, 3)))
        other = gaussian_field(x, 0.5, 4, 3)
        self.assertLess(abs(np.corrcoef(z, other)[0, 1]), 0.1)

    def test_solver_reads_card(self):
        sd, s = _block(CARD)
        g = s.sy_scale.numpy()
        ref = flow_stress_multiplier(np.asarray(sd.positions, np.float64), CARD["cv"],
                                     CARD["correlationLength"], CARD["seed"], 2)
        self.assertLess(np.abs(g - ref).max(), 1.0e-6)
        self.assertGreater(g.std(), 0.1)
        _, s0 = _block(None)
        self.assertTrue(np.all(s0.sy_scale.numpy() == 1.0))

    def test_return_map_scaled(self):
        sd, s = _block(CARD)
        N = s.num_particles
        # a pure-shear deviator whose von Mises stress is 3 SY, applied over dt = 1
        t = 3.0 * SY / np.sqrt(3.0)
        dsig = np.zeros((N, 3, 3), np.float32)
        dsig[:, 0, 1] = dsig[:, 1, 0] = t
        s.dsig.assign(dsig)
        s.s.zero_()
        wp.launch(ss.stress_update_kernel, dim=N, device=s.device,
                  inputs=[s.dsig, s.d_eps_rate, s.d_jcf, s.temp, s.mat_ids, s.matc, s.sy_scale,
                          1.0, 0, 0, 0, s.d_por, s.porosity, 0, s.d_hjc, s.mu_max, s.damage_t,
                          s.p, s.grad_v, s.s, s.eps_p, s.omega, s.damage, s.d_eps_prod,
                          s.von_mises])
        vm = s.von_mises.numpy().astype(np.float64)
        g = s.sy_scale.numpy().astype(np.float64)
        err = np.abs(vm / (g * SY) - 1.0).max()
        print(f"\n  von Mises / (g sigma_y): largest deviation {err:.2e}, g in "
              f"[{g.min():.3f}, {g.max():.3f}]")
        self.assertLess(err, 1.0e-5)


if __name__ == "__main__":
    unittest.main()
