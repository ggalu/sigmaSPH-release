# -*- coding: utf-8 -*-
"""
Verification: the ALE transport of the internal energy, and its upwind diffusion.

The question.  A shifted particle is no longer a material point, and the solid step corrects
the internal energy it carries by the transport term (delta u . grad) e, written in the
difference form [div(rho e du) - e div(rho du)] / rho (CODE_DESCRIPTION §6.10).  For e that form
reduces to a centred difference advected by the neighbour's shift velocity, and centred
advection under one-stage forward Euler is unstable: a von Neumann analysis gives
|g| = sqrt(1 + (nu S)^2) per step, nu = |dr| / dx0 the shift Courant number.  The solver adds an
upwind-equivalent diffusion, xi (dx0/2) |du| times the delta-SPH psi operator on e
(Shifting.aleDiffusion = xi, default 1).  This module asks four things of the operator:

1. A uniform e feels nothing: both rates are exactly zero.
2. A linear e under a uniform shift dr moves at lambda dr . grad e in the interior, lambda the
   lattice's moment eigenvalue; the diffusion of a linear field vanishes there.
3. The diffusion conserves Sum m e: it only redistributes.
4. How fast the operator amplifies a perturbation of e, with and without the diffusion.

The instrument.  The solver's own stress-rate pass (which forms the two rates) is launched on a
frozen, slightly disordered plane-strain lattice (40 x 40, positions perturbed by up to 0.1 dx0),
with a prescribed shift field, and e is iterated e <- e + dt (advection + diffusion) for 400
iterations with nothing else changing.  That isolates the transport operator from the pair work
and the motion, which a full run would mix in.  The growth factor per iteration is read from
the mass-weighted norm of e - mean(e) between iterations 200 and 400.  The shift field has a
fixed magnitude nu dx0 and an independent random direction per particle, the harshest case.

What came out (2026-10-06, RTX 4050, one exploratory run per case with these settings; random
field; the module's own four cases use another seed for the directions and print their values):

    nu = |dr|/dx0     0.002     0.005     0.01      0.02      0.05
    xi = 0          1.00028   1.00165   1.00533   1.01443   1.05108
    xi = 1          0.99915   0.99928   1.00088   1.00498   1.01988

and with a smooth field (direction varying over the patch) the xi = 1 row is 0.9985, 0.9981,
0.9992, 1.0007, 1.0016.  Without diffusion the growth is second order in nu at small nu, as the
von Neumann factor says, and 1.0017 per step at nu = 0.005 reproduces the growth recorded on a
strengthless free-surface deck before the diffusion existed (1.0012 - 1.0019 per step).  With
xi = 1 the operator decays for nu below about 0.01 (random field) or 0.015 (smooth field), and
still grows, more slowly, above that.  The shift clamp Shifting.maxShift (default 0.05 dx0)
admits such shifts.  The module asserts the stable regime and the comparison, and prints the
rest; it does not establish how often a production run reaches nu > 0.01, nor whether the
growth then matters over the run's length.

5. The operand of the advection (Shifting.aleAdvection, 2026-10-09). With the neighbour's shift
   the advective rate of particle i contains -e_i div(rho du)/rho_i summed over its neighbours,
   which grows e_i exponentially wherever the neighbours' shifts converge on it, whether or not
   i itself moves. In the axisymmetric bullet runs this drove a failed copper particle inside the
   lead sheet to 30 to 50 times its neighbours' internal energy and, through the same operator,
   its plastic strain from 21 to 64, after which runs stopped on a NaN position
   (reports/ale_advection_runaway_2026-10-09.md). The module's last test builds that situation in
   miniature: one particle of a second material in the middle of the lattice, a high e on it, and
   the shifts of its neighbours pointing at it while it does not move. It asserts that the
   neighbour form ('neighbour') raises e there, that the default ('sameMaterial', no advection
   across materials) and 'ownShift' (the particle's own shift) leave it unchanged, and that on a
   lattice of one material 'sameMaterial' gives the same rates as 'neighbour' to the last bit.
"""
import dataclasses
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
import testkit_ops as ops  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

DX0 = 0.01
L = 0.4
DT = 1.0e-4


def _solver(xi, disorder=0.1, advection=None, inclusion=None):
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(L, L, 0.5 * DX0), dx0=DX0, dim_mode=1,
                         E=1.0e7, nu=0.3, kernel_correction=False, pst_enabled=True)
    sd.pst_ale_diffusion = xi
    if advection is not None:
        sd.pst_ale_advection = advection
    if inclusion is not None:
        # a second material, identical but for its id, on the particle `inclusion`
        sd.materials = list(sd.materials) + [dataclasses.replace(sd.materials[0], name="test_mat_b",
                                                                 mat_id=1)]
        sd.mat_ids = np.array(sd.mat_ids, copy=True)
        sd.mat_ids[inclusion] = 1
    if disorder > 0.0:
        rng = np.random.default_rng(1)
        n = sd.num_particles
        sd.positions = (sd.positions + np.c_[rng.uniform(-disorder, disorder, (n, 2)) * DX0,
                                             np.zeros(n)]).astype(np.float32)
    s = WarpSPHSolver(sd)
    assert s.ale_history
    ops.build_neighbours(s)
    return s


def _growth(xi, nu, iters=400):
    s = _solver(xi)
    rng = np.random.default_rng(2)
    N = s.num_particles
    m = s.m.numpy().astype(np.float64)
    ang = rng.uniform(0.0, 2.0 * np.pi, N)
    shift = np.c_[np.cos(ang), np.sin(ang), np.zeros(N)] * nu * DX0
    e = 1.0 + 1.0e-3 * rng.standard_normal(N)
    norms = []
    for _ in range(iters):
        r = ops.ale_e_rates(s, shift, e, DT)
        e = e + DT * (r[:, 0] + r[:, 1])
        d = e - np.average(e, weights=m)
        norms.append(np.sqrt((m * d * d).sum()))
    half = iters // 2
    return (norms[-1] / norms[half - 1]) ** (1.0 / (iters - half))


class TestAleEnergyTransport(unittest.TestCase):

    def test_uniform_field_feels_nothing(self):
        s = _solver(1.0)
        N = s.num_particles
        rng = np.random.default_rng(4)
        shift = np.c_[rng.uniform(-1, 1, (N, 2)) * 0.01 * DX0, np.zeros(N)]
        r = ops.ale_e_rates(s, shift, np.full(N, 2.5), DT)
        print(f"\nuniform e: max |advection rate| {np.abs(r[:, 0]).max():.1e}, "
              f"max |diffusion rate| {np.abs(r[:, 1]).max():.1e}")
        self.assertEqual(np.abs(r).max(), 0.0)

    def test_linear_field_moves_at_lambda(self):
        s = _solver(1.0, disorder=0.0)
        N = s.num_particles
        x = s.x.numpy().astype(np.float64)
        lam = ops.lam_and_L(s)
        grad = np.array([3.0, -2.0, 0.0])
        dr = np.array([0.004, 0.003, 0.0]) * DX0
        e = 1.0 + x @ grad
        r = ops.ale_e_rates(s, np.tile(dr, (N, 1)), e, DT)
        h = s.h
        inner = (x[:, 0] > h) & (x[:, 0] < L - h) & (x[:, 1] > h) & (x[:, 1] < L - h)
        expect = lam[inner] * (dr @ grad)
        got = DT * r[inner, 0]
        rel = np.abs(got - expect).max() / abs(dr @ grad)
        diff = DT * np.abs(r[inner, 1]).max() / abs(dr @ grad)
        print(f"\nlinear e, uniform shift: max |de_adv - lambda dr.grad e| / |dr.grad e| = {rel:.1e}; "
              f"diffusion / advection {diff:.1e}")
        self.assertLess(rel, 1.0e-3)
        self.assertLess(diff, 1.0e-3)

    def test_diffusion_conserves(self):
        s = _solver(1.0)
        N = s.num_particles
        rng = np.random.default_rng(5)
        ang = rng.uniform(0.0, 2.0 * np.pi, N)
        shift = np.c_[np.cos(ang), np.sin(ang), np.zeros(N)] * 0.01 * DX0
        r = ops.ale_e_rates(s, shift, 1.0 + 0.1 * rng.standard_normal(N), DT)
        m = s.m.numpy().astype(np.float64)
        ratio = abs((m * r[:, 1]).sum()) / (m * np.abs(r[:, 1])).sum()
        print(f"\ndiffusion: |Sum m rate| / Sum m |rate| = {ratio:.1e}")
        self.assertLess(ratio, 1.0e-6)

    def test_amplification(self):
        g = {(xi, nu): _growth(xi, nu) for xi in (0.0, 1.0) for nu in (0.005, 0.02)}
        print("\ngrowth of e - mean(e) per iteration, random shift field")
        for nu in (0.005, 0.02):
            print(f"  nu = {nu}: xi = 0: {g[(0.0, nu)]:.6f}   xi = 1: {g[(1.0, nu)]:.6f}")
        self.assertGreater(g[(0.0, 0.005)], 1.0005)     # unstable without the diffusion
        self.assertLess(g[(1.0, 0.005)], 1.0)           # decays with it, at a small shift
        for nu in (0.005, 0.02):                        # and is slower with it at every shift
            self.assertLess(g[(1.0, nu)], g[(0.0, nu)])


def _centre(sd_or_solver):
    x = sd_or_solver.x.numpy() if hasattr(sd_or_solver, "x") else sd_or_solver.positions
    return int(np.argmin(np.linalg.norm(np.asarray(x)[:, :2] - 0.5 * L, axis=1)))


class TestAleAdvectionOperand(unittest.TestCase):

    def _inclusion(self, advection, iters=200, nu=0.02):
        sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(L, L, 0.5 * DX0), dx0=DX0, dim_mode=1)
        i0 = _centre(sd)
        s = _solver(1.0, disorder=0.0, advection=advection, inclusion=i0)
        N = s.num_particles
        x = s.x.numpy().astype(np.float64)
        d = x - x[i0]
        r = np.linalg.norm(d, axis=1)
        near = (r > 0.0) & (r < s.h)
        shift = np.zeros((N, 3))
        shift[near] = -d[near] / r[near, None] * nu * DX0      # the neighbours move towards i0
        e = np.ones(N)
        e[i0] = 30.0
        rate0 = ops.ale_e_rates(s, shift, e, DT)[i0, 0]
        for _ in range(iters):
            rr = ops.ale_e_rates(s, shift, e, DT)
            e = e + DT * (rr[:, 0] + rr[:, 1])
        return rate0, e[i0] / 30.0

    def test_inclusion_under_converging_shift(self):
        res = {m: self._inclusion(m) for m in ("neighbour", "sameMaterial", "ownShift")}
        print("\nparticle of a second material, e = 30 among e = 1, neighbours shifted towards it:")
        for m, (r0, g) in res.items():
            print(f"  {m:12s}: advective rate {r0:+.3e}, e after 200 iterations / e0 = {g:.6f}")
        self.assertGreater(res["neighbour"][0], 0.0)           # the old form raises e on it
        self.assertGreater(res["neighbour"][1], 1.0)
        self.assertEqual(res["sameMaterial"][0], 0.0)          # no advection across materials
        self.assertEqual(res["ownShift"][0], 0.0)              # it does not move, so nothing
        self.assertEqual(res["sameMaterial"][1], 1.0)
        self.assertEqual(res["ownShift"][1], 1.0)

    def test_same_material_is_neighbour_on_one_material(self):
        rng = np.random.default_rng(6)
        s1 = _solver(1.0, advection="neighbour")
        s2 = _solver(1.0, advection="sameMaterial")
        N = s1.num_particles
        ang = rng.uniform(0.0, 2.0 * np.pi, N)
        shift = np.c_[np.cos(ang), np.sin(ang), np.zeros(N)] * 0.01 * DX0
        e = 1.0 + 0.1 * rng.standard_normal(N)
        r1 = ops.ale_e_rates(s1, shift, e, DT)
        r2 = ops.ale_e_rates(s2, shift, e, DT)
        print(f"\none material: max |sameMaterial - neighbour| = {np.abs(r1 - r2).max():.1e}")
        self.assertTrue(np.array_equal(r1, r2))


if __name__ == "__main__":
    unittest.main()
