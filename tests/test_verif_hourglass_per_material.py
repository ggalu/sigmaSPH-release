# -*- coding: utf-8 -*-
"""
Verification: the hourglass damper acts within a material only, with a per-material amplitude
(`Materials[].hourglassAlpha`, by default `Hourglass.alpha`; CODE_DESCRIPTION §6.9).

The question.  Until 2026-10-21 one amplitude acted on every pair, and a pair of two materials
carried the impedance factor 2 Z_j / (Z_i + Z_j).  That made the damper act on the products of a
JWL explosive with c_p = D at every expansion, where it created energy, and no deck could damp
the solid while leaving the explosive undamped.  The damper now skips every pair of two
materials, takes alpha from the material table, and on a deck with several materials subtracts
the velocity gradient over the same-material neighbours instead of the full one.  The tests
call the damper kernel (`hg_accel_kernel`, the operator of the sub-cycled damper) directly on a
plane-strain block of two materials with identical constants, side by side at x = 0.2, with a
velocity field the test sets, so that the operator is measured without the rest of the step.

Test 1, no term across two materials.  With a random velocity field and alpha = 2 on both
materials, the damper force summed over each material separately vanishes to float32 round-off
(|Sum m a| / Sum m |a| < 1e-5 per material).  A pair term between the materials would move
momentum from one to the other, and the per-material sums would not vanish; only their total
would.

Test 2, a material with alpha 0 is not damped.  With alpha 0 on material B and 2 on A, every
particle of B has exactly zero damper acceleration, while A's are not zero.

Test 3, the same-material gradient.  The two materials move apart rigidly, A at +U and B at -U
along y: a shear jump across the interface and no motion within either material.  With the
same-material gradient (`grad_v_same_kernel`, written into dsig) the damper acceleration is
exactly zero, because every same-material pair has zero relative velocity and zero gradient.
With the full gradient, which contains the jump within h of the interface, the particles
within 2h of it are accelerated and no others.  This is the defect that made the Al 2017 impact deck run away when the
cross-material pairs were dropped but the full gradient was kept (§6.9).

Test 4, the key and the rate.  A single-material block with `Hourglass.alpha` 0 and
`hourglassAlpha` 2 on its material gives a state bit-identical, after 20 steps, to the same block
with `Hourglass.alpha` 2 and no per-material key.  On the two-material block with alpha 0 on B,
the damper rate is alpha_A c_p S / h, and with alpha 0 on both the damper is off.  Mass scaling
divides a material's hourglassAlpha by sqrt(s), as it does Hourglass.alpha.

What this module does not establish: the effect on an explosive deck, which is a matter of the
dated runs quoted in §6.9, and the inline damper of the force pass, which shares the pair
function and the same-material test with the operator measured here.
"""
import copy
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_ops import build_neighbours, lam_and_L  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.mass_scaling import apply_mass_scaling  # noqa: E402

MAT = {"density0": 1000.0, "eos": {"type": "linear"},
       "strength": {"type": "hypoElastic", "youngsModulus": 1.0e7, "poissonRatio": 0.3}}


def _deck(alpha_a=None, alpha_b=None, alpha=2.0, two=True):
    mats = [dict(MAT, name="A"), dict(MAT, name="B")]
    if alpha_a is not None:
        mats[0]["hourglassAlpha"] = alpha_a
    if alpha_b is not None:
        mats[1]["hourglassAlpha"] = alpha_b
    blocks = [{"objectId": 0, "material": "A", "start": [0.0, 0.0, 0.05],
               "end": [0.195, 0.2, 0.0501], "velocity": [0.0, 0.0, 0.0], "density": 1000.0}]
    if two:
        blocks.append({"objectId": 1, "material": "B", "start": [0.2, 0.0, 0.05],
                       "end": [0.4, 0.2, 0.0501], "velocity": [0.0, 0.0, 0.0],
                       "density": 1000.0})
    else:
        mats = mats[:1]
        blocks[0]["end"] = [0.4, 0.2, 0.0501]
    return {
        "Domain": {"start": [-0.1, -0.1, 0.0], "end": [0.5, 0.3, 0.1], "particleRadius": 0.005,
                   "supportRadiusFactor": 6.0, "planeStrain": True, "boundary": "open"},
        "Time": {"CFL": 0.3, "duration": 1.0, "maxSteps": 100},
        "Solver": {"type": "hypoElastic", "viscosity": 0.0, "allowNegativePressure": True,
                   "kernelCorrection": False},
        "Materials": mats,
        "Load": {"gravitation": [0.0, 0.0, 0.0]},
        "Hourglass": {"alpha": alpha, "superTimeStepping": {"mode": "subcycle"}},
        "Diffusion": {"delta": 0.0},
        "Output": {"txt": False, "ply": False, "obj": False, "frame": False},
        "SolidBlocks": blocks,
    }


def _solver(deck):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(deck, f)
    try:
        return WarpSPHSolver(path)
    finally:
        os.remove(path)


def _damper(s, grad):
    """hg_a of the sub-cycled damper for the current velocity and the gradient `grad`, with
    the pair limiter at the run's sub-step length (inactive on this lattice)."""
    sub = s.dt / max(1, int(s.hg_sts_last))
    wp.launch(s.sk.hg_accel_kernel, dim=s.num_particles, device=s.device,
              inputs=[s.nstart, s.nbr, s.x, s.v, s.V, s.m, grad, s.damage, s.mat_ids,
                      s.body_id, s.cm, s.msp, s.temp, s.h, s.h_p, s.hg_V0, s.hg_w0, s.dim_mode, s.mmask,
                      s.axi_r_min, int(s.axi_conservative_x), int(s.axi_conservative_r), sub,
                      s.hg_star_rate, s.hg_lim_beta, 0.0, s.hg_a])
    return s.hg_a.numpy().astype(np.float64)


def _prepare(s, v):
    """Neighbour list, the full gradient into grad_v and the same-material one into dsig."""
    s.v.assign(v.astype(np.float32))
    build_neighbours(s)
    lam_and_L(s)
    s._grad_v_same(s.bnd_args)


class TestHourglassPerMaterial(unittest.TestCase):

    def test_no_cross_material_term(self):
        s = _solver(_deck())
        mid = s.mat_ids.numpy()
        rng = np.random.default_rng(3)
        v = np.zeros((s.num_particles, 3))
        v[:, :2] = rng.normal(0.0, 1.0, (s.num_particles, 2))
        _prepare(s, v)
        a = _damper(s, s.dsig)
        m = s.m.numpy().astype(np.float64)
        for k in (0, 1):
            sel = mid == k
            net = np.linalg.norm((m[sel, None] * a[sel]).sum(axis=0))
            gross = (m[sel] * np.linalg.norm(a[sel], axis=1)).sum()
            self.assertGreater(gross, 0.0)
            self.assertLess(net / gross, 1.0e-5, f"material {k}: {net / gross:.2e}")

    def test_alpha_zero_material_not_damped(self):
        s = _solver(_deck(alpha_a=2.0, alpha_b=0.0))
        mid = s.mat_ids.numpy()
        rng = np.random.default_rng(4)
        v = np.zeros((s.num_particles, 3))
        v[:, :2] = rng.normal(0.0, 1.0, (s.num_particles, 2))
        _prepare(s, v)
        a = _damper(s, s.dsig)
        self.assertEqual(float(np.abs(a[mid == 1]).max()), 0.0)
        self.assertGreater(float(np.abs(a[mid == 0]).max()), 0.0)

    def test_same_material_gradient(self):
        s = _solver(_deck())
        mid = s.mat_ids.numpy()
        v = np.zeros((s.num_particles, 3))
        v[:, 1] = np.where(mid == 0, 1.0, -1.0)
        _prepare(s, v)
        a_same = _damper(s, s.dsig)
        a_full = _damper(s, s.grad_v)
        self.assertEqual(float(np.abs(a_same).max()), 0.0)
        x = s.x.numpy()
        # the full gradient carries the jump within h of the interface, and a pair reaches
        # such a particle from up to 2h away
        near = np.abs(x[:, 0] - 0.1975) < 2.0 * s.h
        self.assertGreater(float(np.abs(a_full[near]).max()), 0.0)
        self.assertEqual(float(np.abs(a_full[~near]).max()), 0.0)

    def test_key_rate_and_mass_scaling(self):
        a = _solver(_deck(alpha=0.0, alpha_a=2.0, two=False))
        b = _solver(_deck(alpha=2.0, two=False))
        for _ in range(20):
            a.step()
            b.step()
        da, db = a.dump(), b.dump()
        for k in ("position", "velocity", "pressure"):
            self.assertTrue(np.array_equal(np.asarray(da[k]), np.asarray(db[k])), k)
        s = _solver(_deck(alpha_a=2.0, alpha_b=0.0))
        import warp_sph.solid_step as ss
        cp = float(s.msp.numpy()[0, int(ss.MSP_C_P)])
        self.assertAlmostEqual(s.hg_rate / (2.0 * cp / s.h * s.hg_S), 1.0, places=6)
        self.assertTrue(s.hg_on and s.hg_same_grad)
        off = _solver(_deck(alpha=0.0, alpha_a=0.0, alpha_b=0.0))
        self.assertFalse(off.hg_on)
        self.assertEqual(off.hg_rate, 0.0)
        deck = copy.deepcopy(_deck(alpha_a=2.0))
        deck["Time"]["massScaling"] = 4.0
        out = apply_mass_scaling(deck)
        self.assertAlmostEqual(out["Materials"][0]["hourglassAlpha"], 1.0)
        self.assertAlmostEqual(out["Hourglass"]["alpha"], 1.0)

    def test_molten_material_skips_damper(self):
        s = _solver(_deck(alpha=2.0, two=False))
        # Set Tm on material 0 in the material table
        import warp_sph.solid_step as ss
        cm = s.cm.numpy().copy()
        cm[0, int(ss.CM_TM)] = 1000.0
        s.cm = wp.array(cm, dtype=float, device=s.device)

        # Create non-affine perturbation velocity
        v = np.zeros((s.num_particles, 3))
        v[:, 1] = np.sin(np.linspace(0, 10 * np.pi, s.num_particles))
        _prepare(s, v)

        # 1. Solid state (T = 300 K < Tm = 1000 K) -> damper is active
        s.temp.fill_(300.0)
        a_solid = _damper(s, s.dsig)
        self.assertGreater(float(np.abs(a_solid).max()), 1e-3)

        # 2. Molten state (T = 1200 K >= Tm = 1000 K) -> damper is skipped
        s.temp.fill_(1200.0)
        a_molten = _damper(s, s.dsig)
        self.assertEqual(float(np.abs(a_molten).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
