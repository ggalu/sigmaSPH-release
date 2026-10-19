# -*- coding: utf-8 -*-
"""
Verification: the JWL explosive and its programmed burn on the solid step.

The question.  Stage 3 of PLAN_one_step_implementation_2026-10-11.md ported the
Jones-Wilkins-Lee equation of state, the programmed burn (SOLID.update_burn) and the products'
time-step limit (SOLID.clamp_dt_jwl) from the Taichi solver into the solid step
(CODE_DESCRIPTION §6.4).  Three statements are checked.

1. The device functions `jwl_pressure` and `jwl_sound_speed_sq` reproduce the closed forms of
   the Taichi solver's EOS002 (transcribed below in float64) at expanded, reference and
   compressed states, to float32 round-off, including the vMin floor and the sound-speed
   floors.
2. `burn_kernel` computes F = clamp(max(F1, F2), 0, 1) with F1 = (t - t_l) D / (b L) and
   F2 = (1 - V)/(1 - V_CJ), and never lowers a stored F: a particle before its lighting time
   and uncompressed stays at 0, one compressed to V_CJ is fully lit, and an expansion after
   burning leaves F where it was.
3. On `detonation2d_axi` (plane strain, PBX-9404, one detonator at the left end) the pressure
   peak on the charge's centre line moves at D to within 2%.  Measured on 2026-10-12 (L40):
   8864 mm/ms = 1.007 D between x = 8 and 20 mm; the test fits a shorter stretch to stay fast.

What it does not establish: agreement with the Taichi solver over a run (recorded in
reports/one_step_stage3_jwl_2026-10-12.md), or the Chapman-Jouguet pressure, which a burn
smeared over 1.5 h does not reach.
"""
import math
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testkit  # noqa: E402,F401  (puts src on the path)
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph import solid_step as ss  # noqa: E402

DEV = "cuda:0"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# PBX-9404 as in data/scenes/detonation2d_axi.json (mm, ms, GPa, kg/mm^3)
RHO0, A, B, R1, R2, OM, E0, D, RHO_CJ, VMIN = (1.84e-06, 852.4, 18.02, 4.6, 1.3, 0.38,
                                               5543500.0, 8800.0, 2.4878e-06, 0.1)


def _matc():
    row = np.zeros(ss.MATC_NCOL, np.float32)
    row[ss.MATC_RHO0] = RHO0
    row[ss.MATC_EKIND] = 4
    row[ss.MATC_JWL_A], row[ss.MATC_JWL_B] = A, B
    row[ss.MATC_JWL_R1], row[ss.MATC_JWL_R2] = R1, R2
    row[ss.MATC_JWL_OMEGA], row[ss.MATC_JWL_D] = OM, D
    row[ss.MATC_JWL_VCJ], row[ss.MATC_JWL_VMIN] = RHO0 / RHO_CJ, VMIN
    return wp.array(row[None, :], dtype=float, device=DEV)


def _p_ref(rho, e):
    V = max(RHO0 / rho, VMIN)
    return (A * (1 - OM / (R1 * V)) * math.exp(-R1 * V) + B * (1 - OM / (R2 * V)) * math.exp(-R2 * V)
            + OM * rho * e)


def _c2_ref(rho, e):
    V = max(RHO0 / rho, VMIN)
    e1, e2 = math.exp(-R1 * V), math.exp(-R2 * V)
    f = A * (1 - OM / (R1 * V)) * e1 + B * (1 - OM / (R2 * V)) * e2
    fp = A * e1 * (OM / (R1 * V * V) - R1 + OM / V) + B * e2 * (OM / (R2 * V * V) - R2 + OM / V)
    p = f + OM * rho * e
    c2 = -(V / rho) * fp + OM * e + OM * p / rho
    return max(c2, max(OM * (1 + OM) * max(e, 0.0), (1e-3 * D) ** 2))


@wp.kernel
def _eval(rho: wp.array(dtype=float), e: wp.array(dtype=float), matc: wp.array2d(dtype=float),
          p: wp.array(dtype=float), c2: wp.array(dtype=float)):
    i = wp.tid()
    p[i] = ss.jwl_pressure(rho[i], e[i], matc, 0)
    c2[i] = ss.jwl_sound_speed_sq(rho[i], e[i], matc, 0)


class TestJwlEos(unittest.TestCase):

    def test_against_closed_form(self):
        states = [(RHO0 * r, e) for r in (0.05, 0.3, 1.0, 1.35, 2.0) for e in (0.0, E0, 3 * E0)]
        rho = wp.array(np.float32([s[0] for s in states]), dtype=float, device=DEV)
        e = wp.array(np.float32([s[1] for s in states]), dtype=float, device=DEV)
        p = wp.zeros(len(states), dtype=float, device=DEV)
        c2 = wp.zeros(len(states), dtype=float, device=DEV)
        wp.launch(_eval, dim=len(states), device=DEV, inputs=[rho, e, _matc(), p, c2])
        for k, (r, ee) in enumerate(states):
            pr, cr = _p_ref(float(np.float32(r)), float(np.float32(ee))), _c2_ref(float(np.float32(r)), float(np.float32(ee)))
            self.assertAlmostEqual(float(p.numpy()[k]), pr, delta=2e-5 * max(abs(pr), 1.0), msg=f"p at {r / RHO0}, {ee}")
            self.assertAlmostEqual(float(c2.numpy()[k]), cr, delta=2e-5 * cr, msg=f"c2 at {r / RHO0}, {ee}")


class TestBurn(unittest.TestCase):

    def test_fractions_and_monotone(self):
        burn_len = 1.125
        v_cj = RHO0 / RHO_CJ
        # V_p per particle so that rho0 V_p / m = V; m = 1
        Vrel = np.float32([1.01, 1.0, 1.0, v_cj, 1.0 - 0.5 * (1 - v_cj), 1.2])
        m = wp.array(np.ones(6, np.float32), dtype=float, device=DEV)
        V = wp.array((Vrel / RHO0).astype(np.float32), dtype=float, device=DEV)
        mat = wp.zeros(6, dtype=int, device=DEV)
        t_l = np.float32([1.0e30, 0.001, 0.0, 1.0e30, 1.0e30, 0.0])
        f = wp.zeros(6, dtype=float, device=DEV)
        t = 0.001 + 0.5 * burn_len / D          # particle 1 half way through its burn length
        wp.launch(ss.burn_kernel, dim=6, device=DEV,
                  inputs=[float(t), m, V, mat, _matc(), wp.array(t_l, dtype=float, device=DEV),
                          burn_len, 1, f])
        F = f.numpy()
        self.assertEqual(F[0], 0.0)                                  # unlit, uncompressed
        self.assertAlmostEqual(float(F[1]), 0.5, places=4)           # F1 half way
        self.assertEqual(F[2], 1.0)                                  # lit long ago
        self.assertAlmostEqual(float(F[3]), 1.0, places=5)           # compressed to V_CJ
        self.assertAlmostEqual(float(F[4]), 0.5, places=4)           # half way to V_CJ
        self.assertEqual(F[5], 1.0)                                  # lit, and expanded
        # expand every particle and go back in time: F must not fall
        V.assign((np.full(6, 1.5, np.float32) / RHO0).astype(np.float32))
        wp.launch(ss.burn_kernel, dim=6, device=DEV,
                  inputs=[0.0, m, V, mat, _matc(), wp.array(t_l, dtype=float, device=DEV),
                          burn_len, 1, f])
        np.testing.assert_array_equal(f.numpy(), F)


class TestFrontSpeed(unittest.TestCase):

    def test_plane_front_at_D(self):
        s = WarpSPHSolver(os.path.join(REPO, "data", "scenes", "detonation2d_axi.json"))
        self.assertTrue(s.jwl_on)
        sd = s.scene_data
        det = np.asarray(sd.detonators[0]["point"], float)
        rows = []
        while s.time < 0.0012:
            s.step()
            if s.step_count % 5 == 0:
                oid = s.orig_id.numpy()
                x0 = np.empty_like(s.x0.numpy())
                x0[oid] = s.x0.numpy()
                p = np.empty_like(s.p.numpy())
                p[oid] = s.p.numpy()
                band = np.abs(x0[:, 1] - det[1]) <= 1.01 * s.dx0
                rows.append((s.time, float(x0[band, 0][np.argmax(p[band])])))
        r = np.array(rows)
        sel = (r[:, 1] >= 7.0) & (r[:, 1] <= 13.0)
        k = np.polyfit(r[sel, 0], r[sel, 1], 1)[0]
        print(f"\n  pressure-peak speed {k:.5g} mm/ms = {k / D:.4f} D over {sel.sum()} samples")
        self.assertLess(abs(k / D - 1.0), 0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
