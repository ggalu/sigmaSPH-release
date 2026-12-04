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
4. The products' temperature (added 2026-10-25, CODE_DESCRIPTION §6.6) is the temperature of a
   Mie-Grueneisen material with the constant Grueneisen coefficient omega of the JWL form and
   a constant c_v.  `temperature_kernel` is checked against two properties that do not use
   its formula: at the Chapman-Jouguet state (V_CJ, e_CJ = e0 + D^2 (1 - V_CJ)^2 / 2) of a
   fully burnt particle it returns the deck's cjTemperature, and along the isentrope through
   that state, integrated here with de = -p dV / rho0, it returns T_CJ (V_CJ / V)^omega, which
   is the temperature of every isentrope of such a material.  An unburnt particle keeps T0,
   and a half-burnt one the mean of T0 and the products' temperature.  The constant T_ref
   of the reference curve is derived by the solver from the deck, so a solver is built from
   detonation2d_axi with a specificHeat and a cjTemperature added, and its row of the material
   table cm is used.

What it does not establish: agreement with the Taichi solver over a run (recorded in
reports/one_step_architecture_2026-10.md (Part III)), or the Chapman-Jouguet pressure, which a burn
smeared over 1.5 h does not reach.  Item 4 checks that the temperature is consistent with the
EOS; whether it is the real temperature of the products depends on the c_v and the
cjTemperature of the deck, which this test does not check.
"""
import json
import math
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testkit  # noqa: E402,F401  (puts src on the path)
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph import solid_step as ss  # noqa: E402
from warp_sph.scene_loader import strip_json_comments  # noqa: E402

DEV = "cuda:0"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# PBX-9404 as in data/scenes/13-00_detonation2d_axi.json (mm, ms, GPa, kg/mm^3)
RHO0, A, B, R1, R2, OM, E0, D, RHO_CJ, VMIN = (1.84e-06, 852.4, 18.02, 4.6, 1.3, 0.38,
                                               5543500.0, 8800.0, 2.4878e-06, 0.1)


# the material table of one JWL material (constitutive/registry.py: pack_material_table); its EOS
# slice starts at OFF_EOS
_ROW = {"rho0": RHO0, "k_eos": 4, "JWL_A": A, "JWL_B": B, "JWL_R1": R1, "JWL_R2": R2,
        "JWL_OMEGA": OM, "JWL_D": D, "JWL_VCJ": RHO0 / RHO_CJ, "JWL_VMIN": VMIN}
_LAYOUT, _CM_ROWS = ss.cregistry.pack_material_table([_ROW])
OFF_EOS = wp.constant(_LAYOUT.offset["eos"])


def _cm():
    return wp.array(np.array(_CM_ROWS, np.float32), dtype=float, device=DEV)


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
def _eval(rho: wp.array(dtype=float), e: wp.array(dtype=float), cm: wp.array2d(dtype=float),
          p: wp.array(dtype=float), c2: wp.array(dtype=float)):
    i = wp.tid()
    p[i] = ss.jwl_pressure(rho[i], e[i], cm, 0, OFF_EOS)
    c2[i] = ss.jwl_sound_speed_sq(rho[i], e[i], cm, 0, OFF_EOS)


class TestJwlEos(unittest.TestCase):

    def test_against_closed_form(self):
        states = [(RHO0 * r, e) for r in (0.05, 0.3, 1.0, 1.35, 2.0) for e in (0.0, E0, 3 * E0)]
        rho = wp.array(np.float32([s[0] for s in states]), dtype=float, device=DEV)
        e = wp.array(np.float32([s[1] for s in states]), dtype=float, device=DEV)
        p = wp.zeros(len(states), dtype=float, device=DEV)
        c2 = wp.zeros(len(states), dtype=float, device=DEV)
        wp.launch(_eval, dim=len(states), device=DEV, inputs=[rho, e, _cm(), p, c2])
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
                  inputs=[float(t), m, V, mat, _cm(), int(OFF_EOS), wp.array(t_l, dtype=float, device=DEV),
                          burn_len, 1, f, wp.zeros(1, dtype=float, device=DEV), 1.0, 0])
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
                  inputs=[0.0, m, V, mat, _cm(), int(OFF_EOS), wp.array(t_l, dtype=float, device=DEV),
                          burn_len, 1, f, wp.zeros(1, dtype=float, device=DEV), 1.0, 0])
        np.testing.assert_array_equal(f.numpy(), F)


class TestFrontSpeed(unittest.TestCase):

    def test_plane_front_at_D(self):
        s = WarpSPHSolver(scene("13-00_detonation2d_axi.json"))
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


class TestProductsTemperature(unittest.TestCase):

    CV, T_CJ = 1000.0, 3500.0

    @classmethod
    def setUpClass(cls):
        path = scene("13-00_detonation2d_axi.json")
        with open(path) as fh:
            deck = json.loads(strip_json_comments(fh.read()))
        for m in deck["Materials"]:
            if m["eos"]["type"] == "jwl":
                m["specificHeat"] = cls.CV
                m["eos"]["cjTemperature"] = cls.T_CJ
        with tempfile.NamedTemporaryFile("w", suffix=".json", dir=os.path.dirname(path),
                                         delete=False) as fh:
            json.dump(deck, fh)
        try:
            s = WarpSPHSolver(fh.name)
        finally:
            os.remove(fh.name)
        mi = [k for k, m in enumerate(s.scene_data.materials) if m.eos_type == 4][0]
        cls.row = s.cm.numpy()[mi]
        cls.cm = wp.array(cls.row[None, :], dtype=float, device=DEV)
        cls.off_eos = s.cm_off[2]
        cls.msp = wp.array(s.msp.numpy()[mi][None, :], dtype=float, device=DEV)

    def _temperature(self, Vrel, e, F):
        n = len(Vrel)
        m = wp.array(np.ones(n, np.float32), dtype=float, device=DEV)
        V = wp.array((np.asarray(Vrel) / RHO0).astype(np.float32), dtype=float, device=DEV)
        T = wp.zeros(n, dtype=float, device=DEV)
        wp.launch(ss.temperature_kernel, dim=n, device=DEV,
                  inputs=[V, m, wp.array(np.float32(e), dtype=float, device=DEV),
                          wp.zeros(n, dtype=int, device=DEV), self.cm, self.off_eos, 1,
                          wp.array(np.float32(F), dtype=float, device=DEV),
                          wp.zeros(n, dtype=float, device=DEV), self.msp, T])
        return T.numpy()

    def test_cj_state_and_isentrope(self):
        self.assertEqual(self.row[ss.CM_CV], np.float32(self.CV))
        v_cj = RHO0 / RHO_CJ
        e_cj = E0 + 0.5 * D * D * (1.0 - v_cj) ** 2
        # the isentrope through the CJ state, de/dV = -p/rho0, classical RK4 in float64
        Vs, es = [v_cj], [e_cj]
        V, e, n = v_cj, e_cj, 20000
        dV = (7.0 - v_cj) / n
        f = lambda V_, e_: -_p_ref(RHO0 / V_, e_) / RHO0  # noqa: E731
        for k in range(n):
            k1 = f(V, e)
            k2 = f(V + 0.5 * dV, e + 0.5 * dV * k1)
            k3 = f(V + 0.5 * dV, e + 0.5 * dV * k2)
            k4 = f(V + dV, e + dV * k3)
            e += dV * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            V += dV
            if (k + 1) % 2000 == 0:
                Vs.append(V)
                es.append(e)
        T = self._temperature(Vs, es, np.ones(len(Vs)))
        T_exact = self.T_CJ * (v_cj / np.asarray(Vs)) ** OM
        print("\n  V / V0, T kernel, T_CJ (V_CJ/V)^w: "
              + "; ".join(f"{a:.2f} {b:.1f} {c:.1f}" for a, b, c in zip(Vs, T, T_exact)))
        # e is float32 on the device: 1 ulp of e_CJ ~ 0.5 J/kg, i.e. 5e-4 K at c_v = 1000
        np.testing.assert_allclose(T, T_exact, rtol=2e-4)

    def test_burn_fraction(self):
        v_cj = RHO0 / RHO_CJ
        e_cj = E0 + 0.5 * D * D * (1.0 - v_cj) ** 2
        T = self._temperature([1.0, v_cj, v_cj], [E0, e_cj, e_cj], [0.0, 0.5, 1.0])
        T0 = float(self.row[ss.CM_T0])
        self.assertEqual(T[0], T0)
        self.assertAlmostEqual(float(T[1]), 0.5 * (T0 + float(T[2])), delta=1e-3 * T[2])
        self.assertAlmostEqual(float(T[2]), self.T_CJ, delta=1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
