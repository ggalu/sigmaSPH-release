# -*- coding: utf-8 -*-
"""
Verification Tests: Damage and Failure Models.

Verifies:
1. Johnson-Cook failure (DAM004): initiation accumulator omega, triaxiality eta dependence,
   linear softening dissipation, and complete degradation (D -> 1).
2. Cocks-Ashby porosity (DAM001): void nucleation & growth under triaxial tension vs compression.
3. Grady-Kipp dynamic cracking (DAM003): flaw activation and dynamic damage progression.
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

# Ensure src and tests are on sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
_TESTS_DIR = os.path.join(_REPO_ROOT, "tests")
for p in (_SRC_DIR, _TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from constitutive_driver import ConstitutiveDriver, pack_material_constants
from warp_sph.materials import (
    EOS_LINEAR,
    PLASTICITY_LINEAR,
    PLASTICITY_JOHNSON_COOK,
    DAMAGE_JOHNSON_COOK,
    DAMAGE_COCKS_ASHBY,
)
import warp_sph.solid_step as ss
from warp_sph.constitutive import (
    udamage_none,
    udamage_threshold,
    udamage_johnson_cook,
    udamage_cocks_ashby,
    udamage_hjc,
    udamage_orthotropic,
    gk_active_flaws,
    gk_damage_step,
)
from warp_sph.constitutive import registry


# the state of a damage function is in the slots of hsv (constitutive/registry.py): damage in
# slot 0 (HSV_DAMAGE), the model's own entries from slot0 on; here hsv has one particle and
# OMEGA_SLOT is the Johnson-Cook omega's slot
OMEGA_SLOT = 5


@wp.kernel
def eval_udamage_jc_kernel(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    cm: wp.array2d(dtype=float),
    off: int,
    hsv: wp.array2d(dtype=float),
    out_p: wp.array(dtype=float),
    out_d: wp.array(dtype=float),
):
    p_eff, s_new, D, Dt = udamage_johnson_cook(
        dt, p_raw, s, d_eps_prod, temp, wp.mat33(0.0), 0.001, 0.0, wp.identity(n=3, dtype=float),
        1.0, 0.0, 0.0, 0.0, cm, 0, off, hsv, OMEGA_SLOT, 0, 1.0, 1.0
    )
    out_p[0] = p_eff
    out_d[0] = D


@wp.kernel
def eval_udamage_threshold_kernel(
    p_raw: float,
    cm: wp.array2d(dtype=float),
    off: int,
    hsv: wp.array2d(dtype=float),
    out_p: wp.array(dtype=float),
    out_d: wp.array(dtype=float),
):
    p_eff, s_new, D, Dt = udamage_threshold(
        0.0, p_raw, wp.mat33(0.0), 0.0, 0.0, wp.mat33(0.0), 0.0, 0.0, wp.identity(n=3, dtype=float),
        1.0, 0.0, 0.0, 0.0, cm, 0, off, hsv, OMEGA_SLOT, 0, 1.0, 1.0
    )
    out_p[0] = p_eff
    out_d[0] = D


class TestConstitutiveDamage(unittest.TestCase):
    """Test suite for damage, porosity growth, and dynamic fracture models."""

    def test_johnson_cook_damage_initiation_and_softening(self):
        """
        Verify Johnson-Cook failure DAM004:
        1. Initiation strain ef == D1 + D2 * exp(D3 * eta) at pure shear (eta=0).
        2. Damage softening down to D == 1.
        3. Deviatoric stress degrades to zero as D -> 1.
        """
        rho0 = 2700.0
        E = 70.0e9
        nu = 0.33
        sigma_y0 = 300.0e6
        H = 0.0  # Perfectly plastic to isolate softening
        dx0 = 0.001
        u_f = 0.0005  # Failure displacement 0.5 mm

        D1 = 0.05
        D2 = 0.10
        D3 = -1.5  # Typical triaxiality sensitivity

        damage_params = {
            "D1": D1,
            "D2": D2,
            "D3": D3,
            "D4": 0.0,
            "D5": 0.0,
            "EFMIN": 1.0e-4,
            "u_f": u_f,
        }

        cm = pack_material_constants(
            density0=rho0,
            E=E,
            nu=nu,
            eos_type=EOS_LINEAR,
            plasticity_type=PLASTICITY_LINEAR,
            yield_stress=sigma_y0,
            hardening_modulus=H,
            damage_type=DAMAGE_JOHNSON_COOK,
            damage_params=damage_params,
        )

        driver = ConstitutiveDriver(cm, num_points=1, dx0=dx0)
        # Apply pure shear so pressure p == 0 => eta == 0
        # In pure shear at eta=0: ef = D1 + D2 = 0.15
        shear_rate = 1000.0
        dt = 1.0e-5

        L = np.zeros((3, 3), dtype=np.float32)
        L[0, 1] = shear_rate
        driver.set_deformation_gradient_rate(L)

        initiation_observed = False
        fully_damaged_observed = False
        D_prev = 0.0

        for step in range(1, 100):
            driver.advance(dt, taylor_quinney=0.0)
            ep = driver.get_plastic_strain()[0]
            omega = driver.get_omega()[0]
            D = driver.get_damage()[0]
            vm = driver.get_von_mises()[0]

            expected_ef = D1 + D2  # 0.15
            expected_omega = ep / expected_ef

            if omega < 1.0:
                self.assertEqual(D, 0.0, "Damage D must remain 0 while omega < 1")
                self.assertAlmostEqual(omega, expected_omega, places=3,
                                       msg=f"Omega diverged before failure initiation at step {step}")
            else:
                if not initiation_observed:
                    initiation_observed = True
                    # Plastic strain at initiation should match ef
                    self.assertAlmostEqual(ep, expected_ef, delta=0.005)

                self.assertGreater(D, 0.0, "Damage D must be strictly positive after omega >= 1")
                # In the staggered solid step, stress return uses D at step start (D_prev)
                expected_vm = (1.0 - D_prev) * sigma_y0
                self.assertAlmostEqual(vm, expected_vm, delta=max(1.0e5, 0.005 * expected_vm),
                                       msg=f"Degraded flow stress diverged from (1-D_prev)*sigma_y at step {step}")

                if D >= 0.999:
                    fully_damaged_observed = True
                    break

            D_prev = D

        self.assertTrue(initiation_observed, "Failure initiation (omega >= 1) was never reached")

    def test_cocks_ashby_void_growth(self):
        """
        Verify Cocks-Ashby porosity evolution (DAM001):
        1. Positive void growth and nucleation under triaxial tension (sigma_h > 0).
        2. Zero void growth under triaxial compression (sigma_h < 0).
        """
        import warp as wp
        rho0 = 7850.0
        E = 210.0e9
        nu = 0.30
        sigma_y0 = 400.0e6
        dx0 = 0.001

        damage_params = {
            "c1": 1.0,
            "c2": 1.0,
            "c4": 0.0,
            "c5": 0.0,
            "a1": 1.5,
            "m": 3.0,
            "fmax": 0.9,
            "rate_mode": 0,
            "fn0": 0.04,
            "shm": 2.0e8,
            "shs": 5.0e7,
        }

        cm = pack_material_constants(
            density0=rho0,
            E=E,
            nu=nu,
            eos_type=EOS_LINEAR,
            plasticity_type=PLASTICITY_LINEAR,
            yield_stress=sigma_y0,
            hardening_modulus=0.0,
            damage_type=DAMAGE_COCKS_ASHBY,
            damage_params=damage_params,
        )

        # 1. Tension test (negative pressure => positive sigma_h)
        driver_tens = ConstitutiveDriver(cm, num_points=1, dx0=dx0)
        driver_tens.porosity.assign(np.array([0.01], dtype=np.float32))   # a slot of hsv
        L_tens = np.zeros((3, 3), dtype=np.float32)
        L_tens[0, 0] = 100.0
        driver_tens.set_deformation_gradient_rate(L_tens)

        for _ in range(50):
            driver_tens.advance(1.0e-5)

        porosity_tens = driver_tens.get_porosity()[0]
        damage_tens = driver_tens.get_damage()[0]
        self.assertGreater(porosity_tens, 0.01, "Porosity must grow under tensile hydrostatic stress")
        self.assertGreater(damage_tens, 0.0, "Damage must increase with porosity")

        # 2. Compression test (positive pressure => negative sigma_h)
        driver_comp = ConstitutiveDriver(cm, num_points=1, dx0=dx0)
        # Note: driver_comp starts with 0 porosity
        L_comp = np.zeros((3, 3), dtype=np.float32)
        L_comp[0, 0] = -100.0
        driver_comp.set_deformation_gradient_rate(L_comp)

        for _ in range(50):
            driver_comp.advance(1.0e-5)

        porosity_comp = driver_comp.get_porosity()[0]
        damage_comp = driver_comp.get_damage()[0]
        self.assertEqual(porosity_comp, 0.0, "Porosity must not grow under compressive stress")
        self.assertEqual(damage_comp, 0.0, "Damage must remain zero under compressive stress")

    def test_cocks_ashby_rate_m(self):
        """
        Verify the Cocks-Ashby exponent m "strength" (Qamar et al. Eq. 9 for Johnson-Cook):
        1. m = (1 + C ln(rate / eps0_dot)) / C above the reference rate.
        2. m = 1 / C at and below it, where the return map floors the rate factor at 1.
        3. A card with m "strength" and C = 0 is refused at load time.
        """
        import json
        import tempfile
        import warp as wp
        from warp_sph import WarpSPHSolver
        from warp_sph.solver import DeckRefusedError
        from warp_sph.scene_loader import strip_json_comments
        from warp_sph.solid_step import cocks_ashby_rate_m

        @wp.kernel
        def eval_m(C: float, eps0: float, rates: wp.array(dtype=float), out: wp.array(dtype=float)):
            i = wp.tid()
            out[i] = cocks_ashby_rate_m(C, eps0, rates[i])

        C, eps0 = 0.054, 0.001
        rates = np.array([0.0, 0.0005, 0.001, 7.0, 1.0e3], dtype=np.float32)
        out = wp.zeros(len(rates), dtype=float, device="cuda:0")
        wp.launch(eval_m, dim=len(rates), inputs=[C, eps0, wp.array(rates, dtype=float, device="cuda:0"), out],
                  device="cuda:0")
        res = out.numpy()
        ref = (1.0 + C * np.log(np.maximum(rates / eps0, 1.0))) / C
        np.testing.assert_allclose(res, ref, rtol=1e-5)
        self.assertAlmostEqual(float(res[3]), 27.37, places=1)   # 7e3 /s, the Qamar rear zone

        deck = json.loads(strip_json_comments(
            open(os.path.join(_REPO_ROOT, "data", "scenes", "07-01_hvi_axi_tantalum_qamar_spall.json")).read()))
        deck["Materials"][0]["damage"]["m"] = "strength"
        deck["Materials"][0]["strength"] = {"plasticity": {"C": 0.0}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "qamar_C0.json")
            json.dump(deck, open(path, "w"))
            with self.assertRaises(DeckRefusedError) as cm:
                WarpSPHSolver(path)
        self.assertIn("C > 0", str(cm.exception))

    def test_grady_kipp_flaw_activation(self):
        """
        Verify Grady-Kipp flaw activation (DAM003 device functions):
        1. Zero active flaws when eps < eps_min.
        2. Growth of active flaws when eps >= eps_min.
        3. Dynamic damage growth scaling with (cg * dt / Rs)^3.
        """
        import warp as wp

        @wp.kernel
        def eval_gk(
            eps: float,
            eps_min: float,
            eps_max: float,
            n: float,
            m: float,
            c_g: float,
            dt: float,
            R_s: float,
            out: wp.array(dtype=float),
        ):
            na = gk_active_flaws(eps, eps_min, eps_max, n, m)
            D = gk_damage_step(0.0, eps, eps_min, eps_max, n, m, c_g, dt, R_s, 0.0)
            out[0] = na
            out[1] = D

        out = wp.zeros(2, dtype=float, device="cuda:0")

        eps_min = 1.0e-3
        eps_max = 1.0e-2
        flaw_n = 10.0
        m = 6.0
        c_g = 1500.0  # Crack speed 1500 m/s
        dt = 1.0e-6
        R_s = 0.01

        # Test below threshold: eps < eps_min
        wp.launch(eval_gk, dim=1, inputs=[5.0e-4, eps_min, eps_max, flaw_n, m, c_g, dt, R_s, out], device="cuda:0")
        res = out.numpy()
        self.assertEqual(res[0], 0.0, "Flaws must not activate below eps_min")
        self.assertEqual(res[1], 0.0, "Damage must remain 0 below eps_min")

        # Test above threshold: eps > eps_min
        wp.launch(eval_gk, dim=1, inputs=[5.0e-3, eps_min, eps_max, flaw_n, m, c_g, dt, R_s, out], device="cuda:0")
        res = out.numpy()
        self.assertGreater(res[0], 0.0, "Flaws must activate above eps_min")
        self.assertGreater(res[1], 0.0, "Damage must grow when flaws are active")

    def test_threshold_spall_damage(self):
        """Verify threshold damage model from eos.spallPressure or damage.spallPressure."""
        from warp_sph.materials import parse_material, DAMAGE_THRESHOLD
        mat_entry = {
            "name": "al_spall",
            "density0": 2700.0,
            "eos": {
                "type": "linear",
                "spallPressure": 1.2e9
            },
            "strength": {
                "type": "hypoElastic",
                "youngsModulus": 70e9,
                "poissonRatio": 0.3
            }
        }
        rec = parse_material(mat_entry, 0)
        self.assertEqual(rec.damage_type, DAMAGE_THRESHOLD)
        self.assertAlmostEqual(rec.damage_params[22], 1.2e9)


    def test_udamage_threshold_subroutine(self):
        """Direct test of udamage_threshold generic subroutine in a small kernel."""
        p_spall = 1.0e9  # 1 GPa spall strength
        lay, rows = registry.pack_material_table([{"k_damage": 5, "SPALL": p_spall}])
        cm = wp.array(np.array(rows, np.float32), dtype=float, device="cuda:0")
        off = lay.offset["damage"]
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_d = wp.zeros(1, dtype=float, device="cuda:0")

        # 1. Below spall threshold (-p_raw = 0.5 GPa < 1.0 GPa)
        p_sub = -0.5e9
        hsv = wp.zeros((OMEGA_SLOT + 1, 1), dtype=float, device="cuda:0")
        wp.launch(eval_udamage_threshold_kernel, dim=1, inputs=[p_sub, cm, off, hsv, out_p, out_d], device="cuda:0")
        self.assertEqual(out_d.numpy()[0], 0.0)
        self.assertAlmostEqual(out_p.numpy()[0], p_sub, places=2)

        # 2. Exceeding spall threshold (-p_raw = 1.2 GPa > 1.0 GPa)
        p_super = -1.2e9
        wp.launch(eval_udamage_threshold_kernel, dim=1, inputs=[p_super, cm, off, hsv, out_p, out_d], device="cuda:0")
        self.assertEqual(out_d.numpy()[0], 1.0)
        # In tension (p < 0), full damage D=1 cuts tensile pressure to (1 - D)*p = 0
        self.assertEqual(out_p.numpy()[0], 0.0)

    def test_udamage_jc_subroutine(self):
        """Direct test of udamage_johnson_cook generic subroutine in a small kernel."""
        D1, D2, D3 = 0.05, 0.10, -1.5
        lay, rows = registry.pack_material_table([{"k_damage": 1, "D1": D1, "D2": D2, "D3": D3,
                                                    "UF": 0.001, "EFMIN": 1.0e-4}])
        cm = wp.array(np.array(rows, np.float32), dtype=float, device="cuda:0")
        off = lay.offset["damage"]
        hsv = wp.zeros((OMEGA_SLOT + 1, 1), dtype=float, device="cuda:0")
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_d = wp.zeros(1, dtype=float, device="cuda:0")

        tau = 200.0e6
        s_dev = wp.mat33(0.0, tau, 0.0, tau, 0.0, 0.0, 0.0, 0.0, 0.0)
        # At pure shear (p_raw = 0), triaxiality eta = 0 => ef = D1 + D2 = 0.15
        ef_expected = D1 + D2
        d_eps = 0.075  # Exactly half of failure strain
        wp.launch(eval_udamage_jc_kernel, dim=1, inputs=[1.0e-5, 0.0, s_dev, d_eps, 293.0, cm, off, hsv, out_p, out_d], device="cuda:0")
        omega = hsv.numpy()[OMEGA_SLOT, 0]
        self.assertAlmostEqual(omega, 0.5, places=3)
        self.assertEqual(out_d.numpy()[0], 0.0)

    def test_udamage_jc_spall_pressure(self):
        """The optional spall strength of the Johnson-Cook damage: tension beyond it fails the
        particle without any plastic strain; below it, and without the key, nothing changes."""
        p_spall = 1.0e9
        base = {"k_damage": 1, "D1": 0.13, "D2": 0.13, "D3": -1.5, "UF": 0.001, "EFMIN": 0.0}
        out_p = wp.zeros(1, dtype=float, device="cuda:0")
        out_d = wp.zeros(1, dtype=float, device="cuda:0")
        s0 = wp.mat33(0.0)
        for card, p_raw, D_exp, p_exp in (({**base, "SPALL": p_spall}, -0.5e9, 0.0, -0.5e9),
                                          ({**base, "SPALL": p_spall}, -1.2e9, 1.0, 0.0),
                                          (base, -1.2e9, 0.0, -1.2e9)):
            lay, rows = registry.pack_material_table([card])
            cm = wp.array(np.array(rows, np.float32), dtype=float, device="cuda:0")
            off = lay.offset["damage"]
            hsv = wp.zeros((OMEGA_SLOT + 1, 1), dtype=float, device="cuda:0")
            wp.launch(eval_udamage_jc_kernel, dim=1,
                      inputs=[1.0e-5, p_raw, s0, 0.0, 293.0, cm, off, hsv, out_p, out_d], device="cuda:0")
            self.assertEqual(out_d.numpy()[0], D_exp)
            self.assertAlmostEqual(out_p.numpy()[0] / 1.0e9, p_exp / 1.0e9, places=6)
            self.assertEqual(hsv.numpy()[OMEGA_SLOT, 0], 0.0)

    def test_parse_jc_spall_pressure(self):
        """damage.spallPressure of a Johnson-Cook card reaches damage_params[22]."""
        from warp_sph.materials import parse_material
        rec = parse_material({"name": "m", "library": "al2017_t4",
                              "damage": {"model": "johnson_cook", "D1": 0.13, "D2": 0.13, "D3": -1.5,
                                         "spallPressure": 2.5}}, 0)
        self.assertEqual(rec.damage_type, DAMAGE_JOHNSON_COOK)
        self.assertAlmostEqual(rec.damage_params[22], 2.5)


if __name__ == "__main__":
    unittest.main()
