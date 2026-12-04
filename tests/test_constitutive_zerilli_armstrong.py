# -*- coding: utf-8 -*-
"""
Verification Tests: Zerilli-Armstrong Plasticity Model.

Principle:
The Zerilli-Armstrong flow stress (constitutive/plasticity.py, za_flow_stress) is

    sigma_y = C0 + (C1 + C2 sqrt(eps_p)) exp(-C3 T + C4 T ln r) + C5 eps_p^n,

with T the absolute temperature and r = max(1, eps_dot_p / eps0_dot) the ratio of the plastic
strain rate of the step to the reference rate, floored at one.  C2 = 0 gives the form for
body-centred cubic metals, C1 = C5 = 0 the form for face-centred cubic metals.  The radial return
(za_radial_return) solves the consistency condition vm - 3 G d = sigma_y(eps_p + d, d / dt) for the
plastic increment d, so that after a plastic step the von Mises stress equals the flow stress at
the step's plastic strain, its plastic strain rate d / dt and the temperature at the step start.
The tests drive one material point of tests/constitutive_driver.py with a constant velocity
gradient and compare the von Mises stress with the formula evaluated at the driver's state.

The constant sets are of the form and the order of magnitude published for iron (bcc) and
copper (fcc); the tests check the implementation of the formula, not the constants.

This test verifies:
1. Strain hardening at the rate floor and a fixed temperature, for the bcc and the fcc form.
2. Rate dependence through ln r from 10 to 10^4 /s, with r taken from the model's history entry
   eps_p_rate, which must equal the plastic increment of the step divided by dt.
3. Temperature dependence at T = 300, 600 and 900 K (no specific heat, so T stays fixed).
4. The history entry flow_stress equals the von Mises stress after a plastic step.
5. The last step's rate only starts the iteration: zeroing it before every step changes the
   flow stress by less than the tolerance of the return map.
6. The card validation refuses negative constants, a card without a positive C0, C1 or C2, and
   a non-positive n, eps0_dot or T0.
7. On a deck (the plane-strain detonation slab of tests/test_restart.py, its copper given the fcc
   form), the history entry with an output name, flow_stress, is written as a NetCDF variable and
   is offered as a colour field of the viewer (viewer.py takes its fields from the solver's scalar
   output fields), while eps_p_rate, which has no output name, appears in neither.  The restart
   of a run with the model is checked in tests/test_restart.py.
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(_REPO_ROOT, "src"), os.path.join(_REPO_ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from constitutive_driver import ConstitutiveDriver, pack_material_constants
from warp_sph.materials import EOS_LINEAR, PLASTICITY_ZERILLI_ARMSTRONG
from warp_sph.material_cards import derive_zerilli_armstrong

BCC = {"C0": 50.0e6, "C1": 1033.0e6, "C2": 0.0, "C3": 0.00698, "C4": 0.000415,
       "C5": 266.0e6, "n": 0.289, "eps0_dot": 1.0, "T0": 293.0}
FCC = {"C0": 65.0e6, "C1": 0.0, "C2": 890.0e6, "C3": 0.0028, "C4": 0.000115,
       "C5": 0.0, "n": 1.0, "eps0_dot": 1.0, "T0": 293.0}


def za_sigma(c, ep, rate, T):
    r = max(1.0, rate / c["eps0_dot"])
    th = math.exp(-c["C3"] * T + c["C4"] * T * math.log(r))
    return c["C0"] + (c["C1"] + c["C2"] * math.sqrt(max(ep, 0.0))) * th + c["C5"] * max(ep, 0.0) ** c["n"]


def make_driver(c, cv=0.0):
    row = pack_material_constants(density0=7850.0, E=200.0e9, nu=0.3, eos_type=EOS_LINEAR,
                                  plasticity_type=PLASTICITY_ZERILLI_ARMSTRONG, za_params=c, cv=cv)
    return ConstitutiveDriver(row, num_points=1)


def uniaxial(driver, rate):
    L = np.zeros((3, 3), dtype=np.float32)
    L[0, 0] = rate
    driver.set_deformation_gradient_rate(L)


class TestConstitutiveZerilliArmstrong(unittest.TestCase):

    def _check_state(self, c, driver, dt, T, tol=1.0e-3):
        ep = float(driver.get_plastic_strain()[0])
        vm = float(driver.get_von_mises()[0])
        d = float(driver.d_eps_prod.numpy()[0])
        rate = float(driver.eps_p_rate.numpy()[0])
        self.assertAlmostEqual(rate * dt, d, delta=1.0e-6 * max(d, 1.0e-12),
                               msg="eps_p_rate is not the plastic increment over dt")
        expected = za_sigma(c, ep, rate, T)
        self.assertLess(abs(vm - expected) / expected, tol,
                        msg=f"vm {vm:.6g} against the formula {expected:.6g} at ep={ep:.4g}, "
                            f"rate={rate:.4g}, T={T}")
        fs = float(driver.flow_stress.numpy()[0])
        self.assertLess(abs(fs - vm) / vm, 1.0e-5, msg="flow_stress is not the von Mises stress")
        return vm

    def test_strain_hardening(self):
        """bcc and fcc forms at the rate floor (eps0_dot far above the loading rate)."""
        for name, c0 in (("bcc", BCC), ("fcc", FCC)):
            c = dict(c0, eps0_dot=1.0e6)
            driver = make_driver(c)
            uniaxial(driver, 1.0)
            dt = 1.0e-4
            checked = 0
            for _ in range(300):
                driver.advance(dt, taylor_quinney=0.0)
                if driver.get_plastic_strain()[0] > 1.0e-3:
                    self._check_state(c, driver, dt, c["T0"])
                    checked += 1
            self.assertGreater(checked, 50, msg=f"{name}: the point did not yield")

    def test_strain_rate_sensitivity(self):
        """ln r dependence from 10 to 10^4 /s; the flow stress rises with the rate."""
        for name, c in (("bcc", BCC), ("fcc", FCC)):
            stresses = []
            for rate in (10.0, 100.0, 1000.0, 10000.0):
                driver = make_driver(c)
                uniaxial(driver, rate)
                dt = 1.0e-3 / rate
                for _ in range(40):
                    driver.advance(dt, taylor_quinney=0.0)
                self.assertGreater(driver.get_plastic_strain()[0], 0.0)
                stresses.append(self._check_state(c, driver, dt, c["T0"]))
            for a, b in zip(stresses, stresses[1:]):
                self.assertGreater(b, a, msg=f"{name}: the flow stress must rise with the rate")

    def test_thermal_softening(self):
        """exp(-C3 T + C4 T ln r) at fixed T: no specific heat, so the temperature stays put."""
        for name, c in (("bcc", BCC), ("fcc", FCC)):
            stresses = []
            for T in (300.0, 600.0, 900.0):
                driver = make_driver(c)
                driver.temperature.fill_(T)
                uniaxial(driver, 1000.0)
                dt = 1.0e-6
                for _ in range(40):
                    driver.advance(dt, taylor_quinney=0.0)
                self.assertEqual(float(driver.get_temperature()[0]), T)
                stresses.append(self._check_state(c, driver, dt, T))
            for a, b in zip(stresses, stresses[1:]):
                self.assertLess(b, a, msg=f"{name}: the flow stress must fall with T")

    def test_lagged_rate_only_starts_the_iteration(self):
        """Zeroing eps_p_rate before every step leaves the result within the return map's
        tolerance (1e-6 of vm on the residual)."""
        c = BCC
        a, b = make_driver(c), make_driver(c)
        for drv in (a, b):
            uniaxial(drv, 1000.0)
        dt = 1.0e-6
        for _ in range(60):
            a.advance(dt, taylor_quinney=0.0)
            b.eps_p_rate.zero_()
            b.advance(dt, taylor_quinney=0.0)
        va, vb = float(a.get_von_mises()[0]), float(b.get_von_mises()[0])
        self.assertGreater(float(a.get_plastic_strain()[0]), 0.0)
        self.assertLess(abs(va - vb) / va, 1.0e-5)

    def test_card_validation(self):
        derive_zerilli_armstrong(BCC)
        derive_zerilli_armstrong({"C1": 1.0})
        for bad in ({"C0": -1.0}, {"C0": 1.0, "C4": -1.0}, {"C3": 0.01}, {"C0": 1.0, "n": 0.0},
                    {"C0": 1.0, "eps0_dot": 0.0}, {"C0": 1.0, "T0": -1.0}, {"C0": "x"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                derive_zerilli_armstrong(bad)


class TestZerilliArmstrongOutput(unittest.TestCase):

    def test_flow_stress_in_netcdf_and_viewer(self):
        import netCDF4
        from test_restart import _build
        s = _build(0.125, za=True)
        names = [f.name for f in s.output_fields if f.entry.ncomp == 1]
        self.assertIn("flow_stress", names, "flow_stress is not a colour field of the viewer")
        self.assertNotIn("eps_p_rate", names)
        tmp = tempfile.mkdtemp(prefix="za_out_")
        nc_path = os.path.join(tmp, "slab_za.nc")
        s.enable_netcdf(nc_path, every_steps=10)
        for _ in range(30):
            s.step()
        s.close_output()
        with netCDF4.Dataset(nc_path) as ds:
            self.assertIn("flow_stress", ds.variables)
            self.assertNotIn("eps_p_rate", ds.variables)
            fs = np.asarray(ds.variables["flow_stress"][-1])
        self.assertTrue(np.allclose(np.sort(fs), np.sort(s.dump()["flow_stress"])))
        self.assertGreater(float(fs.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
