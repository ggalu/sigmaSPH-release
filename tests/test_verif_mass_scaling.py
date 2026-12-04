# -*- coding: utf-8 -*-
"""
Verification test: uniform mass scaling (`Time.massScaling`, CODE_DESCRIPTION §6.17).

Mass scaling multiplies every density by s and rescales the constants tied to it, so that the
response changes only through the inertia.  The test checks three things.

1. The transformation of the deck (mass_scaling.apply_mass_scaling) on a dictionary that holds
   every scaled key: densities x s, the specific heat (and the deprecated plasticity Cp) / s, a
   linear c0 / sqrt(s), Monaghan alpha and the hourglass alpha / sqrt(s), Monaghan beta, the
   Morris viscosity, the damping and the bulk viscosity / s, the mass and density of a rigid mesh
   body x s, the contact damping ratio of every mesh body (default 0.7) / sqrt(s), the delta of
   the delta-SPH diffusion (global and per material) x sqrt(s); library values are scaled after the library expansion; s = 1 returns the deck
   untouched; each refused case raises.
2. With massScaling 1 the dump of tensile2d_elastic after 100 steps is bit-identical to the
   dump without the key.
3. The physics: the free plane-strain bar of 03-02_oscillation.json, run with s = 1 and with s = 4
   and its initial velocity divided by sqrt(4).  The period must double (T ~ sqrt(rho)) to
   within 1%, and the peak kinetic energy, s (v0/sqrt(s))^2 = v0^2, must be unchanged to within
   1%, which is the statement that the strain amplitude is unchanged.  The same number of steps
   covers the same number of periods, because dt doubles too.
"""
import copy
import json
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from warp_sph.mass_scaling import apply_mass_scaling  # noqa: E402

DECK = {
    "Time": {"massScaling": 16.0},
    "Solver": {"type": "hypoElastic", "viscosity": 0.32, "dampingCoefficient": 1.6,
               "artificialViscosity": {"alpha": 1.0, "beta": 2.0},
               "bulkViscosity": {"quadratic": 1.6, "lengthScale": "dx0"}},
    "Hourglass": {"alpha": 4.0},
    "Diffusion": {"delta": 0.1},
    "Load": {"gravitation": [0.0, 0.0, 0.0]},
    "Materials": [
        {"name": "steel", "library": "stainless_steel"},
        {"name": "rubber", "density0": 1000.0, "specificHeat": 1600.0,
         "eos": {"type": "linear", "c0": 400.0}, "delta": 0.05,
         "strength": {"type": "hypoElastic", "youngsModulus": 1.0, "poissonRatio": 0.4}},
    ],
    "SolidBlocks": [{"material": "steel", "density": 7.9e-6}, {"material": "rubber"}],
    "MeshBodies": [{"name": "ball", "type": "rigid_6dof", "mass": 2.0, "density": 500.0},
                   {"name": "tool", "type": "kinematic", "velocity": [-1.0, 0.0, 0.0]}],
}


def load_dump(path, steps):
    from warp_sph import WarpSPHSolver
    s = WarpSPHSolver(path)
    for _ in range(steps):
        s.step()
    return s.dump()


class TestMassScaling(unittest.TestCase):
    def test_transformation(self):
        out = apply_mass_scaling(DECK)
        self.assertIsNot(out, DECK)
        self.assertEqual(DECK["Materials"][0], {"name": "steel", "library": "stainless_steel"})
        steel, rubber = out["Materials"]
        self.assertAlmostEqual(steel["density0"], 16 * 7.9e-6, delta=1e-15)
        self.assertAlmostEqual(steel["specificHeat"], 500.0 / 16)
        self.assertAlmostEqual(steel["strength"]["plasticity"]["Cp"], 500.0 / 16)
        self.assertAlmostEqual(steel["strength"]["plasticity"]["A"], 0.310)    # strength untouched
        self.assertAlmostEqual(rubber["density0"], 16000.0)
        self.assertAlmostEqual(rubber["specificHeat"], 100.0)
        self.assertAlmostEqual(rubber["eos"]["c0"], 100.0)                    # rho0 c0^2 kept
        sv = out["Solver"]
        self.assertAlmostEqual(sv["artificialViscosity"]["alpha"], 0.25)
        self.assertAlmostEqual(sv["artificialViscosity"]["beta"], 0.125)
        self.assertAlmostEqual(sv["viscosity"], 0.02)
        self.assertAlmostEqual(sv["dampingCoefficient"], 0.1)
        self.assertAlmostEqual(sv["bulkViscosity"]["quadratic"], 0.1)
        self.assertAlmostEqual(out["Hourglass"]["alpha"], 1.0)
        self.assertAlmostEqual(out["Diffusion"]["delta"], 0.4)
        self.assertAlmostEqual(rubber["delta"], 0.2)
        self.assertAlmostEqual(out["SolidBlocks"][0]["density"], 16 * 7.9e-6, delta=1e-15)
        self.assertNotIn("density", out["SolidBlocks"][1])                    # takes density0
        self.assertAlmostEqual(out["MeshBodies"][0]["mass"], 32.0)
        self.assertAlmostEqual(out["MeshBodies"][0]["density"], 8000.0)
        self.assertNotIn("mass", out["MeshBodies"][1])
        self.assertAlmostEqual(out["MeshBodies"][0]["contact_damping_ratio"], 0.175)
        self.assertAlmostEqual(out["MeshBodies"][1]["contact_damping_ratio"], 0.175)

        one = copy.deepcopy(DECK)
        one["Time"]["massScaling"] = 1
        self.assertIs(apply_mass_scaling(one), one)

    def test_refusals(self):
        cases = {
            "below one": lambda d: d["Time"].update(massScaling=0.5),
            "gravity": lambda d: d["Load"].update(gravitation=[0.0, -9.81, 0.0]),
            "fluid deck": lambda d: d["Solver"].update(type="deltaPlusSPH"),
            "shells": lambda d: d.update(ShellBodies=[{"name": "s"}]),
            "tait": lambda d: d["Materials"][1]["eos"].update(type="tait"),
        }
        for name, change in cases.items():
            d = copy.deepcopy(DECK)
            change(d)
            with self.assertRaises(ValueError, msg=name):
                apply_mass_scaling(d)

    def test_factor_one_is_bit_identical(self):
        src = scene("00-00_tensile2d_elastic.json")
        with open(src) as f:
            text = f.read()
        self.assertNotIn("massScaling", text)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "with_key.json")
            with open(path, "w") as f:
                f.write(text.replace('"CFL"', '"massScaling": 1, "CFL"', 1))
            a = load_dump(src, 100)
            b = load_dump(path, 100)
        for k in a:
            if isinstance(a[k], np.ndarray):
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)

    def test_oscillation_period(self):
        with open(scene("03-02_oscillation.json")) as f:
            base = json.load(f)
        res = {}
        with tempfile.TemporaryDirectory() as tmp:
            for s in (1.0, 4.0):
                d = copy.deepcopy(base)
                d["Time"]["massScaling"] = s
                blk = d["SolidBlocks"][0]
                blk["divVelocity"] = [v / np.sqrt(s) for v in blk["divVelocity"]]
                path = os.path.join(tmp, f"osc_{s:g}.json")
                with open(path, "w") as f:
                    json.dump(d, f)
                from warp_sph import WarpSPHSolver
                sol = WarpSPHSolver(path)
                t, ke = [], []
                for _ in range(250):
                    sol.step()
                    t.append(sol.time)
                    ke.append(sol.compute_kinetic_energy())
                t, ke = np.array(t), np.array(ke)
                valleys = [i for i in range(1, len(ke) - 1)
                           if ke[i] < ke[i - 1] and ke[i] < ke[i + 1] and ke[i] < 0.1 * ke.max()]
                self.assertGreaterEqual(len(valleys), 3)
                res[s] = (2.0 * float(np.mean(np.diff(t[valleys]))), float(ke.max()))
        (T1, K1), (T4, K4) = res[1.0], res[4.0]
        self.assertAlmostEqual(T4 / T1, 2.0, delta=0.02, msg=f"periods {T1} and {T4}")
        self.assertAlmostEqual(K4 / K1, 1.0, delta=0.01, msg=f"peak KE {K1} and {K4}")


if __name__ == "__main__":
    unittest.main()
