# -*- coding: utf-8 -*-
"""
Test: the global metrics log (src/warp_sph/metrics_log.py).

What the log must do:
Every run of the runners writes `<scene>_metrics.csv`, a row every Output.metricsInterval
steps, with the energy stores of WarpSPHSolver.energy_terms(), the parts of IE, and the linear
and angular momentum of the particles, which WarpSPHSolver.global_sums() forms in float64 on the
device.  The log only reads the state, so that a run with it is the same run as one without.

This test verifies, on the plane-strain disc of data/scenes/04-00_spinning_disc_elastic.json at
dx0 = 0.01 m (316 particles), set in rigid rotation at omega = 30 rad/s as in
test_verif_angular_momentum.py, over 1,000 steps with a row every 100 steps:
1. solver.dump() after the run is bit-identical with and without the log;
2. the file has a row at step 0 and after every 100th step, and its column set is that of the
   deck (no mW_BC, no PE; momentum columns of a Cartesian deck);
3. the last row's stores and E_total equal energy_terms() after the run, to 1e-12 relative
   (the same device sums, read twice);
4. the last row's Lz equals Sum m (x - x_c) x v formed in NumPy from the dumped state, to 1e-9
   relative, and its dL_rel equals (L - L0) / |L0| from the NumPy values of the first and last
   state; dP_rel stays below 1e-5, the bound of test_verif_angular_momentum.py;
5. on an axisymmetric deck (02-00_tensile_axi_dogbone.json, 50 steps, a row every 10) the file holds
   M, xc, Px and dP_rel and no angular momentum, and the grips' work column mW_BC.
6. on a 3D elastic cube (1,000 particles, full correction, damper alpha = 0.1) that moves at
   (1, -0.5, 0.3) m/s without spin onto a static floor, the contact's impulse and angular impulse
   are booked: over 300 steps, through the bounce, |P - P0 - J_ext| < 1e-6 sqrt(2 M KE0) and
   dL_res_rel = |L_O - L_O0 - H_ext| / (sqrt(2 M KE0) Rg0) < 1e-6, while |H_ext| is above 0.1
   of that scale.  The cube without spin has no internal torque, so the residual is round-off
   (3e-8 to 7e-8 measured at 2 m/s on 2026-10-28).  Until 2026-10-28 the static wall's impulse
   was not booked at all, and that of rigid and kinematic bodies was read after it was zeroed.

What it does not cover: the cost of a row (measured in reports/metrics_log_2026-10-23.md, not
asserted, because wall-clock times scatter between runs), and the runners' deck keys and flags,
which only pass Output.metrics and Output.metricsInterval to enable_deck_output().
"""
import csv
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver
from warp_sph.scene_loader import strip_json_comments

DISC = scene("04-00_spinning_disc_elastic.json")
AXI = scene("02-00_tensile_axi_dogbone.json")
OMEGA = 30.0
STEPS, EVERY = 1000, 100


def _disc(tmp):
    with open(DISC) as f:
        deck = json.loads(strip_json_comments(f.read()))
    deck.pop("ParticlesFile", None)
    deck["Domain"]["particleRadius"] = 0.005
    path = os.path.join(tmp, "disc.json")
    with open(path, "w") as f:
        json.dump(deck, f)
    s = WarpSPHSolver(path, device="cuda:0")
    m = s.m.numpy().astype(np.float64)
    x = s.x.numpy().astype(np.float64)
    r = x - (m[:, None] * x).sum(0) / m.sum()
    v = np.zeros_like(x)
    v[:, 0] = -OMEGA * r[:, 1]
    v[:, 1] = OMEGA * r[:, 0]
    s.v = wp.from_numpy(v.astype(np.float32), dtype=wp.vec3, device=s.device)
    return s


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _L(d, m):
    x = d["x"].astype(np.float64) if "x" in d else d["position"].astype(np.float64)
    v = d["v"].astype(np.float64) if "v" in d else d["velocity"].astype(np.float64)
    r = x - (m[:, None] * x).sum(0) / m.sum()
    return float((m * (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0])).sum())


class TestMetricsLog(unittest.TestCase):
    def test_disc_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = _disc(tmp)
            for _ in range(STEPS):
                ref.step()
            d_ref = ref.dump()

            s = _disc(tmp)
            m = s.m.numpy().astype(np.float64)   # all equal, so the order does not matter
            d0 = s.dump()
            path = os.path.join(tmp, "disc_metrics.csv")
            s.enable_metrics(path, EVERY)
            for _ in range(STEPS):
                s.step()
            d1 = s.dump()
            et = s.energy_terms()
            s.close_output()

            for k in d_ref:
                self.assertTrue(np.array_equal(d_ref[k], d1[k]), f"dump field {k} changed by the log")

            rows = _rows(path)
            self.assertEqual([int(r["step"]) for r in rows], list(range(0, STEPS + 1, EVERY)))
            cols = set(rows[0])
            for c in ("KE", "IE", "HE", "mLW", "E_total", "dE_rel", "SE", "Lz", "Px", "dL_rel"):
                self.assertIn(c, cols)
            for c in ("mW_BC", "PE"):
                self.assertNotIn(c, cols)

            last = rows[-1]
            E = sum(et["stores"].values())
            self.assertAlmostEqual(float(last["E_total"]) / E, 1.0, delta=1e-12)
            for key, col in (("KE kinetic", "KE"), ("IE internal", "IE")):
                self.assertAlmostEqual(float(last[col]), et["stores"][key], delta=1e-12 * abs(E))

            L0, L1 = _L(d0, m), _L(d1, m)
            self.assertAlmostEqual(float(last["Lz"]) / L1, 1.0, delta=1e-9)
            self.assertAlmostEqual(float(last["dL_rel"]), (L1 - L0) / abs(L0), delta=1e-9)
            self.assertLess(max(float(r["dP_rel"]) for r in rows), 1e-5)

    def test_axisymmetric_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = WarpSPHSolver(AXI, device="cuda:0")
            path = os.path.join(tmp, "axi_metrics.csv")
            s.enable_metrics(path, 10)
            for _ in range(50):
                s.step()
            s.close_output()
            rows = _rows(path)
            self.assertEqual(len(rows), 6)
            cols = set(rows[0])
            for c in ("M", "xc", "Px", "dP_rel", "mW_BC"):
                self.assertIn(c, cols)
            for c in ("yc", "Py", "Lx", "Lz", "dL_rel"):
                self.assertNotIn(c, cols)
            self.assertIn("Jx_ext", cols)
            self.assertTrue(all(math.isfinite(float(r["E_total"])) for r in rows))

    def test_external_impulse_gravity_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "Domain": {"particleRadius": 0.05, "planeStrain": True, "boundary": "open"},
                "Time": {"CFL": 0.2, "duration": 0.01, "maxSteps": 100},
                "Solver": {"type": "hypoElastic"},
                "Materials": [{"name": "mat", "density0": 1000.0, "eos": {"type": "linear"},
                               "strength": {"type": "hypoElastic", "youngsModulus": 1e7, "poissonRatio": 0.3}}],
                "Load": {"gravitation": [0.0, -9.81, 0.0]},
                "SolidBlocks": [{"objectId": 0, "material": "mat", "start": [0.05, 0.05, 0.0],
                                 "end": [0.45, 0.45, 0.001], "density": 1000.0}]
            }
            path_scene = os.path.join(tmp, "falling.json")
            with open(path_scene, "w") as f:
                json.dump(cfg, f)
            s = WarpSPHSolver(path_scene, device="cuda:0")
            path_csv = os.path.join(tmp, "falling_metrics.csv")
            s.enable_metrics(path_csv, 5)
            for _ in range(20):
                s.step()
            s.close_output()

            rows = _rows(path_csv)
            self.assertGreater(len(rows), 2)
            cols = set(rows[0])
            self.assertIn("Jy_ext", cols)
            # Verify momentum balance P_y - P_y0 - Jy_ext == 0 to round-off
            for r in rows[1:]:
                Py = float(r["Py"])
                Jy = float(r["Jy_ext"])
                self.assertAlmostEqual(Py, Jy, delta=1e-4 * abs(Py))

    def test_static_wall_impulse_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "Domain": {"particleRadius": 0.005, "planeStrain": False, "boundary": "open"},
                "Time": {"CFL": 0.3, "duration": 1.0, "maxSteps": 100000},
                "Solver": {"type": "hypoElastic", "kernelCorrection": "full"},
                "Hourglass": {"alpha": 0.1},
                "Materials": [{"name": "mat", "density0": 1000.0, "eos": {"type": "linear"},
                               "strength": {"type": "hypoElastic", "youngsModulus": 1e7, "poissonRatio": 0.3}}],
                "SolidBlocks": [{"objectId": 0, "material": "mat", "start": [0.0, 0.006, 0.0],
                                 "end": [0.1, 0.106, 0.1]}],
                "MeshBodies": [{"name": "floor", "type": "static",
                                "geometry": {"primitive": "box", "min": [-1.0, -0.1, -1.0], "max": [1.0, 0.0, 1.0]},
                                "contact_damping_ratio": 0.08}]
            }
            path_scene = os.path.join(tmp, "cube.json")
            with open(path_scene, "w") as f:
                json.dump(cfg, f)
            s = WarpSPHSolver(path_scene, device="cuda:0")
            v = np.tile(np.array([1.0, -0.5, 0.3], dtype=np.float32), (s.num_particles, 1))
            s.v = wp.from_numpy(v, dtype=wp.vec3, device=s.device)
            path_csv = os.path.join(tmp, "cube_metrics.csv")
            s.enable_metrics(path_csv, 25)
            for _ in range(300):
                s.step()
            s.close_output()

            rows = _rows(path_csv)
            for c in ("Jy_ext", "Hz_ext", "dLz_res", "dL_res_rel"):
                self.assertIn(c, rows[0])
            M, KE0, Rg0 = float(rows[0]["M"]), float(rows[0]["KE"]), float(rows[0]["Rg"])
            scale = math.sqrt(2.0 * M * KE0) * Rg0
            last = rows[-1]
            self.assertGreater(float(last["Py"]), 0.0, "the cube has not bounced")
            H = np.array([float(last[c]) for c in ("Hx_ext", "Hy_ext", "Hz_ext")])
            self.assertGreater(float(np.linalg.norm(H)), 0.1 * scale)
            self.assertLess(max(float(r["dP_rel"]) for r in rows), 1e-6)
            self.assertLess(max(float(r["dL_res_rel"]) for r in rows), 1e-6)


if __name__ == "__main__":
    unittest.main()
