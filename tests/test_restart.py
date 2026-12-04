# -*- coding: utf-8 -*-
"""
Verification Test: a restart continues a run bit-identically.

Principle:
A restart file (warp_sph/restart.py) holds every per-particle array that a step reads before it
writes it, in device order and in its own dtype, together with the host values that change during
a run (time and dt in float64, the step count, the flags of the re-sort and of the initial
relaxation) and the float64 energy counters.  A run continued from it must then reach the same
particle state, bit for bit, as the run that wrote it, because the step is deterministic: two runs
of the same deck give the same dump().  The energy counters are sums formed with atomic additions,
whose order is not fixed once a slot receives more than one particle, so they are compared to a
relative tolerance and not for identity.

The case:
The plane-strain detonation slab of data/scenes/13-01_detonation2d_slab_pbx9404_copper.json
(JWL products driving copper, the sub-stepped hourglass damper, particle shifting, the
Mie-Grueneisen copper), with Domain.particleRadius halved from 0.125 to 0.0625 mm, so that the
deck has more than 4096 particles and the solver re-sorts them every 20 steps.  The restart is
written after 30 steps, so that re-sorts occur both before it (steps 0 and 20) and after it
(steps 40 and 60).

This test verifies:
1. After 30 + 40 steps, the run continued from the restart has the same dump() as the run that
   wrote it, every array bit for bit, at the same time and step count.
2. The stores of energy_terms() agree to 1e-9 of their scale.
3. A restart file is refused by a deck with a different number of particles.
4. The same holds with the copper's strength card replaced by the Zerilli-Armstrong model (fcc
   form, with a specific heat, so that the temperature enters the flow stress): its two history
   entries, the flow stress and the last step's plastic strain rate, are restored with the rest
   of hsv, and the continued run is again bit-identical (constitutive interface plan, Stage 6).

What it does not cover: decks with mesh or shell bodies, boundary particles or displacement
constraints, which the restart refuses (their state lives outside the particle arrays), and the
arrays of features this deck does not use (damage, HJC, porosity, the flaw and random fields),
which are written whenever a deck allocates them but are not exercised here.  The state set was
established on 2026-10-26 on three decks, among them the 3D EFP quarter at 410,685 particles
(reports/efp_investigations_2026-10/efp_investigations_2026-10.md Part X §10.2).
"""
import json
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver
from warp_sph.restart import RestartWriter
from warp_sph.scene_loader import strip_json_comments

DECK = scene("13-01_detonation2d_slab_pbx9404_copper.json")
N1, N2 = 30, 40


# the fcc form, with constants of the order published for OFHC copper (deck units mm, GPa, ms)
ZA_COPPER = {"model": "zerilli_armstrong", "C0": 0.065, "C2": 0.89, "C3": 0.0028, "C4": 0.000115,
             "eps0_dot": 1.0e-3, "T0": 293.0}


def _build(radius, za=False):
    with open(DECK) as f:
        deck = json.loads(strip_json_comments(f.read()))
    deck["Domain"]["particleRadius"] = radius
    if za:
        cu = [m for m in deck["Materials"] if "strength" in m]
        assert len(cu) == 1
        cu[0]["strength"]["plasticity"] = dict(ZA_COPPER)
        cu[0]["specificHeat"] = 383.0
    deck.setdefault("Output", {})["netcdf"] = False
    fd, path = tempfile.mkstemp(suffix=".json", prefix="restart_")
    with os.fdopen(fd, "w") as f:
        json.dump(deck, f)
    try:
        return WarpSPHSolver(path, device="cuda:0")
    finally:
        os.remove(path)


class TestRestart(unittest.TestCase):
    def test_restart_is_bit_identical(self):
        self._check(False)

    def test_restart_zerilli_armstrong(self):
        s = self._check(True)
        fs = s.dump()["flow_stress"]
        self.assertGreater(float(np.max(fs)), 0.0, "the copper did not reach the return map")

    def _check(self, za):
        tmp = tempfile.mkdtemp(prefix="restart_")
        path = os.path.join(tmp, "slab_restart.nc")
        s = _build(0.0625, za)
        self.assertGreaterEqual(s.num_particles, 4096, "the deck must be large enough to re-sort")
        self.assertEqual(s.resort_every, 20)
        w = RestartWriter(path, s)
        for _ in range(N1):
            s.step()
        w.write()
        w.close()
        for _ in range(N2):
            s.step()
        ref, E_ref = s.dump(), s.energy_terms()["stores"]

        t = _build(0.0625, za)
        t_r = t.load_restart(path)
        self.assertEqual(t.step_count, N1)
        self.assertFalse(t.relax_pending)
        for _ in range(N2):
            t.step()
        self.assertEqual(t.time, s.time)
        self.assertEqual(t.step_count, s.step_count)
        self.assertGreater(s.time, t_r)
        got, E = t.dump(), t.energy_terms()["stores"]
        for k in ref:
            self.assertTrue(np.array_equal(ref[k], got[k], equal_nan=True),
                            f"{k} differs after the restart")
        scale = max(abs(v) for v in E_ref.values())
        for k in E_ref:
            self.assertLess(abs(E[k] - E_ref[k]), 1.0e-9 * scale,
                            f"{k}: {E[k]!r} against {E_ref[k]!r}")

        # a deck with another particle count refuses the file
        u = _build(0.125, za)
        with self.assertRaises(ValueError):
            u.load_restart(path)
        return s


if __name__ == "__main__":
    unittest.main()
