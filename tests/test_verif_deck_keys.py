# -*- coding: utf-8 -*-
"""
Verification: the key registry (src/warp_sph/deck_keys.py) agrees with the loader.

The question.  The registry states, for every deck key, its default and meaning; the manual's
parameter tables are generated from it, and deck_check builds its rules from it.  A default
stated there that the loader does not actually apply would put a wrong number into the manual
without anything noticing.  This module loads a minimal deck (one material, one block, only the
required keys) with scene_loader.load_json_scene and compares, for every registry entry that
names a SceneData attribute and a value to check, the attribute against the stated default.
It also checks that every key the registry lists for the documentation has a meaning, so that
no table row is generated empty.

What it does not establish: defaults that depend on other keys (lambdaLo, clamp) are checked at
the one combination the minimal deck has; defaults read outside SceneData (Output) are not
checked here.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from warp_sph.scene_loader import load_json_scene  # noqa: E402
from warp_sph import deck_keys  # noqa: E402

MINIMAL = {
    "Domain": {"particleRadius": 0.5},
    "Materials": [{"name": "m", "density0": 1000.0, "eos": {"type": "tait", "c0": 10.0}}],
    "FluidBlocks": [{"start": [0, 0, 0], "end": [3, 3, 3]}],
}

# inert subtrees and accepted-and-ignored leaves, which need no row of their own
_NO_MEANING = {"Diffusion.gamma.*", "Shifting.initialRelaxationTolerance", "Hourglass.reanchorEvery",
               "Output.relaxationInterval"}


class TestDeckKeys(unittest.TestCase):

    def test_defaults_match_loader(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(MINIMAL, f)
            path = f.name
        try:
            sd = load_json_scene(path)
        finally:
            os.unlink(path)
        checked, bad = 0, []
        for k in deck_keys.KEYS:
            if k.attr is None or k.check is deck_keys._UNSET:
                continue
            got = getattr(sd, k.attr)
            exp = k.check
            if isinstance(exp, list):
                ok = np.allclose(np.asarray(got, float), np.asarray(exp, float))
            elif isinstance(exp, float):
                ok = got is not None and abs(float(got) - exp) <= 1e-12 * max(1.0, abs(exp))
            else:
                ok = got == exp
            checked += 1
            if not ok:
                bad.append(f"{k.pattern}: registry says {exp!r}, loader sets {k.attr} = {got!r}")
        print(f"\n{checked} defaults compared with the loader")
        self.assertEqual(bad, [], "\n".join(bad))
        self.assertGreater(checked, 40)

    def test_every_documented_key_has_a_meaning(self):
        empty = [pat for card, pat, paths, default, meaning in deck_keys.documented()
                 if not meaning and pat not in _NO_MEANING]
        self.assertEqual(empty, [])


if __name__ == "__main__":
    unittest.main()
