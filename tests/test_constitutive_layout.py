# -*- coding: utf-8 -*-
"""
The slot layout of the constitutive registry (src/warp_sph/constitutive/registry.py;
plans/PLAN_constitutive_interface_2026-10-30.md §2.5, Stage 3).

The layout is host-side arithmetic, so the test needs no GPU. It checks the properties that the
kernels will rely on once they read their state from hsv:
1. the public slots damage, damage_t and eps_p are 0, 1 and 2 in every deck;
2. the shared entries (mu_max, p_c, pair, ldf_dev, ldf_ev) have the fixed slots 3 to 7 whichever
   model declares them, and the block is allocated whole once one of them is declared;
3. each kind has one block, as wide as its widest model in the deck, so that two models of one
   kind overlap rather than add, and blocks of different kinds do not overlap;
4. a model's entries keep their positions inside the block whatever other models the deck has;
5. a deck allocates no slot for a model it does not use;
6. the properties of the solver features come first in hprop, and the scratch block is sized
   from the declarations;
7. the output fields (§2.6): damage and damage_t appear only when a model of the deck shows them,
   eps_plastic always; a model's entry is masked to the materials that declare it, which matters
   because two damage models share the slots of the damage block;
8. the material table cm (§2.4, Stage 5): every constant that a model function reads, directly or
   through the helpers it calls, is declared by the model whose slice offset the function is given,
   at the index the constant's name stands for.  The test reads the sources of the constitutive
   package (no Warp is run): the index constants of common.py name their model and constant
   (`P_X = _ix(kind, ident, name)`), and the calls are followed through elastic.py, eos.py,
   plasticity.py and damage.py.  A function given the offset of one kind that calls a helper of
   another kind reads that helper's constants from its own slice; this happened in Stage 5 (the
   HJC damage called the EOS helper hjc_plastic_vol_strain) and was found only because the
   reference decks changed, since the test of the slice offsets moves both reads alike.
"""
import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.constitutive import registry as R


def slots_of(layout, array="hsv"):
    """Every (slot, key) that the layout occupies, one per component."""
    table = getattr(layout, array)
    out = []
    for key, s in table.items():
        e = layout.entries[key] if array == "hsv" else layout.entries.get(
            (array,) + (key if isinstance(key, tuple) else (key,)))
        out += [(s + c, key) for c in range(e.ncomp)]
    return out


class TestConstitutiveLayout(unittest.TestCase):
    def test_public_slots(self):
        for models in ({}, {"damage": [1]}, {"elastic": [1], "damage": [6], "eos": [2]}):
            L = R.build_layout(models)
            self.assertEqual((L.hsv["damage"], L.hsv["damage_t"], L.hsv["eps_p"]), (0, 1, 2))
        self.assertEqual(R.build_layout({}).n_hsv, 3)

    def test_shared_entry(self):
        # HJC EOS with Grady-Kipp damage, HJC damage alone, Grady-Kipp alone
        for models in ({"eos": [3], "damage": [3]}, {"damage": [2]}, {"eos": [0], "damage": [3]},
                       {"eos": [3], "damage": [2, 3]}):
            L = R.build_layout(models)
            self.assertEqual((L.hsv["mu_max"], L.hsv["p_c"]), (3, 4))
            self.assertEqual(L.n_hsv, 9)
            self.assertEqual(L.find("mu_max"), 3)
        # p_c alone (orthotropic elastic) opens the same block
        L = R.build_layout({"elastic": [1]})
        self.assertEqual((L.hsv["mu_max"], L.hsv["p_c"]), (3, 4))
        self.assertEqual(L.hsv[("elastic", 1, "mat_frame")], 9)
        self.assertEqual(L.n_hsv, 18)
        # the foam models open the block at their own entries; the block is still whole
        L = R.build_layout({"strength": [5], "eos": [5]})
        self.assertEqual((L.hsv["pair"], L.hsv["ldf_dev"], L.hsv["ldf_ev"]), (5, 6, 7))
        self.assertEqual((L.hsv["mu_max"], L.hsv["p_c"]), (3, 4))
        self.assertEqual((L.find("sig_bar"), L.find("p_skel")), (9, 10))
        self.assertEqual(L.n_hsv, 11)
        # foam_plasticity opens the same shared block (fp_p at slot 8)
        L = R.build_layout({"strength": [6], "eos": [6]})
        self.assertEqual(L.hsv["fp_p"], 8)
        self.assertEqual((L.find("fp_ekk"), L.find("fp_phi"), L.find("fp_a"), L.find("fp_b")),
                         (9, 10, 11, 12))
        self.assertEqual(L.n_hsv, 13)

    def test_blocks_overlap_within_a_kind_only(self):
        # Johnson-Cook (omega) and Cocks-Ashby (porosity, sigma_h_peak) share the damage block,
        # whose width is that of Cocks-Ashby; the orthotropic elastic block comes before it
        L = R.build_layout({"elastic": [0, 1], "damage": [1, 4]})
        self.assertEqual(L.block0["elastic"], 9)
        self.assertEqual(L.hsv[("elastic", 1, "mat_frame")], 9)
        self.assertEqual(L.block0["damage"], 18)
        self.assertEqual(L.hsv[("damage", 1, "omega")], 18)
        self.assertEqual(L.hsv[("damage", 4, "porosity")], 18)
        self.assertEqual(L.hsv[("damage", 4, "sigma_h_peak")], 19)
        self.assertEqual(L.n_hsv, 20)
        # no two kinds share a slot
        owner = {}
        for s, key in slots_of(L):
            kind = key[0] if isinstance(key, tuple) else "public"
            self.assertIn(owner.setdefault(s, kind), (kind,), f"slot {s}")

    def test_positions_do_not_depend_on_other_models(self):
        a = R.build_layout({"damage": [4]})
        b = R.build_layout({"damage": [1, 4, 6]})
        off_a = a.hsv[("damage", 4, "sigma_h_peak")] - a.block0["damage"]
        off_b = b.hsv[("damage", 4, "sigma_h_peak")] - b.block0["damage"]
        self.assertEqual(off_a, off_b)
        # the block is as wide as the orthotropic damage vector
        self.assertEqual(b.n_hsv - b.block0["damage"], 8)

    def test_unused_models_get_no_slots(self):
        L = R.build_layout({"strength": [1], "eos": [0], "damage": [0]})
        self.assertEqual(L.n_hsv, 3)
        self.assertEqual((L.n_hprop, L.n_hscr), (0, 0))
        self.assertIsNone(L.find("omega"))
        self.assertIsNone(L.find("mu_max"))

    def test_props_and_scratch(self):
        L = R.build_layout({"elastic": [1], "damage": [3]},
                           features=("strength_scatter", "failure_scatter"))
        self.assertEqual((L.hprop["sy_scale"], L.hprop["ef_scale"]), (0, 1))
        self.assertEqual([L.hprop[("damage", 3, n)] for n in ("flaw_eps_min", "flaw_eps_max", "flaw_n")],
                         [2, 3, 4])
        self.assertEqual(L.n_hprop, 5)
        self.assertEqual(L.hscr[("elastic", 1, "d_pc")], 0)
        self.assertEqual(L.n_hscr, 1)

    def test_output_fields_mask_shared_slots(self):
        mm = [{"elastic": 0, "strength": 2, "eos": 2, "damage": 1},     # Johnson-Cook damage
              {"elastic": 0, "strength": 2, "eos": 2, "damage": 4}]     # Cocks-Ashby
        L = R.build_layout({k: {m[k] for m in mm} for k in R.KINDS}, ("failure_scatter",))
        out = {f.name: f for f in R.output_fields(mm, L)}
        self.assertEqual(set(out), {"damage", "eps_plastic", "jc_omega", "porosity", "ef_scale"})
        self.assertEqual(out["jc_omega"].slot, out["porosity"].slot)
        self.assertEqual(out["jc_omega"].mat_mask, (True, False))
        self.assertEqual(out["porosity"].mat_mask, (False, True))
        self.assertEqual(out["damage"].mat_mask, (True, True))
        self.assertEqual((out["ef_scale"].array, out["ef_scale"].mat_mask), ("hprop", (True, True)))

    def test_output_fields_visibility(self):
        none = [{"elastic": 0, "strength": 1, "eos": 0, "damage": 0}]
        L = R.build_layout({k: {m[k] for m in none} for k in R.KINDS})
        self.assertEqual([f.name for f in R.output_fields(none, L)], ["eps_plastic"])
        gk = [{"elastic": 0, "strength": 2, "eos": 2, "damage": 0},
              {"elastic": 0, "strength": 3, "eos": 3, "damage": 3}]
        L = R.build_layout({k: {m[k] for m in gk} for k in R.KINDS})
        out = {f.name: f for f in R.output_fields(gk, L)}
        self.assertEqual(set(out), {"damage", "damage_t", "eps_plastic", "flaw_eps_min"})
        self.assertEqual(out["flaw_eps_min"].mat_mask, (False, True))
        # the shared entries have no output name: the NetCDF file has never held them
        self.assertNotIn("mu_max", out)

    def test_unknown_model(self):
        with self.assertRaises(KeyError):
            R.build_layout({"damage": [99]})


_PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "warp_sph",
                    "constitutive")
# the functions that the kernels call with the slice offset of a model, and the models whose
# offset they are given
ENTRY = {
    "uelas_rate_orthotropic": [("elastic", 1)], "ortho_sound_speed": [("elastic", 1)],
    "ortho_elastic_energy": [("elastic", 1)],
    "ustrength_linear": [("strength", 1)], "ustrength_johnson_cook": [("strength", 2)],
    "ustrength_hjc": [("strength", 3)], "ustrength_zerilli_armstrong": [("strength", 4)],
    "ustrength_low_density_foam": [("strength", 5)],
    "ustrength_foam_plasticity": [("strength", 6)],
    "ueos_linear_tait": [("eos", 0), ("eos", 1)], "ueos_bulk_csq_linear_tait": [("eos", 0), ("eos", 1)],
    "ueos_mie_gruneisen": [("eos", 2)], "ueos_bulk_csq_mie_gruneisen": [("eos", 2)],
    "mg_sound_speed_sq": [("eos", 2)],
    "ueos_hjc": [("eos", 3)], "ueos_bulk_csq_hjc": [("eos", 3)], "hjc_unload_modulus": [("eos", 3)],
    "ueos_jwl": [("eos", 4)], "ueos_bulk_csq_jwl": [("eos", 4)],
    "ueos_low_density_foam": [("eos", 5)], "ueos_bulk_csq_low_density_foam": [("eos", 5)],
    "ueos_foam_plasticity": [("eos", 6)], "ueos_bulk_csq_foam_plasticity": [("eos", 6)],
    "ldf_air_pressure": [("eos", 5)], "ldf_skeleton_pressure": [("eos", 5)],
    "ldf_cold_energy": [("eos", 5)], "ldf_sound_speed_sq": [("eos", 5)],
    "udamage_johnson_cook": [("damage", 1)], "udamage_hjc": [("damage", 2), ("damage", 3)],
    "dev_transmitted": [("damage", 2), ("damage", 3)], "udamage_cocks_ashby": [("damage", 4)],
    "udamage_threshold": [("damage", 5)], "udamage_orthotropic": [("damage", 6)],
    "udamage_cockcroft_latham": [("damage", 7)],
}


def _index_constants():
    """NAME -> (kind, ident, constant name), from the `_ix` assignments of common.py."""
    tree = ast.parse(open(os.path.join(_PKG, "common.py")).read())
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "id", None) == "_ix"):
            kind, ident, name = (a.value for a in node.value.args)
            out[node.targets[0].id] = (kind, ident, name)
    return out


def _functions():
    """function name -> (the index constants it names, the functions it calls)."""
    out = {}
    for mod in ("elastic", "eos", "plasticity", "damage"):
        tree = ast.parse(open(os.path.join(_PKG, mod + ".py")).read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                calls = {n.func.id for n in ast.walk(node)
                         if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                out[node.name] = (names, calls)
    return out


class TestMaterialTable(unittest.TestCase):

    def test_constants_belong_to_the_offset_model(self):
        ix = _index_constants()
        funcs = _functions()
        reached_all = set()
        for entry, models in ENTRY.items():
            self.assertIn(entry, funcs)
            seen, stack, consts = set(), [entry], set()
            while stack:
                f = stack.pop()
                if f in seen or f not in funcs:
                    continue
                seen.add(f)
                names, calls = funcs[f]
                consts |= {n for n in names if n in ix}
                stack += list(calls)
            reached_all |= seen
            for kind, ident in models:
                m = R.model(kind, ident)
                for c in sorted(consts):
                    okind, oident, name = ix[c]
                    with self.subTest(entry=entry, model=m.name, constant=c):
                        self.assertIn(name, m.constants,
                                      f"{entry} reads {c} ({okind} {oident}: {name}) with the "
                                      f"offset of the {kind} model {m.name!r}, which does not "
                                      "declare it")
                        self.assertEqual(R.constant_index(okind, oident, name),
                                         R.constant_index(kind, ident, name),
                                         f"{entry}: {name} sits at another index in {m.name!r}")
        # every function that reads a model constant is reached from an entry, so none is unchecked
        readers = {f for f, (names, _) in funcs.items() if names & set(ix)}
        self.assertEqual(readers - reached_all, set())

    def test_layout(self):
        mm = [{"elastic": 1, "strength": 2, "eos": 2, "damage": 6},
              {"elastic": 0, "strength": 3, "eos": 3, "damage": 3}]
        lay = R.material_table(mm)
        self.assertEqual(lay.offset["elastic"], len(R.HEADER))
        self.assertEqual(lay.offset["strength"],
                         lay.offset["elastic"] + len(R.model("elastic", 1).constants))
        self.assertEqual(lay.width, lay.offset["damage"] + max(
            len(R.model("damage", 6).constants), len(R.model("damage", 3).constants)))
        # a constant two kinds read is copied into both slices by its name
        _, rows = R.pack_material_table([{"k_strength": 2, "k_damage": 1, "EPS0": 3.0}])
        lay1 = R.material_table([{"elastic": 0, "strength": 2, "eos": 0, "damage": 1}])
        self.assertEqual(rows[0][lay1.columns[0][("strength", "EPS0")]], 3.0)
        self.assertEqual(rows[0][lay1.columns[0][("damage", "EPS0")]], 3.0)
        for name in R.HEADER:
            self.assertIn(name, lay1.columns[0])


if __name__ == "__main__":
    unittest.main()
