# -*- coding: utf-8 -*-
"""
The generic ALE transport of the material history (plans/PLAN_constitutive_interface_2026-10-30.md
§2.7, Stage 4).

Since Stage 4 the stress-rate kernel forms the ALE rates of the history in one loop over the deck's
transported entries, and the stress update applies each rate in the materials that transport the
entry. The table of entries and the per-material masks come from constitutive/registry.py
(`transport_entries`). The reference decks of the plan give dumps bit-identical with Stage 3 after
1, 5 and 200 steps (tools/verify_stage_dumps.py), so the transport of eps_p, of the Johnson-Cook
history, of the HJC and Grady-Kipp history, of p_c and of the porosity is checked there. Those decks
all run with Shifting.aleAdvection "sameMaterial", so no deck reaches the rule for a neighbour of
another material under the setting "neighbour". This module checks that rule and the table itself:

1. The table of a deck (host only). The entries are those that the materials' models list in
   `transports`; the masks give each material its own entries. In a deck with the Johnson-Cook and
   the Cocks-Ashby damage, omega and the porosity share one slot of the damage block, and they are
   two entries, each transported only in its own material. Before Stage 4 the porosity rate was
   applied to every particle of such a deck, and so also to the omega of the Johnson-Cook
   particles. The orthotropic damage vector and the material frame are not transported, p_c is
   transported and integrated by its model (own_rate), and a model that lists a vector entry is
   refused.
2. The rule for a neighbour of another material (GPU). An entry of the mode that follows
   Shifting.aleAdvection reads a neighbour of another material only if that material has the same
   model of the entry's kind (the kind column of the material table cm), and zero otherwise. A plane-strain block
   with one particle of a second material is given a shift that moves its neighbours towards it
   and the inclusion sideways, with the setting "neighbour", so that the pair across the interface contributes. The entry holds
   1 on the block and 5 on the inclusion. With the two materials' damage identifiers equal, the
   rates at the neighbours depend on the inclusion's value; with them different, the rates equal
   those of a run where the inclusion holds 0, to the bit. An entry of the same-material mode gives
   at every particle the rate of the following mode under the setting "sameMaterial", to the bit,
   because that setting gives the pair across the interface the weight zero.

What the module does not establish: that the rule is the right physics at an interface, which the
plan took over from the present code without testing it.
"""
import dataclasses
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.constitutive import registry as R  # noqa: E402

DX0 = 0.01
L = 0.2
DT = 1.0e-4


def _table(mm):
    lay = R.build_layout({k: {m[k] for m in mm} for k in R.KINDS})
    return R.transport_entries(mm, lay)


class TestTransportTable(unittest.TestCase):

    def test_concrete_target(self):
        # an aluminium projectile (Johnson-Cook, no damage) and an HJC target with Grady-Kipp
        mm = [{"elastic": 0, "strength": 2, "eos": 2, "damage": 0},
              {"elastic": 0, "strength": 3, "eos": 3, "damage": 3}]
        ent, masks = _table(mm)
        self.assertEqual([(e.name, e.slot) for e in ent],
                         [("damage", 0), ("damage_t", 1), ("eps_p", 2), ("mu_max", 3)])
        self.assertEqual([e.mode for e in ent], [R.SAME_MATERIAL, R.SAME_MATERIAL,
                                                 R.ALE_SETTING, R.SAME_MATERIAL])
        self.assertEqual(masks, [0b0100, 0b1111])
        # the HJC damage without the tension card has no tensile damage to transport
        e2, m2 = _table([{"elastic": 0, "strength": 3, "eos": 3, "damage": 2}])
        self.assertEqual([e.name for e in e2], ["damage", "eps_p", "mu_max"])
        self.assertEqual(m2, [0b111])

    def test_shared_slot_two_entries(self):
        mm = [{"elastic": 0, "strength": 2, "eos": 2, "damage": 1},     # Johnson-Cook damage
              {"elastic": 0, "strength": 2, "eos": 2, "damage": 4}]     # Cocks-Ashby
        ent, masks = _table(mm)
        names = [e.name for e in ent]
        self.assertEqual(names, ["damage", "eps_p", "omega", "porosity"])
        om, po = ent[2], ent[3]
        self.assertEqual(om.slot, po.slot)
        self.assertEqual((om.mode, om.kind), (R.SAME_MATERIAL, "damage"))
        self.assertEqual((po.mode, po.kind), (R.ALE_SETTING, "damage"))
        self.assertEqual(masks, [0b0111, 0b1010])

    def test_orthotropic(self):
        mm = [{"elastic": 1, "strength": 0, "eos": 0, "damage": 6},
              {"elastic": 0, "strength": 1, "eos": 0, "damage": 0}]
        ent, masks = _table(mm)
        self.assertEqual([(e.name, e.own_rate) for e in ent],
                         [("eps_p", False), ("p_c", True)] + [("ortho_damage", False)] * 8)
        self.assertEqual(masks, [(1 << 10) - 2, 0b01])

    def test_vector_entry_expanded(self):
        ent, masks = _table([{"elastic": 1, "strength": 0, "eos": 0, "damage": 6}])
        rows = [e for e in ent if e.name == "ortho_damage"]
        self.assertEqual(len(rows), 8)
        base = rows[0].slot
        self.assertEqual([r.slot for r in rows], [base + c for c in range(8)])
        self.assertEqual(rows[0].clamp, (0.0, 1.0))


class TestInterfaceRule(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import warp as wp
        from testkit import make_scene_data
        import testkit_ops as ops
        from warp_sph import WarpSPHSolver
        from warp_sph import solid_step as ss
        cls.wp, cls.ss = wp, ss
        sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(L, L, 0.5 * DX0), dx0=DX0, dim_mode=1,
                             E=1.0e7, nu=0.3, kernel_correction=False, pst_enabled=True)
        x = np.asarray(sd.positions)
        i0 = int(np.argmin(np.linalg.norm(x[:, :2] - 0.5 * L, axis=1)))
        sd.materials = list(sd.materials) + [dataclasses.replace(sd.materials[0], name="test_mat_b",
                                                                 mat_id=1)]
        sd.mat_ids = np.array(sd.mat_ids, copy=True)
        sd.mat_ids[i0] = 1
        s = WarpSPHSolver(sd)
        assert s.ale_history
        ops.build_neighbours(s)
        cls.s = s
        N = s.num_particles
        xs = s.x.numpy().astype(np.float64)
        cls.i0 = int(np.nonzero(s.mat_ids.numpy() == 1)[0][0])
        d = xs - xs[cls.i0]
        r = np.linalg.norm(d, axis=1)
        cls.near = (r > 0.0) & (r < s.h)
        shift = np.zeros((N, 3), np.float32)
        shift[cls.near] = -d[cls.near] / r[cls.near, None] * 0.02 * DX0
        # the inclusion moves too: a neighbour's value enters the rate through the neighbour's shift
        shift[cls.i0] = (0.02 * DX0, 0.01 * DX0, 0.0)
        cls.shift = wp.array(shift, dtype=wp.vec3, device=s.device)

    def _rates(self, mode, aleadv, f_incl, same_kind):
        wp, ss, s = self.wp, self.ss, self.s
        N = s.num_particles
        # one transported entry in slot 0, read across materials by the damage column of cm
        tr = ((0, mode, int(ss.CM_K_DAMAGE), 0, 0.0, 0, 0.0, 0),)
        k = ss._make_stress_rate_kernel({**s.kernel_consts, "TRANSPORT": tr, "ALEADV": aleadv})
        cm = s.cm.numpy().copy()
        cm[1, int(ss.CM_K_DAMAGE)] = cm[0, int(ss.CM_K_DAMAGE)] + (0.0 if same_kind else 1.0)
        cm = wp.array(cm, dtype=float, device=s.device)
        hsv = s.hsv.numpy().copy()
        hsv[0, :] = 1.0
        hsv[0, self.i0] = f_incl
        hsv = wp.array(hsv, dtype=float, device=s.device)
        dh = wp.zeros((1, N), dtype=float, device=s.device)
        split = wp.zeros(2 * ss.ACC_SLOTS, dtype=wp.float64, device=s.device)
        sums = wp.zeros(2 * ss.ACC_SLOTS, dtype=wp.float64, device=s.device)
        wp.launch(k, dim=N, device=s.device,
                  inputs=[s.nstart, s.nbr, s.x, s.V, s.m, s.grad_v, s.s, self.shift, s.mat_ids,
                          cm, DT, s.h, s.h_p, s.dim_mode, s.mmask, s.axi_r_min, 1, s.dsig, dh,
                          s.e_int, s.dx0, 0.0, s.ale_e_rate, sums, split, hsv, s.d_pc, s.p])
        return dh.numpy()[0].astype(np.float64)

    def test_neighbour_of_another_model_reads_zero(self):
        near = self.near
        same5 = self._rates(1, 0, 5.0, True)
        same0 = self._rates(1, 0, 0.0, True)
        diff5 = self._rates(1, 0, 5.0, False)
        print(f"\n  rates at the {int(near.sum())} neighbours of the inclusion: same model, "
              f"inclusion 5: {np.abs(same5[near]).max():.3e}; inclusion 0: "
              f"{np.abs(same0[near]).max():.3e}; other model, inclusion 5: "
              f"{np.abs(diff5[near]).max():.3e}")
        self.assertGreater(np.abs(same5[near] - same0[near]).max(), 1.0)
        self.assertTrue(np.array_equal(diff5[near], same0[near]))

    def test_same_material_mode(self):
        a = self._rates(0, 0, 5.0, True)
        b = self._rates(1, 1, 5.0, True)
        c = self._rates(1, 0, 5.0, True)
        self.assertTrue(np.array_equal(a, b))
        self.assertGreater(np.abs(c[self.near] - a[self.near]).max(), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
