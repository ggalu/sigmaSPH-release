# -*- coding: utf-8 -*-
"""
Verification test: the slice offsets of the material table (plan §2.4, Stage 5; review item R62).

The material table cm holds, after a header at fixed columns, one slice per kind of model (elastic,
strength, EOS, damage), at offsets that depend on the deck's models and that the kernels receive as
compile-time constants (constitutive/registry.py: material_table). A model function reads its
constant X at cm[mat_id, off + X], with off the offset of its own kind's slice. A read that lacks
the offset, or that is given the offset of another kind (as the HJC damage gave the EOS helper
hjc_plastic_vol_strain during Stage 5, which this test now covers), reads a constant of another
model without any error, so this test moves the slices and requires the results not to change.

The test evaluates every §3 function of a material's own models (the elastic rate, the strength,
the equation of state and the damage function), and the three helpers that the kernels call
directly (ortho_sound_speed and ortho_elastic_energy on an orthotropic material, dev_transmitted on
every material), twice: once on table A, packed at the deck offsets of the materials, and once on
table B, in which each slice is moved by a different number of columns (5, 12, 23 and 31 for the
elastic, strength, EOS and damage slices) and the columns in between hold a perturbed copy of the
neighbouring constants (1.5 x + 0.25), so that a misread finds a plausible but different value.
The results, including the history that the damage functions write, must be bit-identical. A
negative control reads table B at the offsets of table A and requires a difference.

The materials are those of the reference decks (tests/data/material_rows_reference_decks.json,
written by tools/dump_material_rows.py from the solver's packer), so that the functions run
through the branches the decks use, and one synthetic material for the Cockcroft-Latham damage,
which no reference deck uses: the dogbone steel with that damage model (2026-12-10). Each is evaluated in six deformation states: strain
amplitudes 1e-4, 1e-2 and 0.2, in tension and in compression, with stresses scaled by the
material's own shear modulus.

What the test does not establish: a misread of a constant that no evaluated branch uses goes
undetected, and the solver's own kernels, which read the header and some model constants directly,
are covered by the bit-identity of the reference decks (tools/verify_stage_dumps.py) and not here.
"""
import json
import os
import sys
import unittest

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph.kernel_math import vec8
from warp_sph.constitutive import registry
from warp_sph.constitutive.common import (CM_G, CM_RHO0, CM_T0, CM_K_ELASTIC, CM_K_STRENGTH,
                                           CM_K_EOS, CM_K_DAMAGE)
from warp_sph.constitutive import (
    uelas_rate_isotropic, uelas_rate_orthotropic,
    ustrength_elastic, ustrength_linear, ustrength_johnson_cook, ustrength_hjc,
    ueos_linear_tait, ueos_bulk_csq_linear_tait, ueos_mie_gruneisen, ueos_bulk_csq_mie_gruneisen,
    ueos_hjc, ueos_bulk_csq_hjc, ueos_jwl, ueos_bulk_csq_jwl,
    udamage_none, udamage_threshold, udamage_johnson_cook, udamage_cocks_ashby, udamage_hjc,
    udamage_orthotropic, udamage_cockcroft_latham,
    ortho_sound_speed, ortho_elastic_energy, dev_transmitted,
)

FIXTURE = os.path.join(_REPO_ROOT, "tests", "data", "material_rows_reference_decks.json")
AMPS = (1.0e-4, 1.0e-2, 0.2)
N_HSV = 13          # public 0-2, shared 3-4, a model block of 8 from slot 5
SLOT0 = 5
N_OUT = 256


@wp.func
def put33(out: wp.array2d(dtype=float), t: int, k: int, A: wp.mat33) -> int:
    for r in range(3):
        for c in range(3):
            out[t, k + 3 * r + c] = A[r, c]
    return k + 9


@wp.func
def put1(out: wp.array2d(dtype=float), t: int, k: int, x: float) -> int:
    out[t, k] = x
    return k + 1


@wp.kernel
def eval_all_kernel(
    cm: wp.array2d(dtype=float),
    o_el: int,
    o_st: int,
    o_eos: int,
    o_dmg: int,
    rows: wp.array(dtype=int),
    amp: wp.array(dtype=float),
    hsv: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
):
    t = wp.tid()
    mi = rows[t]
    a = amp[t]                     # signed: > 0 tension, < 0 compression
    G = cm[mi, CM_G]
    rho0 = cm[mi, CM_RHO0]
    sc = wp.max(G, 1.0e-6)
    c = wp.sqrt(sc / wp.max(rho0, 1.0e-12))
    lc = float(1.0e-3)
    dt = 0.1 * lc / wp.max(c, 1.0e-12)
    rho = rho0 * (1.0 - a)
    temp = cm[mi, CM_T0] + 100.0 * wp.abs(a)
    L = (a / dt) * wp.mat33(1.0, 0.3, 0.0, -0.1, -0.5, 0.2, 0.05, 0.0, -0.5)
    D = 0.5 * (L + wp.transpose(L))
    W = 0.5 * (L - wp.transpose(L))
    s_trial = (2.0 * a * sc) * wp.mat33(1.0, 0.3, 0.1, 0.3, -0.5, 0.2, 0.1, 0.2, -0.5)
    p_raw = -3.0 * a * sc
    ca = wp.cos(0.4)
    sa = wp.sin(0.4)
    R = wp.mat33(ca, -sa, 0.0, sa, ca, 0.0, 0.0, 0.0, 1.0)
    dmg = vec8(0.1, 0.05, 0.2, 0.0, 0.15, 0.3, 0.1, 0.05)
    dot_eps = wp.abs(a) / dt
    ek = int(cm[mi, CM_K_ELASTIC])
    sk = int(cm[mi, CM_K_STRENGTH])
    eosk = int(cm[mi, CM_K_EOS])
    dk = int(cm[mi, CM_K_DAMAGE])
    k = int(0)

    S1 = wp.mat33(0.0)
    x1 = float(0.0)
    if ek == 0:
        S1, x1 = uelas_rate_isotropic(D, W, s_trial, R, cm, mi, o_el, dmg)
    else:
        S1, x1 = uelas_rate_orthotropic(D, W, s_trial, R, cm, mi, o_el, dmg, p_raw)
    k = put33(out, t, k, S1)
    k = put1(out, t, k, x1)

    if sk == 0:
        S1, x1 = ustrength_elastic(dt, s_trial, 0.01, 0.1, 0.05, temp, -p_raw, dot_eps, 1.0, cm, mi,
                                   o_st, hsv, 0, t)
    elif sk == 1:
        S1, x1 = ustrength_linear(dt, s_trial, 0.01, 0.1, 0.05, temp, -p_raw, dot_eps, 1.0, cm, mi,
                                  o_st, hsv, 0, t)
    elif sk == 2:
        S1, x1 = ustrength_johnson_cook(dt, s_trial, 0.01, 0.1, 0.05, temp, -p_raw, dot_eps, 1.0,
                                        cm, mi, o_st, hsv, 0, t)
    else:
        S1, x1 = ustrength_hjc(dt, s_trial, 0.01, 0.1, 0.05, temp, -p_raw, dot_eps, 1.0, cm, mi,
                               o_st, hsv, 0, t)
    k = put33(out, t, k, S1)
    k = put1(out, t, k, x1)

    e = 1.0e-3 * c * c
    for neg in range(2):
        pv = float(0.0)
        if eosk == 0 or eosk == 1:
            pv = ueos_linear_tait(rho, rho0, e, 0.7, neg, cm, mi, o_eos, hsv, 0, t)
        elif eosk == 2:
            pv = ueos_mie_gruneisen(rho, rho0, e, 0.7, neg, cm, mi, o_eos, hsv, 0, t)
        elif eosk == 3:
            pv = ueos_hjc(rho, rho0, e, 0.7, neg, cm, mi, o_eos, hsv, 0, t)
        else:
            pv = ueos_jwl(rho, rho0, e, 0.7, neg, cm, mi, o_eos, hsv, 0, t)
        k = put1(out, t, k, pv)
    cs = float(0.0)
    if eosk == 0 or eosk == 1:
        cs = ueos_bulk_csq_linear_tait(rho, rho0, e, cm, mi, o_eos, hsv, 0, t)
    elif eosk == 2:
        cs = ueos_bulk_csq_mie_gruneisen(rho, rho0, e, cm, mi, o_eos, hsv, 0, t)
    elif eosk == 3:
        cs = ueos_bulk_csq_hjc(rho, rho0, e, cm, mi, o_eos, hsv, 0, t)
    else:
        cs = ueos_bulk_csq_jwl(rho, rho0, e, cm, mi, o_eos, hsv, 0, t)
    k = put1(out, t, k, cs)

    d_eps = wp.abs(a)
    fmin = float(1.0e-4)
    fmax = float(1.0e-2)
    fn = float(100.0)
    y0 = float(0.0)
    Y1 = wp.mat33(0.0)
    y2 = float(0.0)
    y3 = float(0.0)
    if dk == 0:
        y0, Y1, y2, y3 = udamage_none(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc, R, 1.0,
                                      fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0, t, rho, rho0)
    elif dk == 5:
        y0, Y1, y2, y3 = udamage_threshold(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc, R, 1.0,
                                           fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0, t, rho, rho0)
    elif dk == 1:
        y0, Y1, y2, y3 = udamage_johnson_cook(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc, R,
                                              1.0, fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0, t,
                                              rho, rho0)
    elif dk == 4:
        y0, Y1, y2, y3 = udamage_cocks_ashby(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc, R,
                                             1.0, fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0, t,
                                             rho, rho0)
    elif dk == 7:
        y0, Y1, y2, y3 = udamage_cockcroft_latham(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc,
                                                  R, 1.0, fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0,
                                                  t, rho, rho0)
    elif dk == 2 or dk == 3:
        y0, Y1, y2, y3 = udamage_hjc(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc, R, 1.0,
                                     fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0, t, rho, rho0)
    else:
        y0, Y1, y2, y3 = udamage_orthotropic(dt, p_raw, s_trial, d_eps, temp, L, lc, 0.5 * lc, R,
                                             1.0, fmin, fmax, fn, cm, mi, o_dmg, hsv, SLOT0, t,
                                             rho, rho0)
    k = put1(out, t, k, y0)
    k = put33(out, t, k, Y1)
    k = put1(out, t, k, y2)
    k = put1(out, t, k, y3)

    r_hat = wp.normalize(wp.vec3(1.0, 0.5, 0.25))
    cso = float(0.0)
    eo = float(0.0)
    if ek == 1:
        cso = ortho_sound_speed(r_hat, R, rho, cm, mi, o_el)
        eo = ortho_elastic_energy(s_trial, cm, mi, o_el, dmg)
    k = put1(out, t, k, cso)
    k = put1(out, t, k, eo)
    k = put33(out, t, k, dev_transmitted(s_trial, p_raw, 0.3, cm, mi, o_dmg))
    out[t, N_OUT - 1] = float(k)   # the number of entries written


SHIFT = {"elastic": 5, "strength": 12, "eos": 23, "damage": 31}


def _load_rows():
    with open(FIXTURE) as fh:
        d = json.load(fh)
    rows, labels = d["rows"], d["labels"]
    # No reference deck uses the Cockcroft-Latham damage (2026-12-10), so the dogbone steel is
    # given it here: W_cr just above the history value 0.05 that _eval starts from, so that the
    # larger amplitudes initiate, u_f > 0 for the softening branch, and a spall strength
    k = labels.index("tensile_axi_dogbone:0")
    rows = rows + [{**rows[k], "k_damage": 7.0, "WCR": 0.06, "UF": 0.01, "SPALL": 5.0}]
    labels = labels + ["synthetic: tensile_axi_dogbone:0 with cockcroft_latham"]
    return rows, labels


def _table_a(rows):
    """Table A, packed at the deck offsets of the fixture's materials, and its offsets."""
    lay, packed = registry.pack_material_table(rows)
    return np.array(packed, dtype=np.float32), lay.offset


def _table_b(table, offset):
    """Table B: the header in place, each slice moved by SHIFT[kind] columns more than the one
    before, and the columns in between holding a perturbed copy of the neighbouring constants."""
    kinds = registry.KINDS
    width_a = table.shape[1]
    ends = [offset[k] for k in kinds[1:]] + [width_a]
    off_b, col, extra = {}, offset[kinds[0]], 0
    parts = [table[:, :col]]
    for kind, end in zip(kinds, ends):
        start = offset[kind]
        gap = SHIFT[kind]
        src = table[:, max(0, start - gap):start] if start >= gap else table[:, :gap]
        pert = (1.5 * src.astype(np.float64) + 0.25).astype(np.float32)
        parts.append(np.resize(pert, (table.shape[0], gap)) if pert.shape[1] != gap else pert)
        extra += gap
        off_b[kind] = start + extra
        parts.append(table[:, start:end])
    return np.ascontiguousarray(np.concatenate(parts, axis=1)), off_b


class TestColumnOffset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        wp.init()
        rows, cls.labels = _load_rows()
        cls.table_a, cls.off_a = _table_a(rows)
        cls.table_b, cls.off_b = _table_b(cls.table_a, cls.off_a)
        n = len(rows)
        cls.thread_rows = np.repeat(np.arange(n, dtype=np.int32), 2 * len(AMPS))
        cls.thread_amp = np.tile(np.array([s * a for a in AMPS for s in (1.0, -1.0)],
                                          dtype=np.float32), n)

    def _eval(self, table, off):
        nt = len(self.thread_rows)
        hsv0 = np.zeros((N_HSV, nt), dtype=np.float32)
        hsv0[0], hsv0[1], hsv0[2], hsv0[3] = 0.1, 0.05, 0.01, 0.002
        hsv0[SLOT0:] = 0.05
        hsv = wp.array(hsv0, dtype=float)
        out = wp.zeros((nt, N_OUT), dtype=float)
        wp.launch(eval_all_kernel, dim=nt,
                  inputs=[wp.array(table, dtype=float)] + [off[k] for k in registry.KINDS]
                  + [wp.array(self.thread_rows, dtype=int),
                     wp.array(self.thread_amp, dtype=float), hsv, out])
        return out.numpy(), hsv.numpy()

    def _assert_bit_identical(self, a, b, what):
        ua, ub = a.view(np.uint32), b.view(np.uint32)
        bad = np.argwhere(ua != ub)
        if bad.size:
            t, j = bad[0]
            self.fail(f"{what}: {len(bad)} entries differ; first at thread {t} "
                      f"({self.labels[self.thread_rows[t]]}, amplitude {self.thread_amp[t]:g}), "
                      f"entry {j}: {a[t, j]!r} against {b[t, j]!r}")

    def test_offset_bit_identical(self):
        # the fixture covers every kind of model, so every slice is moved
        self.assertTrue(all(self.off_b[k] > self.off_a[k] for k in registry.KINDS))
        out_a, hsv_a = self._eval(self.table_a, self.off_a)
        n_written = int(out_a[0, N_OUT - 1])
        self.assertGreater(n_written, 30)
        self.assertLess(n_written, N_OUT)
        # the evaluation must reach finite values on most entries, or the comparison says little
        frac_finite = np.isfinite(out_a[:, :n_written]).mean()
        self.assertGreater(frac_finite, 0.9)
        out_b, hsv_b = self._eval(self.table_b, self.off_b)
        self._assert_bit_identical(out_a, out_b, "results on the moved slices")
        self._assert_bit_identical(hsv_a, hsv_b, "history on the moved slices")

    def test_negative_control(self):
        """Table B read at the offsets of table A gives other results, so a misread is detected."""
        out_a, _ = self._eval(self.table_a, self.off_a)
        out_c, _ = self._eval(self.table_b, self.off_a)
        n_written = int(out_a[0, N_OUT - 1])
        differ = (out_a[:, :n_written].view(np.uint32) != out_c[:, :n_written].view(np.uint32))
        self.assertGreater(differ.mean(), 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
