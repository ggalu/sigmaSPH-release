#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Measure how often, and where, the sub-stepped hourglass damper has a negative dissipation rate.

The question (CMAME review, comment 6; WP1 step 1 of the revision plan) is whether the current
product form of the damper can add energy.  Its pair term on particle i is
a_ij = c_ij (delta v_ij . e_ij) e_ij, with delta v_ij = (v_j - v_i) - grad_avg r_ji the
non-affine part of the pair velocity, so that the dissipation rate of the pair is
D_ij proportional to (delta v_ij . e_ij)(Delta v_ij . e_ij), Delta v_ij = v_j - v_i.  This
product of two different velocities has no definite sign.  Two instruments measure it:

1. The step budget.  HE is the kinetic energy that the damper's explicit sub-steps remove in a
   step (the cross term with the kick is booked separately).  The tool reads HE after every step
   and writes its change; a step with dHE < 0 is a step in which the damper operator as a whole
   added kinetic energy.  This count includes the effect of the explicit sub-stepping, which adds
   a term of order sub^2 |a|^2 to the kinetic energy, so it does not by itself separate the sign
   of the formula from the time integration.

2. The instantaneous rate.  Every --sample-every steps, the tool intercepts the first damper
   sub-step (it wraps warp.launch and recognises the solver's own hg_accel_kernel) and evaluates
   a copy of the kernel's pair loop on exactly the same inputs: the half-kicked velocity, the
   frozen gradient, the pair limiter and the axisymmetric factors.  For each half pair it forms
   d_ij = 1/2 m_i f_ij a_ij . (v_j - v_i), which is positive when the pair removes energy, and it
   accumulates per particle the positive and the negative parts and the pair counts.  A Shepard
   sum S_i = sum_j w_j W_ij (self term included, axis images included) marks surface particles
   (S_i < --surface-shepard); the axis is therefore not a surface.  As a check of the copy, the
   acceleration it computes is compared with the solver's hg_a for the same sub-step, and the
   global power -sum_i m_i v_i . a_i is written next to the pair sum.

The solver is not modified.  With --perturb-seed and --perturb-amp the initial positions are
displaced as in runs/2026-12-03_hg_rev1_baseline/perturbed/run_perturbed.py (Gaussian, standard
deviation amp * dx0, in x and r), so that the measurement belongs to the seeded production set.
The tool supports decks with one smoothing length and without Contact.bodies gating, which
covers the dogbone; it refuses others.

Outputs: <out>_steps.csv (step, t, dt, sub-steps, HE, dHE) and <out>_samples.csv (one row per
sample: totals over all particles and split into surface and interior, and the check of the copy).

Usage:
    python3 tools/hg_dissipation.py --scene_file DECK --out PREFIX [--duration T]
        [--sample-every 50] [--perturb-seed S --perturb-amp A] [--device cuda:0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import warp as wp  # noqa: E402

import warp_sph.solver as solver_mod  # noqa: E402
from warp_sph.constitutive.common import CM_RHO0, CM_TM, MSP_C_P, MSP_HG_ALPHA  # noqa: E402
from warp_sph.solid_step import (NB_MASK, NB_SHIFT, _hg_pair_accel, _hg_pair_limit,  # noqa: E402
                                 kern_W, mir_c, mir_cm, nbr_at, qw, r_axi)


@wp.kernel(enable_backward=False)
def hg_dissipation_kernel(
    nstart: wp.array(dtype=wp.int64),
    nbr: wp.array2d(dtype=int),
    x: wp.array(dtype=wp.vec3),
    yb: wp.array(dtype=wp.vec3),
    V: wp.array(dtype=float),
    m: wp.array(dtype=float),
    grad_v: wp.array(dtype=wp.mat33),
    damage: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    cm: wp.array2d(dtype=float),
    msp: wp.array2d(dtype=float),
    temperature: wp.array(dtype=float),
    h: float,
    V0: float,
    w0: float,
    dim_mode: int,
    mmask: int,
    r_min: float,
    axi_cx: int,
    axi_cr: int,
    sub: float,
    acc_out: wp.array(dtype=wp.vec3),
    d_pos: wp.array(dtype=float),
    d_neg: wp.array(dtype=float),
    n_pos: wp.array(dtype=int),
    n_neg: wp.array(dtype=int),
    shep: wp.array(dtype=float),
):
    """The pair loop of solid_step.hg_accel_kernel (one smoothing length, no body gating), with
    the half-pair dissipation rates and the Shepard sum as additional outputs."""
    i = wp.tid()
    xi = x[i]
    vi = yb[i]
    gv_i = grad_v[i]
    rho_i = m[i] / V[i]
    mi = mat_id[i]
    rho0_i = cm[mi, CM_RHO0]
    cp_i = msp[mi, MSP_C_P]
    hg_i = msp[mi, MSP_HG_ALPHA]
    D_i = damage[i]
    ri = r_axi(xi[1], r_min)
    acc = wp.vec3(0.0, 0.0, 0.0)
    dp = float(0.0)
    dn = float(0.0)
    np_ = int(0)
    nn = int(0)
    s = qw(V[i], xi[1], dim_mode, r_min) * kern_W(0.0, h, dim_mode)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        mir = (e >> NB_SHIFT) & mmask
        xj = x[j]
        vj = yb[j]
        gv_j = grad_v[j]
        yj = xj[1]
        if mir >= 1:
            xj = mir_c(xj, mir)
            vj = mir_c(vj, mir)
            gv_j = mir_cm(gv_j, mir)
        r = wp.length(xi - xj)
        wj = qw(V[j], yj, dim_mode, r_min)
        if r < h:
            s = s + wj * kern_W(r, h, dim_mode)
        if r < h and mat_id[j] == mi:
            Tm_i = cm[mi, CM_TM]
            molten = Tm_i > 0.0 and (temperature[i] >= Tm_i or temperature[j] >= Tm_i)
            if not molten:
                ratio = float(1.0)
                if dim_mode == 2:
                    ratio = 0.5 * (ri + r_axi(yj, r_min)) / ri
                f = _hg_pair_limit(xi, xj, qw(V[i], xi[1], dim_mode, r_min), wj, rho_i,
                                   m[j] / V[j], rho0_i, cp_i, D_i, damage[j], hg_i, h,
                                   V0, w0, dim_mode, sub)
                a = f * _hg_pair_accel(xi, xj, vi, vj, gv_i, gv_j, wj, rho_i, rho0_i, cp_i, D_i,
                                       damage[j], hg_i, h, V0, w0, dim_mode, axi_cx, axi_cr,
                                       ratio)
                acc = acc + a
                d = 0.5 * m[i] * wp.dot(a, vj - vi)
                if d >= 0.0:
                    dp = dp + d
                    np_ = np_ + 1
                else:
                    dn = dn + d
                    nn = nn + 1
        k += wp.int64(1)
    acc_out[i] = acc
    d_pos[i] = dp
    d_neg[i] = dn
    n_pos[i] = np_
    n_neg[i] = nn
    shep[i] = s


class Sampler:
    """Wraps warp.launch; on a sampled step it evaluates hg_dissipation_kernel on the inputs of
    the solver's first hg_accel_kernel launch and, after the original launch, compares."""

    def __init__(self, solver, surface_shepard):
        self.s = solver
        self.thr = surface_shepard
        self.armed = False
        self.rows = []
        self._orig = wp.launch
        N = solver.num_particles
        dev = solver.device
        self.acc = wp.zeros(N, dtype=wp.vec3, device=dev)
        self.dp = wp.zeros(N, dtype=float, device=dev)
        self.dn = wp.zeros(N, dtype=float, device=dev)
        self.np_ = wp.zeros(N, dtype=int, device=dev)
        self.nn = wp.zeros(N, dtype=int, device=dev)
        self.shep = wp.zeros(N, dtype=float, device=dev)
        wp.launch = self.launch

    def launch(self, kernel, *args, **kw):
        if not (self.armed and kernel is self.s.sk.hg_accel_kernel):
            return self._orig(kernel, *args, **kw)
        self.armed = False
        (nstart, nbr, x, yb, V, m, grad, damage, mat_ids, _body, cm, msp, temp, h, _h_p, V0,
         w0, dm, mm, rmin, axcx, axcr, sub, hg_a) = kw["inputs"]
        self._orig(hg_dissipation_kernel, dim=kw["dim"], device=kw["device"],
                   inputs=[nstart, nbr, x, yb, V, m, grad, damage, mat_ids, cm, msp, temp, h,
                           V0, w0, dm, mm, rmin, axcx, axcr, sub, self.acc, self.dp, self.dn,
                           self.np_, self.nn, self.shep])
        out = self._orig(kernel, *args, **kw)
        a_ref = hg_a.numpy().astype(np.float64)
        a_cp = self.acc.numpy().astype(np.float64)
        scale = max(np.abs(a_ref).max(), 1e-300)
        v = yb.numpy().astype(np.float64)
        mass = m.numpy().astype(np.float64)
        dp, dn = self.dp.numpy().astype(np.float64), self.dn.numpy().astype(np.float64)
        npos, nneg = self.np_.numpy(), self.nn.numpy()
        surf = self.shep.numpy() < self.thr
        self.rows.append(dict(
            step=self.s.step_count + 1, t=self.s.time, sub=sub,
            P_global=float(-(mass[:, None] * v * a_ref).sum()),
            D_pairs=float(dp.sum() + dn.sum()), D_pos=float(dp.sum()), D_neg=float(dn.sum()),
            n_pos=int(npos.sum()), n_neg=int(nneg.sum()),
            D_neg_surf=float(dn[surf].sum()), D_pos_surf=float(dp[surf].sum()),
            n_neg_surf=int(nneg[surf].sum()), n_pairs_surf=int((npos + nneg)[surf].sum()),
            n_surf=int(surf.sum()), check_rel=float(np.abs(a_cp - a_ref).max() / scale)))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--surface-shepard", type=float, default=0.95)
    ap.add_argument("--perturb-seed", type=int, default=None)
    ap.add_argument("--perturb-amp", type=float, default=0.0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    if a.perturb_seed is not None and a.perturb_amp > 0.0:
        load = solver_mod.load_json_scene

        def load_perturbed(path):
            sd = load(path)
            rng = np.random.default_rng(a.perturb_seed)
            pos = sd.positions.astype(np.float64)
            pos[:, :2] += rng.normal(0.0, a.perturb_amp * sd.dx0, size=(len(pos), 2))
            if sd.dim_mode == 2:
                pos[:, 1] = np.maximum(pos[:, 1], 0.25 * sd.dx0)
            sd.positions = pos.astype(sd.positions.dtype)
            return sd
        solver_mod.load_json_scene = load_perturbed

    s = solver_mod.WarpSPHSolver(a.scene_file, device=a.device)
    for need in ("hg_sts", "sk", "he_acc"):
        if not hasattr(s, need):
            sys.exit(f"hg_dissipation: the solver has no attribute {need}; deck not supported")
    if not s.hg_sts:
        sys.exit("hg_dissipation: the deck does not use the sub-stepped damper")
    if getattr(s, "h_p", None) is not None and np.ptp(s.h_p.numpy()) > 0.0:
        sys.exit("hg_dissipation: variable smoothing lengths are not supported")
    T = a.duration if a.duration is not None else s.scene_data.duration
    sampler = Sampler(s, a.surface_shepard)
    he = float(s._acc(s.he_acc)[0])
    fs = open(a.out + "_steps.csv", "w")
    fs.write("step,t,dt,n_sub,HE,dHE\n")
    n_neg_steps = 0
    while s.time < T - 1e-12:
        if (s.step_count + 1) % a.sample_every == 0:
            sampler.armed = True
        s.step()
        he_new = float(s._acc(s.he_acc)[0])
        d = he_new - he
        n_neg_steps += d < 0.0
        fs.write(f"{s.step_count},{s.time:.10e},{s.dt:.6e},{s.hg_sts_last},{he_new:.12e},"
                 f"{d:.6e}\n")
        he = he_new
        if s.step_count % 1000 == 0:
            fs.flush()
            print(f"step {s.step_count}, t = {s.time:.4g}, HE = {he:.6g}, steps with dHE < 0: "
                  f"{n_neg_steps}", flush=True)
    fs.close()
    keys = list(sampler.rows[0].keys()) if sampler.rows else []
    with open(a.out + "_samples.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in sampler.rows:
            f.write(",".join(f"{r[k]:.10g}" if isinstance(r[k], float) else str(r[k])
                             for k in keys) + "\n")
    print(f"done: {s.step_count} steps, {n_neg_steps} with dHE < 0, {len(sampler.rows)} samples",
          flush=True)


if __name__ == "__main__":
    main()
