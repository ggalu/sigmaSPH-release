#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Measure the net force and the net torque that the sub-stepped hourglass damper exerts, for the
rate form and for the Rayleigh form.

The question (CMAME revision, plan of 2026-12-03, Phase 1 item 3): the author adopts the Rayleigh
form of the damper only if it conserves linear and angular momentum as well as the rate form.
The rate form exerts central pair forces of equal size and opposite sign, so its net force and,
in planar and three-dimensional cases, its net torque vanish to round-off. The Rayleigh form
f = -dR/dv has a net force of zero, because R is unchanged by a translation; its torque is
omega . sum x x f = -(B w)^T K (B v) for the rotation field w, which vanishes only where the
damper's velocity gradient reproduces a rigid rotation exactly. With Solver.kernelCorrection
"full" that holds wherever the eigenvalue guard of the correction is inactive, that is where the
smallest eigenvalue of the moment matrix E is at least 2 lEigTol
(tests/test_verif_hourglass_rayleigh.py, test 8). This tool measures the torque in a running
simulation and says how much of it comes from particles where the guard is active.

The instrument. The tool wraps warp.launch and recognises the two kernels that bracket every
application of the damper in SolidStep._damper_apply (ke_kernel before, _ke_post_kernel after),
for both forms and for explicit sub-steps and backward Euler alike. It keeps the velocity before
and, after the application, adds in float64, over all particles, m_i dv_i (the damper impulse)
and (x_i - x_c) x m_i dv_i (its angular impulse about the mass centre x_c), and
the absolute values of the components, as the gross amounts against which the net values are
judged. The angular impulse is also split by the guard flag: a particle is flagged when the
smallest eigenvalue of the symmetric part of its moment matrix E, formed over the neighbours of
its own pair group (material, and body under Contact.bodies), is below 2 lEigTol. The solver is
not modified, and its own arrays are only read.

Per step, the tool writes <out>_steps.csv with: step, t, dt, n_sub, HE, dHE, the damper impulse
(Fx, Fy, Fz), its angular impulse (Tx, Ty, Tz), the gross angular impulse |T|, the angular
impulse and gross angular impulse of the flagged particles (Tz_flag, |T|_flag for the z
component, which is the only one in a planar case), the number of flagged particles, and the
total momentum and angular momentum of the body, P and L about the mass centre, and the kinetic
energy KE, in float64. HE is the kinetic energy before the damper minus the kinetic energy after
it, summed from float32 velocities, so where the true dissipation is near zero (a rigid rotation)
dHE scatters around zero at the rounding level of KE; a decrease of HE counts as an energy
injection only above that level (of order 1e-8 KE per step was measured on the spinning disc).
Cumulative sums of the impulse columns give the change of momentum that the damper causes; the
change of L that the damper causes, relative to L(0), is the measure of the comparison.

With --perturb-seed and --perturb-amp the initial positions are displaced as in
runs/2026-12-03_hg_rev1_baseline/perturbed/run_perturbed.py (Gaussian, standard deviation
amp dx0, in x and y; in axisymmetry y is kept above dx0/4).

Usage:
    python3 tools/hg_momentum.py --scene_file DECK --out PREFIX [--duration T]
        [--perturb-seed S --perturb-amp A] [--device cuda:0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import warp as wp  # noqa: E402

import warp_sph.solid_step as solid_step  # noqa: E402
import warp_sph.solver as solver_mod  # noqa: E402
from warp_sph.hg_rayleigh import rl_group_kernel  # noqa: E402
from warp_sph.solid_step import NB_MASK, NB_SHIFT, kern_gW, mir_c, nbr_at, qw, zero33  # noqa: E402

NACC = 12  # Fx Fy Fz Tx Ty Tz |Tx| |Ty| |Tz| Tz_flag |Tz|_flag n_flag


@wp.kernel(enable_backward=False)
def guard_flag_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                      x: wp.array(dtype=wp.vec3), V: wp.array(dtype=float),
                      grp: wp.array(dtype=int), h: float, dim_mode: int, mmask: int,
                      r_min: float, tol: float, flag: wp.array(dtype=int)):
    """flag_i = 1 if the smallest eigenvalue of sym(E_i) is below 2 tol."""
    i = wp.tid()
    xi = x[i]
    E = zero33()
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            E = E + qw(V[j], x[j][1], dim_mode, r_min) * wp.outer(xjm - xi, kern_gW(xi - xjm, h, dim_mode))
        k += wp.int64(1)
    Es = 0.5 * (E + wp.transpose(E))
    lam = float(0.0)
    if dim_mode == 0:
        Q, d = wp.eig3(Es)
        lam = wp.min(d[0], wp.min(d[1], d[2]))
    else:
        a = Es[0, 0]
        b = Es[0, 1]
        c = Es[1, 1]
        lam = 0.5 * (a + c) - wp.sqrt(0.25 * (a - c) * (a - c) + b * b)
    f = int(0)
    if lam < 2.0 * tol:
        f = 1
    flag[i] = f


@wp.kernel(enable_backward=False)
def impulse_kernel(x: wp.array(dtype=wp.vec3), m: wp.array(dtype=float),
                   a: wp.array(dtype=wp.vec3), flag: wp.array(dtype=int), sub: float,
                   xc: wp.vec3d, acc: wp.array(dtype=wp.float64)):
    i = wp.tid()
    s = wp.float64(sub) * wp.float64(m[i])
    ai = a[i]
    fx = s * wp.float64(ai[0])
    fy = s * wp.float64(ai[1])
    fz = s * wp.float64(ai[2])
    xi = x[i]
    rx = wp.float64(xi[0]) - xc[0]
    ry = wp.float64(xi[1]) - xc[1]
    rz = wp.float64(xi[2]) - xc[2]
    tx = ry * fz - rz * fy
    ty = rz * fx - rx * fz
    tz = rx * fy - ry * fx
    wp.atomic_add(acc, 0, fx)
    wp.atomic_add(acc, 1, fy)
    wp.atomic_add(acc, 2, fz)
    wp.atomic_add(acc, 3, tx)
    wp.atomic_add(acc, 4, ty)
    wp.atomic_add(acc, 5, tz)
    wp.atomic_add(acc, 6, wp.abs(tx))
    wp.atomic_add(acc, 7, wp.abs(ty))
    wp.atomic_add(acc, 8, wp.abs(tz))
    if flag[i] != 0:
        wp.atomic_add(acc, 9, tz)
        wp.atomic_add(acc, 10, wp.abs(tz))


@wp.kernel(enable_backward=False)
def dv_kernel(v: wp.array(dtype=wp.vec3), v0: wp.array(dtype=wp.vec3), dv: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    dv[i] = v[i] - v0[i]


class Watcher:
    """Adds the damper's impulse and angular impulse after every damper sub-step."""

    def __init__(self, solver):
        self.s = solver
        dev = solver.device
        N = solver.num_particles
        self.acc = wp.zeros(NACC, dtype=wp.float64, device=dev)
        self.flag = wp.zeros(N, dtype=int, device=dev)
        self.grp = wp.zeros(N, dtype=int, device=dev)
        self.xc = wp.vec3d(0.0, 0.0, 0.0)
        self.need_flags = True
        self._n_steps = 0
        self._vsnap = None
        self._dv = None
        self._orig = wp.launch
        wp.launch = self.launch

    def begin_step(self):
        """Mass centre of the step; the guard flags follow at the first damper sub-step (the
        positions do not move during the sub-steps)."""
        s = self.s
        # the mass centre every 100 steps: the damper's net force vanishes to round-off, so its
        # torque depends on the reference point only through that round-off, and the host copy
        # of x and m in every step cost more than the run on small decks
        if self._n_steps % 100 == 0:
            m = s.m.numpy().astype(np.float64)
            x = s.x.numpy().astype(np.float64)
            c = (m[:, None] * x).sum(0) / m.sum()
            self.xc = wp.vec3d(*c)
        self._n_steps += 1
        self.acc.zero_()
        self.need_flags = True

    def _flags(self):
        """Guard flags, at the first damper sub-step of a step, when the neighbour list of the
        step exists."""
        s = self.s
        dev, N = s.device, s.num_particles
        self._orig(rl_group_kernel, dim=N, device=dev,
                   inputs=[s.mat_ids, s.body_id, int(s.contact_bodies), s.n_body, self.grp])
        self._orig(guard_flag_kernel, dim=N, device=dev,
                   inputs=[s.nstart, s.nbr, s.x, s.V, self.grp, s.h, s.dim_mode, s.mmask,
                           s.axi_r_min, s.corr_tol, self.flag])

    def launch(self, kernel, *args, **kw):
        # The damper application is bracketed by ke_kernel (velocity before) and _ke_post_kernel
        # (velocity after) in SolidStep._damper_apply, for every integrator (explicit sub-steps
        # and backward Euler); the positions do not move in between, so the impulse m dv and its
        # torque over the whole application equal the sums over the sub-steps.
        s = self.s
        if kernel is solid_step.ke_kernel:
            if self._vsnap is None or self._vsnap.shape[0] != s.num_particles:
                self._vsnap = wp.zeros(s.num_particles, dtype=wp.vec3, device=s.device)
                self._dv = wp.zeros(s.num_particles, dtype=wp.vec3, device=s.device)
            wp.copy(self._vsnap, s.v)
        out = self._orig(kernel, *args, **kw)
        if kernel is solid_step._ke_post_kernel and self._vsnap is not None:
            if self.need_flags:
                self._flags()
                self.need_flags = False
            self._orig(dv_kernel, dim=s.num_particles, device=s.device,
                       inputs=[s.v, self._vsnap, self._dv])
            self._orig(impulse_kernel, dim=s.num_particles, device=s.device,
                       inputs=[s.x, s.m, self._dv, self.flag, 1.0, self.xc, self.acc])
        return out

    def read(self):
        acc = self.acc.numpy()
        n_flag = int(self.flag.numpy().sum())
        return acc, n_flag


def momentum(s):
    m = s.m.numpy().astype(np.float64)
    x = s.x.numpy().astype(np.float64)
    v = s.v.numpy().astype(np.float64)
    c = (m[:, None] * x).sum(0) / m.sum()
    P = (m[:, None] * v).sum(0)
    L = (m[:, None] * np.cross(x - c, v)).sum(0)
    KE = 0.5 * float((m[:, None] * v * v).sum())
    return P, L, KE


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=None)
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
    if not getattr(s, "hg_sts", False):
        sys.exit("hg_momentum: the deck does not use the sub-stepped damper")
    T = a.duration if a.duration is not None else s.scene_data.duration
    w = Watcher(s)
    he = float(s._acc(s.he_acc)[0])
    P0, L0, KE0 = momentum(s)
    cols = ("step,t,dt,n_sub,HE,dHE,Fx,Fy,Fz,Tx,Ty,Tz,absTx,absTy,absTz,Tz_flag,absTz_flag,"
            "n_flag,Px,Py,Pz,Lx,Ly,Lz,KE")
    f = open(a.out + "_steps.csv", "w")
    f.write(cols + "\n")
    f.write(f"0,0,0,0,{he:.12e},0," + ",".join(["0"] * 11) + ",0,"
            + ",".join(f"{q:.12e}" for q in (*P0, *L0, KE0)) + "\n")
    cum = np.zeros(NACC)
    n_neg = 0
    while s.time < T - 1e-12:
        w.begin_step()
        s.step()
        acc, n_flag = w.read()
        cum += acc
        he_new = float(s._acc(s.he_acc)[0])
        d = he_new - he
        n_neg += d < 0.0
        he = he_new
        P, L, KE = momentum(s)
        f.write(f"{s.step_count},{s.time:.10e},{s.dt:.6e},{s.hg_sts_last},{he:.12e},{d:.6e},"
                + ",".join(f"{q:.10e}" for q in acc[:11]) + f",{n_flag},"
                + ",".join(f"{q:.12e}" for q in (*P, *L, KE)) + "\n")
        if s.step_count % 1000 == 0:
            f.flush()
            print(f"step {s.step_count}, t = {s.time:.4g}, HE = {he:.6g}, dHE<0 steps {n_neg}, "
                  f"damper angular impulse z {cum[5]:.4e} (gross {cum[8]:.4e}), Lz {L[2]:.6e} "
                  f"(Lz0 {L0[2]:.6e})", flush=True)
    f.close()
    print(f"done: {s.step_count} steps, {n_neg} with dHE < 0; damper impulse {cum[:3]}, "
          f"angular impulse {cum[3:6]} (gross {cum[6:9]}), flagged part z {cum[9]:.4e} "
          f"(gross {cum[10]:.4e}); L0 {L0}, L_end {L}", flush=True)


if __name__ == "__main__":
    main()
