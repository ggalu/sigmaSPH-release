# -*- coding: utf-8 -*-
"""
Direct access to single operators of the specialised solid step, for the verification
modules that measure one operator in isolation rather than a whole step.

`SolidStep._advance` (solid_step.py) builds the step's neighbour list and then runs every neighbour
pass from it.  The functions here run the same kernels (`solver.sk`, compiled for the deck)
on a state the test has set, so that a measurement such as the uniform-stress patch test
reads exactly the operator the solver uses, without the rest of the step changing the
state first.
"""
import os
import sys

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import solid_step as ss  # noqa: E402

NB_SHIFT = 29
NB_MASK = (1 << 29) - 1


def build_neighbours(solver):
    """Rebuild the hash grid and the neighbour list from the current positions, as the first
    lines of `SolidStep._advance` do.  Returns (nstart, j, code) as numpy arrays: the entries of
    particle i are j[nstart[i]:nstart[i+1]], with code the mirror-image code (0 direct)."""
    N = solver.num_particles
    dev = solver.device
    solver.grid.build(points=solver.x, radius=solver.h)
    g = solver.grid.id
    wp.launch(solver.sk.nbr_count_kernel, dim=N, device=dev,
              inputs=[g, solver.x, solver.h, solver.mmask, solver.ncnt])
    wp.utils.array_scan(solver.ncnt, solver.nstart, inclusive=False)
    n_nbr = int(solver.nstart[N:].numpy()[0])
    if n_nbr > solver.nbr.shape[0]:
        solver.nbr = wp.empty(int(1.25 * n_nbr) + 1024, dtype=int, device=dev)
    wp.launch(solver.sk.nbr_fill_kernel, dim=N, device=dev,
              inputs=[g, solver.x, solver.h, solver.mmask, solver.nstart, solver.nbr])
    nstart = solver.nstart.numpy().astype(np.int64)
    e = solver.nbr.numpy()[:n_nbr].astype(np.int64)
    return nstart, e & NB_MASK, (e >> NB_SHIFT) & 3


def lam_and_L(solver):
    """lambda and L of the current positions (the fused velocity-gradient pass), after
    build_neighbours.  Returns lambda as a numpy array."""
    N = solver.num_particles
    wp.launch(solver.sk.grad_v_lam_kernel, dim=N, device=solver.device,
              inputs=[solver.nstart, solver.nbr, solver.x, solver.v, solver.V, solver.h,
                      solver.dim_mode, solver.mmask, solver.axi_r_min,
                      int(solver.kernel_correction), solver.corr_tol, solver.grad_v,
                      solver.lam_tol, solver.lam, solver.L, solver.bnd_args])
    return solver.lam.numpy().copy()


def pair_accel(solver, p, s=None):
    """The acceleration of the force pass for a given pressure field `p` (numpy, per
    particle) and deviator `s` (numpy (N,3,3), default zero), with the current velocities,
    no gravity, no viscosities and no damper; after build_neighbours.  Returns a (N,3)."""
    return pair_rates(solver, p, s)[0]


def pair_rates(solver, p, s=None):
    """pair_accel and the specific internal energy rate de/dt of the same launch:
    (a (N,3), de (N,))."""
    N = solver.num_particles
    dev = solver.device
    p_w = wp.array(np.asarray(p, dtype=np.float32), dtype=float, device=dev)
    s_np = np.zeros((N, 3, 3), np.float32) if s is None else np.asarray(s, np.float32)
    s_w = wp.array(s_np, dtype=wp.mat33, device=dev)
    zeros = wp.zeros(N, dtype=float, device=dev)
    a = wp.zeros(N, dtype=wp.vec3, device=dev)
    de = wp.zeros(N, dtype=float, device=dev)
    dv = wp.zeros(N, dtype=float, device=dev)
    mu = wp.zeros(N, dtype=float, device=dev)
    shift = wp.zeros(N, dtype=wp.vec3, device=dev)
    wp.launch(solver.sk.forces_kernel, dim=N, device=dev,
              inputs=[solver.nstart, solver.nbr, solver.x, solver.v, solver.V, solver.m, s_w, p_w,
                      zeros, shift, solver.grad_v, zeros, zeros, solver.mat_ids, solver.body_id, solver.matc,
                      wp.vec3(0.0, 0.0, 0.0), 1.0, solver.h, solver.dim_mode, solver.mmask,
                      solver.axi_r_min, int(solver.axi_conservative_x),
                      int(solver.axi_conservative_r), 0.0, solver.morris_d, 0.0, 0.0,
                      solver.av_eps, 0, 0.0, solver.hg_V0, solver.hg_w0, 0.0, a, de, dv, mu,
                      solver.bnd_args])
    return a.numpy(), de.numpy()


def mirror(x, code):
    """Reflect positions x (N,3) by the image code (bit 0: y, bit 1: z)."""
    y = np.array(x, dtype=np.float64, copy=True)
    if code & 1:
        y[:, 1] = -y[:, 1]
    if code & 2:
        y[:, 2] = -y[:, 2]
    return y


def kernel_grad_sum(solver, nstart, j, code):
    """h Sum_j w_j grad W_ij per particle from the solver's neighbour list (float64), with
    w_j the quadrature weight (V_j, or V_j / max(y_j, r_min) in axisymmetry)."""
    x = solver.x.numpy().astype(np.float64)
    V = solver.V.numpy().astype(np.float64)
    h = solver.h
    if solver.dim_mode == 2:
        w = V / np.maximum(x[:, 1], solver.axi_r_min)
    else:
        w = V
    N = len(x)
    i_idx = np.repeat(np.arange(N), np.diff(nstart[:N + 1]))
    xj = x[j].copy()
    xj[:, 1] = np.where(code & 1, -xj[:, 1], xj[:, 1])
    xj[:, 2] = np.where(code & 2, -xj[:, 2], xj[:, 2])
    r = x[i_idx] - xj
    rn = np.linalg.norm(r, axis=1)
    q = rn / h
    if solver.dim_mode == 0:
        alpha = 21.0 / (2.0 * np.pi * h ** 3)
    else:
        alpha = 7.0 / (np.pi * h * h)
    fac = np.where((q < 1.0) & (rn > 1e-12), -(20.0 * alpha / h) * q * (1.0 - q) ** 3 / np.maximum(rn, 1e-30), 0.0)
    g = fac[:, None] * r
    if solver.dim_mode != 0:
        g[:, 2] = 0.0
    out = np.zeros((N, 3))
    np.add.at(out, i_idx, w[j][:, None] * g)
    return h * out


def ale_e_rates(solver, shift, e, dt):
    """The ALE rates of the internal energy, (advection, upwind diffusion) per particle, for a
    prescribed shift field `shift` (numpy (N,3), the displacement of one step) and internal
    energy `e` (numpy (N,)), with the time step `dt`; one launch of the solver's stress-rate
    pass (which forms them) after build_neighbours.  The deck must have ALE history transport
    on (Shifting.aleHistory with shifting enabled).  Returns a (N,2) numpy array."""
    assert solver.ale_history, "ALE history transport must be on"
    N = solver.num_particles
    dev = solver.device
    sh = wp.array(np.asarray(shift, np.float32), dtype=wp.vec3, device=dev)
    solver.e_int.assign(np.asarray(e, np.float32))
    solver.ale_sums.zero_()
    split = wp.zeros(2 * ss.ACC_SLOTS, dtype=wp.float64, device=dev)
    wp.launch(solver.sk.stress_rate_kernel, dim=N, device=dev,
              inputs=[solver.nstart, solver.nbr, solver.x, solver.V, solver.m, solver.grad_v,
                      solver.s, solver.eps_p, solver.omega, solver.damage, sh, solver.mat_ids,
                      solver.matc, float(dt), solver.h, solver.dim_mode, solver.mmask,
                      solver.axi_r_min, 1, solver.porosity, solver.mu_max, solver.damage_t,
                      solver.dsig, solver.d_eps_rate, solver.d_jcf, solver.d_por, solver.d_hjc,
                      solver.e_int, solver.dx0, solver.pst_ale_diffusion, solver.ale_e_rate,
                      solver.ale_sums, split])
    return solver.ale_e_rate.numpy().astype(np.float64)
