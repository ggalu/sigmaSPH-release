#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The non-affine-speed probe u_na of the hourglass article, rebuilt for the Warp solver (CMAME
revision, Step 0 item 4 of the plan).

The submission's C1 table and Figure 3c report the root-mean-square non-affine relative speed
over the gauge band of the dogbone, which the Taichi solver measured with SOLID.measure_hourglass
(removed in a356fdae). The same quantity is formed here from the Warp solver's state: per
particle,

    u_i = sqrt( sum_j w_ij (delta v_ij . e_ij)^2 / sum_j w_ij ),
    delta v_ij = (v_j - v_i) - 1/2 (grad v_i + grad v_j)(x_j - x_i),
    w_ij = (A_j or V_j / V0) (W_ij / W(dx0)),

that is the damper's own integrand with its own kernel weights, evaluated but not applied, over
the neighbours of the same material (axis images included). The velocity gradient is the
solver's grad_v of the last step. The probe reads the state and changes nothing. Probe.sample()
returns the rms of u_i over all particles and over a band of the reference configuration,
|X - X_mid| < half_band, with X the solver's reference label x0, together with the largest u_i.
runs/run_watch.py calls it every HG_PROBE_EVERY steps when HG_PROBE_BAND (the half width of the
band, in deck units) is set, and writes <stem>_hg_probe.csv.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import warp as wp  # noqa: E402

from warp_sph.solid_step import NB_MASK, NB_SHIFT, kern_W, mir_c, mir_cm, nbr_at, qw  # noqa: E402


@wp.kernel(enable_backward=False)
def u_na_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                V: wp.array(dtype=float), G: wp.array(dtype=wp.mat33),
                mat_id: wp.array(dtype=int), h: float, V0: float, w0: float, dim_mode: int,
                mmask: int, r_min: float, u: wp.array(dtype=float)):
    i = wp.tid()
    xi = x[i]
    vi = v[i]
    Gi = G[i]
    s = float(0.0)
    sw = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if mat_id[j] == mat_id[i]:
            xj = mir_c(x[j], code)
            rv = xj - xi
            r = wp.length(rv)
            if r > 1.0e-9 and r < h:
                ev = rv / r
                d = wp.dot(mir_c(v[j], code) - vi - 0.5 * (Gi + mir_cm(G[j], code)) * rv, ev)
                w = (qw(V[j], x[j][1], dim_mode, r_min) / V0) * (kern_W(r, h, dim_mode) / w0)
                s = s + w * d * d
                sw = sw + w
        k += wp.int64(1)
    u[i] = wp.sqrt(s / wp.max(sw, 1.0e-30))


class Probe:
    def __init__(self, solver, half_band):
        self.s = solver
        self.half = float(half_band)
        self.u = wp.zeros(solver.num_particles, dtype=float, device=solver.device)

    def sample(self):
        s = self.s
        wp.launch(u_na_kernel, dim=s.num_particles, device=s.device,
                  inputs=[s.nstart, s.nbr, s.x, s.v, s.V, s.grad_v, s.mat_ids, s.h, s.hg_V0,
                          s.hg_w0, s.dim_mode, s.mmask, s.axi_r_min, self.u])
        u = self.u.numpy().astype(np.float64)
        X = s.x0.numpy().astype(np.float64)
        mid = 0.5 * (X[:, 0].min() + X[:, 0].max())
        band = np.abs(X[:, 0] - mid) < self.half
        return dict(u_rms_all=float(np.sqrt((u * u).mean())),
                    u_rms_band=float(np.sqrt((u[band] * u[band]).mean())) if band.any() else 0.0,
                    u_max_all=float(u.max()), n_band=int(band.sum()))
