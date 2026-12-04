#!/usr/bin/env python3
"""
Stage 5, precision: what single precision costs in the two places the plan names, measured on
the host without changing the solver.

The solver stores positions as x = x0 + u, with x0 and u in float32 (deck key
Solver.displacementPositions accepts only true, development commit f3de091c), and forms its energy sums on the device in float64. Neither can be
switched, so the plan's comparison "x0 + u against plain x" and "single against double" is made
by an emulation of the representation, on states taken from the article's runs:

(1) Positions. For a reference state in float64 (x0 on the lattice, u a displacement field), the
    relative displacement of neighbouring particles, u_j - u_i, is what the velocity gradient
    and the strain see. It is formed three ways: in float64 (the reference); from plain float32
    positions, float32(x0 + u)_j - float32(x0 + u)_i; and from float32 u, float32(u_j) -
    float32(u_i). The error of each against the reference, relative to the rms of the reference,
    is reported for three cases:
      a. the E2 cantilever (lattice of 10 particles across the depth, x up to 1 m) in its first
         bending mode with a tip amplitude of 5 mm (the run's amplitude);
      b. the same lattice with a plane elastic wave of strain amplitude 1e-6 (a small-strain
         wave such as the beam's own stress waves);
      c. a body far from the origin: the E5 sheet (coordinates up to 40 mm, spacing 0.097 mm)
         with a uniform strain of 1e-4.
    The neighbour pairs are the lattice neighbours at one spacing along x.
(2) Energy. The kinetic energy sum 1/2 sum m v^2 over the fine E5 state (2,269,019 particles,
    the frame at 20 us after contact), in float64, and in float32 summed sequentially (the worst
    case of a single accumulator) and pairwise (numpy's float32 sum), relative to the float64
    value. The masses are taken as equal, because the frame does not hold them; this measures
    the summation, not the physics.

Usage: python perf/precision_check.py
"""
import glob
import os
import json
import math

import numpy as np
from netCDF4 import Dataset

F32, F64 = np.float32, np.float64


def lattice(nx, ny, nz, dx, x0=(0.0, 0.0, 0.0)):
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    X = np.stack([(i + 0.5) * dx + x0[0], (j + 0.5) * dx + x0[1], (k + 0.5) * dx + x0[2]], -1)
    return X.reshape(-1, 3).astype(F64), (nx, ny, nz)


def pair_errors(X0, U, shape):
    nx, ny, nz = shape
    a = np.arange(len(X0)).reshape(shape)
    i, j = a[:-1].ravel(), a[1:].ravel()          # neighbours along x
    ref = U[j] - U[i]
    xf = (X0 + U).astype(F32)
    plain = (xf[j].astype(F64) - xf[i].astype(F64)) - (X0[j] - X0[i])
    uf = U.astype(F32)
    split = uf[j].astype(F64) - uf[i].astype(F64)
    rms = np.sqrt(np.mean(ref ** 2))
    e = lambda v: float(np.sqrt(np.mean((v - ref) ** 2)) / rms)
    return {"rms_ref_m": float(rms), "plain_x_rel_err": e(plain), "x0_plus_u_rel_err": e(split)}


def main():
    out = {}
    b = 1.875104068711961
    sig = (math.cosh(b) + math.cos(b)) / (math.sinh(b) + math.sin(b))
    phi = lambda s: np.cosh(b * s) - np.cos(b * s) - sig * (np.sinh(b * s) - np.sin(b * s))
    X0, sh = lattice(100, 10, 10, 0.01, (0.0, -0.05, -0.05))
    U = np.zeros_like(X0); U[:, 1] = 0.005 * phi(X0[:, 0]) / phi(1.0)
    out["a_beam_mode_5mm"] = pair_errors(X0, U, sh)
    U = np.zeros_like(X0); U[:, 0] = 1e-6 / (2 * math.pi / 0.5) * np.sin(2 * math.pi * X0[:, 0] / 0.5)
    out["b_beam_wave_strain_1e-6"] = pair_errors(X0, U, sh)
    X0, sh = lattice(16, 400, 40, 0.0968, (0.0, 0.0, 0.0))
    U = 1e-4 * (X0 - X0.mean(0))
    out["c_sheet_strain_1e-4"] = pair_errors(X0, U, sh)
    nc = [f for f in glob.glob(os.path.join(os.environ.get("SIGMASPH_RUNS", "runs"), "E5_piekutowski_2026-11-11", "fine", "*_warp.nc"))][0]
    d = Dataset(nc)
    t = np.asarray(d.variables["time"][:]) * 1e3
    k = int(np.argmin(np.abs(t - 20.0)))
    v = np.asarray(d.variables["velocities"][k]).astype(F32)
    e = 0.5 * (v * v).sum(1)
    e64 = float(np.sum(e.astype(F64)))
    seq = F32(0.0)
    for c in np.array_split(e, 1):
        seq = np.add.accumulate(c, dtype=F32)[-1]
    out["energy_sum"] = {"particles": int(len(e)), "frame_time_us": float(t[k]),
                         "float32_sequential_rel_err": float(abs(float(seq) - e64) / e64),
                         "float32_pairwise_rel_err": float(abs(float(np.sum(e, dtype=F32)) - e64) / e64)}
    print(json.dumps(out, indent=1))
    json.dump(out, open("precision_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
