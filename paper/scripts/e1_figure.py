#!/usr/bin/env python3
"""
E1, the main figure of the graded axisymmetric tensile bar:
(a) the four particle sets (N = 8, 15, 30, 60 elements across the gauge radius), each particle
    at its laid position and coloured by its spacing sqrt(A_i), on one shared scale;
(b) the grip force against the grip separation at the four levels, averaged over one elastic
    transit (0.007 ms), with the LS-DYNA solution at h = 0.05 mm as a black dashed line;
(c) the particle states of the N = 30 runs with all mechanisms, without particle shifting and
    without the delta-SPH diffusion, coloured by the equivalent plastic strain (viridis, one
    shared scale), in the NetCDF frame whose grip separation is closest to U_SHOW.

Data: the particle files of data/particles/ (made by preprocessor/make_dogbone_axi_mesh.py and
mesh_to_particles_2d.py) and the runs under <runs>/E1_*_2026-11-11/, whose
RUN_RECORD.md files give the commit (f3de091c), the GPU (NVIDIA L40) and the date.

Usage: python figures/e1_figure.py <out.pdf>
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

C = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]
RUNS = os.environ.get("SIGMASPH_RUNS", "runs")   # the directory that holds the run directories
PART = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), "data", "particles")
LSD = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), "data", "lsdyna", "results", "h0.05_nip1.csv")
U_SHOW = 5.0
LEVELS = [("N = 8", "particles_dogbone_axi_graded_r8.nc", "E1_convergence_2026-11-11/N08"),
          ("N = 15", "particles_dogbone_axi_graded.nc", "E1_convergence_2026-11-11/N15"),
          ("N = 30", "particles_dogbone_axi_graded_r30.nc", "E1_convergence_2026-11-11/N30"),
          ("N = 60", "particles_dogbone_axi_graded_r60.nc", "E1_convergence_2026-11-11/N60")]
STATES = [("all mechanisms", "E1_convergence_2026-11-11/N30"),
          ("no particle shifting", "E1_variants_2026-11-11/N30_noshift"),
          (r"no $\delta$-SPH diffusion", "E1_variants_2026-11-11/N30_nodiffusion")]


def curve(path, smooth=0.007):
    d = np.genfromtxt(path, delimiter=",", names=True)
    # a run with an initial relaxation writes rows before t = 0; keep those after the last
    # decrease of time, so that time increases
    back = np.flatnonzero(np.diff(d["time"]) < 0)
    if len(back):
        d = d[back[-1] + 1:]
    w = max(1, int(round(smooth / np.median(np.diff(d["time"])))))
    return d["time"], d["u_rel_mag"], np.convolve(d["F_axial_avg"], np.ones(w) / w, mode="same")


def main():
    out = sys.argv[1]
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.15])
    # (a) the meshes
    sizes = []
    for _, f, _ in LEVELS:
        p = Dataset(os.path.join(PART, f))
        sizes.append(np.sqrt(np.asarray(p.variables["area"][:])))
    vmin, vmax = min(s.min() for s in sizes), max(s.max() for s in sizes)
    for k, (lab, f, _) in enumerate(LEVELS):
        p = Dataset(os.path.join(PART, f))
        x = np.asarray(p.variables["position"][:])
        a = fig.add_subplot(gs[k // 2, k % 2])
        sc = a.scatter(x[:, 0], x[:, 1], c=sizes[k], s=min(6.0, 2500.0 / len(x)),
                       cmap="viridis", vmin=vmin, vmax=vmax, linewidths=0)
        a.set_aspect("equal"); a.set_title(f"(a) {lab}, {len(x)} particles", fontsize=9)
        a.set_xlabel("x [mm]", fontsize=8); a.set_ylabel("r [mm]", fontsize=8); a.tick_params(labelsize=7)
    cb = fig.colorbar(sc, ax=fig.axes[:4], shrink=0.7, pad=0.01)
    cb.set_label(r"particle spacing $\sqrt{A_i}$ [mm]", fontsize=8)
    # (b) force-displacement
    a = fig.add_subplot(gs[0:2, 2])
    _, lu, lf = curve(LSD)
    a.plot(lu, lf, "k--", lw=1.2, label="LS-DYNA, h = 0.05 mm")
    for k, (lab, _, rel) in enumerate(LEVELS):
        _, u, f = curve(glob.glob(os.path.join(RUNS, rel, "*_constraints.csv"))[0])
        a.plot(u, f, color=C[k], lw=1.0, label=lab)
    a.set_xlim(0, 10); a.set_ylim(0, 22); a.set_xlabel("grip separation u [mm]"); a.set_ylabel("grip force F [kN]")
    a.set_title("(b) four levels", fontsize=9); a.legend(fontsize=8)
    # (c) particle states
    frames = []
    for lab, rel in STATES:
        run = os.path.join(RUNS, rel)
        t, u, _ = curve(glob.glob(os.path.join(run, "*_constraints.csv"))[0])
        d = Dataset([f for f in glob.glob(os.path.join(run, "*_warp.nc")) if "_relaxation_" not in f][0])
        tf = np.asarray(d.variables["time"][:])
        uf = np.interp(tf, t, u)
        k = int(np.argmin(np.abs(uf - U_SHOW)))
        frames.append((lab, np.asarray(d.variables["coordinates"][k]), np.asarray(d.variables["eps_plastic"][k]), uf[k]))
    emax = max(np.percentile(e, 99.5) for _, _, e, _ in frames)
    for k, (lab, x, e, u) in enumerate(frames):
        a = fig.add_subplot(gs[2, k])
        sc = a.scatter(x[:, 0], x[:, 1], c=e, s=0.3, cmap="viridis", vmin=0, vmax=emax, linewidths=0)
        a.set_aspect("equal"); a.set_xlim(-14, 14); a.set_ylim(0, 5.5)
        a.set_title(f"(c) N = 30, {lab}, u = {u:.2f} mm", fontsize=9)
        a.set_xlabel("x [mm]", fontsize=8); a.set_ylabel("r [mm]", fontsize=8); a.tick_params(labelsize=7)
    cb = fig.colorbar(sc, ax=fig.axes[-3:], shrink=0.8, pad=0.01, orientation="vertical")
    cb.set_label("equivalent plastic strain", fontsize=8)
    fig.savefig(out, bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main()
