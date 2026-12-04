#!/usr/bin/env python3
"""
E1: force-displacement curves of the graded axisymmetric tensile bar, (a) the CFL series at
N = 15, (b) and (c) the ablation of one stabilisation mechanism at a time at N = 15 and N = 30,
each against the LS-DYNA solution at h = 0.05 mm (black dashed).

The grip force is F_axial_avg of each run's <stem>_constraints.csv (the mean of the two grips'
axial reactions, kN) against the grip separation u_rel_mag (mm), averaged over one elastic
transit of the bar, 0.007 ms, as tools/dogbone_convergence.py does. The runs, their commit, GPU
and date are in the RUN_RECORD.md of each directory under
<runs>/E1_*_2026-11-11/ (development commit f3de091c, NVIDIA L40).

Usage: python figures/e1_ablation.py <out.pdf>
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]
RUNS = os.environ.get("SIGMASPH_RUNS", "runs")   # the directory that holds the run directories
LSD = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), "data", "lsdyna", "results", "h0.05_nip1.csv")


def curve(path, smooth=0.007):
    d = np.genfromtxt(path, delimiter=",", names=True)
    t, u, f = d["time"], d["u_rel_mag"], d["F_axial_avg"]
    dt = np.median(np.diff(t))
    w = max(1, int(round(smooth / dt)))
    fs = np.convolve(f, np.ones(w) / w, mode="same")
    return u, fs


def run_csv(rel):
    return glob.glob(os.path.join(RUNS, rel, "*_constraints.csv"))[0]


def main():
    out = sys.argv[1]
    lu, lf = curve(LSD)
    panels = [
        ("(a) CFL series, N = 15", [("CFL 0.1", "E1_variants_2026-11-11/N15_cfl0.1"),
                                     ("CFL 0.2", "E1_variants_2026-11-11/N15_cfl0.2"),
                                     ("CFL 0.3 (deck)", "E1_convergence_2026-11-11/N15"),
                                     ("CFL 0.4", "E1_variants_2026-11-11/N15_cfl0.4")]),
        ("(b) ablation, N = 15", [("all mechanisms", "E1_convergence_2026-11-11/N15"),
                                   ("no particle shifting", "E1_variants_2026-11-11/N15_noshift"),
                                   ("no hourglass damper", "E1_variants_2026-11-11/N15_nohourglass"),
                                   (r"no $\delta$-SPH diffusion", "E1_variants_2026-11-11/N15_nodiffusion"),
                                   ("no initial relaxation", "E1_variants_2026-11-11/N15_norelax")]),
        ("(c) ablation, N = 30", [("all mechanisms", "E1_convergence_2026-11-11/N30"),
                                   ("no particle shifting", "E1_variants_2026-11-11/N30_noshift"),
                                   ("no hourglass damper", "E1_variants_2026-11-11/N30_nohourglass"),
                                   (r"no $\delta$-SPH diffusion", "E1_variants_2026-11-11/N30_nodiffusion"),
                                   ("no initial relaxation", "E1_variants_2026-11-11/N30_norelax")])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for a, (title, runs) in zip(ax, panels):
        a.plot(lu, lf, "k--", lw=1.2, label="LS-DYNA, h = 0.05 mm")
        for k, (lab, rel) in enumerate(runs):
            u, f = curve(run_csv(rel))
            a.plot(u, f, color=C[k], lw=1.0, label=lab)
        a.set_title(title, fontsize=10); a.set_xlabel("grip separation u [mm]")
        a.set_xlim(0, 10); a.set_ylim(0, 22); a.legend(fontsize=7)
    ax[0].set_ylabel("grip force F [kN]")
    fig.tight_layout(); fig.savefig(out)


if __name__ == "__main__":
    main()
