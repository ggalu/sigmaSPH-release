"""
E4 figure: the aluminium sphere on the 150 MPa concrete plate (Chocron et al. 2019, as modelled
by Kim et al. 2025), full 3D model, at the two particle spacings of the article.

Each panel shows the particles of a slab |z| < dx0 through the shot line (a section of the full
3D model) at the last frame, 1.1 ms after impact, coloured by the combined damage
max(D, D_t) of the plate (D the Holmquist-Johnson-Cook damage, D_t the Grady-Kipp tensile
damage; viridis from 0 to 1); the projectile particles are drawn in grey. The runs are those of
the article, Section 7.5: decks E4_dx2_a0.1 and E4_dx1_a0.1 (the full 3D deck
08-01 at 2 mm and 1 mm with the hourglass damper amplitude alpha = 0.1), development commit
f3de091c (cpc-rc1), one NVIDIA L40 of primeline, 2026-11-12
(<runs>/E4_chocron_2026-11-12/, RUN_RECORD.md in each directory).

Usage: python figures/e4_figure.py <out.pdf> <run_dir_2mm> <run_dir_1mm>
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset


def load(run, t_want):
    nc = [f for f in glob.glob(os.path.join(run, "*_warp.nc")) if "_relaxation_" not in f][0]
    d = Dataset(nc)
    t = np.asarray(d.variables["time"][:])
    k = int(np.argmin(np.abs(t - t_want)))
    o = np.argsort(np.asarray(d.variables["id"][k]))
    X = np.asarray(d.variables["coordinates"][k])[o]
    obj = np.asarray(d.variables["object_id"][k])[o]
    D = np.asarray(d.variables["damage"][k])[o]
    if "damage_t" in d.variables:
        D = np.maximum(D, np.asarray(d.variables["damage_t"][k])[o])
    o0 = np.argsort(np.asarray(d.variables["id"][0]))
    X0 = np.asarray(d.variables["coordinates"][0])[o0]
    xp = X0[obj == 1, 0]
    dx = float(np.min(np.diff(np.unique(np.round(xp, 4)))))
    return float(t[k]), X, obj, D, dx


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    fig, axes = plt.subplots(1, len(runs), figsize=(2.6 * len(runs), 4.6), sharex=True, sharey=True)
    for ax, run, lab in zip(np.atleast_1d(axes), runs, "ab"):
        t, X, obj, D, dx = load(run, 1.103)
        slab = np.abs(X[:, 2]) < dx
        pl = slab & (obj == 1)
        pr = slab & (obj == 0)
        ax.scatter(X[pr, 0], X[pr, 1], s=0.3, c="0.6", lw=0, rasterized=True)
        sc = ax.scatter(X[pl, 0], X[pl, 1], s=0.3, c=D[pl], cmap="viridis", vmin=0, vmax=1, lw=0,
                        rasterized=True)
        ax.set_aspect("equal")
        ax.set_xlim(-40, 70); ax.set_ylim(-160, 160)
        ax.set_xlabel("x [mm]")
        ax.set_title(f"({lab}) $\\Delta x_0$ = {dx:g} mm, {1e3*(t-0.003):.0f} µs after impact", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("y [mm]")
    fig.colorbar(sc, ax=list(np.atleast_1d(axes)), label="combined damage max($D$, $D_t$)",
                 fraction=0.03, pad=0.02)
    fig.savefig(out, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
