#!/usr/bin/env python3
"""
E5 figure: the flash radiograph of shot 4-1291 (Piekutowski 1996, NASA CR-4707, Fig. 6, second
row, cropped from the report's page 20 at 300 dpi; a mosaic of separate exposures: the sphere
before impact, the cloud at an early time, and the cloud at a later time) above the simulated
cloud of the fine level (deck 27-01, 2,269,019 particles), mirrored about the shot line, at
7.2 and 20.3 us after contact, the times of the report's second and third radiograph.

The comparison is by eye only. The radiograph carries no scale of its own: the sphere's
diameter (9.53 mm) gives one, but with it the pre-impact sphere would lie 15.6 mm in front of
the sheet instead of the 25.6 mm that the exposure time of -3.1 us implies, so the views of the
mosaic have their own positions and magnifications and the simulation is not overlaid.

Usage: python figures/e5_figure.py <out.png>
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RAD = os.path.join(HERE, "..", "reference", "piekutowski1996_shot4-1291", "fig6_shot4-1291_radiograph.png")
RUN = os.path.join(os.environ.get("SIGMASPH_RUNS", "runs"), "E5_piekutowski_2026-11-11", "fine")
TC = 0.0433   # us, contact time of deck 27-01


def main():
    out = sys.argv[1]
    nc = [f for f in glob.glob(os.path.join(RUN, "*_warp.nc")) if "_relaxation_" not in f][0]
    d = Dataset(nc)
    t = np.asarray(d.variables["time"][:]) * 1e3 - TC
    o0 = np.argsort(np.asarray(d.variables["id"][0]))
    obj = np.asarray(d.variables["object_id"][0])[o0]
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    a = fig.add_subplot(gs[0, :])
    a.imshow(Image.open(RAD), cmap="gray"); a.axis("off")
    a.set_title("(a) flash radiograph of shot 4-1291, Piekutowski (1996), Fig. 6", fontsize=9)
    for j, (tq, xl) in enumerate(((7.2, (-30, 80)), (20.3, (-30, 160)))):
        k = int(np.argmin(np.abs(t - tq)))
        o = np.argsort(np.asarray(d.variables["id"][k]))
        X = np.asarray(d.variables["coordinates"][k])[o]
        r = np.hypot(X[:, 1], X[:, 2])
        a = fig.add_subplot(gs[1, j])
        for oid, col, lab in ((1, "0.55", "sheet"), (0, "#E69F00", "sphere")):
            m = np.flatnonzero(obj == oid)[::4]
            a.scatter(np.concatenate([X[m, 0], X[m, 0]]), np.concatenate([r[m], -r[m]]),
                      s=0.15, c=col, linewidths=0, label=lab)
        a.set_aspect("equal"); a.set_xlim(*xl); a.set_ylim(-75, 75)
        a.set_xlabel("x [mm]", fontsize=8); a.set_ylabel("r [mm]", fontsize=8); a.tick_params(labelsize=7)
        a.set_title(f"({'bc'[j]}) simulation, fine level, {t[k]:.1f} us after contact", fontsize=9)
        a.legend(fontsize=7, markerscale=20, loc="upper left")
    fig.tight_layout(); fig.savefig(out, dpi=200)


if __name__ == "__main__":
    main()
