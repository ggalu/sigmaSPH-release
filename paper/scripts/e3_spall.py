#!/usr/bin/env python3
"""
E3: the tantalum plate struck at 5 km/s (Qamar et al. 2025), at three particle spacings.

What is measured, and how:
- The axial velocity of the rear free surface on the axis: the mean x velocity of the target
  particles that start in the last layer of the plate (the largest initial x of the target, 50 mm - dx0/2... within half a spacing) within 1 mm of
  the axis, in every NetCDF frame (a frame every 0.2 us). The probe has the same physical size
  at every spacing. Qamar et al. call their trace (Fig. 3b) "velocity at the center of target";
  its rise at 10 us fits the arrival of the shock at the rear face of the 50 mm plate, not at its
  mid-plane, so the rear face on the axis is taken as the comparable point. That reading is an
  inference from the arrival time, not a statement of the source.
- The spall: in the last frame (40 us), the target particles with damage D > 0.5 that start in
  the rear part of the plate (initial x > 35 mm, r < 20 mm), counted and weighted by their ring
  volume (the axisymmetric particle's volume per radian times 2 pi, from its initial radius);
  the initial axial positions of the damaged particles within 2 mm of the axis (where the spall
  plane crosses the axis); and the position of the rear face on the axis at 40 us.

The reference curve is the vector extraction of Qamar et al. Fig. 3b
(paper/reference/qamar2025_fig3b/qamar2025_fig3b.csv), drawn as a black dashed line; it is an
ALE3D result, not a measurement.

Usage: python figures/e3_spall.py <out.pdf> <run_dir>...   (each run dir holds one *_warp.nc)
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

C = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "reference", "qamar2025_fig3b", "qamar2025_fig3b.csv")


def analyse(run):
    nc = glob.glob(os.path.join(run, "*_warp.nc"))[0]
    deck = glob.glob(os.path.join(run, "*.json"))[0]
    dx = 2.0 * float([l for l in open(deck) if '"particleRadius"' in l][0].split(":")[1].split(",")[0])
    d = Dataset(nc)
    t = np.asarray(d.variables["time"][:]) * 1e3            # ms -> us
    ids0 = np.asarray(d.variables["id"][0])
    o0 = np.argsort(ids0)
    X0 = np.asarray(d.variables["coordinates"][0])[o0]
    obj = np.asarray(d.variables["object_id"][0])[o0]
    tgt = obj == 1
    xr = X0[tgt, 0].max()
    probe = tgt & (X0[:, 0] > xr - 0.5 * dx) & (X0[:, 1] < 1.0)
    v = np.empty(len(t))
    for k in range(len(t)):
        o = np.argsort(np.asarray(d.variables["id"][k]))
        v[k] = np.asarray(d.variables["velocities"][k])[o][probe, 0].mean()
    v *= 1e-3                                                # m/s -> km/s
    o = np.argsort(np.asarray(d.variables["id"][-1]))
    D = np.asarray(d.variables["damage"][-1])[o]
    X = np.asarray(d.variables["coordinates"][-1])[o]
    rear = tgt & (X0[:, 0] > 35.0) & (X0[:, 1] < 20.0)
    dmg = rear & (D > 0.5)
    ring = 2.0 * np.pi * np.maximum(X0[:, 1], 0.5 * dx) * dx * dx      # mm^3
    axis_dmg = dmg & (X0[:, 1] < 2.0)
    face = probe
    late = t > 20.0
    i = int(np.argmax(v))
    onset = t[np.argmax(v > 0.05)]
    res = {"run": run, "dx0_mm": dx, "particles": int(len(X0)), "probe_particles": int(probe.sum()),
           "onset_us": float(onset), "peak_kms": float(v[i]), "t_peak_us": float(t[i]),
           "mean_after_20us_kms": float(v[late].mean()), "min_after_20us": float(v[late].min()),
           "max_after_20us": float(v[late].max()), "v_end_kms": float(v[-1]),
           "damaged_rear_particles": int(dmg.sum()), "damaged_rear_volume_mm3": float(ring[dmg].sum()),
           "spall_on_axis_x0_range_mm": [float(X0[axis_dmg, 0].min()), float(X0[axis_dmg, 0].max())]
           if axis_dmg.any() else None,
           "rear_face_on_axis_at_end_mm": float(X[face, 0].mean())}
    return t, v, res


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    ref = np.loadtxt(REF, delimiter=",", skiprows=4)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(ref[:, 0], ref[:, 1], "k--", label="Qamar et al. (2025), ALE3D")
    allres = []
    for k, run in enumerate(runs):
        t, v, r = analyse(run)
        allres.append(r)
        ax.plot(t, v, color=C[k], label=f"SPH, dx0 = {r['dx0_mm']:g} mm")
    ax.set_xlabel(r"t [$\mu$s]"); ax.set_ylabel("axial velocity [km/s]")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out)
    print(json.dumps(allres, indent=1))
    with open(os.path.splitext(out)[0] + "_data.json", "w") as f:
        json.dump({"runs": allres,
                   "records": {r["run"]: open(os.path.join(r["run"], "RUN_RECORD.md")).read() for r in allres}},
                  f, indent=1)


if __name__ == "__main__":
    main()
