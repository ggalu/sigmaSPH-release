#!/usr/bin/env python3
"""
E5: the debris cloud of Piekutowski's shot 4-1291 (9.53 mm 2017-T4 sphere, 6.71 km/s, 1.549 mm
6061-T6 sheet), measured in the simulation at the points the report measures where these can be
defined without judgement, and compared with the report (NASA CR-4707, Tables 3, 4 and 9;
paper/reference/piekutowski1996_shot4-1291/).

Definitions in the quarter model (x along the shot line, front face of the sheet at x = 0,
r = sqrt(y^2 + z^2), times after contact):
- point 1, the leading edge of the cloud on the axis: the largest x of all particles with
  r < 1 mm (the report measures the front of the front element on the cloud's centre line);
- point 4, the rear of the spall shell on the axis: the 2nd percentile of x of the projectile
  particles with r < 3 mm (a percentile, because single particles travel far up-range);
- the spall-shell arc: in the rear hemisphere of the projectile material about its centre of mass,
  the 95th percentile of the distance of the projectile particles from that centre is taken in
  each 5-degree bin of polar angle (from 100 to 180 degrees from the shot direction; bins with at
  least 20 particles), and a circle with its centre on the axis is fitted to these
  points by least squares; its radius is the shell radius and its centre the arc centre;
- the hole in the sheet: the 1st percentile of r of the sheet particles that are still within
  2 mm of their initial position (the rim of the hole that remains in the sheet), in the last
  frame; this is a model quantity at 28.8 us, while the report measures the hole after the test.
Point 4 and the arc use only projectile particles beyond the sheet (x > 5 mm): material that
travels up-range through the hole is not part of the cloud that the radiographs measure.
Velocities are slopes of a straight line fitted to a position against time over the frames from
7.2 to 28.8 us (the report's radiograph times), and are normalized by V0 = 6.71 km/s.
The report's points 2, 3 and 7-8 (the boundaries of the front and the centre element) depend on a
reading of the radiograph's structure; they are not measured here.

Usage: python figures/e5_debris.py <out.pdf> <run_dir>...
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
V0 = 6.71                      # km/s = mm/us
IN = 25.4
REF = {"V1": 0.939, "V4": 0.596, "Vr": 0.283, "Vctr": 0.873,
       "x1_t3": 5.02 * IN, "x4_t3": 2.98 * IN, "xc_t3": 4.64 * IN, "R_t3": 1.67 * IN,
       "hole_d": 0.652 * IN, "t3": 20.3, "times": [7.2, 20.3, 28.8]}


def arc_fit(x, r, xc):
    ang = np.degrees(np.arctan2(r, x - xc))
    pts = []
    for a0 in np.arange(100.0, 180.0, 5.0):
        m = (ang >= a0) & (ang < a0 + 5.0)
        if m.sum() >= 20:
            # the 95th percentile of the distance in the bin, so that single stray particles do
            # not set the envelope
            dd = np.hypot(x[m] - xc, r[m])
            q = np.percentile(dd, 95.0)
            a = np.radians(a0 + 2.5)
            pts.append((xc + q * np.cos(a), q * np.sin(a)))
    if len(pts) < 4:
        return np.nan, np.nan
    p = np.array(pts)
    A = np.column_stack([2 * p[:, 0], np.ones(len(p))])
    b = p[:, 0] ** 2 + p[:, 1] ** 2
    (c, k), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(c), float(np.sqrt(max(k + c * c, 0.0)))


def analyse(run):
    nc = [f for f in glob.glob(os.path.join(run, "*_warp.nc")) if "_relaxation_" not in f][0]
    deck = [l for l in open(glob.glob(os.path.join(run, "*.json"))[0]) if "contact is at t =" in l][0]
    tc = float(deck.split("contact is at t =")[1].split("us")[0])
    d = Dataset(nc)
    t = np.asarray(d.variables["time"][:]) * 1e3 - tc
    o0 = np.argsort(np.asarray(d.variables["id"][0]))
    obj = np.asarray(d.variables["object_id"][0])[o0]
    X0 = np.asarray(d.variables["coordinates"][0])[o0]
    proj = obj == 0
    rows = []
    for k in range(len(t)):
        if t[k] < 5.0:
            continue
        o = np.argsort(np.asarray(d.variables["id"][k]))
        X = np.asarray(d.variables["coordinates"][k])[o]
        r = np.hypot(X[:, 1], X[:, 2])
        ax = r < 1.0
        x1 = X[ax, 0].max()
        down = X[:, 0] > 5.0               # beyond the sheet: the cloud the radiographs show
        near = proj & down & (r < 3.0)
        x4 = np.percentile(X[near, 0], 2.0) if near.sum() >= 20 else np.nan
        pd = proj & down
        xcm = X[pd, 0].mean()
        c, R = arc_fit(X[pd, 0], r[pd], xcm)
        rows.append((t[k], x1, x4, c, R, xcm))
    rows = np.array(rows)
    tt = rows[:, 0]
    sel = (tt >= 7.2 - 0.3) & (tt <= 28.8 + 0.3)
    slope = lambda col: float(np.polyfit(tt[sel], rows[sel, col], 1)[0])
    at = lambda col, tq: float(np.interp(tq, tt, rows[:, col]))
    o = np.argsort(np.asarray(d.variables["id"][len(t) - 1]))
    X = np.asarray(d.variables["coordinates"][len(t) - 1])[o]
    sheet = obj == 1
    stay = sheet & (np.linalg.norm(X - X0, axis=1) < 2.0)
    hole_r = float(np.percentile(np.hypot(X[stay, 1], X[stay, 2]), 1.0))
    res = {"run": run, "particles": int(len(obj)), "contact_us": tc, "t_last_us": float(t[-1]),
           "V1": slope(1) / V0, "V4": slope(2) / V0, "Vctr": slope(3) / V0, "Vr": slope(4) / V0,
           "Vcm_projectile": slope(5) / V0,
           "x1_t3_mm": at(1, 20.3), "x4_t3_mm": at(2, 20.3), "xc_t3_mm": at(3, 20.3), "R_t3_mm": at(4, 20.3),
           "hole_d_mm": 2.0 * hole_r}
    return rows, res, d, o0, obj


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    allres = []
    fig, axs = plt.subplots(len(runs), 3, figsize=(12, 3.2 * len(runs)), squeeze=False)
    for i, run in enumerate(runs):
        rows, res, d, o0, obj = analyse(run)
        allres.append(res)
        t = np.asarray(d.variables["time"][:]) * 1e3 - res["contact_us"]
        for j, tq in enumerate(REF["times"]):
            k = int(np.argmin(np.abs(t - tq)))
            o = np.argsort(np.asarray(d.variables["id"][k]))
            X = np.asarray(d.variables["coordinates"][k])[o]
            r = np.hypot(X[:, 1], X[:, 2])
            a = axs[i, j]
            step = max(1, len(X) // 150000)
            for oid, col, lab in ((1, "#56B4E9", "sheet"), (0, "#E69F00", "sphere")):
                m = np.flatnonzero(obj == oid)[::step]
                a.scatter(X[m, 0], r[m], s=0.2, c=col, linewidths=0, label=lab)
            if abs(tq - REF["t3"]) < 0.01:
                a.axvline(REF["x1_t3"], color="k", ls="--", lw=0.8)
                a.axvline(REF["x4_t3"], color="k", ls="--", lw=0.8)
                th = np.linspace(np.pi / 2, np.pi, 50)
                a.plot(REF["xc_t3"] + REF["R_t3"] * np.cos(th), REF["R_t3"] * np.sin(th), "k--", lw=0.8)
            a.set_aspect("equal"); a.set_xlim(-20, 200); a.set_ylim(0, 80)
            a.set_title(f"{os.path.basename(run)}, t = {t[k]:.1f} us after contact", fontsize=8)
            a.set_xlabel("x [mm]", fontsize=8); a.set_ylabel("r [mm]", fontsize=8); a.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=200)
    print(json.dumps(allres, indent=1))
    with open(os.path.splitext(out)[0] + "_data.json", "w") as f:
        json.dump({"reference": REF, "runs": allres,
                   "records": {r["run"]: open(os.path.join(r["run"], "RUN_RECORD.md")).read() for r in allres}}, f, indent=1)


if __name__ == "__main__":
    main()
