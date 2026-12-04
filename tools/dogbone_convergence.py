#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resolution study of the axisymmetric dogbone's force-displacement curve.

The question this tool answers is which features of the curve that
`data/scenes/02-*_tensile_axi_dogbone*.json` records are converged with the particle spacing
dx0, and at what rate.  Each deck of the study is the same specimen, material, failure
card and grip history at a different dx0 (0.4, 0.2, 0.1, 0.05 mm by default), and each
run writes `<scene>_constraints.csv` with the grip reaction force and the grip
displacement every step.  The force is `F_axial_avg`, the mean of the two grips' axial
reactions with the sign of the left one flipped, in kN (GPa mm^2); the displacement is
`u_rel_mag`, the relative displacement of the two grips, in mm.

**The grip force rings.**  The raw curve oscillates about its mean with an amplitude
of ~1 kN and a period of about one elastic transit of the 40 mm bar, L/c_p = 0.007 ms,
and at first yield it overshoots sigma_y0 A0 = 8.77 kN to ~11.5 kN (dx0 = 0.2 mm, no
failure card, 2026-09-25 run).  A yield force read off the raw curve would measure
that overshoot.  So K and both yield forces are read off the curve averaged over one
transit time (`--smooth-time`, a moving average in time), and the raw first maximum,
the overshoot itself, is reported separately as F_y overshoot.

What is extracted from each curve, and why that is the instrument:

- **K**, the elastic slope, a least-squares line over 0.15 F_y0 < F < 0.6 F_y0 with
  F_y0 = sigma_y0 A0 the analytic yield load.  It includes the compliance of the heads
  and fillets, so it is a structural stiffness, not E A0 / L -- the same on every level.
- **F_y (offset)**, the initial yield force by the offset rule: the first crossing of
  the curve below the elastic line shifted by delta = 0.002 L_g (L_g the gauge length),
  the structural analogue of a 0.2% proof stress.  **F_y (departure)** is the first
  point above 0.5 F_y0 at which the curve falls 2% below the elastic line.  Both are
  compared with F_y0 = 8.765 kN (A = 0.31 GPa, r0 = 3 mm).
- **F_max** and **u(F_max)**: the maximum load and the displacement it is reached at.
  F_max is flat at its top, so u(F_max) is the least precise of the pre-peak numbers.
- **u_sep**: the first displacement after the peak at which the RAW F has fallen below
  0.1 F_max -- the separation of the specimen.  Raw, because after separation the two
  halves ring with spikes of up to half F_max, whose average would place it late.  NaN
  if the run ends before it.
- **W**, the work to separation, the integral of F du up to u_sep (or the end).

Every difference is reported next to the **noise floor** of that level: the standard
deviation of F about its transit-time average on the plastic branch before the peak,
which is the ringing of the grip force.  A difference between two levels
that is smaller than that is not evidence of anything.

With three or more levels, the three finest give the observed order of convergence
p = ln(|f3 - f2| / |f2 - f1|) / ln 2 (f1 the finest, refinement ratio 2; with unequal
ratios, as on the graded meshes, the generalised form of `order`), the
Richardson extrapolant f1 + (f1 - f2) / (2^p - 1), and Roache's grid convergence index
GCI = 1.25 |f1 - f2| / |f1| / (2^p - 1).  p is only meaningful when the differences
shrink monotonically; where they do not, the tool says so rather than printing a
number.  For the curve as a whole, the relative L2 distance between successive levels
on a common displacement grid, split at the finest level's u(F_max) into a pre-peak
and a post-peak part.

**The laid section is not the same on every level.**  Ring centres sit at
(k + 1/2) dx0, and a ring is kept when its centre is inside the profile, so the laid
gauge radius is the last centre plus dx0/2: 3.0 mm at dx0 = 0.2, 0.1, 0.05 mm, but
3.2 mm at dx0 = 0.4 mm, where the ring centred on r = 3.0 is kept -- 13.8% more
cross-section.  `--laid-radius DX=R` states it per level (measure it from the first
NetCDF frame), and every force metric is then also reported normalised to the nominal
section, F (r0 / r_laid)^2, which is the instrument for comparing the constitutive
response across levels; the raw numbers are what the deck actually does.

What this does NOT establish: agreement with an experiment (the material constants are
literature values, not a calibration), or seed-independence (there is no randomness in
the model, but each level is a single run).

Usage:
    python3 tools/dogbone_convergence.py                       # the four default CSVs
    python3 tools/dogbone_convergence.py --run 0.4=a.csv --run 0.2=b.csv ...
    python3 tools/dogbone_convergence.py --out study.png --json study.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_force_displacement import load_data  # noqa: E402

# The constraint files of the four-level study with the damage card.  The decks that
# write them other than 02-00_tensile_axi_dogbone.json (_dx0.4, _dx0.1, _dx0.05) are on the
# master branch, not on warp; there, pass the runs with --run DX=CSV.
DEFAULT_RUNS = [
    (0.4, "tensile_axi_dogbone_dx0.4_constraints.csv"),
    (0.2, "02-00_tensile_axi_dogbone_constraints.csv"),
    (0.1, "tensile_axi_dogbone_dx0.1_constraints.csv"),
    (0.05, "tensile_axi_dogbone_dx0.05_constraints.csv"),
]
METRICS = [("K", "K [kN/mm]"), ("F_y_overshoot", "F_y overshoot (raw) [kN]"),
           ("F_y_offset", "F_y offset [kN]"),
           ("F_y_departure", "F_y departure [kN]"), ("F_max", "F_max [kN]"),
           ("u_Fmax", "u(F_max) [mm]"), ("u_sep", "u_sep [mm]"), ("W", "W [J]")]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--run", action="append", default=None, metavar="DX=CSV",
                    help="one level: its dx0 [mm] and its constraints CSV; repeatable")
    ap.add_argument("--sigma-y", type=float, default=0.310, help="A [GPa]")
    ap.add_argument("--radius", type=float, default=3.0, help="gauge radius [mm]")
    ap.add_argument("--gauge-length", type=float, default=20.0, help="L_g [mm]")
    ap.add_argument("--laid-radius", action="append", default=None, metavar="DX=R",
                    help="laid gauge radius [mm] of one level, if not the nominal one")
    ap.add_argument("--smooth-time", type=float, default=0.007,
                    help="averaging window [ms], one elastic transit of the bar")
    ap.add_argument("--out", default="tensile_axi_dogbone_convergence.png")
    ap.add_argument("--json", default=None, help="write the metrics here as JSON")
    return ap.parse_args()


def curve(csv_path, smooth_time):
    """(u, F, F_s) with u strictly increasing -- the grip displacement is a smoothstep
    ramp, monotone after the first step, so only the leading zeros need dropping -- and
    F_s the force averaged over `smooth_time`.  dt is near-constant within a run, so
    the window is a fixed number of samples."""
    _, t = load_data(csv_path)
    time, u, F = t["time"], t["u_rel_mag"], t["F_axial_avg"]
    keep = np.concatenate([[True], np.diff(u) > 0.0])
    time, u, F = time[keep], u[keep], F[keep]
    n = max(1, int(round(smooth_time / np.median(np.diff(time)))))
    return u, F, running_mean(F, n)


def running_mean(y, n):
    """Centred moving average; the ends average over what exists rather than over
    zero padding, which would drag the first transit toward zero."""
    k = np.ones(n)
    return np.convolve(y, k, mode="same") / np.convolve(np.ones_like(y), k, mode="same")


def metrics(u, F_raw, F, F_y0, L_g):
    """Everything but the overshoot, u_sep and W is read off the averaged F."""
    out = {}
    i_first_high = int(np.argmax(F_raw > 0.6 * F_y0))
    j = i_first_high + int(np.argmax(np.diff(F_raw[i_first_high:]) < 0.0))
    out["F_y_overshoot"] = float(F_raw[j])
    el = (F > 0.15 * F_y0) & (F < 0.6 * F_y0)
    i_first_high = int(np.argmax(F > 0.6 * F_y0))
    el[i_first_high:] = False          # the elastic rise only, not a post-peak pass
    K, b = np.polyfit(u[el], F[el], 1)
    out["K"] = K
    line_off = K * (u - 0.002 * L_g) + b
    above = u > 0.002 * L_g
    cross = np.where(above & (F < line_off))[0]
    out["F_y_offset"] = float(F[cross[0]]) if len(cross) else math.nan
    dep = np.where((F > 0.5 * F_y0) & (F < 0.98 * (K * u + b)))[0]
    out["F_y_departure"] = float(F[dep[0]]) if len(dep) else math.nan
    i_max = int(np.argmax(F))
    out["F_max"] = float(F[i_max])
    out["u_Fmax"] = float(u[i_max])
    # The raw force: after separation the broken halves ring and the average of those
    # spikes would put the separation later than the first drop, where it is.
    after = np.where((np.arange(len(F)) > i_max) & (F_raw < 0.1 * F[i_max]))[0]
    i_sep = after[0] if len(after) else len(F) - 1
    out["u_sep"] = float(u[i_sep]) if len(after) else math.nan
    # kN mm = J; the raw force, since averaging does not change an integral
    out["W"] = float(np.trapezoid(F_raw[:i_sep + 1], u[:i_sep + 1]))
    plast = (u > 0.3 * u[i_max]) & (u < 0.9 * u[i_max])
    out["noise"] = float(np.std((F_raw - F)[plast])) if plast.sum() > 20 else math.nan
    return out


def order(vals, dxs=None):
    """Observed order, Richardson extrapolant and GCI from the three finest levels,
    vals ordered coarse -> fine, dxs their spacings (refinement ratio 2 if not given).
    With unequal ratios r21 = dx2/dx1 and r32 = dx3/dx2, p solves
    p ln r21 = |ln|e32/e21| + ln((r21^p - s)/(r32^p - s))|, s = sign(e32/e21), by fixed-point
    iteration (Celik et al., J. Fluids Eng. 130, 078001, 2008), which is the formula with
    ln 2 when both ratios are 2.  None where the differences are not monotone."""
    if len(vals) < 3 or any(not np.isfinite(v) for v in vals[-3:]):
        return "n/a"
    f3, f2, f1 = vals[-3:]
    r32, r21 = (2.0, 2.0) if dxs is None else (dxs[-3] / dxs[-2], dxs[-2] / dxs[-1])
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0.0 or e32 == 0.0 or np.sign(e32) != np.sign(e21) or abs(e21) >= abs(e32):
        return "not monotone"
    p = math.log(abs(e32) / abs(e21)) / math.log(r21)
    for _ in range(100):
        p_new = abs(math.log(abs(e32 / e21))
                    + math.log((r21 ** p - 1.0) / (r32 ** p - 1.0))) / math.log(r21)
        if abs(p_new - p) < 1e-10:
            break
        p = p_new
    ext = f1 - e21 / (r21 ** p - 1.0)
    gci = 1.25 * abs(e21) / abs(f1) / (r21 ** p - 1.0)
    return {"p": p, "extrapolated": ext, "GCI": gci}


def main():
    a = parse_args()
    runs = DEFAULT_RUNS
    if a.run:
        runs = [(float(r.split("=", 1)[0]), r.split("=", 1)[1]) for r in a.run]
    runs = sorted([r for r in runs if os.path.isfile(r[1])], key=lambda r: -r[0])
    if not runs:
        sys.exit("no constraints CSV found")
    F_y0 = a.sigma_y * math.pi * a.radius ** 2
    curves = [curve(p, a.smooth_time) for _, p in runs]
    res = [metrics(u, F, Fs, F_y0, a.gauge_length) for u, F, Fs in curves]
    dxs = [dx for dx, _ in runs]
    laid = {float(x.split("=")[0]): float(x.split("=")[1]) for x in (a.laid_radius or [])}
    scale = [(a.radius / laid.get(dx, a.radius)) ** 2 for dx in dxs]

    print("F_y0 = sigma_y0 A0 = %.4f kN (A = %.3f GPa, r0 = %.2f mm)"
          % (F_y0, a.sigma_y, a.radius))
    hdr = "| quantity | " + " | ".join("dx0 = %g" % d for d in dxs) + " | p | Richardson | GCI |"
    print(hdr)
    print("|" + "---|" * (len(dxs) + 4))
    orders = {}
    for key, label in METRICS:
        vals = [r[key] for r in res]
        o = order(vals, dxs)
        orders[key] = o
        cells = " | ".join("%.4g" % v for v in vals)
        tail = ("%.2f | %.4g | %.2f%% |" % (o["p"], o["extrapolated"], 100 * o["GCI"])
                if isinstance(o, dict) else "%s | -- | -- |" % o)
        print("| %s | %s | %s" % (label, cells, tail))
    print("| noise floor of F [kN] | " + " | ".join("%.3g" % r["noise"] for r in res) + " | | | |")
    if any(sc != 1.0 for sc in scale):
        print("\nnormalised to the nominal section, F (r0/r_laid)^2 (factors %s):"
              % ", ".join("%.4f" % sc for sc in scale))
        print(hdr)
        print("|" + "---|" * (len(dxs) + 4))
        for key, label in METRICS:
            if key in ("u_Fmax", "u_sep"):
                continue
            vals = [r[key] * sc for r, sc in zip(res, scale)]
            o = order(vals, dxs)
            orders[key + "_normalised"] = o
            cells = " | ".join("%.4g" % v for v in vals)
            tail = ("%.2f | %.4g | %.2f%% |" % (o["p"], o["extrapolated"], 100 * o["GCI"])
                    if isinstance(o, dict) else "%s | -- | -- |" % o)
            print("| %s | %s | %s" % (label, cells, tail))

    # The curve as a whole: relative L2 distance between successive levels.
    u_split = res[-1]["u_Fmax"]
    u_end = min(c[0][-1] for c in curves)
    grid = np.linspace(0.0, u_end, 4000)
    Fi = [np.interp(grid, u, Fs) for u, _, Fs in curves]
    print("\nrelative L2 distance of the averaged curves between successive levels "
          "(pre-peak u < %.3f mm | post-peak):" % u_split)
    dist = []
    for k in range(1, len(Fi)):
        d = Fi[k] - Fi[k - 1]
        pre, post = grid < u_split, grid >= u_split
        rp = np.linalg.norm(d[pre]) / np.linalg.norm(Fi[k][pre])
        rq = np.linalg.norm(d[post]) / max(np.linalg.norm(Fi[k][post]), 1e-12)
        dist.append((dxs[k - 1], dxs[k], rp, rq))
        print("  dx0 %g -> %g: %.3e | %.3e" % (dxs[k - 1], dxs[k], rp, rq))

    fig, ax = plt.subplots(2, 2, figsize=(13, 10), dpi=150)
    for (dx, _), (u, F, Fs), r in zip(runs, curves, res):
        line, = ax[0, 0].plot(u, F, lw=0.8, label="dx0 = %g mm" % dx)
        ax[0, 1].plot(u, F, lw=0.6, alpha=0.5, color=line.get_color())
        ax[0, 1].plot(u, Fs, lw=1.4, color=line.get_color(),
                      label="dx0 = %g mm, averaged" % dx)
    ax[0, 0].set(xlabel="grip displacement u [mm]", ylabel="F [kN]",
                 title="force-displacement, all levels")
    ax[0, 1].axhline(F_y0, color="k", ls=":", lw=0.8, label="sigma_y0 A0")
    ax[0, 1].set(xlim=(0, 0.3), ylim=(0, 1.6 * F_y0), xlabel="u [mm]", ylabel="F [kN]",
                 title="elastic-plastic knee")
    for axx in ax[0]:
        axx.legend(fontsize=8)
        axx.grid(alpha=0.3)
    for key, label in METRICS:
        if key in ("K", "W", "F_y_overshoot"):
            continue
        vals = np.array([r[key] for r in res])
        ref = vals[-1]
        if np.isfinite(ref) and ref != 0:
            ax[1, 0].plot(dxs, vals / ref, "o-", label=label)
    ax[1, 0].set(xscale="log", xlabel="dx0 [mm]", ylabel="value / finest value",
                 title="key points against the finest level")
    ax[1, 0].invert_xaxis()
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.3, which="both")
    for k in range(1, len(Fi)):
        ax[1, 1].plot(grid, Fi[k] - Fi[k - 1], lw=0.8,
                      label="F(%g) - F(%g)" % (dxs[k], dxs[k - 1]))
    ax[1, 1].axvline(u_split, color="k", ls=":", lw=0.8)
    ax[1, 1].set(xlabel="u [mm]", ylabel="dF [kN]", title="difference between successive levels")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out)
    print("\nwrote %s" % a.out)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"F_y0": F_y0,
                       "levels": [dict(dx0=d, area_scale=sc, **r)
                                  for d, r, sc in zip(dxs, res, scale)],
                       "orders": orders, "L2": dist}, fh, indent=2)
        print("wrote %s" % a.json)


if __name__ == "__main__":
    main()
