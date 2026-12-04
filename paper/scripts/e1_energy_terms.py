#!/usr/bin/env python3
"""
E1: the energy terms of the graded axisymmetric tensile bar over time, at N = 30.

Reads the global metrics log that run_warp.py writes every 100 steps
(<stem>_metrics.csv; columns from warp_sph/metrics_log.py), and draws in two panels:
(a) the grip work W_BC and the stores it goes into: the kinetic energy KE, the internal energy
IE, the energy banked by the hourglass damper HE, the integrator's leftover -LW, and the
residual E_total = KE + IE + HE - LW - W_BC, which a conserving scheme keeps at zero;
(b) on its own scale, the residual, HE and the small parts of IE: the recoverable elastic energy SE, the work of the Morris viscosity VW,
the work of the delta-SPH diffusion left in IE, and the ALE transport of e by particle
shifting.

The data, their commit, GPU and date are those of the run directory's RUN_RECORD.md, which this
script copies into the caption file it writes beside the figure.

Usage: python figures/e1_energy_terms.py <run_dir> <out.pdf>
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]

run, out = sys.argv[1], sys.argv[2]
csv = glob.glob(os.path.join(run, "*_metrics.csv"))[0]
d = np.genfromtxt(csv, delimiter=",", names=True)
t = d["t"]
WBC = -d["mW_BC"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
a = ax[0]
a.plot(t, WBC, "k--", label=r"$W_\mathrm{BC}$ (grips)")
a.plot(t, d["IE"], color=C[0], label="IE")
a.plot(t, d["KE"], color=C[1], label="KE")
a.plot(t, d["HE"], color=C[2], label="HE (hourglass damper)")
a.plot(t, d["mLW"], color=C[3], label=r"$-$LW (integrator)")
a.plot(t, d["E_total"], color=C[5], label=r"residual $E_\mathrm{total}$")
a.set_xlabel("t [ms]"); a.set_ylabel("energy [J]"); a.legend(fontsize=8); a.set_title("(a) stores")
b = ax[1]
b.plot(t, d["E_total"], color=C[5], label=r"residual $E_\mathrm{total}$")
b.plot(t, d["HE"], color=C[4], label="HE (hourglass damper)")
b.axhline(0.0, color="0.6", lw=0.5)
b.plot(t, d["SE"], color=C[0], label="SE (recoverable elastic)")
b.plot(t, -d["VW"] if np.nanmean(d["VW"]) < 0 else d["VW"], color=C[1], label="VW (Morris viscosity)")
b.plot(t, d["WD_in_IE"], color=C[2], label=r"$\delta$-SPH diffusion work")
b.plot(t, d["ie_ale"], color=C[3], label="ALE transport of e")
b.set_xlabel("t [ms]"); b.set_ylabel("energy [J]"); b.legend(fontsize=8); b.set_title("(b) small terms")
fig.tight_layout(); fig.savefig(out)
rec = open(os.path.join(run, "RUN_RECORD.md")).read()
with open(os.path.splitext(out)[0] + "_data.txt", "w") as f:
    f.write(f"data: {csv}\n\n{rec}\n")
    f.write("end values [J]: " + ", ".join(f"{k} {d[k][-1]:.4g}" for k in
            ("KE", "IE", "HE", "mLW", "mW_BC", "E_total", "SE", "VW", "WD_in_IE", "ie_ale")) + "\n")
print(open(os.path.splitext(out)[0] + "_data.txt").read().splitlines()[-1])
i = np.argmax(np.abs(d["E_total"]))
print(f"largest |E_total| {d['E_total'][i]:.4g} J at t = {t[i]:.4g} ms; W_BC there {WBC[i]:.4g} J")
