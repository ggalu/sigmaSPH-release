#!/usr/bin/env python3
"""
E4, validation part: the momentum enhancement beta of the concrete cylinder of Chocron et al. (2019)
(394 mm diameter, 508 mm long; 25.4 mm aluminium sphere at 2.05 km/s), from the NetCDF frames of the
runs with the 44 and the 150 MPa HJC card (decks 08-02, 08-03).

beta is the momentum the target receives over the momentum the projectile brings,
beta = p_target / p0 = 1 + p_ejecta / p0, where p_ejecta = - sum m v_x over all particles (target
and projectile) that move up-range (v_x < 0). This follows from the conservation of momentum, which
the solver keeps to round-off: p0 = p_target + p_projectile + p_ejecta; in the experiment, the swing
measures the target with the projectile embedded, and the ejecta fly up-range. The particle mass is
the block's density times dx0^3 (the frames do not hold masses; the decks lay the bodies on a lattice
and the masses do not change). beta is reported in every frame, so that its approach to a final
value can be judged; the runs end at 1 ms, the experiment's swing is read over 100 ms.

Usage: python figures/e4_beta.py <out.pdf> <label>=<run_dir> ...
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

C = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]
BETA_EXP = (2.14, 2.40, 2.16)   # Chocron et al. (2019) Table 1, tests 10, 13, 16 (test 12 off-axis)


def deck_values(run):
    txt = open(glob.glob(os.path.join(run, "*.json"))[0]).read()
    dx = 2.0 * float(re.search(r'"particleRadius":\s*([0-9.eE+-]+)', txt).group(1))
    dens = [float(x) for x in re.findall(r'"density":\s*([0-9.eE+-]+)', txt)]
    v0 = float(re.search(r'"velocity":\s*\[([0-9.eE+-]+)', txt).group(1))
    return dx, dens, v0


def main():
    out, pairs = sys.argv[1], [a.rsplit("=", 1) for a in sys.argv[2:]]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    res = {}
    for k, (lab, run) in enumerate(pairs):
        dx, dens, v0 = deck_values(run)
        nc = [f for f in glob.glob(os.path.join(run, "*_warp.nc")) if "_relaxation_" not in f][0]
        d = Dataset(nc)
        t = np.asarray(d.variables["time"][:])
        obj = np.asarray(d.variables["object_id"][0])
        m = np.where(obj == 0, dens[0], dens[1]) * dx ** 3        # kg
        p0 = float(m[obj == 0].sum() * v0)                         # kg mm/ms = kg m/s
        beta, ptot = [], []
        for i in range(len(t)):
            vx = np.asarray(d.variables["velocities"][i][:, 0], dtype=np.float64)
            o = np.asarray(d.variables["object_id"][i])
            mi = np.where(o == 0, dens[0], dens[1]) * dx ** 3
            back = vx < 0.0
            beta.append(1.0 + float(-(mi[back] * vx[back]).sum()) / p0)
            ptot.append(float((mi * vx).sum()) / p0)
        res[lab] = {"run": run, "p0_kg_m_per_s": p0, "t_ms": t.tolist(), "beta": beta,
                    "total_momentum_over_p0": ptot, "beta_end": beta[-1]}
        ax.plot(t, beta, color=C[k], label=lab)
        print(f"{lab}: p0 = {p0:.2f} kg m/s; beta at 0.1, 0.5, 1.0 ms: "
              f"{np.interp(0.1, t, beta):.3f}, {np.interp(0.5, t, beta):.3f}, {beta[-1]:.3f}; "
              f"total momentum / p0 from {min(ptot):.5f} to {max(ptot):.5f}")
    for b in BETA_EXP:
        ax.axhline(b, color="k", ls="--", lw=0.8)
    ax.set_xlabel("t [ms]"); ax.set_ylabel(r"momentum enhancement $\beta$")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out)
    json.dump(res, open(os.path.splitext(out)[0] + "_data.json", "w"), indent=1)


if __name__ == "__main__":
    main()
