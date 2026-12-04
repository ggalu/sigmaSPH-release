#!/usr/bin/env python3
"""
E4: the aluminium sphere on the 150 MPa concrete plate (Chocron et al. 2019, after Kim et al.
2025): the diameter of the fully damaged area on the front and the rear face of the plate, and
the axial velocity of the projectile's centre of mass, over time.

Definitions:
- a plate particle counts as fully damaged when max(D, D_t) >= 0.99, D the HJC damage and D_t the
  Grady-Kipp tensile damage (the NetCDF fields `damage` and `damage_t`, where present);
- the front face is the layer of plate particles that started within one spacing of x = 0, the
  rear face the layer that started within one spacing of the rear surface (x = 24 mm);
- in each face the particles are binned by their initial radius in 1 mm rings; the damaged
  radius is the outer edge of the last ring, counted outwards from the axis, in which at least
  half of the particles are fully damaged before the first ring in which fewer are; the diameter
  is twice that radius. This is the "completely damaged area" Kim et al. compare with the
  experiment's crater diameter of 80 mm (their Table 6); that the two are the same quantity is
  their reading, not checked here, because the paper of Chocron et al. is not at hand;
- the residual velocity is the x velocity of the projectile's centre of mass.
The particles' initial positions are used, so the measure is that of the plate as laid.

Usage: python figures/e4_crater.py <run_dir> [times in ms...]
"""
import glob
import json
import os
import sys

import numpy as np
from netCDF4 import Dataset


def damaged_radius(r, full, ring=1.0):
    edges = np.arange(0.0, r.max() + ring, ring)
    rad = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        if not m.any():
            continue
        if full[m].mean() >= 0.5:
            rad = b
        else:
            break
    return rad


def main():
    run = sys.argv[1]
    want = [float(x) for x in sys.argv[2:]]
    nc = [f for f in glob.glob(os.path.join(run, "*_warp.nc")) if "_relaxation_" not in f][0]
    d = Dataset(nc)
    t = np.asarray(d.variables["time"][:])
    o0 = np.argsort(np.asarray(d.variables["id"][0]))
    X0 = np.asarray(d.variables["coordinates"][0])[o0]
    obj = np.asarray(d.variables["object_id"][0])[o0]
    plate, proj = obj == 1, obj == 0
    xp = X0[plate, 0]
    dx = np.min(np.diff(np.unique(np.round(xp, 4))))
    front = plate & (X0[:, 0] < xp.min() + 0.5 * dx)
    rear = plate & (X0[:, 0] > xp.max() - 0.5 * dx)
    r0 = np.hypot(X0[:, 1], X0[:, 2])
    has_t = "damage_t" in d.variables
    ks = range(len(t)) if not want else [int(np.argmin(np.abs(t - w))) for w in want]
    rows = []
    for k in ks:
        o = np.argsort(np.asarray(d.variables["id"][k]))
        D = np.asarray(d.variables["damage"][k])[o]
        if has_t:
            D = np.maximum(D, np.asarray(d.variables["damage_t"][k])[o])
        V = np.asarray(d.variables["velocities"][k])[o]
        full = D >= 0.99
        rows.append({"t_ms": float(t[k]),
                     "front_diameter_mm": 2.0 * damaged_radius(r0[front], full[front]),
                     "rear_diameter_mm": 2.0 * damaged_radius(r0[rear], full[rear]),
                     "projectile_vx_ms": float(V[proj, 0].mean())})
    print(json.dumps(rows, indent=1))
    with open(os.path.join(run, "e4_crater.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
