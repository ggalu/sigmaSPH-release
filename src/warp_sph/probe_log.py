# -*- coding: utf-8 -*-
"""
Point probes: the mean position and velocity of fixed sets of particles, written every few steps.

Why this exists: a free-surface velocity record (a VISAR or PDV trace) needs the velocity of a few
particles at a cadence of a few steps, over the whole run. The NetCDF trajectory can give it only
by writing every particle at that cadence, which on a deck of 4e5 particles is about 35 MB a frame
and several tens of GB a run. A probe writes one CSV row instead.

Deck form (Output card):

    "probes": [{"name": "rear_axis", "region": [[12.6, 0.0, -1.0], [12.8, 0.5, 1.0]]}],
    "probesInterval": 5

Each probe selects, once and before the first step, the particles whose initial position lies in
the closed box `region`, as `Constraints[].region` does. Every `probesInterval` steps, counted
from zero so that the first row is the state at t = 0, the file `<stem>_probes.csv` gets a row
with step, t and, per probe, the mass-weighted means of the position and of the velocity of its
particles (columns `<name>_x`, `_y`, `_z`, `_vx`, `_vy`, `_vz`). The particles are followed by
identity, not by place: a probe on a free surface follows that surface as it moves. The probe only
reads the state, so it does not change the results.
"""

import numpy as np


class ProbeLog:
    """Writes `path`; row() appends the present state. WarpSPHSolver.step calls row() before the
    first step and after every `every`-th step."""

    def __init__(self, solver, path, probes, every=5):
        self.solver = solver
        self.path = path
        self.every = max(1, int(every))
        self.last_step = -1
        self.names = []
        self.ids = []
        x0 = solver.dump()["position"]
        for k, pr in enumerate(probes):
            name = str(pr.get("name") or f"probe_{k}")
            region = pr.get("region")
            if region is None or len(region) != 2:
                raise ValueError(f"Output.probes[{k}].region must be [[lower], [upper]]")
            lo = np.asarray(region[0], dtype=float)
            hi = np.asarray(region[1], dtype=float)
            sel = np.nonzero(np.all((x0 >= lo) & (x0 <= hi), axis=1))[0]
            if sel.size == 0:
                raise ValueError(f"Output.probes[{k}] ('{name}') selects no particle")
            self.names.append(name)
            self.ids.append(sel)
            box = [[float(c) for c in lo], [float(c) for c in hi]]
            print(f"warp_sph: probe '{name}': {sel.size} particles in {box}")
        self.f = open(path, "w")
        cols = ["step", "t"]
        for name in self.names:
            cols += [f"{name}_{c}" for c in ("x", "y", "z", "vx", "vy", "vz")]
        self.f.write(",".join(cols) + "\n")

    def row(self):
        s = self.solver
        oid = s.orig_id.numpy() if hasattr(s, "orig_id") else np.arange(s.num_particles)
        pos = np.empty((s.num_particles,), dtype=np.int64)
        pos[oid] = np.arange(s.num_particles)          # original id -> present slot
        x = s.x.numpy()
        v = s.v.numpy()
        m = s.m.numpy()
        out = [str(int(s.step_count)), f"{float(s.time):.12e}"]
        for sel in self.ids:
            j = pos[sel]
            w = m[j].astype(np.float64)
            W = w.sum()
            xm = (w[:, None] * x[j]).sum(axis=0) / W
            vm = (w[:, None] * v[j]).sum(axis=0) / W
            out += [f"{c:.9e}" for c in xm] + [f"{c:.9e}" for c in vm]
        self.f.write(",".join(out) + "\n")
        self.last_step = s.step_count

    def close(self):
        if not self.f.closed:
            if self.last_step != self.solver.step_count:
                self.row()
            self.f.close()
