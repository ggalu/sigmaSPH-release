# -*- coding: utf-8 -*-
"""
Run the clamped elastic cantilever of data/scenes/26-00_cantilever_3d_elastic.json in its first
bending mode, and record the tip displacement and the energy stores over time.

The question.  A free elastic vibration has a period that beam theory predicts and, in the
continuum, no loss of amplitude. A scheme that dissipates energy shows it as a decay of the
amplitude from period to period. The cantilever therefore measures two things at once: the
stiffness of the discrete beam, through the period, against the Euler-Bernoulli and the
Timoshenko frequency (tools/cantilever_reference.py), and the numerical dissipation of the
stabilisers, through the logarithmic decrement of the tip amplitude and through the energy
the hourglass damper banks (HE). The energy stores close the check: KE + IE + HE - LW - W_BC
is conserved by construction, so a decay of KE + IE must reappear in HE (the damper) or in
the integrator's leftover LW.

The instrument.  The deck is loaded and overridden as the variant asks (spacing, damper
amplitude, particle shifting, CFL); the clamp block behind x = 0 is resized to three spacings
so that the free length stays 1 m at every resolution. After the solver is built, the
velocity of the first clamped-free Euler-Bernoulli mode, v_y = v_tip phi(x/L) / phi(1), is
written into the velocity array; the clamp particles keep zero velocity. Every --every steps
the tool records the time, the tip deflection and the energy stores. The tip deflection is
measured geometrically in a fixed window: y_tip is the mean y of the particles whose current x
lies beyond L - 2 dx0, and y_mid the mean y of those within half a spacing of mid-span; x_end is
the largest current x and x_end_p99 the 99th percentile of x in the tip window. A second version
took the particles within one spacing of the current free end; single particles that stand
beyond the end made that set unrepresentative. The full particle state is written to
<out>_frames.nc --nc-frames times per period, so that any other measure can be taken afterwards. A first version followed the
particles that started at the tip (u_tip, still recorded); with particle shifting these
particles move against the material (in a 15-period run at 10 particles across the depth, they
moved 12 mm towards the clamp), so that measure mixes the shifting drift into the deflection and
is not used. Positions are float32; at a tip amplitude of 5 mm and positions of order 1 m,
float32 resolves them to about 1e-7 m.

What it does not measure.  The mode velocity is that of Euler-Bernoulli theory, not the
discrete beam's own mode, so the higher modes are excited slightly and show as a small
ripple on the tip signal; paper/scripts/e2_cantilever.py fits a damped sine to the deflection
of an interior slab of the beam, taken from the NetCDF frames, and that fit is insensitive to
the ripple only to the extent that the ripple is small. The effective position of the clamp in the particle model is not
exactly x = 0; an offset of half a spacing changes the free length by dx0/2 and the
frequency by about dx0/L, which is 0.5% at 10 particles across the depth.

Usage:
  python tools/cantilever_e2.py --nd 20 --alpha 0.1 --periods 15 --out tip.csv
  python tools/cantilever_e2.py --nd 20 --alpha 0 --no-shift --out tip.csv
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
import warp as wp  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.scene_loader import strip_json_comments  # noqa: E402

DECK = os.path.join(_ROOT, "data", "scenes", "26-00_cantilever_3d_elastic.json")
BETA1 = 1.875104068711961   # first root of cos(b) cosh(b) = -1, the clamped-free beam
T_TIMOSHENKO = 0.623879     # s, tools/cantilever_reference.py for the deck's beam


def mode_shape(xi):
    """First clamped-free Euler-Bernoulli mode at xi = x / L in [0, 1], 0 at the clamp."""
    b = BETA1
    sig = (math.cosh(b) + math.cos(b)) / (math.sinh(b) + math.sin(b))
    return np.cosh(b * xi) - np.cos(b * xi) - sig * (np.sinh(b * xi) - np.sin(b * xi))


def build(args):
    with open(DECK) as f:
        deck = json.loads(strip_json_comments(f.read()))
    dx0 = deck_dx0 = 2.0 * deck["Domain"]["particleRadius"]
    blk = deck["SolidBlocks"][0]
    depth = blk["end"][1] - blk["start"][1]
    dx0 = depth / args.nd
    L = blk["end"][0]
    deck["Domain"]["particleRadius"] = 0.5 * dx0
    blk["start"][0] = -3.0 * dx0
    if args.alpha > 0.0:
        deck["Hourglass"] = {"alpha": args.alpha}
    else:
        deck.pop("Hourglass", None)
    if args.no_shift:
        deck.pop("Shifting", None)
    if args.cfl is not None:
        deck["Time"]["CFL"] = args.cfl
    deck["Time"]["duration"] = args.periods * T_TIMOSHENKO
    deck["Output"] = {"netcdf": False, "constraints": False}
    fd, path = tempfile.mkstemp(suffix=".json", prefix="cantilever_")
    with os.fdopen(fd, "w") as f:
        json.dump(deck, f)
    try:
        s = WarpSPHSolver(path)
    finally:
        os.remove(path)
    return s, deck, dx0, L, depth, deck_dx0


class Run:
    def __init__(self, args):
        self.args = args
        self.s, self.deck, self.dx0, self.L, self.depth, _ = build(args)
        s = self.s
        self.X = self._orig(s.x).astype(np.float64)
        n_y = len(np.unique(np.round(self.X[:, 1] / self.dx0, 3)))
        n_z = len(np.unique(np.round(self.X[:, 2] / self.dx0, 3)))
        xi = np.clip(self.X[:, 0] / self.L, 0.0, None)
        vy = args.tip_velocity * mode_shape(xi) / mode_shape(1.0)
        vy[self.X[:, 0] < 0.0] = 0.0
        v = np.zeros_like(self.X)
        v[:, 1] = vy
        oid = s.orig_id.numpy()
        s.v = wp.from_numpy(v[oid].astype(np.float32), dtype=wp.vec3, device=s.device)
        self.tip = np.flatnonzero(self.X[:, 0] > self.X[:, 0].max() - 0.5 * self.dx0)
        xm = self.X[self.X[:, 0] > 0.0, 0]
        mid = xm[np.argmin(np.abs(xm - 0.5 * self.L))]
        self.mid = np.flatnonzero(np.abs(self.X[:, 0] - mid) < 0.25 * self.dx0)
        self.info = {"particles": int(s.num_particles), "dx0": self.dx0, "across_y": n_y,
                     "across_z": n_z, "tip_x": float(self.X[self.tip, 0].mean()),
                     "clamp_particles": int((self.X[:, 0] < 0.0).sum())}
        self.rows = []

    def _orig(self, arr):
        oid = self.s.orig_id.numpy()
        b = arr.numpy()
        out = np.empty_like(b)
        out[oid] = b
        return out

    def sample(self, step):
        s = self.s
        x = self._orig(s.x).astype(np.float64)
        u = x - self.X
        st = s.energy_terms()["stores"]
        # geometric measure: the centroid of the particles that are now within one spacing of
        # the beam's current free end, and of those now within half a spacing of mid-span;
        # particle shifting moves particles against the material, so the particles that started
        # at the tip do not stay at the tip, and only the geometry tracks the beam
        xmax = x[:, 0].max()
        g_tip = x[:, 0] > self.L - 2.0 * self.dx0
        g_mid = np.abs(x[:, 0] - 0.5 * self.L) < 0.5 * self.dx0
        q = x[g_tip, 0]
        row = {"step": step, "t": float(s.time), "dt": float(s.dt),
               "y_tip": float(x[g_tip, 1].mean()), "z_tip": float(x[g_tip, 2].mean()),
               "n_tip": int(g_tip.sum()), "x_end": float(xmax),
               "x_end_p99": float(np.percentile(q, 99.0)) if len(q) else float("nan"),
               "y_mid": float(x[g_mid, 1].mean()),
               "u_tip": float(u[self.tip, 1].mean()), "u_mid": float(u[self.mid, 1].mean()),
               "u_tip_x": float(u[self.tip, 0].mean()), "u_tip_z": float(u[self.tip, 2].mean())}
        for k, val in st.items():
            row[k.split()[0]] = float(val)
        row["E_total"] = float(sum(st.values()))
        self.rows.append(row)

    def run(self):
        t_end = self.args.periods * T_TIMOSHENKO
        if self.args.nc_frames > 0:
            self.s.enable_netcdf(os.path.splitext(self.args.out)[0] + "_frames.nc", 1,
                                 T_TIMOSHENKO / self.args.nc_frames)
        self.sample(0)
        step, t0 = 0, time.time()
        dt0 = float(self.s.dt)
        self.stopped = ""
        while self.s.time < t_end:
            self.s.step()
            step += 1
            if step % self.args.every == 0:
                self.sample(step)
            if not math.isfinite(float(self.s.dt)) or float(self.s.dt) < 0.01 * dt0:
                self.stopped = f"dt below 0.01 dt0 at t = {self.s.time:.4g} s"
                break
        if step % self.args.every:
            self.sample(step)
        if self.args.nc_frames > 0:
            self.s.close_output()
        self.wall = time.time() - t0
        self.steps = step


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nd", type=int, default=20, help="particles across the depth")
    ap.add_argument("--alpha", type=float, default=0.1, help="hourglass damper amplitude (0: off)")
    ap.add_argument("--no-shift", action="store_true", help="turn particle shifting off")
    ap.add_argument("--cfl", type=float, default=None)
    ap.add_argument("--periods", type=float, default=15.0)
    ap.add_argument("--tip-velocity", type=float, default=0.05, help="m/s")
    ap.add_argument("--every", type=int, default=20, help="steps between samples")
    ap.add_argument("--out", default="cantilever_tip.csv")
    ap.add_argument("--nc-frames", type=int, default=20,
                    help="NetCDF frames of the full particle state per Timoshenko period (0: none)")
    args = ap.parse_args()
    r = Run(args)
    print(json.dumps(r.info))
    r.run()
    keys = list(r.rows[0].keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(r.rows)
    commit = subprocess.run(["git", "-C", _ROOT, "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    summary = dict(r.info, steps=r.steps, wall_s=round(r.wall, 1), stopped=r.stopped,
                   args=vars(args), commit=commit, device=str(r.s.device),
                   gpu=wp.get_device(r.s.device).name, date=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
