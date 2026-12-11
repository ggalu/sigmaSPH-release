# -*- coding: utf-8 -*-
"""
Verification: the Contact card lets bodies separate, and a failed band is traction-free only once
it is wider than the support.

The question.  The stress pair force of the solid step, f_ij = w_i w_j (sigma_i + sigma_j)
grad W_ij, does not distinguish bodies (CODE_DESCRIPTION §6.8): two bodies that touch are welded.
On the bullet-on-bullet decks (reports/bullet_petalling_runs_2026-10-07.md) this joined the two
lead cores and the two jacket rims across the impact plane.  `Contact.bodies: "frictionless"`
gates a pair across two object ids: a stress pair force that pulls the pair together
(f . r_hat < 0) is dropped, one that pushes it apart is passed whole, and no hourglass or Morris
term is passed.  Until 2026-10-18 the passed force was projected onto the pair direction,
f <- max(f . r_hat, 0) r_hat, which cuts the force a solid passes in uniaxial compression
(reports/mesh_boundary_investigations_2026-10.md (Part VI)).  A second question is
what makes a band of failed particles traction-free, which decides whether a crack can open.

Test 1, two bars in collinear impact.  Two identical plane-strain elastic blocks, 0.2 x 0.06 m,
dx0 = 0.005 m, E = 10 MPa, nu = 0.3, rho = 1000 kg/m^3, hourglass alpha = 0.5, laid as one lattice
and split at x = 0.2 into two object ids; the left block moves at v0 = 1 m/s, the right one is at
rest.  For one-dimensional elastic bars of equal length the velocities are exchanged and the bars
part at t = 2L/c = 4 ms (bar speed c = 100 m/s).  Sampled every 2 ms to 20 ms:

    weld:          the mean velocities of the halves oscillate (0.99/0.01, 0.51/0.52,
                   0.08/0.97, ... with an 8 ms period, the welded bar ringing); gap 0.33 h throughout
    frictionless:  exchange at 4 ms (0.074/0.973), then constant (0.064/0.984); the gap grows
                   linearly from 0.33 h at 4 ms to 1.46 h at 20 ms

(the weld on 2026-10-07, NVIDIA L40; the frictionless gate in its present form on 2026-10-18, on
the laptop GPU; with the projection it gave 0.07/0.98 at 4 ms and then 0.055/0.993).  The
residual 0.064 v0 of the left block is the plane-strain block's departure from the
one-dimensional bar.  Momentum is conserved to round-off in both, the gate
being antisymmetric.

Test 2, a pulled bar with a failed band (no gate).  A plane-strain block, 0.2 x 0.4 m,
dx0 = 0.01 m, pulled along y by displacement constraints on its end rows to 0.5% over a 0.1 s ramp
(elastic everywhere).  A band of rows at mid-height is set to D = 1 at the start; the material
carries a Johnson-Cook damage card with D1 = 1e-6, which initiates wherever the material flows
plastically.  The yield stress (1 GPa, linear plasticity) is scaled by 1 - D, so only the band
flows, and the band has no tensile pressure and no deviator.  Until 2026-10-21 the card had
D1 = 100, but linear plasticity leaves eps0_dot at 0, the damage step's rate term was then NaN,
and the failure strain was its floor of 1e-6 (CODE_DESCRIPTION §6.7): the numbers below were
measured with that, and D1 = 1e-6 reproduces them bit for bit.  With D1 = 100 honoured, the
five-row band carried 3.0% of the intact force (one run, 2026-10-21; band D at least 0.985,
D up to 0.09 outside it from the ALE transport of D), which this test does not explain.  The top grip force, averaged over the second half of the ramp, against the intact bar:

    band rows    1      3      5      7
    force ratio  0.84   0.14   0.000         (until 2026-10-28)
    force ratio  0.78   0.22   0.054  -0.000  (since 2026-10-28, the laptop GPU)

The change on 2026-10-28 is the gate of the delta-SPH diffusion across failed particles
(CODE_DESCRIPTION §6.2; the test kit sets delta = 0.1).  Before it, the diffusion filled the failed
particles with density drained from the faces, so that their volumes stayed small, the faces'
neighbourhoods stayed truncated, and a five-row band was traction-free.  Without the diffusion
term at all the ratios are 0.85, 0.40, 0.026 and 0.002, close to those with the gate: the
five-row zero came from the diffusion.

A failed particle does not transmit tension in the pair form: an intact particle's own-stress term
sigma_i sum_j w_j grad W_ij cancels over its complete neighbourhood, failed neighbours included,
and the failed particles, carrying no stress, follow the faces.  What carries load across a narrow
band is the intact pairs that reach across it: rows 2 dx0 apart across a one-row band, the pairs
through the middle row of a three-row band.  At h = 3 dx0 a band must be about seven rows
(2h + dx0) wide to be traction-free; a five-row band still passes 5% through the failed particles
inside the faces' support.  Isolated failed particles therefore never open a crack.  (A gate that
removed tension across failed pairs as well was tried on 2026-10-07 and made things worse: the
failed particles then stayed behind while the faces still counted them in their velocity
gradient, and the grip force became -1.7 and -3.2 times the intact one for three- and five-row
bands.  It is not in the code.)

What this module does not establish: friction, bodies laid apart that meet at speed, and the
velocity gradient and continuity sums across a gated pair, which still see the other body (a face
that separates sees the other body's motion as strain while the two are within h).
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.materials import DAMAGE_JOHNSON_COOK  # noqa: E402

E, NU, RHO = 1.0e7, 0.3, 1000.0


def _impact(bodies, t_end=20.0e-3, every=2.0e-3, riemann_solver=False, riemann_normal="pairline"):
    """Samples (t, mean v_x of the left and right block over v0, gap over h) and the relative
    change of total momentum at the end."""
    dx0, L, W, v0 = 0.005, 0.2, 0.06, 1.0
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(2 * L, W, 0.5 * dx0), dx0=dx0, dim_mode=1,
                         E=E, nu=NU, density0=RHO, kernel_correction=False, hourglass_alpha=0.5)
    x = sd.positions[:, 0]
    right = x > L
    sd.object_ids = np.where(right, 1, 0).astype(np.int32)
    vel = np.zeros((len(x), 3), np.float32)
    vel[~right, 0] = v0
    sd.velocities = vel
    sd.contact_bodies = bodies
    sd.riemann_solver = riemann_solver
    sd.contact_riemann_normal = riemann_normal
    s = WarpSPHSolver(sd)
    assert s.resort_every == 0
    m = sd.masses.astype(np.float64)
    p0 = (m * vel[:, 0]).sum()
    rows, nxt = [], every
    while s.time < t_end:
        s.step()
        if s.time >= nxt:
            st = s.dump()
            v = st["velocity"][:, 0].astype(np.float64)
            xs = st["position"][:, 0]
            rows.append((s.time,
                         (m[~right] * v[~right]).sum() / m[~right].sum() / v0,
                         (m[right] * v[right]).sum() / m[right].sum() / v0,
                         (xs[right].min() - xs[~right].max()) / sd.h))
            nxt += every
    v = s.dump()["velocity"][:, 0].astype(np.float64)
    return np.array(rows), abs((m * v).sum() - p0) / abs(p0)


def _pull(band_rows):
    """Top grip force averaged over the second half of the ramp."""
    dx0, Wd, H, strain, ramp = 0.01, 0.2, 0.4, 0.005, 0.1
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(Wd, H, 0.5 * dx0), dx0=dx0, dim_mode=1,
                         E=E, nu=NU, density0=RHO, kernel_correction=False, hourglass_alpha=0.5,
                         plasticity_model="linear", yield_stress=1.0e9, hardening_modulus=0.0,
                         pst_enabled=True)
    mat = sd.materials[0]
    mat.damage_type = DAMAGE_JOHNSON_COOK
    dp = np.zeros(24, np.float32)
    dp[0], dp[5] = 1.0e-6, 1.0         # D1 = 1e-6: initiates where it flows; u_f = 1 m
    mat.damage_params = dp
    sd.pst_mode, sd.pst_ma_mode, sd.pst_ma_fixed, sd.pst_clamp = "colle", "fixed", 0.05, "displacement"
    y = sd.positions[:, 1]
    y0, y1 = float(y.min()), float(y.max())
    d = 0.5 * strain * (y1 - y0)
    sd.constraints = [
        {"name": "bottom", "region": [[-1, y0 - dx0, -1], [1, y0 + 1.1 * dx0, 1]],
         "components": "y", "displacement": [0.0, -d, 0.0]},
        {"name": "top", "region": [[-1, y1 - 1.1 * dx0, -1], [1, y1 + dx0, 1]],
         "components": "y", "displacement": [0.0, d, 0.0]}]
    sd.ramp_time = ramp
    s = WarpSPHSolver(sd)
    assert s.resort_every == 0
    rows = np.round(y / dx0).astype(int)
    mid = np.unique(rows)[len(np.unique(rows)) // 2]
    D = np.zeros(len(y), np.float32)
    if band_rows:
        D[np.abs(rows - mid) <= (band_rows - 1) // 2] = 1.0
    s.damage.assign(D)
    f = []
    while s.time < ramp:
        s.step()
        if s.time > 0.5 * ramp:
            f.append([c for c in s.get_constraint_data() if c["name"] == "top"][0]["force"][1])
    return float(np.mean(f))


class TestContactGate(unittest.TestCase):

    def test_bodies_separate(self):
        weld, dp_w = _impact("weld")
        free, dp_f = _impact("frictionless")
        print("\n  t [ms]   weld: vL    vR   gap/h    frictionless: vL    vR   gap/h")
        for a, b in zip(weld, free):
            print(f"  {a[0] * 1e3:5.1f}  {a[1]:+8.3f} {a[2]:+6.3f} {a[3]:6.2f}      "
                  f"{b[1]:+12.3f} {b[2]:+6.3f} {b[3]:6.2f}")
        print(f"  momentum change: weld {dp_w:.1e}, frictionless {dp_f:.1e}")
        late = weld[:, 0] > 5.0e-3
        # welded: the halves keep exchanging momentum as one ringing bar; no gap opens
        self.assertGreater(weld[late, 1].max() - weld[late, 1].min(), 0.5)
        self.assertLess(weld[:, 3].max(), 0.5)
        # gated: exchanged by 2L/c = 4 ms, constant afterwards, and the gap grows past h
        self.assertLess(free[late, 1].max() - free[late, 1].min(), 0.02)
        self.assertLess(abs(free[late, 1]).max(), 0.1)
        self.assertGreater(free[late, 2].min(), 0.95)
        self.assertGreater(free[-1, 3], 1.2)
        self.assertTrue(np.all(np.diff(free[late, 3]) > 0.0))
        self.assertLess(dp_w, 1.0e-4)
        self.assertLess(dp_f, 1.0e-4)

    def test_failed_band_width(self):
        f_intact = _pull(0)
        ratios = {rows: _pull(rows) / f_intact for rows in (1, 3, 5, 7)}
        print(f"\nintact top force {f_intact:.4g} N per m of depth (mean over the 2nd half of the ramp)")
        for rows, r in ratios.items():
            print(f"  failed band of {rows} rows: force / intact = {r:+.3f}")
        # intact pairs reach across a one-row band and carry most of the load
        self.assertGreater(ratios[1], 0.5)
        # a band wider than about 2h + dx0 is traction-free
        self.assertLess(abs(ratios[7]), 0.02)
        self.assertLess(ratios[3], ratios[1])
        self.assertLess(ratios[5], ratios[3])

    def test_riemann_interface_normal(self):
        rn, dp_rn = _impact("frictionless", riemann_solver=True, riemann_normal="interface")
        late = rn[:, 0] > 5.0e-3
        self.assertLess(rn[late, 1].max() - rn[late, 1].min(), 0.02)
        self.assertLess(abs(rn[late, 1]).max(), 0.15)
        self.assertGreater(rn[late, 2].min(), 0.90)
        self.assertGreater(rn[-1, 3], 1.2)
        self.assertTrue(np.all(np.diff(rn[late, 3]) > 0.0))
        self.assertLess(dp_rn, 1.0e-4)


if __name__ == "__main__":
    unittest.main()
