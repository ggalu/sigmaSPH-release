# -*- coding: utf-8 -*-
"""
Verification: the hourglass damper removes the kinematic null space, and particle shifting is
needed beside it.

The question.  The kernel-sum velocity gradient cannot see some relative motion of particles (a
zero-energy mode); motion in that null space generates no stress.  The rate damper of the solid
step acts on the non-affine relative velocity along the line of centres (CODE_DESCRIPTION §6.9).
A test that only runs with the damper on checks the physical answer, but cannot show that it
would tell a working damper from a missing one.  This module therefore pulls the same block with
the damper off and on and measures how much of the stretch the constitutive model never saw.

The instrument.  A plane-strain block, 0.4 x 0.8, dx0 = 0.02 (800 particles), linear EOS,
E = 10 MPa, nu = 0.3, rho = 1000, h = 3 dx0, pulled by displacement constraints on its top and
bottom rows (y only) to 5% nominal strain over a 0.2 s smoothstep ramp, then measured at
t = 0.22.  Collé shifting at a fixed Mach number of 0.05.  Over the middle half of the height:

- e_geo, the logarithmic stretch the particles actually made: the log of the slope of current
  against reference y;
- the null-space fraction phi = 1 - mean(ln F_yy) / e_geo, with F integrated in the test from the
  solver's velocity gradient, F <- F + dt grad(v) F, so that ln F_yy is the strain the stress
  update registered;
- the stress ratio mean(sigma_yy) / (E e_geo / (1 - nu^2)), the plane-strain uniaxial answer;
- the rms deviation of v_x from a linear fit in x, a measure of non-affine motion.

Cases: alpha = 0 and alpha = 0.5 with shifting; alpha = 0.5 without shifting (the second
stabiliser removed); alpha = 0.5 with shifting at dx0 = 0.01, to see the damped residual change
with the spacing.

What came out (2026-10-06, RTX 4050, one run each; the module prints its own values):

    case                          e_geo    phi      stress ratio   rms non-affine v_x [m/s]
    alpha 0,   shifting            0.048   1.07     -0.07          0.43
    alpha 0.5, shifting            0.050   0.068     0.92          0.0014
    alpha 2,   shifting            0.050   0.058     0.93          0.0006
    alpha 0.5, no shifting         0.013   0.96      0.04          0.0044
    alpha 0.5, shifting, dx0/2     0.050   0.050     0.95          0.0007

Without the damper the whole stretch sits in the null space and the block carries no load.
Without shifting the gauge hardly stretches at all: the imposed displacement goes elsewhere (into
the rows next to the grips, where pairing opens), and what stretch there is carries no stress.
With both, a residual of 5-7% of the stretch is still not registered; it falls under refinement,
from 0.068 to 0.050 for one halving of dx0, so it is a discretisation error, but at this order it
is not yet in an asymptotic range.  The thresholds below sit between the groups.

What it does not establish: how the residual behaves on a necking specimen, or at other support
ratios, or with the Sun shift.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

E, NU = 1.0e7, 0.3


def _pull(alpha, shifting=True, dx0=0.02, width=0.4, height=0.8, strain=0.05, ramp=0.2):
    sd = make_scene_data(lower=(0.0, 0.0, 0.0), size=(width, height, 0.5 * dx0), dx0=dx0,
                         dim_mode=1, E=E, nu=NU, kernel_correction=False,
                         pst_enabled=shifting, hourglass_alpha=alpha)
    y = sd.positions[:, 1]
    y0, y1 = float(y.min()), float(y.max())
    d = 0.5 * strain * (y1 - y0)
    sd.constraints = [
        {"name": "bottom", "region": [[-1, y0 - dx0, -1], [1, y0 + 1.1 * dx0, 1]],
         "components": "y", "displacement": [0.0, -d, 0.0]},
        {"name": "top", "region": [[-1, y1 - 1.1 * dx0, -1], [1, y1 + dx0, 1]],
         "components": "y", "displacement": [0.0, d, 0.0]}]
    sd.ramp_time = ramp
    sd.pst_mode, sd.pst_ma_mode, sd.pst_ma_fixed, sd.pst_clamp = "colle", "fixed", 0.05, "displacement"
    s = WarpSPHSolver(sd)
    assert s.resort_every == 0      # the arrays stay in scene order
    N = s.num_particles
    F = np.tile(np.eye(3), (N, 1, 1))
    while s.time < 1.1 * ramp:
        dt = s.dt
        s.step()
        F = F + dt * np.einsum("nij,njk->nik", s.grad_v.numpy().astype(np.float64), F)
    st = s.dump()
    x0 = sd.positions.astype(np.float64)
    x = st["position"].astype(np.float64)
    g = (x0[:, 1] > y0 + 0.25 * (y1 - y0)) & (x0[:, 1] < y1 - 0.25 * (y1 - y0))
    e_geo = np.log(np.polyfit(x0[g, 1], x[g, 1], 1)[0])
    phi = 1.0 - np.log(F[g, 1, 1]).mean() / e_geo
    ratio = st["sigma_yy"][g].mean() / (E / (1.0 - NU ** 2) * e_geo)
    v = st["velocity"]
    res = v[g, 0] - np.polyval(np.polyfit(x[g, 0], v[g, 0], 1), x[g, 0])
    return e_geo, phi, ratio, float(np.sqrt((res ** 2).mean()))


class TestHourglassNullSpace(unittest.TestCase):

    def test_damper_and_shift(self):
        cases = {"alpha 0,   shifting": _pull(0.0),
                 "alpha 0.5, shifting": _pull(0.5),
                 "alpha 0.5, no shifting": _pull(0.5, shifting=False),
                 "alpha 0.5, shifting, dx0/2": _pull(0.5, dx0=0.01)}
        print("\ncase                          e_geo     phi    stress ratio   rms non-affine v_x")
        for k, (eg, ph, ra, vr) in cases.items():
            print(f"{k:<28}{eg:7.4f}  {ph:7.3f}   {ra:9.3f}       {vr:9.2e}")
        off = cases["alpha 0,   shifting"]
        on = cases["alpha 0.5, shifting"]
        nopst = cases["alpha 0.5, no shifting"]
        fine = cases["alpha 0.5, shifting, dx0/2"]
        # without the damper the stretch is in the null space and carries no load
        self.assertGreater(off[1], 0.5)
        self.assertLess(off[2], 0.3)
        # with it, most of the stretch is registered and the stress is near the elastic answer
        self.assertLess(on[1], 0.15)
        self.assertGreater(on[2], 0.8)
        self.assertGreater(off[3], 100.0 * on[3])
        # without shifting the gauge does not stretch as imposed and carries no load
        self.assertLess(nopst[0], 0.5 * on[0])
        self.assertLess(nopst[2], 0.3)
        # the residual falls with the spacing
        self.assertLess(fine[1], on[1])


if __name__ == "__main__":
    unittest.main()
