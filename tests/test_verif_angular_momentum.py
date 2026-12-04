# -*- coding: utf-8 -*-
"""
Verification Test: Angular Momentum of a Free Elastic Disc in Rigid Rotation.

Mathematical principle:
The integrator is symplectic Euler (CODE_DESCRIPTION §6.11): v_{n+1/2} = v_{n-1/2} + dt a_n,
x_{n+1} = x_n + dt v_{n+1/2}.  For L = Sum m (x x v), evaluated with the stored half-step
velocity, x_{n+1} x v_{n+1/2} = x_n x v_{n+1/2}, so that
    L_{n+1} - L_n = dt Sum_i x_i x m_i a_i,
and the integrator itself conserves L exactly.  On a free body, with no contact, no grips and no
gravity, any change of L is the torque of the discrete internal forces.  The stress pair force
V_i V_j (sigma_i + sigma_j) grad W_ij is antisymmetric but not central (§6.5), so it conserves
linear momentum exactly and angular momentum only approximately.

The case:
The plane-strain disc of data/scenes/04-00_spinning_disc_elastic.json (R = 0.1 m, E = 10 MPa,
dx0 = 0.01 m, 316 particles) is given the rigid rotation omega = 30 rad/s about its mass centre
(surface speed 2.6% of the P-wave speed) and run for one revolution, with the kernel correction
and the hourglass damper (alpha = 0.1) on and particle shifting off.

This test verifies, over one revolution (2,700 steps):
1. |L - L0| / L0 < 1e-4.  Measured on 2026-10-23 (RTX 4050): at most 2.7e-6 over four
   revolutions, at the level of the float32 round-off of the sums.
2. |P| / (M omega R_g) < 1e-5, R_g the radius of gyration.  Measured: at most 2.0e-7.
3. |E - E0| / E0 < 1e-3 for the stores of energy_terms().  Measured: at most 1.1e-4.

What it does not cover (reports/velocity_gradient_corrections_2026-10-29.md §3):
- Without the kernel correction, the bare velocity gradient gives a rigid rotation a spurious
  strain rate near the free surface, and the disc loses all its angular momentum within one
  revolution (with the damper) or comes apart (without it).  That is the default of
  Solver.kernelCorrection and is not tested here, because it fails.
- Without the damper, a particle-scale mode grows exponentially and the drift of L reaches 1.6%.
- With particle shifting, linear momentum is no longer conserved to round-off and L drifts by
  about 1%; the shift is outside this test.
"""
import json
import math
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)

import numpy as np
import warp as wp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph import WarpSPHSolver
from warp_sph.scene_loader import strip_json_comments

DECK = scene("04-00_spinning_disc_elastic.json")
OMEGA = 30.0


def _build_disc(kc=True):
    with open(DECK) as f:
        deck = json.loads(strip_json_comments(f.read()))
    # the block's lattice, not the deck's ParticlesFile (which is not in the repository)
    deck.pop("ParticlesFile", None)
    deck["Domain"]["particleRadius"] = 0.005
    deck["Solver"]["kernelCorrection"] = kc
    deck["Hourglass"] = {"alpha": 0.1}
    fd, path = tempfile.mkstemp(suffix=".json", prefix="disc_")
    with os.fdopen(fd, "w") as f:
        json.dump(deck, f)
    try:
        return WarpSPHSolver(path, device="cuda:0")
    finally:
        os.remove(path)


def _momenta(solver, c):
    m = solver.m.numpy().astype(np.float64)
    x = solver.x.numpy().astype(np.float64) - c
    v = solver.v.numpy().astype(np.float64)
    L = float((m * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])).sum())
    P = (m[:, None] * v).sum(0)
    return L, P


class TestAngularMomentum(unittest.TestCase):
    def test_spinning_disc_conserves_angular_momentum(self):
        """Rigidly rotating free disc: L, P and E conserved over one revolution."""
        s = _build_disc()
        m = s.m.numpy().astype(np.float64)
        x = s.x.numpy().astype(np.float64)
        c = (m[:, None] * x).sum(0) / m.sum()
        r = x - c
        v = np.zeros_like(x)
        v[:, 0] = -OMEGA * r[:, 1]
        v[:, 1] = OMEGA * r[:, 0]
        s.v = wp.from_numpy(v.astype(np.float32), dtype=wp.vec3, device=s.device)
        M = m.sum()
        Rg = math.sqrt((m * (r[:, 0] ** 2 + r[:, 1] ** 2)).sum() / M)

        L0, _ = _momenta(s, c)
        E0 = sum(s.energy_terms()["stores"].values())
        t_end = 2.0 * math.pi / OMEGA
        max_dL, max_P = 0.0, 0.0
        step = 0
        while s.time < t_end:
            s.step()
            step += 1
            if step % 100 == 0:
                L, P = _momenta(s, c)
                max_dL = max(max_dL, abs(L - L0) / L0)
                max_P = max(max_P, float(np.linalg.norm(P)) / (M * OMEGA * Rg))
        L, P = _momenta(s, c)
        max_dL = max(max_dL, abs(L - L0) / L0)
        max_P = max(max_P, float(np.linalg.norm(P)) / (M * OMEGA * Rg))
        dE = abs(sum(s.energy_terms()["stores"].values()) - E0) / E0

        self.assertTrue(np.all(np.isfinite(s.x.numpy())), "positions must stay finite")
        self.assertLess(max_dL, 1e-4, f"angular momentum drift {max_dL:.3e} exceeds 1e-4")
        self.assertLess(max_P, 1e-5, f"linear momentum {max_P:.3e} (relative) exceeds 1e-5")
        self.assertLess(dE, 1e-3, f"energy change {dE:.3e} (relative) exceeds 1e-3")

    def test_spinning_disc_rpic_conserves_angular_momentum(self):
        """Rigidly rotating free disc with matrix-inverse-free RPIC correction."""
        s = _build_disc(kc="rpic")
        m = s.m.numpy().astype(np.float64)
        x = s.x.numpy().astype(np.float64)
        c = (m[:, None] * x).sum(0) / m.sum()
        r = x - c
        v = np.zeros_like(x)
        v[:, 0] = -OMEGA * r[:, 1]
        v[:, 1] = OMEGA * r[:, 0]
        s.v = wp.from_numpy(v.astype(np.float32), dtype=wp.vec3, device=s.device)
        M = m.sum()
        Rg = math.sqrt((m * (r[:, 0] ** 2 + r[:, 1] ** 2)).sum() / M)

        L0, _ = _momenta(s, c)
        E0 = sum(s.energy_terms()["stores"].values())
        t_end = 2.0 * math.pi / OMEGA
        max_dL, max_P = 0.0, 0.0
        step = 0
        while s.time < t_end:
            s.step()
            step += 1
            if step % 100 == 0:
                L, P = _momenta(s, c)
                max_dL = max(max_dL, abs(L - L0) / L0)
                max_P = max(max_P, float(np.linalg.norm(P)) / (M * OMEGA * Rg))
        L, P = _momenta(s, c)
        max_dL = max(max_dL, abs(L - L0) / L0)
        max_P = max(max_P, float(np.linalg.norm(P)) / (M * OMEGA * Rg))
        dE = abs(sum(s.energy_terms()["stores"].values()) - E0) / E0

        self.assertTrue(np.all(np.isfinite(s.x.numpy())), "positions must stay finite")
        self.assertLess(max_dL, 1e-4, f"RPIC angular momentum drift {max_dL:.3e} exceeds 1e-4")
        self.assertLess(max_P, 1e-5, f"RPIC linear momentum {max_P:.3e} (relative) exceeds 1e-5")
        self.assertLess(dE, 1e-3, f"RPIC energy change {dE:.3e} (relative) exceeds 1e-3")

    def test_inline_hourglass_energy_booked(self):
        """Verify that the inline damper books its dissipated work into HE.

        Without kernel correction, the spinning disc rapidly dissipates kinetic
        energy via the inline hourglass damper. HE must capture this dissipation,
        closing the energy balance to within 2e-3 over 300 steps (whereas without
        booking HE remains 0 and energy drifts by > 7%).
        """
        s = _build_disc(kc=False)
        m = s.m.numpy().astype(np.float64)
        x = s.x.numpy().astype(np.float64)
        c = (m[:, None] * x).sum(0) / m.sum()
        r = x - c
        v = np.zeros_like(x)
        v[:, 0] = -OMEGA * r[:, 1]
        v[:, 1] = OMEGA * r[:, 0]
        s.v = wp.from_numpy(v.astype(np.float32), dtype=wp.vec3, device=s.device)

        E0 = sum(s.energy_terms()["stores"].values())
        for _ in range(300):
            s.step()

        stores = s.energy_terms()["stores"]
        he = stores["HE hourglass damper"]
        self.assertGreater(he, 1.0, f"Inline damper work HE {he:.3e} was not booked into stores")
        dE = abs(sum(stores.values()) - E0) / E0
        self.assertLess(dE, 2.0e-3, f"Energy balance not closed with inline damper: dE/E0 = {dE:.3e}")


    def test_inline_hourglass_energy_uses_step_dt(self):
        """Verify that the inline damper's work is banked with the dt of its own step.

        The flyer-plate deck 12-00 runs the inline damper (alpha = 0.5) with a time step
        that changes from step to step. The increment of HE over one step must equal
        sum_i m_i P_i dt^n, where P_i is the specific power of that step's force pass and
        dt^n the step the advance used. Booking with the previous step's dt (TODO item 62)
        leaves a residual of the order of |dt^n - dt^(n-1)| / dt^n, which this test resolves.
        """
        s = WarpSPHSolver(scene("12-00_shock_1d_planar_flyer_plate.json"))
        self.assertTrue(s.hg_on and not s.hg_sts, "deck 12-00 should run the inline damper")
        m = s.m.numpy().astype(np.float64)
        he_prev = float(s._acc(s.he_acc)[0])
        dts, worst = [], 0.0
        for _ in range(40):
            s.step()
            he = float(s._acc(s.he_acc)[0])
            expected = float((m * s.hg_pow.numpy().astype(np.float64)).sum()) * float(s.dt)
            dts.append(float(s.dt))
            if abs(expected) > 1e-30:
                worst = max(worst, abs((he - he_prev) - expected) / abs(expected))
            he_prev = he
        rel_dt_change = max(abs(a - b) / b for a, b in zip(dts[1:], dts[:-1]))
        self.assertGreater(rel_dt_change, 1e-4, "dt did not change; the test would not resolve the lag")
        self.assertLess(worst, 1e-5, f"HE increment differs from sum m P dt^n by {worst:.3e} (relative)")


if __name__ == "__main__":
    unittest.main()
