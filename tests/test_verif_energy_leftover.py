# -*- coding: utf-8 -*-
"""
Verification: the energy balance of the solid step, and the integrator's leftover in it.

The question.  The solid step conserves E = KE + IE + HE + WD + PE - LW (- W_BC with grips),
where LW = Sum (1/2) m dt^2 (|a - g|^2 - |g|^2) over the steps is the energy the symplectic step
adds to the kinetic energy beyond the work of the forces (CODE_DESCRIPTION §6.11, §7).  Three
statements about it are checked here:

1. In free fall the leftover is negative.  f = a - g = 0, so LW = -(1/2) m dt^2 |g|^2 per step:
   the kinetic plus potential energy of a falling body loses exactly that much, and the total
   with -LW stays flat.  The tempting form (1/2) m dt^2 |a|^2 has the opposite sign there and
   would double the drift instead of removing it.
2. The leftover is first order in dt: on an impact, halving the CFL number halves it over the
   same physical time, which is what identifies it as a property of the discrete update.
3. The split of IE is complete: over a run, the change of IE equals ie_pair + ie_ale (the
   pair-force work and the ALE transport of e_int; minus the delta-SPH diffusion work WD only
   with Diffusion.workIntoIE false, which takes it out of e_int) to round-off; run_warp.py
   prints this as its check line.
4. With the sub-stepped hourglass damper, the damper-kick cross term Sum m (dt/2) a . dv_D is
   part of LW (TODO item 5, booked on 2026-10-16): the second half kick acts on the velocity the
   damper has changed.  On the impact without shifting and without diffusion, whose total
   change would otherwise be about the cross term, booking it must remove at least 90% of that
   change.  Measured on 2026-10-16 (RTX 4060 Ti): cross term 4.6e-3 of E0, change of the total
   with it booked -2.2e-4 of E0 (95% removed); without Monaghan's viscosity 5.9e-2 and -6.1e-4
   (99%); on the plane-strain copper-aluminium deck with the same switches, 4000 steps, 2.9e-2
   and -4e-6.  The remainder is not the leftover of the last step, which is booked only at the
   start of the next one (5e-6 of E0 here); what it is has not been established.

The impact is a plane-strain block (0.1 x 0.2, linear EOS, E = 10 MPa, J2 plasticity) dropped
at 10 m/s onto a wider block, with Sun shifting, delta-SPH, Monaghan's viscosity and the
sub-stepped hourglass damper on, run to t = 0.01.  It also prints the change of the total, which
is not the leftover (it does not halve with dt): it is the residual of the terms the balance has
no counter for, the ALE transport of the deviatoric stress and the shift's own energy change.

What it does not establish: anything about axisymmetric decks (whose measure gap is a further
residual), or whether the leftover is real energy or bookkeeping on a given deck.
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_scene_data  # noqa: E402
from warp_sph import WarpSPHSolver  # noqa: E402

DX0 = 0.01


def _impact(cfl, t_end=0.01, shifting=True, delta_sph=0.1):
    a = make_scene_data(lower=(0.0, 0.0, 0.0), size=(0.4, 0.2, 0.5 * DX0), dx0=DX0, dim_mode=1,
                        E=1.0e7, nu=0.3, kernel_correction=False, pst_enabled=shifting,
                        hourglass_alpha=0.5, yield_stress=2.0e4, plasticity_model="linear",
                        hardening_modulus=1.0e5)
    b = make_scene_data(lower=(0.1, 0.2 + DX0, 0.0), size=(0.2, 0.1, 0.5 * DX0), dx0=DX0,
                        dim_mode=1, E=1.0e7, nu=0.3)
    n = b.num_particles
    v = np.zeros((n, 3), np.float32)
    v[:, 1] = -10.0
    a.positions = np.vstack([a.positions, b.positions])
    a.velocities = np.vstack([a.velocities, v])
    for f in ("masses", "volumes", "densities", "object_ids", "mat_ids", "colors"):
        setattr(a, f, np.concatenate([getattr(a, f), getattr(b, f)]))
    a.object_ids[-n:] = 1
    a.num_particles = len(a.positions)
    a.cfl = cfl
    a.pst_mode, a.pst_ma_mode = "sun", "local"
    a.delta_sph, a.av_alpha, a.av_beta = delta_sph, 1.0, 2.0
    a.hg_sts_mode = "subcycle"
    s = WarpSPHSolver(a)
    t0 = s.energy_terms()
    while s.time < t_end:
        s.step()
    return s, t0, s.energy_terms()


class TestEnergyLeftover(unittest.TestCase):

    def test_free_fall(self):
        sd = make_scene_data(lower=(0.0, 0.5, 0.0), size=(0.2, 0.2, 0.5 * DX0), dx0=DX0,
                             dim_mode=1, E=1.0e7, nu=0.3, kernel_correction=False)
        sd.gravity = np.array([0.0, -9.81, 0.0], np.float32)
        s = WarpSPHSolver(sd)
        t0 = s.energy_terms()["stores"]
        for _ in range(300):
            s.step()
        t1 = s.energy_terms()["stores"]
        d = {k: t1[k] - t0[k] for k in t0}
        lw = -d["-LW integrator leftover"]
        mech = d["KE kinetic"] + d["PE gravity"]
        total = sum(d.values())
        ke = t1["KE kinetic"]
        print(f"\nfree fall, 300 steps: KE {ke:.6f}, change of KE + PE {mech:+.3e}, LW {lw:+.3e}, "
              f"change of the total {total:+.2e} ({total / ke:+.1e} of KE)")
        self.assertLess(lw, 0.0)                         # negative in free fall
        self.assertLess(abs(mech - lw) / abs(lw), 1.0e-2)  # KE + PE loses exactly LW
        self.assertLess(abs(total) / ke, 1.0e-4)

    def test_impact_split_and_first_order(self):
        res = {}
        for cfl in (0.3, 0.15):
            s, t0, t1 = _impact(cfl)
            E0 = sum(t0["stores"].values())
            dE = sum(t1["stores"].values()) - E0
            lw = -(t1["stores"]["-LW integrator leftover"] - t0["stores"]["-LW integrator leftover"])
            die = t1["stores"]["IE internal"] - t0["stores"]["IE internal"]
            check = die - (t1["ie_sources"] - t0["ie_sources"])
            res[cfl] = (s.step_count, dE / E0, lw, check / E0)
        print("\nimpact to t = 0.01:  CFL   steps   change of E / E0      LW      check line / E0")
        for cfl, (n, de, lw, ch) in res.items():
            print(f"                     {cfl:4.2f}  {n:6d}   {de:+12.3e}   {lw:+10.3f}   {ch:+10.1e}")
        ratio = res[0.3][2] / res[0.15][2]
        print(f"LW(CFL 0.3) / LW(CFL 0.15) = {ratio:.3f}")
        for cfl in res:
            self.assertLess(abs(res[cfl][3]), 1.0e-6)
        self.assertGreater(ratio, 1.8)
        self.assertLess(ratio, 2.2)

    def test_damper_cross_term_closes_the_balance(self):
        s, t0, t1 = _impact(0.3, shifting=False, delta_sph=0.0)
        E0 = sum(t0["stores"].values())
        dE = sum(t1["stores"].values()) - E0
        cross = dict(t1["instruments"])["of which in -LW: damper-kick cross term"]
        he = t1["stores"]["HE hourglass damper"]
        print(f"\nimpact without shifting and diffusion, {s.step_count} steps: HE / E0 {he / E0:+.3e}, "
              f"cross term in -LW / E0 {cross / E0:+.3e}, change of E / E0 {dE / E0:+.2e}")
        self.assertGreater(he, 0.0)
        self.assertGreater(abs(cross) / E0, 1.0e-3)
        # without the cross term the change of the total would be dE + cross
        self.assertLess(abs(dE), 0.1 * abs(dE + cross))


if __name__ == "__main__":
    unittest.main()
