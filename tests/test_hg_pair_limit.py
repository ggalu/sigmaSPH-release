# -*- coding: utf-8 -*-
"""
Verification Test: the sub-stepped hourglass damper is stable on an isolated, expanded pair.

Principle:
The sub-stepped damper (Hourglass.superTimeStepping.mode "subcycle", CODE_DESCRIPTION.md §6.9)
advances the velocity with explicit sub-steps y <- y + sub M y, where M is the damper's linear
operator at a fixed velocity gradient.  The number of sub-steps is chosen so that
sub hg_rate <= 1.6, with hg_rate = alpha c_p/h S the rate of a particle in a regular lattice at
rho0.  The pair coefficient c_ij = alpha (rho0/rho_i)(c_p/h)(V_j/V0)(W_ij/w0) is not bounded by
hg_rate, however.  Two particles that have no other same-material neighbour form an isolated pair,
whose relative velocity along their axis decays with the rate c_ij + c_ji, and the explicit
sub-step amplifies it once sub (c_ij + c_ji) > 2.  In expanded copper, with
(rho0/rho_i)(V_j/V0) of about 9, a nearly coincident pair reached sub (c_ij + c_ji) = 2.43 on the
EFP Type III deck at 0.25 mm and injected kinetic energy that grew by a factor of about 2 per
step (reports/efp_investigations_2026-10/efp_investigations_2026-10.md Part X).  The pair limiter `_hg_pair_limit` scales each
pair term by min(1, 1 / (sub (c_ij + c_ji))), so that the relative mode of an isolated pair is
damped monotonically.

The case:
The plane-strain detonation slab of data/scenes/13-01_detonation2d_slab_pbx9404_copper.json
is built for its materials and constants only.  The damper kernel is then launched on a
hand-made neighbour list in which two copper particles are each other's only neighbour, at a
distance of 0.06 h, with their volumes set to 3 V0, so that (rho0/rho_i)(V_j/V0) = 9 as in the
EFP state.  They are given opposite velocities along their axis, and two sub-steps of length
sub = 1.25 / hg_rate are taken, which is the sub-step length of the EFP state.

This test verifies:
1. With the limiter disabled (the kernel's sub argument 0), the pair's sub (c_ij + c_ji) exceeds
   2 and the relative velocity grows in magnitude, which is the measured instability.
2. With the limiter, the relative velocity decays without changing sign in each sub-step (beyond
   rounding: with sub (c_ij + c_ji) clamped to 1, the first sub-step removes it), the kinetic
   energy of the pair falls, and the pair's momentum is unchanged.
3. On the regular lattice of the deck at rho0, the limiter is inactive: the damper's output for a
   random velocity field is the same, bit for bit, with and without it.
"""
import os
import sys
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
from warp_sph.solid_step import MSP_HG_ALPHA, sts_stage_kernel

DECK = scene("13-01_detonation2d_slab_pbx9404_copper.json")


def _launch(s, nstart, nbr, x, y, V, sub, out):
    wp.launch(s.sk.hg_accel_kernel, dim=s.num_particles, device=s.device,
              inputs=[nstart, nbr, x, y, V, s.m, s.zero_grad, s.damage, s.mat_ids, s.body_id,
                      s.cm, s.msp, s.temp, s.h, s.h_p, s.hg_V0, s.hg_w0, s.dim_mode, s.mmask,
                      s.axi_r_min, int(s.axi_conservative_x), int(s.axi_conservative_r), sub,
                      s.hg_star_rate, s.hg_lim_beta, 0.0, out])


class TestHgPairLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = WarpSPHSolver(DECK, device="cuda:0")
        assert s.hg_sts, "the deck must sub-step the damper"
        s._build_neighbour_list()
        s.zero_grad = wp.zeros(s.num_particles, dtype=wp.mat33, device=s.device)
        cls.s = s

    def _pair_run(self, limit):
        s = self.s
        N = s.num_particles
        mat = s.mat_ids.numpy()
        alpha = s.msp.numpy()[mat, MSP_HG_ALPHA]
        i, j = np.where(alpha > 0.0)[0][:2]
        # i and j are each other's only neighbour
        nstart = np.zeros(N + 1, dtype=np.int64)  # int64 offsets, as the solver builds them
        nstart[i + 1:] += 1
        nstart[j + 1:] += 1
        nbr = np.array([[j, i] if i < j else [i, j]], dtype=np.int32)  # 2-D, as the solver's list
        x = s.x.numpy().copy()
        V = s.V.numpy().copy()
        h = float(s.h_p.numpy()[i]) if s.var_h else s.h
        x[j] = x[i] + np.array([0.06 * h, 0.0, 0.0], dtype=np.float32)
        V[i] = V[j] = 3.0 * s.hg_V0
        y = np.zeros((N, 3), dtype=np.float32)
        y[i, 0], y[j, 0] = 1.0, -1.0
        sub = 1.25 / s.hg_rate
        d = s.device
        nstart_w = wp.array(nstart, dtype=wp.int64, device=d)
        nbr_w = wp.array(nbr, dtype=int, device=d)
        x_w = wp.array(x, dtype=wp.vec3, device=d)
        V_w = wp.array(V, dtype=float, device=d)
        y_w = wp.array(y, dtype=wp.vec3, device=d)
        out = wp.zeros(N, dtype=wp.vec3, device=d)
        m = s.m.numpy().astype(np.float64)
        rel = [float(y[i, 0] - y[j, 0])]
        ke = [0.5 * (m[i] * y[i, 0] ** 2 + m[j] * y[j, 0] ** 2)]
        mom = [m[i] * y[i, 0] + m[j] * y[j, 0]]
        for _ in range(2):
            _launch(s, nstart_w, nbr_w, x_w, y_w, V_w, sub if limit else 0.0, out)
            wp.launch(sts_stage_kernel, dim=N, device=d, inputs=[y_w, out, sub])
            yy = y_w.numpy().astype(np.float64)
            rel.append(yy[i, 0] - yy[j, 0])
            ke.append(0.5 * (m[i] * yy[i] @ yy[i] + m[j] * yy[j] @ yy[j]))
            mom.append(m[i] * yy[i, 0] + m[j] * yy[j, 0])
        return np.array(rel), np.array(ke), np.array(mom)

    def test_unlimited_pair_is_unstable(self):
        rel, ke, _ = self._pair_run(limit=False)
        self.assertGreater(abs(rel[1]), abs(rel[0]), f"relative velocity {rel}")
        self.assertGreater(ke[-1], ke[0])

    def test_limited_pair_decays(self):
        rel, ke, mom = self._pair_run(limit=True)
        for a, b in zip(rel[:-1], rel[1:]):
            # with sub (c_ij + c_ji) clamped to 1, one sub-step removes the relative velocity
            # up to rounding
            self.assertTrue(b * a >= 0.0 or abs(b) <= 1.0e-5 * abs(a),
                            f"relative velocity changes sign: {rel}")
            self.assertLessEqual(abs(b), abs(a), f"relative velocity grows: {rel}")
        self.assertLess(ke[-1], ke[0])
        self.assertLess(abs(mom[-1] - mom[0]), 1.0e-6 * np.sqrt(2.0 * ke[0] * self.s.m.numpy().max()))

    def test_lattice_unchanged(self):
        s = self.s
        N = s.num_particles
        rng = np.random.default_rng(3)
        y = wp.array(rng.standard_normal((N, 3)).astype(np.float32), dtype=wp.vec3, device=s.device)
        a0 = wp.zeros(N, dtype=wp.vec3, device=s.device)
        a1 = wp.zeros(N, dtype=wp.vec3, device=s.device)
        sub = s.dt / max(1, int(s.hg_sts_last))
        _launch(s, s.nstart, s.nbr, s.x, y, s.V, 0.0, a0)
        _launch(s, s.nstart, s.nbr, s.x, y, s.V, sub, a1)
        self.assertTrue(np.array_equal(a0.numpy(), a1.numpy()))
        self.assertTrue(np.any(a0.numpy() != 0.0))


if __name__ == "__main__":
    unittest.main()
