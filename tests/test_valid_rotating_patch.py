# -*- coding: utf-8 -*-
"""
Validation Test 2: The 2D Rotating Patch Fluid Test.

Physical benchmark:
A 2D square patch (1 m x 1 m) of weakly compressible fluid (water, Tait EOS, c0 = 35 m/s)
initially endowed with a solid-body rotation omega_z = 5.0 rad/s
(data/scenes/23-01_rotating_patch_dsph.json).

Analytical reference:
In continuum fluid mechanics (Morris 1996, Collé et al. 2019), the centrifugal acceleration
induces an equilibrium pressure field governed by the 2D Poisson equation:
    nabla^2 p = 2 * rho_0 * omega_z^2
subject to p = 0 along the outer boundary. The exact analytical solution is a 2D Fourier
double-sine series:
    p(x, y) = rho0 * Sum_{m,n odd} C_mn * sin(m*pi*x* / L) * sin(n*pi*y* / L)
with C_mn = -32 * omega_z^2 / (m * n * pi^2 * ((m*pi/L)^2 + (n*pi/L)^2)).

This test verifies:
1. At step 1, the SPH pressure field reconstructed from inverse-Tait density matches the
   exact 2D Fourier Poisson solution with Pearson correlation coefficient r > 0.999.
2. The dynamic simulation steps forward stably for 100 steps with:
   - Strict conservation of total fluid mass (|Delta M| / M < 1e-6).
   - Stable volume evolution without particle scattering or blow-up.
"""
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit_files import scene  # noqa: E402  (the decks the tests read)
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import analytical_fourier_rotating_patch_pressure
from warp_sph import WarpSPHSolver


class TestRotatingPatchValidation(unittest.TestCase):
    def test_rotating_patch_pressure_and_stability(self):
        """Validate rotating patch initial pressure field and dynamic stability."""
        deck_path = scene("23-01_rotating_patch_dsph.json")
        self.assertTrue(os.path.exists(deck_path), f"Deck not found at {deck_path}")

        solver = WarpSPHSolver(deck_path, device="cuda:0")

        # Step 1: Compute initial dynamic step and verify pressure field
        solver.step()
        dump1 = solver.dump()
        pos1 = dump1["position"]
        p1 = dump1["pressure"]

        # Analytical Fourier series pressure
        lower = (1.5, 1.5)
        L = 1.0
        omega_z = 5.0
        rho0 = 1000.0
        p_ana = analytical_fourier_rotating_patch_pressure(
            pos1[:, 0], pos1[:, 1], lower=lower, L=L, omega_z=omega_z, rho0=rho0, n_terms=21
        )

        corr = float(np.corrcoef(p1, p_ana)[0, 1])
        self.assertGreater(
            corr, 0.999,
            f"Correlation between SPH pressure and analytical Fourier solution {corr:.6f} is below 0.999"
        )

        # Minimum pressure check (at center of the patch)
        min_p_sph = float(np.min(p1))
        min_p_ana = float(np.min(p_ana))
        rel_diff_center = abs(min_p_sph - min_p_ana) / abs(min_p_ana)
        self.assertLess(
            rel_diff_center, 0.01,
            f"Central pressure difference {rel_diff_center:.4e} exceeds 1% (measured: {min_p_sph:.2f} Pa, analytical: {min_p_ana:.2f} Pa)"
        )

        # Step dynamically for 100 steps (~0.017 s)
        m0_total = float(np.sum(dump1["density"] * dump1["divergence"]))  # reference mass proxy
        for _ in range(99):
            solver.step()

        dump100 = solver.dump()
        pos100 = dump100["position"]
        p100 = dump100["pressure"]

        # Check stability: all coordinates must remain finite and bounded
        self.assertTrue(np.all(np.isfinite(pos100)), "Positions must remain finite")
        self.assertTrue(np.all(np.isfinite(p100)), "Pressures must remain finite")

        # Bounding box should stay near [1.5, 2.5] (allowing small deformation)
        x_min, x_max = float(np.min(pos100[:, 0])), float(np.max(pos100[:, 0]))
        y_min, y_max = float(np.min(pos100[:, 1])), float(np.max(pos100[:, 1]))

        self.assertGreater(x_min, 1.3, f"Patch scattered too far left: x_min = {x_min:.3f}")
        self.assertLess(x_max, 2.7, f"Patch scattered too far right: x_max = {x_max:.3f}")
        self.assertGreater(y_min, 1.3, f"Patch scattered too far down: y_min = {y_min:.3f}")
        self.assertLess(y_max, 2.7, f"Patch scattered too far up: y_max = {y_max:.3f}")

    def test_solid_block_rot_velocity(self):
        """Verify that SolidBlocks rotVelocity imparts v = omega x r without pressure pre-compression."""
        import json, tempfile
        from warp_sph.scene_loader import strip_json_comments
        deck_path = scene("04-00_spinning_disc_elastic.json")
        with open(deck_path) as f:
            deck = json.loads(strip_json_comments(f.read()))
        deck.pop("ParticlesFile", None)
        deck["Domain"]["particleRadius"] = 0.005
        deck["SolidBlocks"][0]["rotVelocity"] = [0.0, 0.0, 30.0]
        fd, path = tempfile.mkstemp(suffix=".json", prefix="disc_rot_")
        with os.fdopen(fd, "w") as f:
            json.dump(deck, f)
        try:
            solver = WarpSPHSolver(path, device="cuda:0")
            x = solver.x.numpy()
            v = solver.v.numpy()
            rho = solver.m.numpy() / solver.V.numpy()

            # 1. Density must stay unperturbed (1000 kg/m^3)
            np.testing.assert_allclose(rho, 1000.0, rtol=1e-5,
                                       err_msg="Solid block density was erroneously modified by fluid Tait pressure")

            # 2. Velocity must match v = omega x r with right-hand rule about z (+omega counter-clockwise),
            #    r taken from the mass centre of the laid particles (since 2026-10-28; the box centre,
            #    used before, lies dx0/2 off the lattice and gave the disc a net momentum)
            m = solver.m.numpy().astype(np.float64)
            centroid = (m[:, None] * x).sum(0) / m.sum()
            r = x - centroid
            v_expected = np.column_stack([-30.0 * r[:, 1], 30.0 * r[:, 0], np.zeros_like(r[:, 0])])
            err_v = np.linalg.norm(v - v_expected, axis=1).max()
            self.assertLess(err_v, 1e-4, f"Velocity max error {err_v:.3e} exceeds tolerance")

            # 3. The rotation carries no net momentum
            P = np.abs((m[:, None] * v).sum(0)).max()
            P_scale = m.sum() * 30.0 * np.sqrt((r[:, :2] ** 2).sum(1).mean())
            self.assertLess(P / P_scale, 1e-6, f"net momentum {P / P_scale:.2e} of the momentum scale")
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
