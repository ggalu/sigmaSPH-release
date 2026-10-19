# -*- coding: utf-8 -*-
"""
Verification Test 4: Radial Return Plasticity (Linear J2 and Johnson-Cook).

Mathematical principle:
The classical radial return algorithm projects an elastic trial stress s^trial back
onto the von Mises yield surface f(s) = sigma_eq - sigma_y <= 0:
1. Sub-yield regime:
   sigma_eq^trial < sigma_y0  =>  Delta(eps_p) = 0, s^{n+1} = s^trial.
2. Super-yield regime with linear isotropic hardening:
   sigma_eq^trial > sigma_y0  =>
   Delta(eps_p) = (sigma_eq^trial - sigma_y0) / (3*G + H)
   sigma_eq^{n+1} = sigma_y0 + H * Delta(eps_p)
   s^{n+1} = (sigma_eq^{n+1} / sigma_eq^trial) * s^trial.
3. Johnson-Cook return mapping:
   sigma_y = [A + B * (eps_p)^n] * [1 + C * ln(eps_dot*)] * [1 - (T*)^m]
   Solved via bracketed Newton-bisection in Warp to find Delta(eps_p) such that
   sigma_eq^trial - 3*G*Delta(eps_p) = sigma_y(eps_p + Delta(eps_p)).

This test verifies:
1. Sub-yield state remains strictly elastic (Delta(eps_p) == 0).
2. Super-yield linear J2 matches the exact closed-form Delta(eps_p) and sigma_eq.
3. Johnson-Cook plastic strain increment and flow stress match the analytical return.
"""
import math
import os
import sys
import unittest
import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testkit import make_solver, interior_mask


class TestPlasticityReturn(unittest.TestCase):
    def test_linear_j2_radial_return(self):
        """Verify linear J2 radial return: sub-yield and super-yield exact closed forms."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (0.0, 0.0, 0.0)
        h = 3.0 * dx0

        E = 1.0e7
        nu = 0.3
        G = E / (2.0 * (1.0 + nu))
        sigma_y0 = 2.0e5   # 200 kPa yield strength
        H = 5.0e5          # 500 kPa hardening modulus

        solver = make_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            E=E, nu=nu, yield_stress=sigma_y0, hardening_modulus=H,
            plasticity_model="linear", kernel_correction=True, pst_enabled=False
        )
        pos = solver.dump()["position"]
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)
        n_p = solver.num_particles

        # 1. Sub-yield check: impose small shear rate
        # v(x, y) = [gamma_dot * y, 0, 0] with gamma_dot such that sigma_eq^trial < sigma_y0
        dt0 = float(solver.dt)
        gamma_dot_sub = 0.5 * sigma_y0 / (math.sqrt(3.0) * G * dt0)
        v_sub = np.zeros_like(pos)
        v_sub[:, 0] = gamma_dot_sub * pos[:, 1]
        solver.v = wp.from_numpy(v_sub.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        solver.step()
        dump_sub = solver.dump()
        eps_p_sub = dump_sub["eps_plastic"][int_mask]
        self.assertEqual(
            np.max(eps_p_sub), 0.0,
            "Plastic strain must be strictly zero below yield"
        )

        # 2. Super-yield check: reset state and impose large shear rate
        solver = make_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            E=E, nu=nu, yield_stress=sigma_y0, hardening_modulus=H,
            plasticity_model="linear", kernel_correction=True, pst_enabled=False
        )
        dt = float(solver.dt)
        # Choose shear rate to produce trial von Mises stress ~ 2.5 * sigma_y0
        target_trial_vm = 2.5 * sigma_y0
        gamma_dot_super = target_trial_vm / (math.sqrt(3.0) * G * dt)

        v_super = np.zeros_like(pos)
        v_super[:, 0] = gamma_dot_super * pos[:, 1]
        solver.v = wp.from_numpy(v_super.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        solver.step()
        dump_super = solver.dump()
        eps_p_super = dump_super["eps_plastic"][int_mask]
        vm_super = dump_super["von_mises"][int_mask]

        # Analytical prediction:
        # Effective strain increment in pure shear: Delta(e_xy) = 0.5 * gamma_dot * dt
        # Trial deviatoric stress: s_xy^trial = 2 * G * Delta(e_xy) = G * gamma_dot * dt
        # Trial von Mises: sigma_eq^trial = sqrt(3) * s_xy^trial
        # Theoretical Delta(eps_p) = (sigma_eq^trial - sigma_y0) / (3*G + H)
        # Theoretical sigma_eq = sigma_y0 + H * Delta(eps_p)
        actual_trial_vm = math.sqrt(3.0) * G * gamma_dot_super * dt
        expected_deps_p = (actual_trial_vm - sigma_y0) / (3.0 * G + H)
        expected_vm = sigma_y0 + H * expected_deps_p

        measured_deps_p = np.mean(eps_p_super)
        measured_vm = np.mean(vm_super)

        rel_err_deps_p = abs(measured_deps_p - expected_deps_p) / expected_deps_p
        rel_err_vm = abs(measured_vm - expected_vm) / expected_vm

        self.assertLess(
            rel_err_deps_p, 0.02,
            f"Plastic strain increment error {rel_err_deps_p:.4e} exceeds 2% (measured: {measured_deps_p:.6e}, expected: {expected_deps_p:.6e})"
        )
        self.assertLess(
            rel_err_vm, 0.01,
            f"Converged von Mises stress error {rel_err_vm:.4e} exceeds 1% (measured: {measured_vm:.4e}, expected: {expected_vm:.4e})"
        )

    def test_johnson_cook_plasticity(self):
        """Verify Johnson-Cook plasticity return mapping on a yielding block."""
        dx0 = 0.01
        size = (0.20, 0.20, 0.01)
        lower = (0.0, 0.0, 0.0)
        h = 3.0 * dx0

        E = 1.0e7
        nu = 0.3
        G = E / (2.0 * (1.0 + nu))
        A = 2.0e5       # Initial yield stress [Pa]
        B = 5.0e5       # Hardening modulus [Pa]
        n_exp = 0.5     # Hardening exponent
        C_rate = 0.0    # Rate independence for clean algebraic test
        T0 = 293.15
        Tm = 1793.15
        m_exp = 1.0

        jc_dict = {
            "A": A, "B": B, "n": n_exp, "C": C_rate,
            "eps0_dot": 1.0, "T0": T0, "Tm": Tm, "m": m_exp, "Cp": 500.0
        }

        solver = make_solver(
            lower=lower, size=size, dx0=dx0, dim_mode=1,
            E=E, nu=nu, yield_stress=A, plasticity_model="johnson_cook",
            jc_params=jc_dict, kernel_correction=True, pst_enabled=False
        )
        pos = solver.dump()["position"]
        int_mask = interior_mask(pos, lower, size, margin=1.5 * h)

        # Impose shear straining
        dt = float(solver.dt)
        target_trial_vm = 2.5 * A
        gamma_dot = target_trial_vm / (math.sqrt(3.0) * G * dt)

        v_np = np.zeros_like(pos)
        v_np[:, 0] = gamma_dot * pos[:, 1]
        solver.v = wp.from_numpy(v_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")

        solver.step()
        dump = solver.dump()
        eps_p = dump["eps_plastic"][int_mask]
        vm = dump["von_mises"][int_mask]

        measured_deps_p = float(np.mean(eps_p))
        measured_vm = float(np.mean(vm))

        # Residual of the radial return equation:
        # f(deps_p) = sigma_eq^trial - 3*G*deps_p - (A + B * (deps_p)^n) = 0
        actual_trial_vm = math.sqrt(3.0) * G * gamma_dot * dt
        jc_flow_stress = A + B * (measured_deps_p ** n_exp)
        radial_return_stress = actual_trial_vm - 3.0 * G * measured_deps_p

        consistency_error = abs(radial_return_stress - jc_flow_stress) / A
        self.assertLess(
            consistency_error, 0.01,
            f"Johnson-Cook radial return consistency error {consistency_error:.4e} exceeds 1%"
        )
        self.assertAlmostEqual(
            measured_vm, jc_flow_stress, delta=0.02 * A,
            msg=f"Von Mises stress {measured_vm:.4e} did not converge to JC flow stress {jc_flow_stress:.4e}"
        )


if __name__ == "__main__":
    unittest.main()
