# -*- coding: utf-8 -*-
"""
Plane-stress constitutive models for thin-walled shell finite elements.
Links directly to sigmaSPH MaterialRecord and provides:
  - Isotropic linear elasticity
  - J2 / von Mises elastoplasticity with linear isotropic hardening
  - Johnson-Cook rate-dependent plasticity
All return mappings are closed-form in 1D mean/deviatoric coordinates without matrix inversion.
"""
from __future__ import annotations

from typing import Any, Dict
import numpy as np
import warp as wp

from ..materials import (
    MaterialRecord,
    PLASTICITY_NONE,
    PLASTICITY_LINEAR,
    PLASTICITY_JOHNSON_COOK,
)

# Number of state history floats stored per Gauss point:
# [0] = eps_p_bar (equivalent plastic strain)
# [1] = eps_p_11 (plastic strain tensor 11)
# [2] = eps_p_22 (plastic strain tensor 22)
# [3] = eps_p_12 (plastic strain tensor 12, tensorial shear)
# [4] = eps_33_inc (incremental normal thickness strain)
STATE_SIZE = 5


# ---------------------------------------------------------------------------
# Warp Functions for Constitutive Updates
# ---------------------------------------------------------------------------

@wp.func
def plane_stress_elastic_update(
    eps: wp.mat22,
    gamma: wp.vec2,
    E: float,
    nu: float,
    G: float,
    ks: float,
) -> tuple[wp.mat22, wp.vec2, float]:
    """
    Isotropic linear elasticity in plane stress (sigma_33 = 0).
    Returns (sigma, tau, eps33_inc).
    """
    denom = 1.0 - nu * nu
    c11 = E / denom
    c12 = nu * E / denom

    s11 = c11 * eps[0, 0] + c12 * eps[1, 1]
    s22 = c12 * eps[0, 0] + c11 * eps[1, 1]
    s12 = 2.0 * G * eps[0, 1]

    sigma = wp.mat22(s11, s12, s12, s22)
    tau = ks * G * gamma
    eps33_inc = - (nu / (1.0 - nu)) * (eps[0, 0] + eps[1, 1])
    return sigma, tau, eps33_inc


@wp.func
def plane_stress_j2_update(
    eps: wp.mat22,
    gamma: wp.vec2,
    E: float,
    nu: float,
    G: float,
    ks: float,
    yield_stress: float,
    hardening: float,
    s0: float,
    s1: float,
    s2: float,
    s3: float,
) -> tuple[wp.mat22, wp.vec2, float, float, float, float, float]:
    """
    Plane-stress J2 elastoplasticity with linear isotropic hardening.
    Uses 1D Newton-Raphson return mapping in decoupled mean/deviatoric coordinates.
    Returns (sigma, tau, eps33_inc, s0_out, s1_out, s2_out, s3_out).
    """
    denom = 1.0 - nu * nu
    c11 = E / denom
    c12 = nu * E / denom
    k2d = E / (2.0 * (1.0 - nu))

    # Elastic trial strain relative to committed plastic strain
    e11_tr = eps[0, 0] - s1
    e22_tr = eps[1, 1] - s2
    e12_tr = eps[0, 1] - s3

    # Trial stress
    s11_tr = c11 * e11_tr + c12 * e22_tr
    s22_tr = c12 * e11_tr + c11 * e22_tr
    s12_tr = 2.0 * G * e12_tr

    # Decompose into mean and deviatoric differences
    sm_tr = 0.5 * (s11_tr + s22_tr)
    sd_tr = 0.5 * (s11_tr - s22_tr)

    # Von Mises effective trial stress
    sig_bar_tr = wp.sqrt(wp.max(sm_tr * sm_tr + 3.0 * (sd_tr * sd_tr + s12_tr * s12_tr), 1.0e-30))

    # Current yield stress
    sig_y = yield_stress + hardening * s0
    f_tr = sig_bar_tr - sig_y

    if f_tr <= 0.0:
        # Purely elastic step
        sigma = wp.mat22(s11_tr, s12_tr, s12_tr, s22_tr)
        tau = ks * G * gamma
        eps33_inc = - (nu / (1.0 - nu)) * (e11_tr + e22_tr)
        return sigma, tau, eps33_inc, s0, s1, s2, s3

    # Plastic return mapping: solve for x = Delta_gamma / sig_bar >= 0
    # g(x) = sig_bar(x) * (1 + hardening * x) - sig_y = 0
    x = f_tr / wp.max(sig_bar_tr * (3.0 * G + hardening), 1.0e-12)

    for _iter in range(6):
        dm = 1.0 + k2d * x
        dd = 1.0 + 3.0 * G * x
        sm = sm_tr / dm
        sd = sd_tr / dd
        s12 = s12_tr / dd
        sig_bar = wp.sqrt(wp.max(sm * sm + 3.0 * (sd * sd + s12 * s12), 1.0e-30))

        # Analytical rational derivative d(sig_bar)/dx
        dsm_dx = -k2d * sm / dm
        dsd_dx = -3.0 * G * sd / dd
        ds12_dx = -3.0 * G * s12 / dd
        dsig_bar_dx = (sm * dsm_dx + 3.0 * (sd * dsd_dx + s12 * ds12_dx)) / sig_bar

        sig_y_curr = yield_stress + hardening * (s0 + x * sig_bar)
        g_val = sig_bar - sig_y_curr
        dg_dx = dsig_bar_dx - hardening * (sig_bar + x * dsig_bar_dx)

        step = g_val / wp.min(-1.0e-12, dg_dx)
        x = wp.max(0.0, x - step)

    # Converged stresses
    dm_final = 1.0 + k2d * x
    dd_final = 1.0 + 3.0 * G * x
    sm_final = sm_tr / dm_final
    sd_final = sd_tr / dd_final
    s12_final = s12_tr / dd_final

    s11_final = sm_final + sd_final
    s22_final = sm_final - sd_final

    sigma = wp.mat22(s11_final, s12_final, s12_final, s22_final)
    tau = ks * G * gamma

    # Plastic strain increments
    dep_11 = 0.5 * x * (sm_final + 3.0 * sd_final)
    dep_22 = 0.5 * x * (sm_final - 3.0 * sd_final)
    dep_12 = 1.5 * x * s12_final

    sig_bar_final = wp.sqrt(wp.max(sm_final * sm_final + 3.0 * (sd_final * sd_final + s12_final * s12_final), 1.0e-30))
    dep_bar = x * sig_bar_final

    # Thickness strain: elastic + isochoric plastic
    e11_e_new = e11_tr - dep_11
    e22_e_new = e22_tr - dep_22
    eps33_inc = - (nu / (1.0 - nu)) * (e11_e_new + e22_e_new) - (dep_11 + dep_22)

    return (
        sigma,
        tau,
        eps33_inc,
        s0 + dep_bar,
        s1 + dep_11,
        s2 + dep_22,
        s3 + dep_12,
    )


@wp.func
def plane_stress_johnson_cook_update(
    eps: wp.mat22,
    gamma: wp.vec2,
    E: float,
    nu: float,
    G: float,
    ks: float,
    A: float,
    B: float,
    n_exp: float,
    C_rate: float,
    eps0_dot: float,
    dt: float,
    s0: float,
    s1: float,
    s2: float,
    s3: float,
) -> tuple[wp.mat22, wp.vec2, float, float, float, float, float]:
    """
    Plane-stress Johnson-Cook plasticity with strain hardening and rate sensitivity:
        sigma_y = (A + B * (eps_bar)^n) * (1 + C * ln(max(1.0, eps_dot / eps0_dot)))
    """
    denom = 1.0 - nu * nu
    c11 = E / denom
    c12 = nu * E / denom
    k2d = E / (2.0 * (1.0 - nu))

    e11_tr = eps[0, 0] - s1
    e22_tr = eps[1, 1] - s2
    e12_tr = eps[0, 1] - s3

    s11_tr = c11 * e11_tr + c12 * e22_tr
    s22_tr = c12 * e11_tr + c11 * e22_tr
    s12_tr = 2.0 * G * e12_tr

    sm_tr = 0.5 * (s11_tr + s22_tr)
    sd_tr = 0.5 * (s11_tr - s22_tr)
    sig_bar_tr = wp.sqrt(wp.max(sm_tr * sm_tr + 3.0 * (sd_tr * sd_tr + s12_tr * s12_tr), 1.0e-30))

    # Evaluate yield stress at current committed state
    hardening_term = A + B * wp.pow(wp.max(s0, 0.0), n_exp)
    sig_y = hardening_term
    f_tr = sig_bar_tr - sig_y

    if f_tr <= 0.0:
        sigma = wp.mat22(s11_tr, s12_tr, s12_tr, s22_tr)
        tau = ks * G * gamma
        eps33_inc = - (nu / (1.0 - nu)) * (e11_tr + e22_tr)
        return sigma, tau, eps33_inc, s0, s1, s2, s3

    # Newton-Raphson return mapping
    eff_mod = 3.0 * G + wp.max(0.0, B * n_exp * wp.pow(wp.max(s0, 1.0e-6), n_exp - 1.0))
    x = f_tr / wp.max(sig_bar_tr * eff_mod, 1.0e-12)

    for _iter in range(5):
        dm = 1.0 + k2d * x
        dd = 1.0 + 3.0 * G * x
        sm = sm_tr / dm
        sd = sd_tr / dd
        s12 = s12_tr / dd
        sig_bar = wp.sqrt(wp.max(sm * sm + 3.0 * (sd * sd + s12 * s12), 1.0e-30))

        dsm_dx = -k2d * sm / dm
        dsd_dx = -3.0 * G * sd / dd
        ds12_dx = -3.0 * G * s12 / dd
        dsig_bar_dx = (sm * dsm_dx + 3.0 * (sd * dsd_dx + s12 * ds12_dx)) / sig_bar

        p_strain = s0 + x * sig_bar
        flow_stress = A + B * wp.pow(wp.max(p_strain, 0.0), n_exp)

        # Rate sensitivity multiplier
        rate_mult = 1.0
        if C_rate > 0.0 and dt > 1.0e-12:
            eps_dot = (x * sig_bar) / dt
            if eps_dot > eps0_dot and eps0_dot > 0.0:
                rate_mult = 1.0 + C_rate * wp.log(eps_dot / eps0_dot)

        sig_y_curr = flow_stress * rate_mult
        g_val = sig_bar - sig_y_curr

        h_prime = B * n_exp * wp.pow(wp.max(p_strain, 1.0e-6), n_exp - 1.0)
        dg_dx = dsig_bar_dx - h_prime * rate_mult * (sig_bar + x * dsig_bar_dx)

        step = g_val / wp.min(-1.0e-12, dg_dx)
        x = wp.max(0.0, x - step)

    dm_final = 1.0 + k2d * x
    dd_final = 1.0 + 3.0 * G * x
    sm_final = sm_tr / dm_final
    sd_final = sd_tr / dd_final
    s12_final = s12_tr / dd_final

    sigma = wp.mat22(sm_final + sd_final, s12_final, s12_final, sm_final - sd_final)
    tau = ks * G * gamma

    dep_11 = 0.5 * x * (sm_final + 3.0 * sd_final)
    dep_22 = 0.5 * x * (sm_final - 3.0 * sd_final)
    dep_12 = 1.5 * x * s12_final

    sig_bar_final = wp.sqrt(wp.max(sm_final * sm_final + 3.0 * (sd_final * sd_final + s12_final * s12_final), 1.0e-30))
    dep_bar = x * sig_bar_final

    e11_e_new = e11_tr - dep_11
    e22_e_new = e22_tr - dep_22
    eps33_inc = - (nu / (1.0 - nu)) * (e11_e_new + e22_e_new) - (dep_11 + dep_22)

    return (
        sigma,
        tau,
        eps33_inc,
        s0 + dep_bar,
        s1 + dep_11,
        s2 + dep_22,
        s3 + dep_12,
    )


# ---------------------------------------------------------------------------
# Host-side extraction of material parameters from sigmaSPH MaterialRecord
# ---------------------------------------------------------------------------

def extract_shell_material_constants(mat: MaterialRecord) -> Dict[str, Any]:
    """
    Extracts elasticity and plasticity constants from a sigmaSPH MaterialRecord
    configured for shell finite elements.
    """
    rho0 = float(mat.density0)
    G = float(mat.G)
    K = float(mat.K)

    # Derive Young's modulus E and Poisson's ratio nu
    if G > 0.0 and K > 0.0:
        E = float((9.0 * K * G) / (3.0 * K + G))
        nu = float((3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G)))
    elif G > 0.0:
        nu = 0.3
        E = float(2.0 * G * (1.0 + nu))
        K = float(E / (3.0 * (1.0 - 2.0 * nu)))
    else:
        E = 70.0e9
        nu = 0.33
        G = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))

    p_type = mat.plasticity_type
    p_params = np.asarray(mat.plasticity_params, dtype=np.float32)

    yield_stress = 0.0
    hardening = 0.0
    A = 0.0
    B = 0.0
    n_exp = 0.0
    C_rate = 0.0
    eps0_dot = 1.0

    if p_type == PLASTICITY_LINEAR:
        yield_stress = float(p_params[0])
        hardening = float(p_params[1])
    elif p_type == PLASTICITY_JOHNSON_COOK:
        A = float(p_params[0])
        B = float(p_params[1])
        n_exp = float(p_params[2])
        C_rate = float(p_params[3])
        eps0_dot = float(p_params[4]) if p_params[4] > 0.0 else 1.0
        yield_stress = A

    # Dilatational in-plane wave speed for Courant timestep
    c_membrane = float(np.sqrt(E / (rho0 * (1.0 - nu * nu))))

    return {
        "density": rho0,
        "E": E,
        "nu": nu,
        "G": G,
        "K": K,
        "c_membrane": c_membrane,
        "plasticity_type": p_type,
        "yield_stress": yield_stress,
        "hardening": hardening,
        "A": A,
        "B": B,
        "n_exp": n_exp,
        "C_rate": C_rate,
        "eps0_dot": eps0_dot,
    }
