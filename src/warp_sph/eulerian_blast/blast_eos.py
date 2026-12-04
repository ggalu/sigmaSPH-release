# -*- coding: utf-8 -*-
"""
Equations of state and detonation physics for the Eulerian compressible blast solver.
Provides Ideal Gas and JWL (Jones-Wilkins-Lee) EOS functions in NVIDIA Warp.
"""
import warp as wp


# --------------------------------------------------------------------------- #
#  Ideal Gas Equation of State (Air)
# --------------------------------------------------------------------------- #
@wp.func
def ideal_gas_pressure(rho: float, e_int: float, gamma: float) -> float:
    """Ideal gas pressure: p = (gamma - 1) * rho * max(e_int, 0)."""
    return (gamma - 1.0) * rho * wp.max(e_int, 0.0)


@wp.func
def ideal_gas_sound_speed_sq(rho: float, p: float, gamma: float, rho_floor: float = 1.0e-12) -> float:
    """Sound speed squared for ideal gas: c^2 = gamma * p / rho."""
    p_safe = wp.max(p, 0.0)
    rho_safe = wp.max(rho, rho_floor)
    return gamma * p_safe / rho_safe


@wp.func
def ideal_gas_internal_energy(rho: float, p: float, gamma: float, rho_floor: float = 1.0e-12) -> float:
    """Internal energy per unit mass for ideal gas: e = p / ((gamma - 1) * rho)."""
    rho_safe = wp.max(rho, rho_floor)
    return p / ((gamma - 1.0) * rho_safe)


# --------------------------------------------------------------------------- #
#  JWL Equation of State (High Explosive Detonation Products)
# --------------------------------------------------------------------------- #
@wp.func
def jwl_pressure(
    rho: float,
    e_int: float,
    rho0: float,
    A: float,
    B: float,
    R1: float,
    R2: float,
    omega: float,
    v_min: float,
    rho_floor: float = 1.0e-12,
) -> float:
    """
    Standard JWL (Jones-Wilkins-Lee) pressure:
    p = A (1 - omega/(R1 V)) exp(-R1 V) + B (1 - omega/(R2 V)) exp(-R2 V) + omega rho e,
    where V = rho0 / rho floored at v_min.
    """
    rho_safe = wp.max(rho, rho_floor)
    V = wp.max(rho0 / rho_safe, v_min)
    e1 = wp.exp(-R1 * V)
    e2 = wp.exp(-R2 * V)
    e_safe = wp.max(e_int, 0.0)

    p_jwl = (
        A * (1.0 - omega / (R1 * V)) * e1
        + B * (1.0 - omega / (R2 * V)) * e2
        + omega * rho_safe * e_safe
    )
    return wp.max(p_jwl, 0.0)


@wp.func
def jwl_internal_energy(
    rho: float,
    p: float,
    rho0: float,
    A: float,
    B: float,
    R1: float,
    R2: float,
    omega: float,
    v_min: float,
    rho_floor: float = 1.0e-12,
) -> float:
    """Internal energy e consistent with JWL pressure p and density rho."""
    rho_safe = wp.max(rho, rho_floor)
    V = wp.max(rho0 / rho_safe, v_min)
    e1 = wp.exp(-R1 * V)
    e2 = wp.exp(-R2 * V)
    f = A * (1.0 - omega / (R1 * V)) * e1 + B * (1.0 - omega / (R2 * V)) * e2
    p_safe = wp.max(p, 0.0)
    e_val = (p_safe - f) / (omega * rho_safe)
    return wp.max(e_val, 0.0)


@wp.func
def jwl_sound_speed_sq(
    rho: float,
    e_int: float,
    rho0: float,
    A: float,
    B: float,
    R1: float,
    R2: float,
    omega: float,
    v_min: float,
    D: float,
    rho_floor: float = 1.0e-12,
) -> float:
    """
    Acoustic sound speed squared for JWL products:
    c^2 = -(V/rho) * fp + omega * e + omega * p / rho.
    Floored at the ideal gas limit omega*(1+omega)*e and at (1e-3 D)^2.
    """
    rho_safe = wp.max(rho, rho_floor)
    V = wp.max(rho0 / rho_safe, v_min)
    e1 = wp.exp(-R1 * V)
    e2 = wp.exp(-R2 * V)
    e_safe = wp.max(e_int, 0.0)

    f = A * (1.0 - omega / (R1 * V)) * e1 + B * (1.0 - omega / (R2 * V)) * e2
    fp = (
        A * e1 * (omega / (R1 * V * V) - R1 + omega / V)
        + B * e2 * (omega / (R2 * V * V) - R2 + omega / V)
    )
    p = f + omega * rho_safe * e_safe
    c_sq = -(V / rho_safe) * fp + omega * e_safe + omega * p / rho_safe
    c_floor = 1.0e-3 * D
    return wp.max(c_sq, wp.max(omega * (1.0 + omega) * e_safe, c_floor * c_floor))


# --------------------------------------------------------------------------- #
#  Mixture Thermodynamics (Air + JWL Products)
# --------------------------------------------------------------------------- #
@wp.func
def mixture_pressure(
    rho: float,
    e_int: float,
    phi: float,
    gamma_air: float,
    rho0: float,
    A: float,
    B: float,
    R1: float,
    R2: float,
    omega: float,
    v_min: float,
    rho_floor: float = 1.0e-12,
) -> float:
    """Computes mixture pressure as mass-fraction weighted combination of air and JWL products."""
    phi_clamped = wp.clamp(phi, 0.0, 1.0)
    p_air = ideal_gas_pressure(rho, e_int, gamma_air)
    if phi_clamped <= 0.0:
        return p_air
    p_jwl = jwl_pressure(rho, e_int, rho0, A, B, R1, R2, omega, v_min, rho_floor)
    if phi_clamped >= 1.0:
        return p_jwl
    return (1.0 - phi_clamped) * p_air + phi_clamped * p_jwl


@wp.func
def mixture_sound_speed_sq(
    rho: float,
    p: float,
    e_int: float,
    phi: float,
    gamma_air: float,
    rho0: float,
    A: float,
    B: float,
    R1: float,
    R2: float,
    omega: float,
    v_min: float,
    D: float,
    rho_floor: float = 1.0e-12,
) -> float:
    """Computes mixture sound speed squared."""
    phi_clamped = wp.clamp(phi, 0.0, 1.0)
    c_air_sq = ideal_gas_sound_speed_sq(rho, p, gamma_air, rho_floor)
    if phi_clamped <= 0.0:
        return c_air_sq
    c_jwl_sq = jwl_sound_speed_sq(rho, e_int, rho0, A, B, R1, R2, omega, v_min, D, rho_floor)
    if phi_clamped >= 1.0:
        return c_jwl_sq
    return (1.0 - phi_clamped) * c_air_sq + phi_clamped * c_jwl_sq


@wp.func
def mixture_internal_energy(
    rho: float,
    p: float,
    phi: float,
    lambda_burn: float,
    gamma_air: float,
    rho0: float,
    A: float,
    B: float,
    R1: float,
    R2: float,
    omega: float,
    v_min: float,
    p0_unreacted: float,
    e0_unreacted: float,
    rho_floor: float = 1.0e-12,
) -> float:
    """
    Computes exact analytical internal energy consistent with multi-material mixture pressure:
    p = (1 - phi) * p_air(rho, e) + phi * [lambda * p_jwl(rho, e) + (1 - lambda) * p0].
    Solving for e yields:
    e = (p - phi*lambda*f_jwl - phi*(1-lambda)*p0) / (rho * [(1-phi)*(gamma-1) + phi*lambda*omega]) + phi*(1-lambda)*e0.
    """
    phi_c = wp.clamp(phi, 0.0, 1.0)
    lam_c = wp.clamp(lambda_burn, 0.0, 1.0)
    rho_safe = wp.max(rho, rho_floor)
    p_safe = wp.max(p, 0.0)

    if phi_c <= 0.0:
        return ideal_gas_internal_energy(rho_safe, p_safe, gamma_air, rho_floor)

    denom_coef = (1.0 - phi_c) * (gamma_air - 1.0) + phi_c * lam_c * omega
    if denom_coef < 1.0e-5:
        return e0_unreacted

    V = wp.max(rho0 / rho_safe, v_min)
    e1 = wp.exp(-R1 * V)
    e2 = wp.exp(-R2 * V)
    f_jwl = A * (1.0 - omega / (R1 * V)) * e1 + B * (1.0 - omega / (R2 * V)) * e2

    numer = p_safe - phi_c * lam_c * f_jwl - phi_c * (1.0 - lam_c) * p0_unreacted
    denom = rho_safe * denom_coef
    e_val = numer / denom + phi_c * (1.0 - lam_c) * e0_unreacted
    return wp.max(e_val, 0.0)


# --------------------------------------------------------------------------- #
#  Programmed Burn Detonation Wave Tracking
# --------------------------------------------------------------------------- #
@wp.func
def eval_programmed_burn(
    pos: wp.vec3,
    det_pos: wp.vec3,
    det_time: float,
    det_vel: float,
    burn_width: float,
    current_time: float,
) -> float:
    """
    Computes reaction burn progress fraction lambda in [0, 1] based on
    spherical detonation wave arrival from det_pos at velocity det_vel.
    """
    dist = wp.length(pos - det_pos)
    t_front = det_time + dist / det_vel
    if current_time <= t_front:
        return 0.0
    bw = wp.max(burn_width, 1.0e-6)
    delta_t = (current_time - t_front) / (bw / det_vel)
    return wp.clamp(delta_t, 0.0, 1.0)
