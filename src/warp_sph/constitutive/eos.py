# -*- coding: utf-8 -*-
"""
Equations of State (EOS) and Sound Speed Clamp Subroutines.

Implements:
- Linear and Tait EOS
- Polynomial Mie-Grüneisen EOS (EOS003)
- Holmquist-Johnson-Cook (HJC) compaction EOS (EOS004)
- Jones-Wilkins-Lee (JWL) explosive product EOS (EOS002)
- Low density foam EOS (LAMÉ 4.26): crushed skeleton plus cell air
"""
import warp as wp
from .common import (
    HSV_LDF_DEV,
    HSV_LDF_EV,
    HSV_MU_MAX,
    HSV_PAIR,
    HSV_FP_P,
    CM_G,
    CM_P_MIN,
    CM_RHO0,
    FP_K,
    LDF_EPSA,
    LDF_JMIN,
    LDF_NAIR,
    LDF_PHI,
    LDF_P0,
    ldf_sig_bar,
    ldf_switch,
    HJE_K,
    HJE_K1,
    HJE_K1MU,
    HJE_K2,
    HJE_K3,
    HJE_KLOCK,
    HJE_MUC,
    HJE_MUL,
    HJE_MUPB,
    HJE_MUPL,
    HJE_PC,
    JWL_A,
    JWL_B,
    JWL_D,
    JWL_OMEGA,
    JWL_R1,
    JWL_R2,
    JWL_VMIN,
    LT_GAMMA,
    LT_S,
    MG_C0,
    MG_C1,
    MG_C2,
    MG_C3,
    MG_C4,
    MG_C5,
    MG_CREF,
    MG_LIN,
)


@wp.func
def hjc_envelope(mu: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS004 hjc_envelope."""
    p = float(0.0)
    if mu <= cm[mi, off + HJE_MUC]:
        p = cm[mi, off + HJE_K] * mu
    elif mu <= cm[mi, off + HJE_MUPL]:
        p = cm[mi, off + HJE_PC] + cm[mi, off + HJE_KLOCK] * (mu - cm[mi, off + HJE_MUC])
    else:
        mul = cm[mi, off + HJE_MUL]
        x = (mu - mul) / (1.0 + mul)
        p = x * (cm[mi, off + HJE_K1] + x * (cm[mi, off + HJE_K2] + x * cm[mi, off + HJE_K3]))
    return p


@wp.func
def hjc_unload_modulus(mu_max: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS004 hjc_unload_modulus."""
    muc = cm[mi, off + HJE_MUC]
    mupl = cm[mi, off + HJE_MUPL]
    K = cm[mi, off + HJE_K]
    k1mu = cm[mi, off + HJE_K1MU]
    k = k1mu
    if mu_max <= muc:
        k = K
    elif mu_max <= mupl:
        F = (mu_max - muc) / (mupl - muc)
        k = (1.0 - F) * K + F * k1mu
    return k


@wp.func
def hjc_pressure(mu: float, mu_max: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS004 hjc_pressure, uncut."""
    mm = wp.max(mu_max, 0.0)
    p = float(0.0)
    if mu >= mm or mm <= cm[mi, off + HJE_MUC]:
        p = hjc_envelope(mu, cm, mi, off)
    else:
        p = hjc_envelope(mm, cm, mi, off) - hjc_unload_modulus(mm, cm, mi, off) * (mm - mu)
    return p


@wp.func
def hjc_plastic_vol_strain(mu_max: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS004 hjc_plastic_vol_strain."""
    mu_p = cm[mi, off + HJE_MUPB]
    if mu_max <= cm[mi, off + HJE_MUC]:
        mu_p = 0.0
    elif mu_max <= cm[mi, off + HJE_MUPL]:
        p_env = cm[mi, off + HJE_PC] + cm[mi, off + HJE_KLOCK] * (mu_max - cm[mi, off + HJE_MUC])
        mu_p = mu_max - p_env / hjc_unload_modulus(mu_max, cm, mi, off)
    return mu_p


@wp.func
def hjc_tangent_bulk(mu: float, mu_max: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS004 hjc_tangent_bulk."""
    k = wp.max(cm[mi, off + HJE_K], hjc_unload_modulus(wp.max(mu_max, 0.0), cm, mi, off))
    if mu > cm[mi, off + HJE_MUPL] and mu >= mu_max:
        mul = cm[mi, off + HJE_MUL]
        x = (mu - mul) / (1.0 + mul)
        k = wp.max(k, (cm[mi, off + HJE_K1] + x * (2.0 * cm[mi, off + HJE_K2]
                                                     + 3.0 * x * cm[mi, off + HJE_K3])) / (1.0 + mul))
    return k


@wp.func
def mg_pressure(rho: float, e: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS003 mie_gruneisen_pressure."""
    rho0 = cm[mi, CM_RHO0]
    C0 = cm[mi, off + MG_C0]
    C1 = cm[mi, off + MG_C1]
    C2 = cm[mi, off + MG_C2]
    C3 = cm[mi, off + MG_C3]
    C4 = cm[mi, off + MG_C4]
    C5 = cm[mi, off + MG_C5]
    mu = rho / rho0 - 1.0
    ev01 = rho0 * e
    p_thermal = (C4 + C5 * mu) * ev01
    p_cold = float(0.0)
    if mu < 0.0 and cm[mi, off + MG_LIN] > 0.5:
        p_cold = C0 + C1 * mu
    else:
        p_cold = C0 + mu * (C1 + mu * (C2 + mu * C3))
    return p_cold + p_thermal


@wp.func
def mg_sound_speed_sq(rho: float, e: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS003 mie_gruneisen_sound_speed_sq."""
    rho0 = cm[mi, CM_RHO0]
    C0 = cm[mi, off + MG_C0]
    C1 = cm[mi, off + MG_C1]
    C2 = cm[mi, off + MG_C2]
    C3 = cm[mi, off + MG_C3]
    C4 = cm[mi, off + MG_C4]
    C5 = cm[mi, off + MG_C5]
    mu = rho / rho0 - 1.0
    ev01 = rho0 * e
    p_thermal = (C4 + C5 * mu) * ev01
    p_cold = float(0.0)
    dp_cold_dmu = float(0.0)
    if mu < 0.0 and cm[mi, off + MG_LIN] > 0.5:
        p_cold = C0 + C1 * mu
        dp_cold_dmu = C1
    else:
        p_cold = C0 + mu * (C1 + mu * (C2 + mu * C3))
        dp_cold_dmu = C1 + mu * (2.0 * C2 + 3.0 * C3 * mu)
    p = p_cold + p_thermal
    dp_drho_e = (1.0 / rho0) * dp_cold_dmu + C5 * e
    dp_de_rho = (C4 + C5 * mu) * rho0
    c_sq = dp_drho_e + (p / (rho * rho)) * dp_de_rho
    c_floor = 1.0e-3 * cm[mi, off + MG_CREF]
    return wp.max(c_sq, c_floor * c_floor)


@wp.func
def jwl_pressure(rho: float, e: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS002 jwl_pressure: A (1 - w/(R1 V)) exp(-R1 V) + B (1 - w/(R2 V)) exp(-R2 V) + w rho e,
    V = rho0/rho floored at vMin; `e` is e_for_eos = max(e_int, 0)."""
    A = cm[mi, off + JWL_A]
    B = cm[mi, off + JWL_B]
    R1 = cm[mi, off + JWL_R1]
    R2 = cm[mi, off + JWL_R2]
    om = cm[mi, off + JWL_OMEGA]
    V = wp.max(cm[mi, CM_RHO0] / rho, cm[mi, off + JWL_VMIN])
    return (A * (1.0 - om / (R1 * V)) * wp.exp(-R1 * V)
            + B * (1.0 - om / (R2 * V)) * wp.exp(-R2 * V)
            + om * rho * e)


@wp.func
def jwl_sound_speed_sq(rho: float, e: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """EOS002 jwl_sound_speed_sq: (dp/drho)_e + (p/rho^2)(dp/de)_rho, floored at the ideal-gas
    bound w (1 + w) e and at (1e-3 D)^2."""
    A = cm[mi, off + JWL_A]
    B = cm[mi, off + JWL_B]
    R1 = cm[mi, off + JWL_R1]
    R2 = cm[mi, off + JWL_R2]
    om = cm[mi, off + JWL_OMEGA]
    V = wp.max(cm[mi, CM_RHO0] / rho, cm[mi, off + JWL_VMIN])
    e1 = wp.exp(-R1 * V)
    e2 = wp.exp(-R2 * V)
    f = A * (1.0 - om / (R1 * V)) * e1 + B * (1.0 - om / (R2 * V)) * e2
    fp = (A * e1 * (om / (R1 * V * V) - R1 + om / V)
          + B * e2 * (om / (R2 * V * V) - R2 + om / V))
    p = f + om * rho * e
    c_sq = -(V / rho) * fp + om * e + om * p / rho
    c_floor = 1.0e-3 * cm[mi, off + JWL_D]
    return wp.max(c_sq, wp.max(om * (1.0 + om) * wp.max(e, 0.0), c_floor * c_floor))


# --------------------------------------------------------------------------- #
#  Low density foam (LAMÉ 4.26)
# --------------------------------------------------------------------------- #
@wp.func
def ldf_air_pressure(rho: float, rho0: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """The air pressure nair p0 (1 - J) / (J_eff - phi) of LAMÉ 4.26 (compression positive).  It
    starts at 0 on the reference density, rises without bound as the cells close (J_eff floors
    the denominator at phi + jmin (1 - phi)) and tends to -nair p0 in tension."""
    phi = cm[mi, off + LDF_PHI]
    j_eff = wp.max(rho0 / rho, phi + cm[mi, off + LDF_JMIN] * (1.0 - phi))
    return cm[mi, off + LDF_NAIR] * cm[mi, off + LDF_P0] * (1.0 - rho0 / rho) / (j_eff - phi)


@wp.func
def ldf_skeleton_pressure(rho: float, rho0: float, m_cap: float, sig_bar: float,
                          cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """The skeleton pressure -K ln J, clipped at +- m_cap sig_bar: the hypoelastic skeleton of
    the model (nu = 0, K = 2 G / 3) hardened by the current sig_bar, with m_cap = 1 while the
    history is hydrostatic and 1/3 once it is deviatoric (so that the strength return map keeps a
    positive yield stress in the deep crush)."""
    K = (2.0 / 3.0) * cm[mi, CM_G]
    p = -K * wp.log(rho0 / rho)
    cap = m_cap * sig_bar
    return wp.min(wp.max(p, -cap), cap)


@wp.func
def ldf_cold_energy(rho: float, rho0: float, cm: wp.array2d(dtype=float), mi: int,
                    off: int) -> float:
    """The cold energy ∫ p drho / rho^2 of the two equilibrium pressures, both parts positive in
    compression: the skeleton contributes K (1 - J + J ln J) / rho0, the air
    nair p0 [(J_eff - 1) - (1 - phi) ln (J_eff - phi) / (1 - phi)] / rho0."""
    j = rho0 / rho
    phi = cm[mi, off + LDF_PHI]
    j_eff = wp.max(j, phi + cm[mi, off + LDF_JMIN] * (1.0 - phi))
    K = (2.0 / 3.0) * cm[mi, CM_G]
    e = K * (1.0 - j + j * wp.log(j))
    nair = cm[mi, off + LDF_NAIR]
    if nair > 0.0:
        e = e + nair * cm[mi, off + LDF_P0] * (
            (j_eff - 1.0) - (1.0 - phi) * wp.log((j_eff - phi) / (1.0 - phi)))
    return e / rho0


@wp.func
def ldf_sound_speed_sq(rho: float, rho0: float, cm: wp.array2d(dtype=float), mi: int,
                       off: int) -> float:
    """The signal speed squared of the foam: the uncapped skeleton K / rho (an upper bound of the
    clipped tangent), the air dp_air / dp = nair p0 (1 - phi) J / [rho (J_eff - phi)^2], and the
    shear wave (4 / 3) G / rho.  It ignores the cap and so only shortens the time step."""
    j = rho0 / rho
    phi = cm[mi, off + LDF_PHI]
    j_eff = wp.max(j, phi + cm[mi, off + LDF_JMIN] * (1.0 - phi))
    c2 = ((2.0 / 3.0) * cm[mi, CM_G] + (4.0 / 3.0) * cm[mi, CM_G]) / rho
    nair = cm[mi, off + LDF_NAIR]
    if nair > 0.0:
        c2 = c2 + nair * cm[mi, off + LDF_P0] * (1.0 - phi) * j / (rho * (j_eff - phi) * (j_eff - phi))
    return c2


# --------------------------------------------------------------------------- #
#  Generic Subroutine Interface (§3)
# --------------------------------------------------------------------------- #
@wp.func
def ueos_linear_tait(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_fraction: float,
    allow_negative_pressure: int,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Linear or Tait raw pressure (§3 uniform interface)."""
    S = cm[mat_id, off + LT_S]
    gam = cm[mat_id, off + LT_GAMMA]
    p_min = cm[mat_id, CM_P_MIN]
    p = float(0.0)
    if wp.abs(gam - 1.0) < 1.0e-6:
        p = S * (rho / rho0 - 1.0)
    else:
        p = S * (wp.pow(rho / rho0, gam) - 1.0)
    if allow_negative_pressure == 0:
        p = wp.max(p, 0.0)
    if p_min > -1.0e29:
        p = wp.max(p, p_min)
    return p


@wp.func
def ueos_bulk_csq_linear_tait(
    rho: float,
    rho0: float,
    e_int: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Quantity the model's time-step clamp uses today (0 for linear and Tait)."""
    return float(0.0)


@wp.func
def ueos_mie_gruneisen(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_fraction: float,
    allow_negative_pressure: int,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Polynomial Mie-Grüneisen raw pressure (§3 uniform interface)."""
    p_min = cm[mat_id, CM_P_MIN]
    p = mg_pressure(rho, wp.max(e_for_p, 0.0), cm, mat_id, off)
    if allow_negative_pressure == 0:
        p = wp.max(p, 0.0)
    if p_min > -1.0e29:
        p = wp.max(p, p_min)
    return p


@wp.func
def ueos_bulk_csq_mie_gruneisen(
    rho: float,
    rho0: float,
    e_int: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Mie-Grüneisen sound speed squared with c_floor (§3 uniform interface)."""
    return mg_sound_speed_sq(rho, wp.max(e_int, 0.0), cm, mat_id, off)


@wp.func
def ueos_hjc(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_fraction: float,
    allow_negative_pressure: int,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """HJC 3-phase compaction EOS raw pressure (§3 uniform interface)."""
    mu_max = hsv[HSV_MU_MAX, p_id]
    p_min = cm[mat_id, CM_P_MIN]
    mu = rho / rho0 - 1.0
    p = hjc_pressure(mu, mu_max, cm, mat_id, off)
    if allow_negative_pressure == 0:
        p = wp.max(p, 0.0)
    if p_min > -1.0e29:
        p = wp.max(p, p_min)
    return p


@wp.func
def ueos_bulk_csq_hjc(
    rho: float,
    rho0: float,
    e_int: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """HJC tangent bulk modulus divided by rho0 (§3 uniform interface)."""
    mu_max = hsv[HSV_MU_MAX, p_id]
    k = hjc_tangent_bulk(rho / rho0 - 1.0, mu_max, cm, mat_id, off)
    return k / rho0


@wp.func
def ueos_jwl(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_fraction: float,
    allow_negative_pressure: int,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """JWL explosive product raw pressure (§3 uniform interface)."""
    return wp.max(0.0, burn_fraction * jwl_pressure(rho, wp.max(e_for_p, 0.0), cm, mat_id, off))


@wp.func
def ueos_bulk_csq_jwl(
    rho: float,
    rho0: float,
    e_int: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """JWL sound speed squared without shear term (§3 uniform interface)."""
    return jwl_sound_speed_sq(rho, wp.max(e_int, 0.0), cm, mat_id, off)


@wp.func
def ueos_low_density_foam(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_fraction: float,
    allow_negative_pressure: int,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Low density foam raw pressure, skeleton plus air (§3 uniform interface, LAMÉ 4.26).
    Writes the two shared entries the strength half reads back: the air pressure pair and the
    volumetric strain ldf_ev = J_eff - 1 used for the hardening, and reads the accumulated
    deviatoric strain ldf_dev the strength half accumulates."""
    phi = cm[mat_id, off + LDF_PHI]
    j = rho0 / rho
    j_eff = wp.max(j, phi + cm[mat_id, off + LDF_JMIN] * (1.0 - phi))
    h = ldf_switch(hsv[HSV_LDF_DEV, p_id], cm[mat_id, off + LDF_EPSA])
    sig_bar = ldf_sig_bar(h, j_eff - 1.0, cm, mat_id, off)
    p_min = cm[mat_id, CM_P_MIN]
    p = ldf_skeleton_pressure(rho, rho0, 1.0 - (2.0 / 3.0) * h, sig_bar, cm, mat_id, off)
    p_air = ldf_air_pressure(rho, rho0, cm, mat_id, off)
    hsv[HSV_PAIR, p_id] = p_air
    hsv[HSV_LDF_EV, p_id] = j_eff - 1.0
    p = p + p_air
    if allow_negative_pressure == 0:
        p = wp.max(p, 0.0)
    if p_min > -1.0e29:
        p = wp.max(p, p_min)
    return p


@wp.func
def ueos_bulk_csq_low_density_foam(
    rho: float,
    rho0: float,
    e_int: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Foam signal speed squared, shear included (§3 uniform interface)."""
    return ldf_sound_speed_sq(rho, rho0, cm, mat_id, off)


@wp.func
def ueos_foam_plasticity(
    rho: float,
    rho0: float,
    e_for_p: float,
    burn_fraction: float,
    allow_negative_pressure: int,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Foam plasticity pressure (LAMÉ 4.27): reads the converged pressure written by
    ustrength_foam_plasticity into HSV_FP_P."""
    p = hsv[HSV_FP_P, p_id]
    p_min = cm[mat_id, CM_P_MIN]
    if allow_negative_pressure == 0:
        p = wp.max(p, 0.0)
    if p_min > -1.0e29:
        p = wp.max(p, p_min)
    return p


@wp.func
def ueos_bulk_csq_foam_plasticity(
    rho: float,
    rho0: float,
    e_int: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> float:
    """Foam plasticity elastic longitudinal wave speed squared (K + 4G/3) / rho."""
    return (cm[mat_id, off + FP_K] + (4.0 / 3.0) * cm[mat_id, CM_G]) / rho
