# -*- coding: utf-8 -*-
"""
Damage, Porosity and Fracture Subroutines.

Implements:
- Undamaged state (udamage_none)
- Spall pressure threshold (DAM005)
- Johnson-Cook fracture (DAM004)
- Cocks-Ashby void nucleation and growth (DAM001)
- Holmquist-Johnson-Cook (HJC) compressive damage (DAM002) & Grady-Kipp tension (DAM003)
- Orthotropic directional damage (Hashin criteria and unilateral contact)
- Cockcroft-Latham ductile fracture (DAM007): plastic work of the largest tensile principal stress
- Non-local source stub (udamage_source)
"""
import warp as wp
from warp_sph.kernel_math import vec8
from .eos import hjc_plastic_vol_strain
from .common import (
    HSV_DAMAGE,
    HSV_DAMAGE_T,
    HSV_MU_MAX,
    HSV_P_C,
    load_vec8,
    store_vec8,
    eye33,
    frob2,
    erf_approx,
    CM_K_DAMAGE,
    DMG_HJC,
    DMG_GK,
    CA_A1,
    CA_C,
    CA_C1,
    CA_C2,
    CA_C4,
    CA_C5,
    CA_EPS0,
    CA_FMAX,
    CA_FN0,
    CA_M,
    CA_RATE,
    CA_SHM,
    CA_SHS,
    CA_SPALL,
    CA_SY0,
    CM_T0,
    CM_TM,
    HJD_D1,
    HJD_D2,
    HJD_EFMIN,
    HJD_FC,
    HJD_GK_CAP,
    HJD_GK_CG,
    HJD_GK_E,
    HJD_GK_M,
    HJD_GK_ON,
    HJD_GK_RS,
    HJD_T,
    JCD_D1,
    JCD_D2,
    JCD_D3,
    JCD_D4,
    JCD_D5,
    JCD_EFMIN,
    JCD_EPS0,
    JCD_SPALL,
    JCD_UF,
    ODM_GF_S12,
    ODM_GF_S23,
    ODM_GF_S31,
    ODM_GF_XC,
    ODM_GF_XT,
    ODM_GF_YC,
    ODM_GF_YT,
    ODM_GF_ZT,
    ODM_ORTHO_CRIT,
    ODM_ORTHO_DMG_ON,
    ODM_S12,
    ODM_S23,
    ODM_S31,
    ODM_XC,
    ODM_XT,
    ODM_YC,
    ODM_YT,
    ODM_ZT,
    THR_SPALL,
    CLD_WCR,
    CLD_UF,
    CLD_SPALL,
)


@wp.func
def chu_needleman(sigma_h_peak: float, fn0: float, shm: float, shs: float) -> float:
    fn = float(0.0)
    if fn0 > 0.0 and shs > 0.0:
        arg = (sigma_h_peak - shm) / (shs * 1.41421356237)
        fn = 0.5 * fn0 * (1.0 + erf_approx(arg))
    return wp.max(0.0, fn)


@wp.func
def cocks_ashby_rate_m(C: float, eps0_dot: float, dot_eps_p: float) -> float:
    """m of Qamar et al. (2025) Eq. (9), (dot_eps / tau_f d tau_f / d dot_eps)^-1, for the
    Johnson-Cook flow stress: R / C with R = 1 + C ln(dot_eps_p / eps0_dot), floored at 1 as
    in the return map. The strain, temperature and damage factors cancel."""
    rate_f = float(1.0)
    if dot_eps_p > eps0_dot:
        rate_f = 1.0 + C * wp.log(dot_eps_p / eps0_dot)
    return rate_f / C


@wp.func
def cocks_ashby_growth(
    sigma_h: float,
    tau_f: float,
    dot_eps_p: float,
    div_v: float,
    f: float,
    fn: float,
    c1: float,
    c2: float,
    c4: float,
    c5: float,
    m: float,
    rate_mode: int,
) -> wp.vec2:
    """DAM001 cocks_ashby_growth_ext: (dot_f_e, dot_f_s)."""
    dot_f_s = float(0.0)
    tau_safe = wp.max(1.0e-6, tau_f)
    f_safe = wp.min(0.99, wp.max(0.0, f))
    f_star = f_safe
    if sigma_h <= 0.0:
        f_star = wp.max(0.0, f_safe - fn)
    dot_eps_drive = dot_eps_p
    if sigma_h > 0.0:
        if rate_mode == 2:
            dot_eps_drive = wp.max(dot_eps_p, wp.max(0.0, div_v))
        elif rate_mode == 3:
            dot_eps_drive = wp.max(dot_eps_p, 1.0)
        elif rate_mode == 4:
            ratio_s = wp.max(0.0, sigma_h / tau_safe)
            dot_eps_drive = wp.max(dot_eps_p, 0.001 * wp.pow(ratio_s, m))
    m_term = (m - 0.5) / (m + 0.5)
    sinh_arg = wp.min(50.0, wp.max(-50.0, c2 * m_term * (sigma_h / tau_safe)))
    sinh_val = 0.5 * (wp.exp(sinh_arg) - wp.exp(-sinh_arg))
    one_minus_f = wp.max(0.01, 1.0 - f_star)
    term_void = (1.0 / wp.pow(one_minus_f, m)) - one_minus_f
    dot_f_e = c1 * sinh_val * term_void * dot_eps_drive
    if sigma_h > 0.0 and f_star > 0.0:
        stress_ratio = wp.max(0.0, c5 * (sigma_h / tau_safe))
        ratio_pow = wp.pow(stress_ratio, m)
        denom_f = wp.max(0.01, 1.0 - f_safe)
        kappa = (c4 * f_star / (denom_f * (m + 1.0))) * ratio_pow
        kappa_clamped = wp.min(0.95, wp.max(0.0, kappa))
        if rate_mode == 1:
            dot_eps_vol = wp.max(0.0, div_v)
            dot_f_s = (c4 * f_star / (m + 1.0)) * ratio_pow * dot_eps_vol
        else:
            numerator = dot_eps_drive + wp.max(0.0, dot_f_e) / denom_f
            dot_eps_eff = numerator / (1.0 - kappa_clamped)
            dot_f_s = (c4 * f_star / (m + 1.0)) * ratio_pow * dot_eps_eff
    return wp.vec2(dot_f_e, dot_f_s)


@wp.func
def jc_damage_step(
    omega: float,
    D: float,
    d_eps: float,
    eta: float,
    rate_ratio: float,
    t_star: float,
    D1: float,
    D2: float,
    D3: float,
    D4: float,
    D5: float,
    efmin: float,
    u_f: float,
    l_c: float,
    g: float,
):
    """DAM004_johnson_cook.jc_damage_step, with the failure strain scaled by the particle's
    multiplier g of the damage card's scatter (one without it) before the floor."""
    om = omega
    Dn = D
    if d_eps > 0.0:
        ef = ((D1 + D2 * wp.exp(D3 * eta))
              * (1.0 + D4 * wp.log(wp.max(1.0, rate_ratio)))
              * (1.0 + D5 * wp.min(1.0, wp.max(0.0, t_star))))
        ef = wp.max(g * ef, wp.max(efmin, 1.0e-6))
        d_omega = d_eps / ef
        soft = d_eps
        if om < 1.0:
            soft = wp.max(0.0, om + d_omega - 1.0) * ef
        om = om + d_omega
        if soft > 0.0:
            Dn = wp.min(1.0, Dn + l_c * soft / u_f)
    return om, Dn


@wp.func
def cl_max_principal(p_raw: float, s: wp.mat33) -> float:
    """DAM007: the largest principal stress of sigma = s - p_raw I.  In plane strain s holds the
    out-of-plane sigma_zz and in axisymmetry its (2,2) entry is the hoop stress, so the largest
    eigenvalue of the 3x3 is the largest principal stress in every dimensionality."""
    sig = s - p_raw * wp.identity(n=3, dtype=float)
    sig = 0.5 * (sig + wp.transpose(sig))
    Q, ev = wp.eig3(sig)
    return wp.max(wp.max(ev[0], ev[1]), ev[2])


@wp.func
def cl_damage_step(
    W: float,
    D: float,
    sig1: float,
    d_eps: float,
    w_cr: float,
    u_f: float,
    l_c: float,
):
    """DAM007 Cockcroft-Latham: W += <sigma_1> d_eps.  Once W reaches w_cr, the plastic strain
    beyond initiation softens D by l_c d_eps / u_f, as the Johnson-Cook softening does; u_f <= 0
    fails the particle outright (D = 1), the element erosion of Borvik et al. (2009).  In the step
    that crosses w_cr only the part of d_eps beyond initiation, d_eps (W_new - w_cr) / dW, counts.
    A failed particle (D = 1) books no more work: its yield surface has shrunk to zero, so all its
    deformation is plastic and its sigma_1 is the raw tension it no longer carries."""
    Wn = W
    Dn = D
    if d_eps > 0.0 and D < 1.0:
        dW = wp.max(sig1, 0.0) * d_eps
        Wn = W + dW
        if Wn >= w_cr:
            excess = d_eps
            if W < w_cr:
                excess = d_eps * (Wn - w_cr) / dW
            if u_f > 0.0:
                Dn = wp.min(1.0, Dn + l_c * excess / u_f)
            else:
                Dn = float(1.0)
    return Wn, Dn


@wp.func
def hjc_damage_increment(
    d_eps_p: float,
    d_mu_p: float,
    p: float,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
) -> float:
    """DAM002 hjc_damage_increment."""
    s = (p + cm[mi, off + HJD_T]) / cm[mi, off + HJD_FC]
    ef = cm[mi, off + HJD_EFMIN]
    if s > 0.0:
        ef = wp.max(cm[mi, off + HJD_D1] * wp.pow(s, cm[mi, off + HJD_D2]), cm[mi, off + HJD_EFMIN])
    return (d_eps_p + wp.max(d_mu_p, 0.0)) / ef


@wp.func
def gk_active_flaws(eps: float, eps_min: float, eps_max: float, n: float, m: float) -> float:
    """DAM003 gk_active_flaws."""
    na = float(0.0)
    if eps >= eps_min and n > 0.0:
        if n <= 1.0 or eps >= eps_max:
            na = n
        else:
            r0 = wp.pow(eps_min / eps_max, m)
            r = wp.pow(eps / eps_max, m)
            na = wp.min(n, 1.0 + (n - 1.0) * (r - r0) / wp.max(1.0 - r0, 1.0e-7))
    return na


@wp.func
def gk_damage_step(
    D: float,
    eps: float,
    eps_min: float,
    eps_max: float,
    n: float,
    m: float,
    c_g: float,
    dt: float,
    R_s: float,
    cap: float,
) -> float:
    """DAM003 gk_damage_step."""
    D_new = D
    na = gk_active_flaws(eps, eps_min, eps_max, n, m)
    if na > 0.0:
        sx = wp.pow(D, 1.0 / 3.0) + wp.pow(na, 1.0 / 3.0) * c_g * dt / R_s
        lim = float(1.0)
        if cap > 0.5:
            lim = na / n
        D_new = wp.min(1.0, wp.max(D, wp.min(sx * sx * sx, lim)))
    return D_new


@wp.func
def dev_transmitted(
    si: wp.mat33,
    p: float,
    Dt: float,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
) -> wp.mat33:
    """SOLID.dev_transmitted: (1 - D_t) s on a Grady-Kipp material in tension.  It is called
    for every material, so the damage kind is checked before the slice is read: `off` is the
    offset of the damage slice, which holds GK_ON only for the HJC and Grady-Kipp damage."""
    out = si
    dk = int(cm[mi, CM_K_DAMAGE])
    if (dk == DMG_HJC or dk == DMG_GK) and p <= 0.0:
        if cm[mi, off + HJD_GK_ON] > 0.5:
            out = (1.0 - Dt) * si
    return out


@wp.func
def ortho_damage_step(
    s_in: wp.mat33,
    p_raw: float,
    pc_in: float,
    R: wp.mat33,
    Lv: wp.mat33,
    dmg_in: vec8,
    dt: float,
    lc: float,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
):
    """Update orthotropic directional damage, apply unilateral contact in compression,
    and return (s_deg, p_deg, pc_new, dmg_out)."""
    p_tot = p_raw + pc_in
    sig_global = s_in - p_tot * eye33()

    sig_local = wp.transpose(R) * sig_global * R

    D_sym = 0.5 * (Lv + wp.transpose(Lv))
    D_local = wp.transpose(R) * D_sym * R

    d11 = D_local[0, 0]
    d22 = D_local[1, 1]
    d33 = D_local[2, 2]
    d12 = D_local[0, 1]
    d23 = D_local[1, 2]
    d31 = D_local[2, 0]

    xt = cm[mi, off + ODM_XT]
    xc = cm[mi, off + ODM_XC]
    yt = cm[mi, off + ODM_YT]
    yc = cm[mi, off + ODM_YC]
    zt = cm[mi, off + ODM_ZT]
    s12 = cm[mi, off + ODM_S12]
    s23 = cm[mi, off + ODM_S23]
    s31 = cm[mi, off + ODM_S31]

    gf_xt = cm[mi, off + ODM_GF_XT]
    gf_xc = cm[mi, off + ODM_GF_XC]
    gf_yt = cm[mi, off + ODM_GF_YT]
    gf_yc = cm[mi, off + ODM_GF_YC]
    gf_zt = cm[mi, off + ODM_GF_ZT]
    gf_s12 = cm[mi, off + ODM_GF_S12]
    gf_s23 = cm[mi, off + ODM_GF_S23]
    gf_s31 = cm[mi, off + ODM_GF_S31]

    uf_xt = wp.max(1.0e-9, 2.0 * gf_xt / xt)
    uf_xc = wp.max(1.0e-9, 2.0 * gf_xc / xc)
    uf_yt = wp.max(1.0e-9, 2.0 * gf_yt / yt)
    uf_yc = wp.max(1.0e-9, 2.0 * gf_yc / yc)
    uf_zt = wp.max(1.0e-9, 2.0 * gf_zt / zt)
    uf_s12 = wp.max(1.0e-9, 2.0 * gf_s12 / s12)
    uf_s23 = wp.max(1.0e-9, 2.0 * gf_s23 / s23)
    uf_s31 = wp.max(1.0e-9, 2.0 * gf_s31 / s31)

    is_hashin = cm[mi, off + ODM_ORTHO_CRIT] > 0.5

    s11_tot = sig_local[0, 0]
    s22_tot = sig_local[1, 1]
    s33_tot = sig_local[2, 2]
    s_loc = wp.transpose(R) * s_in * R
    s11 = s_loc[0, 0]
    s22 = s_loc[1, 1]
    s33 = s_loc[2, 2]
    t12 = sig_local[0, 1]
    t23 = sig_local[1, 2]
    t31 = sig_local[2, 0]

    d_1t = dmg_in[0]
    d_1c = dmg_in[1]
    d_2t = dmg_in[2]
    d_2c = dmg_in[3]
    d_3t = dmg_in[4]
    d_12 = dmg_in[5]
    d_23 = dmg_in[6]
    d_31 = dmg_in[7]

    f_1t = wp.max(0.0, s11_tot) / xt
    if is_hashin:
        f_1t = f_1t * f_1t + (t12 * t12 + t31 * t31) / (s12 * s12)
    cap_1t = wp.max(0.0, (1.0 - d_1t) * xt)
    if (f_1t >= 1.0 or d_1t > 0.0) and (s11_tot >= cap_1t) and (d11 > 0.0):
        d_1t = wp.min(1.0, d_1t + (lc * d11 * dt) / uf_xt)

    f_1c = wp.max(0.0, -s11) / ((2.0 / 3.0) * xc)
    if is_hashin:
        f_1c = f_1c * f_1c
    cap_1c = wp.max(0.0, (1.0 - d_1c) * (2.0 / 3.0) * xc)
    if (f_1c >= 1.0 or d_1c > 0.0) and (-s11 >= cap_1c) and (d11 < 0.0):
        d_1c = wp.min(1.0, d_1c + (lc * (-d11) * dt) / uf_xc)

    f_2t = wp.max(0.0, s22_tot) / yt
    if is_hashin:
        f_2t = f_2t * f_2t + (t12 * t12) / (s12 * s12) + (t23 * t23) / (s23 * s23)
    cap_2t = wp.max(0.0, (1.0 - d_2t) * yt)
    if (f_2t >= 1.0 or d_2t > 0.0) and (s22_tot >= cap_2t) and (d22 > 0.0):
        d_2t = wp.min(1.0, d_2t + (lc * d22 * dt) / uf_yt)

    sig_c2 = (3.0 / 2.0) * wp.max(0.0, -s22)
    f_2c = sig_c2 / yc
    if is_hashin:
        term1 = sig_c2 / (2.0 * s23)
        term2 = ((yc / (2.0 * s23)) * (yc / (2.0 * s23)) - 1.0) * (sig_c2 / yc)
        f_2c = term1 * term1 - term2 + (t12 * t12) / (s12 * s12)
    cap_2c = wp.max(0.0, (1.0 - d_2c) * (2.0 / 3.0) * yc)
    if (f_2c >= 1.0 or d_2c > 0.0) and (-s22 >= cap_2c) and (d22 < 0.0):
        d_2c = wp.min(1.0, d_2c + (lc * (-d22) * dt) / uf_yc)

    f_3t = wp.max(0.0, s33_tot) / zt
    if is_hashin:
        f_3t = f_3t * f_3t + (t23 * t23) / (s23 * s23) + (t31 * t31) / (s31 * s31)
    cap_3t = wp.max(0.0, (1.0 - d_3t) * zt)
    if (f_3t >= 1.0 or d_3t > 0.0) and (s33_tot >= cap_3t) and (d33 > 0.0):
        d_3t = wp.min(1.0, d_3t + (lc * d33 * dt) / uf_zt)

    f_12 = wp.abs(t12) / s12
    cap_12 = wp.max(0.0, (1.0 - d_12) * s12)
    if (f_12 >= 1.0 or d_12 > 0.0) and (wp.abs(t12) >= cap_12) and (t12 * d12 > 0.0):
        d_12 = wp.min(1.0, d_12 + (lc * wp.abs(2.0 * d12) * dt) / uf_s12)

    f_23 = wp.abs(t23) / s23
    cap_23 = wp.max(0.0, (1.0 - d_23) * s23)
    if (f_23 >= 1.0 or d_23 > 0.0) and (wp.abs(t23) >= cap_23) and (t23 * d23 > 0.0):
        d_23 = wp.min(1.0, d_23 + (lc * wp.abs(2.0 * d23) * dt) / uf_s23)

    f_31 = wp.abs(t31) / s31
    cap_31 = wp.max(0.0, (1.0 - d_31) * s31)
    if (f_31 >= 1.0 or d_31 > 0.0) and (wp.abs(t31) >= cap_31) and (t31 * d31 > 0.0):
        d_31 = wp.min(1.0, d_31 + (lc * wp.abs(2.0 * d31) * dt) / uf_s31)

    dmg_out = vec8(d_1t, d_1c, d_2t, d_2c, d_3t, d_12, d_23, d_31)

    # Form degraded local total stress components
    s11_deg = s11_tot
    s22_deg = s22_tot
    s33_deg = s33_tot
    delta1 = float(0.0)
    delta2 = float(0.0)

    # Axis 1
    if s11_tot > 0.0:
        if d_1t > 0.0:
            s11_deg = wp.min(s11_tot, (1.0 - d_1t) * xt)
    else:
        if d_1c > 0.0:
            dev_cap1 = (1.0 - d_1c) * (2.0 / 3.0) * xc
            if s11 < -dev_cap1:
                delta1 = -dev_cap1 - s11
                s11_deg = -dev_cap1 - p_tot

    # Axis 2
    if s22_tot > 0.0:
        if d_2t > 0.0:
            s22_deg = wp.min(s22_tot, (1.0 - d_2t) * yt)
    else:
        if d_2c > 0.0:
            dev_cap2 = (1.0 - d_2c) * (2.0 / 3.0) * yc
            if s22 < -dev_cap2:
                delta2 = -dev_cap2 - s22
                s22_deg = -dev_cap2 - p_tot

    # Axis 3 (unilateral contact: tension capped by delamination strength, compression carried upon closure)
    if s33_tot > 0.0:
        if d_3t > 0.0:
            s33_deg = wp.min(s33_tot, (1.0 - d_3t) * zt)
        else:
            s33_deg = s33_tot
    else:
        s33_deg = s33_tot

    # Restore trace-free condition under compressive capping by adjusting uncapped diagonal components
    if delta1 != 0.0 and delta2 != 0.0:
        s33_deg = s33_deg - (delta1 + delta2)
    elif delta1 != 0.0:
        s22_deg = s22_deg - 0.5 * delta1
        s33_deg = s33_deg - 0.5 * delta1
    elif delta2 != 0.0:
        s11_deg = s11_deg - 0.5 * delta2
        s33_deg = s33_deg - 0.5 * delta2

    # Shear components
    s12_deg = t12
    if d_12 > 0.0:
        s12_cap = (1.0 - d_12) * s12
        s12_deg = wp.clamp(t12, -s12_cap, s12_cap)

    s23_deg = t23
    if d_23 > 0.0:
        s23_cap = (1.0 - d_23) * s23
        s23_deg = wp.clamp(t23, -s23_cap, s23_cap)

    s31_deg = t31
    if d_31 > 0.0:
        s31_cap = (1.0 - d_31) * s31
        s31_deg = wp.clamp(t31, -s31_cap, s31_cap)

    sig_local_deg = wp.mat33(
        s11_deg, s12_deg, s31_deg,
        s12_deg, s22_deg, s23_deg,
        s31_deg, s23_deg, s33_deg
    )

    sig_global_deg = R * sig_local_deg * wp.transpose(R)

    p_deg = -(wp.trace(sig_global_deg) / 3.0)
    s_deg = sig_global_deg + p_deg * eye33()
    pc_new = p_deg - p_raw

    return s_deg, p_deg, pc_new, dmg_out


# --------------------------------------------------------------------------- #
#  Generic Subroutine Interface (§3)
# --------------------------------------------------------------------------- #
@wp.func
def udamage_source(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    mat_frame: wp.mat33,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    hscr: wp.array2d(dtype=float),
    scr0: int,
    p_id: int,
):
    """The source phase of a non-local damage model (§2.8, §3): writes the source entry into
    hscr[scr0 + k, p_id] from the local state, before the solver averages it.  Provision only:
    no model implements it yet, and no kernel calls it; a local model implements only the update
    phase udamage_*."""
    pass


@wp.func
def udamage_none(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """Undamaged material (§3 uniform interface)."""
    D = hsv[HSV_DAMAGE, p_id]
    p_eff = wp.max(p_raw, 0.0) + (1.0 - D) * wp.min(p_raw, 0.0)
    return p_eff, s, D, float(0.0)


@wp.func
def udamage_threshold(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """Threshold / Spall damage DAM005 (§3 uniform interface)."""
    D = hsv[HSV_DAMAGE, p_id]
    p_spall = cm[mat_id, off + THR_SPALL]
    if p_spall > 0.0 and -p_raw > p_spall:
        D = float(1.0)
    p_eff = wp.max(p_raw, 0.0) + (1.0 - D) * wp.min(p_raw, 0.0)
    hsv[HSV_DAMAGE, p_id] = D
    return p_eff, s, D, float(0.0)


@wp.func
def udamage_johnson_cook(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """Johnson-Cook fracture DAM004 (§3 uniform interface)."""
    omega = hsv[slot0, p_id]
    D = hsv[HSV_DAMAGE, p_id]
    om_new = omega
    D_new = D
    if d_eps_prod > 0.0:
        vm = wp.sqrt(1.5 * frob2(s))
        eta = float(0.0)
        if vm > 0.0:
            eta = -p_raw / vm
        rate_ratio = float(1.0)
        eps0 = cm[mat_id, off + JCD_EPS0]
        if eps0 > 0.0:
            rate_ratio = d_eps_prod / dt / eps0
        T0 = cm[mat_id, CM_T0]
        Tm = cm[mat_id, CM_TM]
        t_star = float(0.0)
        if Tm > T0:
            t_star = (temp - T0) / (Tm - T0)
        om_new, D_new = jc_damage_step(
            omega, D, d_eps_prod, eta, rate_ratio, t_star,
            cm[mat_id, off + JCD_D1], cm[mat_id, off + JCD_D2], cm[mat_id, off + JCD_D3],
            cm[mat_id, off + JCD_D4], cm[mat_id, off + JCD_D5],
            cm[mat_id, off + JCD_EFMIN], cm[mat_id, off + JCD_UF], lc, ef_scale
        )
    # the optional spall strength of the card: tension beyond it fails the particle at once,
    # whatever its plastic strain (the threshold damage DAM005 in the same model)
    p_spall = cm[mat_id, off + JCD_SPALL]
    if p_spall > 0.0 and -p_raw > p_spall:
        D_new = float(1.0)
    p_eff = wp.max(p_raw, 0.0) + (1.0 - D_new) * wp.min(p_raw, 0.0)
    hsv[slot0, p_id] = om_new
    hsv[HSV_DAMAGE, p_id] = D_new
    return p_eff, s, D_new, float(0.0)


@wp.func
def udamage_cockcroft_latham(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """Cockcroft-Latham ductile fracture DAM007 (§3 uniform interface).  The work W (slot0) grows
    by <sigma_1> d_eps_p with the stress after this step's plastic return, the backward-Euler
    reading of W = int <sigma_1> d eps_p; the principal stress is formed only where the particle
    flows.  The optional spall strength acts as on the Johnson-Cook card."""
    W = hsv[slot0, p_id]
    D = hsv[HSV_DAMAGE, p_id]
    W_new = W
    D_new = D
    if d_eps_prod > 0.0:
        sig1 = cl_max_principal(p_raw, s)
        W_new, D_new = cl_damage_step(W, D, sig1, d_eps_prod, cm[mat_id, off + CLD_WCR],
                                      cm[mat_id, off + CLD_UF], lc)
    p_spall = cm[mat_id, off + CLD_SPALL]
    if p_spall > 0.0 and -p_raw > p_spall:
        D_new = float(1.0)
    p_eff = wp.max(p_raw, 0.0) + (1.0 - D_new) * wp.min(p_raw, 0.0)
    hsv[slot0, p_id] = W_new
    hsv[HSV_DAMAGE, p_id] = D_new
    return p_eff, s, D_new, float(0.0)


@wp.func
def udamage_cocks_ashby(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """Cocks-Ashby porosity evolution and failure DAM001 (§3 uniform interface)."""
    porosity = hsv[slot0, p_id]
    sh_old = hsv[slot0 + 1, p_id]
    sigma_h = -p_raw
    sh_new = wp.max(sh_old, sigma_h)
    fn0 = cm[mat_id, off + CA_FN0]
    shm = cm[mat_id, off + CA_SHM]
    shs = cm[mat_id, off + CA_SHS]
    fn_old = chu_needleman(sh_old, fn0, shm, shs)
    fn_new = chu_needleman(sh_new, fn0, shm, shs)
    df_n = wp.max(0.0, fn_new - fn_old)
    vm = wp.sqrt(1.5 * frob2(s))
    tau_f = wp.max(vm, cm[mat_id, off + CA_SY0])
    dot_eps_p = d_eps_prod / dt
    div_v = wp.trace(grad_v)
    m_ca = cm[mat_id, off + CA_M]
    if m_ca < 0.0:
        m_ca = cocks_ashby_rate_m(cm[mat_id, off + CA_C], cm[mat_id, off + CA_EPS0], dot_eps_p)
    g = cocks_ashby_growth(
        sigma_h, tau_f, dot_eps_p, div_v, porosity, fn_new,
        cm[mat_id, off + CA_C1], cm[mat_id, off + CA_C2],
        cm[mat_id, off + CA_C4], cm[mat_id, off + CA_C5],
        m_ca, int(cm[mat_id, off + CA_RATE])
    )
    df_growth = (g[0] + g[1]) * dt
    f_cur = porosity + df_n + df_growth
    f_cur = wp.min(cm[mat_id, off + CA_FMAX], wp.max(0.0, f_cur))
    tanh_val = wp.tanh(wp.min(20.0, cm[mat_id, off + CA_A1] * wp.max(0.0, f_cur)))
    D = wp.min(1.0, tanh_val)
    p_spall = cm[mat_id, off + CA_SPALL]
    if p_spall > 0.0 and -p_raw > p_spall:
        D = 1.0
    p_eff = wp.max(p_raw, 0.0) + (1.0 - D) * wp.min(p_raw, 0.0)
    hsv[slot0, p_id] = f_cur
    hsv[slot0 + 1, p_id] = sh_new
    hsv[HSV_DAMAGE, p_id] = D
    return p_eff, s, D, float(0.0)


@wp.func
def udamage_hjc(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """HJC compressive damage DAM002 and Grady-Kipp cracking DAM003 (§3 uniform interface)."""
    mu_i = rho / rho0 - 1.0
    mm_old = hsv[HSV_MU_MAX, p_id]
    mm_new = wp.max(mm_old, mu_i)
    d_mu_p = hjc_plastic_vol_strain(mm_new, cm, mat_id, off) - hjc_plastic_vol_strain(mm_old, cm, mat_id, off)
    hsv[HSV_MU_MAX, p_id] = mm_new

    dD = hjc_damage_increment(d_eps_prod, d_mu_p, p_raw, cm, mat_id, off)
    D_h = hsv[HSV_DAMAGE, p_id]
    damage_t = hsv[HSV_DAMAGE_T, p_id]
    damage_t_out = float(0.0)
    p_eff = p_raw
    if cm[mat_id, off + HJD_GK_ON] <= 0.5:
        D_h = wp.min(1.0, D_h + dD)
        T_h = cm[mat_id, off + HJD_T]
        p_eff = wp.max(p_raw, -T_h * (1.0 - D_h))
    else:
        if p_raw > 0.0:
            D_h = wp.min(1.0, D_h + dD)
        sig = s - p_raw * eye33()
        sig = 0.5 * (sig + wp.transpose(sig))
        Qe, ev = wp.eig3(sig)
        s1 = wp.max(ev[0], wp.max(ev[1], ev[2]))
        eps_t = wp.max(s1, 0.0) / cm[mat_id, off + HJD_GK_E]
        # crackGrowthLength: a fixed R_s in deck units, not scaled with h (6.7)
        rs_g = rs
        if cm[mat_id, off + HJD_GK_RS] > 0.0:
            rs_g = cm[mat_id, off + HJD_GK_RS]
        damage_t_out = gk_damage_step(
            damage_t, eps_t, flaw_eps_min, flaw_eps_max, flaw_n,
            cm[mat_id, off + HJD_GK_M], cm[mat_id, off + HJD_GK_CG], dt, rs_g,
            cm[mat_id, off + HJD_GK_CAP]
        )
        p_st = p_raw
        if p_raw < 0.0:
            p_st = (1.0 - D_h) * (1.0 - damage_t_out) * p_raw
        p_eff = p_st
        hsv[HSV_DAMAGE_T, p_id] = damage_t_out
    hsv[HSV_DAMAGE, p_id] = D_h
    return p_eff, s, D_h, damage_t_out


@wp.func
def udamage_orthotropic(
    dt: float,
    p_raw: float,
    s: wp.mat33,
    d_eps_prod: float,
    temp: float,
    grad_v: wp.mat33,
    lc: float,
    rs: float,
    mat_frame: wp.mat33,
    ef_scale: float,
    flaw_eps_min: float,
    flaw_eps_max: float,
    flaw_n: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
    rho: float,
    rho0: float,
) -> tuple[float, wp.mat33, float, float]:
    """Orthotropic directional damage (§3 uniform interface)."""
    if cm[mat_id, off + ODM_ORTHO_DMG_ON] > 0.5:
        dmg_in = load_vec8(hsv, slot0, p_id)
        pc_in = hsv[HSV_P_C, p_id]
        s_deg, p_deg, pc_new, dmg_new = ortho_damage_step(
            s, p_raw, pc_in, mat_frame, grad_v, dmg_in, dt, lc, cm, mat_id, off
        )
        max_d = wp.max(dmg_new[0], wp.max(dmg_new[1], wp.max(dmg_new[2], wp.max(dmg_new[3], wp.max(dmg_new[4], wp.max(dmg_new[5], wp.max(dmg_new[6], dmg_new[7])))))))
        d_tens = wp.max(dmg_new[0], wp.max(dmg_new[2], dmg_new[4]))
        store_vec8(hsv, slot0, p_id, dmg_new)
        hsv[HSV_P_C, p_id] = pc_new
        hsv[HSV_DAMAGE, p_id] = max_d
        hsv[HSV_DAMAGE_T, p_id] = d_tens
        return p_deg, s_deg, max_d, d_tens
    else:
        pc_in = hsv[HSV_P_C, p_id]
        return p_raw + pc_in, s, hsv[HSV_DAMAGE, p_id], hsv[HSV_DAMAGE_T, p_id]

