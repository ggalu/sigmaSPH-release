# -*- coding: utf-8 -*-
"""
Elasticity Models and Objective Stress Rates.

Implements:
- Isotropic hypoelasticity (Jaumann rate of deviatoric Cauchy stress)
- Orthotropic hypoelasticity (Anderson et al. 1994, Matzenmiller et al. 1995)
- Material frame co-rotation via Rodrigues' formula
"""
import warp as wp
from warp_sph.kernel_math import vec8
from .common import (
    eye33,
    zero33,
    CM_G,
    ORT_C11,
    ORT_C12,
    ORT_C22,
    ORT_C23,
    ORT_C31,
    ORT_C33,
    ORT_G12,
    ORT_G23,
    ORT_G31,
    ORT_ORTHO_DMG_ON,
    ORT_S11,
    ORT_S22,
    ORT_S33,
    ORT_SC12,
    ORT_SC23,
    ORT_SC31,
    ORT_SG12,
    ORT_SG23,
    ORT_SG31,
)


@wp.func
def rodrigues_rotate(R: wp.mat33, spin: wp.mat33, dt: float) -> wp.mat33:
    """Co-rotate the material frame R by spin Omega = 0.5 * (grad v - (grad v)^T) over dt,
    using Rodrigues' formula and Gram-Schmidt re-orthonormalisation."""
    w0 = -spin[1, 2]
    w1 = spin[0, 2]
    w2 = -spin[0, 1]
    theta = wp.sqrt(w0 * w0 + w1 * w1 + w2 * w2) * dt
    R_inc = eye33()
    W_dt = spin * dt
    if theta > 1.0e-8:
        inv_th = 1.0 / theta
        inv_th2 = inv_th * inv_th
        s_th = wp.sin(theta) * inv_th
        c_th = (1.0 - wp.cos(theta)) * inv_th2
        R_inc = eye33() + s_th * W_dt + c_th * (W_dt * W_dt)
    else:
        R_inc = eye33() + W_dt + 0.5 * (W_dt * W_dt)
    R_new = R_inc * R
    c0 = wp.vec3(R_new[0, 0], R_new[1, 0], R_new[2, 0])
    c1 = wp.vec3(R_new[0, 1], R_new[1, 1], R_new[2, 1])
    l0 = wp.length(c0)
    if l0 > 1.0e-12:
        c0 = c0 / l0
    dot01 = wp.dot(c0, c1)
    c1 = c1 - dot01 * c0
    l1 = wp.length(c1)
    if l1 > 1.0e-12:
        c1 = c1 / l1
    c2 = wp.cross(c0, c1)
    return wp.mat33(
        c0[0], c1[0], c2[0],
        c0[1], c1[1], c2[1],
        c0[2], c1[2], c2[2],
    )


@wp.func
def ortho_deviatoric_rate(
    D_local: wp.mat33,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
    dmg: vec8,
    sig_local_diag: wp.vec3,
) -> tuple[wp.mat33, float]:
    """Contract the fourth-order orthotropic stiffness C(D) with the local rate of
    deformation D_local (Anderson et al. 1994, Matzenmiller et al. 1995), and return it
    beside the mean stiffness k_eff of the (possibly softened) compliance matrix.  The
    tensile and compressive damage variable of a direction is chosen by the sign of the
    local total stress, not by the sign of the rate of deformation, so that the damage
    selection does not follow a transient rate (second review of 2026-10-28, §3)."""
    c11 = cm[mi, off + ORT_C11]
    c22 = cm[mi, off + ORT_C22]
    c33 = cm[mi, off + ORT_C33]
    c12 = cm[mi, off + ORT_C12]
    c23 = cm[mi, off + ORT_C23]
    c31 = cm[mi, off + ORT_C31]
    g23 = cm[mi, off + ORT_G23]
    g31 = cm[mi, off + ORT_G31]
    g12 = cm[mi, off + ORT_G12]

    if cm[mi, off + ORT_ORTHO_DMG_ON] > 0.5:
        # Choose tensile vs compressive damage variable by normal stress sign
        d1 = dmg[0] if sig_local_diag[0] >= 0.0 else dmg[1]
        d2 = dmg[2] if sig_local_diag[1] >= 0.0 else dmg[3]
        d3 = dmg[4] if sig_local_diag[2] >= 0.0 else 0.0  # unilateral crack closure in compression
        d12 = dmg[5]
        d23 = dmg[6]
        d31 = dmg[7]

        phi1 = wp.sqrt(wp.max(0.0, 1.0 - d1))
        phi2 = wp.sqrt(wp.max(0.0, 1.0 - d2))
        phi3 = wp.sqrt(wp.max(0.0, 1.0 - d3))

        c11 = phi1 * phi1 * c11
        c22 = phi2 * phi2 * c22
        c33 = phi3 * phi3 * c33
        c12 = phi1 * phi2 * c12
        c23 = phi2 * phi3 * c23
        c31 = phi3 * phi1 * c31
        g23 = (1.0 - d23) * g23
        g31 = (1.0 - d31) * g31
        g12 = (1.0 - d12) * g12

    d11 = D_local[0, 0]
    d22 = D_local[1, 1]
    d33 = D_local[2, 2]
    d23 = D_local[1, 2]
    d31 = D_local[2, 0]
    d12 = D_local[0, 1]

    s11 = c11 * d11 + c12 * d22 + c31 * d33
    s22 = c12 * d11 + c22 * d22 + c23 * d33
    s33 = c31 * d11 + c23 * d22 + c33 * d33
    s23 = 2.0 * g23 * d23
    s31 = 2.0 * g31 * d31
    s12 = 2.0 * g12 * d12

    k_eff = (c11 + c22 + c33 + 2.0 * (c12 + c23 + c31)) / 9.0

    return wp.mat33(
        s11, s12, s31,
        s12, s22, s23,
        s31, s23, s33,
    ), k_eff


@wp.func
def ortho_sound_speed(r_hat: wp.vec3, R: wp.mat33, rho: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """Quasi-longitudinal acoustic sound speed along unit pair vector r_hat, evaluated from
    the contraction c_n = n_a n_b n_c n_d C_abcd with n = R^T r_hat."""
    n = wp.transpose(R) * r_hat
    n1 = n[0]
    n2 = n[1]
    n3 = n[2]
    n1sq = n1 * n1
    n2sq = n2 * n2
    n3sq = n3 * n3

    c11 = cm[mi, off + ORT_C11]
    c22 = cm[mi, off + ORT_C22]
    c33 = cm[mi, off + ORT_C33]
    c12 = cm[mi, off + ORT_C12]
    c23 = cm[mi, off + ORT_C23]
    c31 = cm[mi, off + ORT_C31]
    g23 = cm[mi, off + ORT_G23]
    g31 = cm[mi, off + ORT_G31]
    g12 = cm[mi, off + ORT_G12]

    cn = (n1sq * n1sq * c11 + n2sq * n2sq * c22 + n3sq * n3sq * c33
          + 2.0 * n1sq * n2sq * (c12 + 2.0 * g12)
          + 2.0 * n2sq * n3sq * (c23 + 2.0 * g23)
          + 2.0 * n3sq * n1sq * (c31 + 2.0 * g31))
    cn = wp.max(cn, 1.0e-6)
    return wp.sqrt(cn / wp.max(rho, 1.0e-6))


@wp.func
def ortho_elastic_energy(sig_local: wp.mat33, cm: wp.array2d(dtype=float), mi: int, off: int, dmg: vec8) -> float:
    """Recoverable elastic strain energy density 0.5 * sigma' : S(d) : sigma' in the local
    material frame.  A damaged direction divides the stress by its softening envelope
    phi = sqrt(max(1 - d, 1e-4)) before the compliance matrix acts (the damaged compliance
    energy of the second review, a111a09), and the two-sided shear convention of S(d)
    leaves the shear term without the former factor two."""
    s11 = sig_local[0, 0]
    s22 = sig_local[1, 1]
    s33 = sig_local[2, 2]
    s23 = sig_local[1, 2]
    s31 = sig_local[2, 0]
    s12 = sig_local[0, 1]

    if cm[mi, off + ORT_ORTHO_DMG_ON] > 0.5:
        d1 = dmg[0] if s11 >= 0.0 else dmg[1]
        d2 = dmg[2] if s22 >= 0.0 else dmg[3]
        d3 = dmg[4] if s33 >= 0.0 else 0.0
        d12 = dmg[5]
        d23 = dmg[6]
        d31 = dmg[7]

        phi1 = wp.sqrt(wp.max(1.0 - d1, 1.0e-4))
        phi2 = wp.sqrt(wp.max(1.0 - d2, 1.0e-4))
        phi3 = wp.sqrt(wp.max(1.0 - d3, 1.0e-4))
        phi12 = wp.sqrt(wp.max(1.0 - d12, 1.0e-4))
        phi23 = wp.sqrt(wp.max(1.0 - d23, 1.0e-4))
        phi31 = wp.sqrt(wp.max(1.0 - d31, 1.0e-4))

        s11 = s11 / phi1
        s22 = s22 / phi2
        s33 = s33 / phi3
        s12 = s12 / phi12
        s23 = s23 / phi23
        s31 = s31 / phi31

    S11 = cm[mi, off + ORT_S11]
    S22 = cm[mi, off + ORT_S22]
    S33 = cm[mi, off + ORT_S33]
    S12 = cm[mi, off + ORT_SC12]
    S23 = cm[mi, off + ORT_SC23]
    S31 = cm[mi, off + ORT_SC31]
    SG23 = cm[mi, off + ORT_SG23]
    SG31 = cm[mi, off + ORT_SG31]
    SG12 = cm[mi, off + ORT_SG12]

    e_diag = (s11 * (S11 * s11 + S12 * s22 + S31 * s33)
            + s22 * (S12 * s11 + S22 * s22 + S23 * s33)
            + s33 * (S31 * s11 + S23 * s22 + S33 * s33))
    e_shear = SG23 * s23 * s23 + SG31 * s31 * s31 + SG12 * s12 * s12
    return 0.5 * (e_diag + e_shear)


@wp.func
def uelas_rate_isotropic(
    D: wp.mat33,
    W: wp.mat33,
    s: wp.mat33,
    mat_frame: wp.mat33,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    dmg_i: vec8,
) -> tuple[wp.mat33, float]:
    """Objective elastic stress rate for isotropic hypoelasticity (§3 uniform interface):
    2 G dev(D) + W s - s W."""
    G = cm[mat_id, CM_G]
    tr = wp.trace(D)
    dev = D - (tr / 3.0) * eye33()
    s_dot = 2.0 * G * dev + (W * s - s * W)
    return s_dot, float(0.0)


@wp.func
def uelas_rate_orthotropic(
    D: wp.mat33,
    W: wp.mat33,
    s: wp.mat33,
    mat_frame: wp.mat33,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    dmg_i: vec8,
    p_tot: float,
) -> tuple[wp.mat33, float]:
    """Objective elastic stress rate for orthotropic material (§3 uniform interface, Anderson
    split).  The contraction C(D) takes the full local rate of deformation and returns the
    mean stiffness k_eff; the acoustic-pressure rate dot_pc = -(tr SigRate)/3 + k_eff tr(D)
    returns the trace part the contraction carries, so that the stress rate itself is deviatoric,
    and the damage selection inside C needs the diagonal of the local total stress
    sig = s + p_tot I (second review of 2026-10-28, §2 and §3)."""
    D_local = wp.transpose(mat_frame) * D * mat_frame
    s_loc = wp.transpose(mat_frame) * s * mat_frame
    sig_local_diag = wp.vec3(
        s_loc[0, 0] - p_tot,
        s_loc[1, 1] - p_tot,
        s_loc[2, 2] - p_tot,
    )
    sig_rate_local, k_eff = ortho_deviatoric_rate(D_local, cm, mat_id, off, dmg_i, sig_local_diag)
    tr_sig_rate = wp.trace(sig_rate_local)
    tr_D = wp.trace(D_local)
    dot_pc = -(tr_sig_rate / 3.0) + k_eff * tr_D
    s_dot_local = sig_rate_local - (tr_sig_rate / 3.0) * eye33()
    s_dot_elast = mat_frame * s_dot_local * wp.transpose(mat_frame)
    s_dot = s_dot_elast + (W * s - s * W)
    return s_dot, dot_pc
