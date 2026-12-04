# -*- coding: utf-8 -*-
"""
Mathematical functions for SPH kernels and matrix operations in NVIDIA Warp.
"""
import math
import warp as wp

PI = 3.141592653589793


@wp.func
def wendland_c2_2d(r: float, h: float) -> float:
    """Wendland C2 kernel in 2D with compact support on [0, h]."""
    alpha = 7.0 / (PI * h * h)
    q = r / h
    res = 0.0
    if q < 1.0:
        omq = 1.0 - q
        res = alpha * omq * omq * omq * omq * (4.0 * q + 1.0)
    return res


@wp.func
def wendland_c2_grad_2d(r_vec: wp.vec3, r: float, h: float) -> wp.vec3:
    """Gradient of Wendland C2 kernel in 2D: grad_i W(r_i - r_j)."""
    alpha = 7.0 / (PI * h * h)
    q = r / h
    grad = wp.vec3(0.0, 0.0, 0.0)
    if q < 1.0 and r > 1.0e-5:
        omq = 1.0 - q
        factor = -(20.0 * alpha / h) * q * omq * omq * omq / r
        grad = wp.vec3(factor * r_vec[0], factor * r_vec[1], 0.0)
    return grad


@wp.func
def wendland_c2_3d(r: float, h: float) -> float:
    """Wendland C2 kernel in 3D with compact support on [0, h]."""
    alpha = 21.0 / (2.0 * PI * h * h * h)
    q = r / h
    res = 0.0
    if q < 1.0:
        omq = 1.0 - q
        res = alpha * omq * omq * omq * omq * (4.0 * q + 1.0)
    return res


@wp.func
def wendland_c2_grad_3d(r_vec: wp.vec3, r: float, h: float) -> wp.vec3:
    """Gradient of Wendland C2 kernel in 3D: grad_i W(r_i - r_j)."""
    alpha = 21.0 / (2.0 * PI * h * h * h)
    q = r / h
    grad = wp.vec3(0.0, 0.0, 0.0)
    if q < 1.0 and r > 1.0e-5:
        omq = 1.0 - q
        factor = -(20.0 * alpha / h) * q * omq * omq * omq / r
        grad = wp.vec3(factor * r_vec[0], factor * r_vec[1], factor * r_vec[2])
    return grad


@wp.func
def _rpic_blend(lam_min: float, tol: float) -> float:
    """Share of the rpic correction: 0 below tol, 1 above 2 tol, smoothstep between (the blend
    of _weight, so that rpic and the full correction leave the same particles uncorrected)."""
    u = wp.clamp((lam_min - tol) / tol, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@wp.func
def _rpic_apply(G: wp.mat33, E: wp.mat33, om: wp.vec3, beta: float) -> wp.mat33:
    """G + beta Omega (I - E), with Omega r = om x r."""
    W = wp.mat33(0.0, -om[2], om[1],
                 om[2], 0.0, -om[0],
                 -om[1], om[0], 0.0)
    I = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    return G + beta * (W * (I - E))


@wp.func
def rpic_correct_2d(G: wp.mat33, E: wp.mat33, tol: float) -> wp.mat33:
    """
    rpic correction of the velocity gradient in 2D (plane strain, axisymmetry), in the plane.

    The spin omega_z is the least-squares rigid rotation of the neighbourhood,
        omega_z = (G_yx - G_xy) / (E_xx + E_yy),
    and the corrected gradient is G + beta Omega (I - E), which equals Omega for a rigid
    rotation wherever beta = 1.  beta is the smoothstep blend of the smaller eigenvalue of E
    between tol and 2 tol, as in the full correction: a stencil with lambda < tol keeps the
    bare gradient, because there the spin of a single close pair, (r x v) / |r|^2, would be
    applied whole (I - E ~ I).  The hoop entry G_zz is not changed.
    """
    a = E[0, 0]
    b = 0.5 * (E[0, 1] + E[1, 0])
    d = E[1, 1]
    tr_E = a + d
    beta = 0.0
    if tr_E > 1.0e-12:
        disc = wp.sqrt(wp.max((a - d) * (a - d) + 4.0 * b * b, 0.0))
        beta = _rpic_blend(0.5 * (tr_E - disc), tol)
    if beta > 0.0:
        Es = wp.mat33(a, b, 0.0, b, d, 0.0, 0.0, 0.0, 1.0)
        om = wp.vec3(0.0, 0.0, (G[1, 0] - G[0, 1]) / tr_E)
        return _rpic_apply(G, Es, om, beta)
    return G


@wp.func
def rpic_correct_3d(G: wp.mat33, E: wp.mat33, tol: float) -> wp.mat33:
    """
    rpic correction of the velocity gradient in 3D.

    The spin omega solves K omega = g, with the rotational inertia K = tr(E) I - E_s of the
    neighbourhood (E_s the symmetric part of E) and g = axial(G - G^T); K is solved by its
    adjugate.  The corrected gradient is G + beta Omega (I - E_s), beta the smoothstep blend
    of the smallest eigenvalue of E_s between tol and 2 tol (rpic_correct_2d).  Where beta > 0,
    lambda_min >= tol, so that the eigenvalues of K, the sums of two eigenvalues of E_s, are at
    least 2 tol and the solve needs no guard.
    """
    Es = 0.5 * (E + wp.transpose(E))
    tr_E = Es[0, 0] + Es[1, 1] + Es[2, 2]
    beta = 0.0
    if tr_E > 1.0e-12:
        Q, ev = wp.eig3(Es)
        beta = _rpic_blend(wp.min(ev[0], wp.min(ev[1], ev[2])), tol)
    if beta > 0.0:
        K = tr_E * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - Es
        g = wp.vec3(G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1])
        om = wp.inverse(K) * g
        return _rpic_apply(G, Es, om, beta)
    return G


@wp.func
def rpic_beta_2d(E: wp.mat33, tol: float) -> float:
    """beta of rpic_correct_2d, for the stored moment matrix of Solver.rpicForce."""
    a = E[0, 0]
    b = 0.5 * (E[0, 1] + E[1, 0])
    d = E[1, 1]
    tr_E = a + d
    beta = 0.0
    if tr_E > 1.0e-12:
        disc = wp.sqrt(wp.max((a - d) * (a - d) + 4.0 * b * b, 0.0))
        beta = _rpic_blend(0.5 * (tr_E - disc), tol)
    return beta


@wp.func
def rpic_beta_3d(E: wp.mat33, tol: float) -> float:
    """beta of rpic_correct_3d, for the stored moment matrix of Solver.rpicForce."""
    Es = 0.5 * (E + wp.transpose(E))
    tr_E = Es[0, 0] + Es[1, 1] + Es[2, 2]
    beta = 0.0
    if tr_E > 1.0e-12:
        Q, ev = wp.eig3(Es)
        beta = _rpic_blend(wp.min(ev[0], wp.min(ev[1], ev[2])), tol)
    return beta


@wp.func
def rpic_skew_stress(sig: wp.mat33, Es: wp.mat33, beta: float, three: int) -> wp.mat33:
    """beta S for the adjoint force of Solver.rpicForce (reports/velocity_gradient_corrections_2026-10-29.md §5.1,
    section 1): S = [s]x with K s = axial(E_s sig), K = tr(E_s) I - E_s and axial(M) =
    (M_32 - M_23, M_13 - M_31, M_21 - M_12).  In 2D the solve is the division s_z = axial_z / tr E.
    Zero where beta = 0, which is also where K is not guaranteed to be invertible."""
    out = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if beta > 0.0:
        M = Es * sig
        sv = wp.vec3(0.0, 0.0, 0.0)
        if three != 0:
            tr_E = Es[0, 0] + Es[1, 1] + Es[2, 2]
            K = tr_E * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - Es
            g = wp.vec3(M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1])
            sv = wp.inverse(K) * g
        else:
            sv = wp.vec3(0.0, 0.0, (M[1, 0] - M[0, 1]) / (Es[0, 0] + Es[1, 1]))
        out = beta * wp.mat33(0.0, -sv[2], sv[1],
                              sv[2], 0.0, -sv[0],
                              -sv[1], sv[0], 0.0)
    return out


# The guards of the rpic mode that need no eigenvalues of E (Solver.rpicGuard; 1 none,
# 2 kmin, 3 ratio, 4 count; 0 is the eigenvalue guard of rpic_correct_*), and their
# thresholds (plans/PLAN_rpic_stability_2026-10-28.md), set from the lattice stencils of
# tests/test_verif_rpic.py at h = 2 and 3 dx0 so that the interior, face, edge and corner of a
# lattice get beta = 1: smallest values there tr E 0.743 (2D), 4 det K/(tr K)^2 0.229 (3D),
# largest rho 2.07, smallest neighbour fraction 0.24
RPIC_KMIN_TOL_2D = wp.constant(0.35)   # tr E: beta = 1 above 2 tol
RPIC_KMIN_TOL_3D = wp.constant(0.1)    # 4 det K / (tr K)^2: beta = 1 above 2 tol
RPIC_RATIO_TOL = wp.constant(2.2)      # |Omega (I - E)| / |G|: beta = 1 below tol, 0 above 2 tol
RPIC_COUNT_TOL = wp.constant(0.1)      # neighbours / those of the interior: beta = 1 above 2 tol
# one particle's diagnostics of the correction (correction_diag)
vec8 = wp.types.vector(length=8, dtype=float)


@wp.func
def rpic_spin_2d(G: wp.mat33, tr_E: float) -> wp.vec3:
    """The spin (0, 0, omega_z) of rpic_correct_2d; zero for an empty stencil."""
    om = wp.vec3(0.0, 0.0, 0.0)
    if tr_E > 1.0e-12:
        om = wp.vec3(0.0, 0.0, (G[1, 0] - G[0, 1]) / tr_E)
    return om


@wp.func
def rpic_spin_3d(G: wp.mat33, Es: wp.mat33) -> wp.vec3:
    """The spin K^-1 axial(G - G^T) of rpic_correct_3d; zero where K is singular (a collinear
    or empty stencil, det K <= 1e-12 (tr K)^3)."""
    tr_E = Es[0, 0] + Es[1, 1] + Es[2, 2]
    K = tr_E * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - Es
    om = wp.vec3(0.0, 0.0, 0.0)
    tk = 2.0 * tr_E
    if wp.determinant(K) > 1.0e-12 * tk * tk * tk:
        g = wp.vec3(G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1])
        om = wp.inverse(K) * g
    return om


@wp.func
def rpic_kmin_bound(Es: wp.mat33, three: int) -> float:
    """The quantity of the kmin guard: in 2D tr E, the inertia of the in-plane spin; in 3D
    4 det K / (tr K)^2, a lower bound of the smallest eigenvalue of K = tr(E) I - E, because
    k_min = det K / (k_mid k_max) and k_mid k_max <= (tr K / 2)^2."""
    tr_E = Es[0, 0] + Es[1, 1]
    if three == 0:
        return tr_E
    tr_E = tr_E + Es[2, 2]
    K = tr_E * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - Es
    tk = 2.0 * tr_E
    b = 0.0
    if tk > 1.0e-12:
        b = 4.0 * wp.determinant(K) / (tk * tk)
    return b


@wp.func
def rpic_guard_beta(G: wp.mat33, Es: wp.mat33, om: wp.vec3, guard: int, nn: float,
                    three: int) -> float:
    """beta of the guards without eigenvalues: 1 none, 2 kmin (rpic_kmin_bound), 3 ratio
    (|Omega (I - E_s)|_F / |G|_F, the size of the correction against the bare gradient),
    4 count (nn, the neighbours in the support over those of an interior lattice particle)."""
    beta = 1.0
    if guard == 2:
        if three == 0:
            beta = _rpic_blend(rpic_kmin_bound(Es, three), RPIC_KMIN_TOL_2D)
        else:
            beta = _rpic_blend(rpic_kmin_bound(Es, three), RPIC_KMIN_TOL_3D)
    elif guard == 3:
        W = wp.mat33(0.0, -om[2], om[1],
                     om[2], 0.0, -om[0],
                     -om[1], om[0], 0.0)
        C = W * (wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - Es)
        gg = wp.ddot(G, G)
        rho = 0.0
        if gg > 0.0:
            rho = wp.sqrt(wp.ddot(C, C) / gg)
        u = wp.clamp((2.0 * RPIC_RATIO_TOL - rho) / RPIC_RATIO_TOL, 0.0, 1.0)
        beta = u * u * (3.0 - 2.0 * u)
    elif guard == 4:
        beta = _rpic_blend(nn, RPIC_COUNT_TOL)
    return beta


@wp.func
def rpic_correct_guarded_2d(G: wp.mat33, E: wp.mat33, guard: int, nn: float) -> wp.mat33:
    """rpic_correct_2d with a guard that needs no eigenvalue (rpic_guard_beta)."""
    b = 0.5 * (E[0, 1] + E[1, 0])
    Es = wp.mat33(E[0, 0], b, 0.0, b, E[1, 1], 0.0, 0.0, 0.0, 1.0)
    om = rpic_spin_2d(G, E[0, 0] + E[1, 1])
    beta = rpic_guard_beta(G, Es, om, guard, nn, 0)
    if beta > 0.0:
        return _rpic_apply(G, Es, om, beta)
    return G


@wp.func
def rpic_correct_guarded_3d(G: wp.mat33, E: wp.mat33, guard: int, nn: float) -> wp.mat33:
    """rpic_correct_3d with a guard that needs no eigenvalue (rpic_guard_beta)."""
    Es = 0.5 * (E + wp.transpose(E))
    om = rpic_spin_3d(G, Es)
    beta = rpic_guard_beta(G, Es, om, guard, nn, 1)
    if beta > 0.0:
        return _rpic_apply(G, Es, om, beta)
    return G


# --------------------------------------------------------------------------- #
#  Contractive congruence correction with neighborhood spin ("contractive", KC = 4)
#  (plans/PLAN_contractive_congruence_corotational_2026-11-01.md)
# --------------------------------------------------------------------------- #
@wp.func
def contractive_corotational_correct_3d(
    G: wp.mat33,
    E: wp.mat33,
    J_rot: wp.vec3,
    I_rot: wp.mat33,
) -> wp.mat33:
    """Contractive congruence rate of deformation with neighborhood angular velocity spin in 3D.
    sym(G_tilde) = sym(E_s G), which is strictly zero under rigid rotation without eigenvalue division.
    skew(G_tilde) is computed from the neighborhood angular momentum and inertia tensor:
    I_rot omega = J_rot."""
    Es = 0.5 * (E + wp.transpose(E))
    Gc = Es * G
    D = 0.5 * (Gc + wp.transpose(Gc))

    # Scalar trace normalization: compensate for boundary stencil attenuation
    # without dividing by directional eigenvalues or causing ill-conditioning.
    tr_E = wp.max(Es[0, 0] + Es[1, 1] + Es[2, 2], 1.0e-4)
    scale = 3.0 / tr_E
    D = scale * D

    tr_I = I_rot[0, 0] + I_rot[1, 1] + I_rot[2, 2]
    W = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if tr_I > 1.0e-12:
        eps = 1.0e-7 * tr_I
        I_reg = wp.mat33(
            I_rot[0, 0] + eps, I_rot[0, 1], I_rot[0, 2],
            I_rot[1, 0], I_rot[1, 1] + eps, I_rot[1, 2],
            I_rot[2, 0], I_rot[2, 1], I_rot[2, 2] + eps,
        )
        om = wp.inverse(I_reg) * J_rot
        W = wp.mat33(
            0.0, -om[2], om[1],
            om[2], 0.0, -om[0],
            -om[1], om[0], 0.0,
        )
    return D + W


@wp.func
def contractive_corotational_correct_2d(
    G: wp.mat33,
    E: wp.mat33,
    J_z: float,
    I_zz: float,
) -> wp.mat33:
    """Contractive congruence rate of deformation with neighborhood angular velocity spin in 2D."""
    b = 0.5 * (E[0, 1] + E[1, 0])
    Es = wp.mat33(E[0, 0], b, 0.0, b, E[1, 1], 0.0, 0.0, 0.0, 1.0)
    Gc = Es * G
    D = 0.5 * (Gc + wp.transpose(Gc))

    # Scalar trace normalization in 2D (in-plane trace)
    tr_E = wp.max(Es[0, 0] + Es[1, 1], 1.0e-4)
    scale = 2.0 / tr_E
    D = scale * D

    W = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if I_zz > 1.0e-12:
        om_z = J_z / (I_zz + 1.0e-7 * I_zz)
        W = wp.mat33(
            0.0, -om_z, 0.0,
            om_z, 0.0, 0.0,
            0.0, 0.0, 0.0,
        )
    return D + W


# --------------------------------------------------------------------------- #
#  Balanced congruence correction ("congruence", KC = 3)
#  (reports/velocity_gradient_corrections_2026-10-29.md §7, section 7)
# --------------------------------------------------------------------------- #
# G_tilde = C G M with M = Q diag(m(e)) Q^T, m(e) = sqrt(w(e) / max(e, CONG_EPS tol)), and
# C = E_s M, where Q, e are the eigenvectors and eigenvalues of E_s and w is the weight of the
# regularised inverse (_weight).  Every operator C G M with C = E_s M and M a symmetric
# function of E_s gives no strain rate for a rigid rotation, no spin for a pure strain rate,
# and, with the force C s M, no torque of the particle.  This M makes the gain of a direction
# c m = e m^2 equal to w(e), that of the full correction: 1/e above 2 tol (C = I, M = E^-1,
# the full correction) and 1 below tol (C = E^1/2, M = E^-1/2, a similarity transform of the
# bare gradient), down to CONG_EPS tol, below which the gain falls as e / (CONG_EPS tol).
CONG_EPS = wp.constant(0.1)


@wp.func
def _congruence_weight(e: float, tol: float) -> float:
    """m(e) = sqrt(w(e) / max(e, CONG_EPS tol)) of the congruence correction."""
    return wp.sqrt(_weight(e, tol) / wp.max(e, CONG_EPS * tol))


@wp.func
def congruence_m_3d(E: wp.mat33, tol: float) -> wp.mat33:
    """M = Q diag(m(e)) Q^T of E_s = (E + E^T) / 2."""
    Es = 0.5 * (E + wp.transpose(E))
    Q, d = wp.eig3(Es)
    M = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for k in range(3):
        n = wp.vec3(Q[0, k], Q[1, k], Q[2, k])
        M = M + _congruence_weight(d[k], tol) * wp.outer(n, n)
    return M


@wp.func
def congruence_c_3d(E: wp.mat33, M: wp.mat33) -> wp.mat33:
    """C = E_s M, symmetrised against round-off (E_s and M commute)."""
    Es = 0.5 * (E + wp.transpose(E))
    C = Es * M
    return 0.5 * (C + wp.transpose(C))


@wp.func
def congruence_m_2d(E: wp.mat33, tol: float) -> wp.mat33:
    """M of the in-plane block of E_s, with M_zz = 1 (the out-of-plane and hoop entries are
    not corrected)."""
    M2 = _spectral_2x2(wp.mat22(E[0, 0], E[0, 1], E[1, 0], E[1, 1]), tol, 1)
    return wp.mat33(M2[0, 0], M2[0, 1], 0.0, M2[1, 0], M2[1, 1], 0.0, 0.0, 0.0, 1.0)


@wp.func
def congruence_c_2d(E: wp.mat33, M: wp.mat33) -> wp.mat33:
    """C = E_s M of the in-plane block, symmetrised against round-off, with C_zz = 1."""
    e01 = 0.5 * (E[0, 1] + E[1, 0])
    C = wp.mat33(E[0, 0], e01, 0.0, e01, E[1, 1], 0.0, 0.0, 0.0, 1.0) * M
    return 0.5 * (C + wp.transpose(C))


@wp.func
def congruence_correct_2d(G: wp.mat33, E: wp.mat33, tol: float) -> wp.mat33:
    """The congruence correction in 2D, C G M on the in-plane block."""
    M = congruence_m_2d(E, tol)
    return congruence_c_2d(E, M) * G * M


@wp.func
def congruence_correct_3d(G: wp.mat33, E: wp.mat33, tol: float) -> wp.mat33:
    """The congruence correction in 3D, C G M."""
    M = congruence_m_3d(E, tol)
    return congruence_c_3d(E, M) * G * M


@wp.func
def congruence_stress_inc(si: wp.mat33, Es: wp.mat33, tol: float, three: int) -> wp.mat33:
    """tau_i - s_i = C_i s_i M_i - s_i of the force adjoint to C G M (Solver.fullForce), for
    which E_s tau_i^T = C_i s_i C_i is symmetric, so that the particle exerts no torque."""
    if three == 0:
        M = congruence_m_2d(Es, tol)
        return congruence_c_2d(Es, M) * si * M - si
    M = congruence_m_3d(Es, tol)
    return congruence_c_3d(Es, M) * si * M - si


@wp.func
def correction_diag(G0: wp.mat33, G1: wp.mat33, E: wp.mat33, three: int, tol: float,
                    kc: int, guard: int, nn: float, nn_rel: float) -> vec8:
    """The diagnostics of the velocity-gradient correction at one particle
    (Output.rpicDiagnostics): beta, lambda_min(E_s), k_min = e2 + e3 and kappa(K) from the
    eigenvalues of E_s (in 2D tr E and 1), |G1 - G0|_F / |G0|_F (the applied correction
    against the bare gradient G0), the neighbour count nn (nn_rel over that of an interior
    lattice particle), |omega| of the unguarded rpic spin, and |G0|_F."""
    Es = 0.5 * (E + wp.transpose(E))
    lmin = 0.0
    kmin = 0.0
    kap = 1.0
    om = wp.vec3(0.0, 0.0, 0.0)
    if three == 0:
        a = Es[0, 0]
        b = Es[0, 1]
        d = Es[1, 1]
        disc = wp.sqrt(wp.max((a - d) * (a - d) + 4.0 * b * b, 0.0))
        lmin = 0.5 * (a + d - disc)
        kmin = a + d
        om = rpic_spin_2d(G0, a + d)
        Es = wp.mat33(a, b, 0.0, b, d, 0.0, 0.0, 0.0, 1.0)
    else:
        Q, ev = wp.eig3(Es)
        tr_E = ev[0] + ev[1] + ev[2]
        lmin = wp.min(ev[0], wp.min(ev[1], ev[2]))
        lmax = wp.max(ev[0], wp.max(ev[1], ev[2]))
        kmin = tr_E - lmax
        kap = 1.0e30
        if kmin > 0.0:
            kap = (tr_E - lmin) / kmin
        om = rpic_spin_3d(G0, Es)
    beta = _rpic_blend(lmin, tol)
    if kc == 2 and guard != 0:
        beta = rpic_guard_beta(G0, Es, om, guard, nn_rel, three)
    D = G1 - G0
    g0 = wp.sqrt(wp.ddot(G0, G0))
    rho = 0.0
    if g0 > 0.0:
        rho = wp.sqrt(wp.ddot(D, D)) / g0
    out = vec8()
    out[0] = beta
    out[1] = lmin
    out[2] = kmin
    out[3] = kap
    out[4] = rho
    out[5] = nn
    out[6] = wp.length(om)
    out[7] = g0
    return out


@wp.func
def _weight(e: float, tol: float) -> float:
    """Direction-wise regularised inverse weight for eigenvalue e."""
    u = wp.clamp((e - tol) / tol, 0.0, 1.0)
    beta = u * u * (3.0 - 2.0 * u)
    return beta / wp.max(e, tol) + (1.0 - beta)


@wp.func
def min_eig_2x2(E: wp.mat22) -> float:
    """Compute the minimum eigenvalue of a symmetric 2x2 matrix."""
    a = E[0, 0]
    b = 0.5 * (E[0, 1] + E[1, 0])
    d = E[1, 1]
    disc = wp.sqrt(wp.max((a - d) * (a - d) + 4.0 * b * b, 0.0))
    return 0.5 * (a + d - disc)


@wp.func
def spd_inverse_2x2(E: wp.mat22, tol: float) -> wp.mat22:
    """
    Regularised inverse of a symmetric positive semi-definite 2x2 matrix.
    Falls back smoothly to identity along starved eigendirections.
    """
    return _spectral_2x2(E, tol, 0)


@wp.func
def _spectral_2x2(E: wp.mat22, tol: float, kind: int) -> wp.mat22:
    """sum_k f(e_k) n_k n_k^T of the symmetric part of E, f = _weight (kind 0, the regularised
    inverse) or _congruence_weight (kind 1, M of the congruence correction)."""
    a = E[0, 0]
    b = 0.5 * (E[0, 1] + E[1, 0])
    d = E[1, 1]
    disc = wp.sqrt(wp.max((a - d) * (a - d) + 4.0 * b * b, 0.0))
    e1 = 0.5 * (a + d + disc)
    e2 = 0.5 * (a + d - disc)

    n1 = wp.vec2(1.0, 0.0)
    scale = wp.abs(a) + wp.abs(d) + 1.0e-30
    if disc > 1.0e-9 * scale:
        v1 = wp.vec2(b, e1 - a)
        v2 = wp.vec2(e1 - d, b)
        if wp.length(v1) >= wp.length(v2):
            n1 = wp.normalize(v1)
        else:
            n1 = wp.normalize(v2)
    n2 = wp.vec2(-n1[1], n1[0])

    w1 = _weight(e1, tol)
    w2 = _weight(e2, tol)
    if kind == 1:
        w1 = _congruence_weight(e1, tol)
        w2 = _congruence_weight(e2, tol)

    return wp.mat22(
        w1 * n1[0] * n1[0] + w2 * n2[0] * n2[0],
        w1 * n1[0] * n1[1] + w2 * n2[0] * n2[1],
        w1 * n1[1] * n1[0] + w2 * n2[1] * n2[0],
        w1 * n1[1] * n1[1] + w2 * n2[1] * n2[1]
    )


