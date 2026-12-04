# -*- coding: utf-8 -*-
"""
Hourglass.form "mm_viscous" and "epj_viscous": the viscous position-error hourglass control of
Ganzenmueller (EPJ ST 2015) and Mohseni-Mofidi & Bierwisch (CPM 2021, Eq. 33), for the comparison
study C2 of the hourglass article (CMAME revision, 2026-12). Ported from the Taichi solver
(SOLID.py at a356fdae^, _hg_visc_pair, _hg_visc_coeff, _hg_visc_accel, compute_hg_F,
compute_hg_visc_rate, hg_visc_prepare); the formulas and the constants are those of that code.

It is Monaghan's linear artificial viscosity, scaled by the relative position error of the pair
against a stored reference configuration X, and gated so that it acts only on motion that
increases that error:

    a_i += k_ij (v_ij . x_ij) grad_i W_ij      if (v_ij . x_ij)(eps_ij . x_ij) <= 0
    eps_ij = (F_i + F_j)/2 X_ij - x_ij,  x_ij = x_j - x_i,  X_ij = X_j - X_i,  v_ij = v_j - v_i
    k_ij = zeta_eff c h_M (rho_j w_j / rho_bar) / |x_ij|^2 (1 - max D),
    zeta_eff = zeta |eps_ij| / max(|X_ij|, dx0/2),

with the gate strict (< 0) for "mm_viscous" and not strict (<= 0) for "epj_viscous". c is the
pair mean of the materials' EOS sound speed c0, h_M = h/2 (Monaghan's smoothing length, half the
support), and zeta is the material's Hourglass.alpha. The force is antisymmetric in the pair, so
linear momentum is conserved; in axisymmetry the components carry the pair-radius factor as every
pair term does.

F_i = E_i G_i^-1 is the deformation gradient against X, formed on the current neighbours, with
E_i = sum_j w_j x_ij (x) grad W_ij and G_i = sum_j w_j X_ij (x) grad W_ij over the pairs of one
group (material, and body under Contact.bodies); a neighbourhood that cannot invert G
(|det G| < 1e-6 |det E|) keeps F = I. In axisymmetry F_zz = r / max(R, r_min).

The reference is anchored (X <- x) at the first step, every Hourglass.reanchorEvery steps if that
is positive, and, if it is -1, whenever some pair's relative displacement |x_ij - X_ij| exceeds
dx0/2 (Ganzenmueller's rule, EPJ section 4.2). Because the effective coefficient grows without a
fixed bound under particle shifting, the explicit sub-step count is taken every step from the
measured largest relaxation rate sum_j k_ij |x_ij| |grad W_ij| (times the pair-radius factor in
axisymmetry), with up to 1024 sub-steps; the gate is re-evaluated in every sub-step.
"""
import warp as wp

from .constitutive.common import CM_C0, MSP_HG_ALPHA
from .solid_step import NB_MASK, NB_SHIFT, kern_gW, mir_c, mir_cm, nbr_at, qw, r_axi, zero33


@wp.kernel(enable_backward=False)
def pe_seed_kernel(x: wp.array(dtype=wp.vec3), X: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    X[i] = x[i]


@wp.kernel(enable_backward=False)
def pe_F_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                x: wp.array(dtype=wp.vec3), X: wp.array(dtype=wp.vec3), V: wp.array(dtype=float),
                grp: wp.array(dtype=int), h: float, dim_mode: int, mmask: int, r_min: float,
                F: wp.array(dtype=wp.mat33)):
    """F_i = E_i G_i^-1 on the in-plane block (planar and axisymmetric decks)."""
    i = wp.tid()
    xi = x[i]
    Xi = X[i]
    E = zero33()
    G = zero33()
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            Xjm = mir_c(X[j], code)
            gW = kern_gW(xi - xjm, h, dim_mode)
            w = qw(V[j], x[j][1], dim_mode, r_min)
            E = E + w * wp.outer(xjm - xi, gW)
            G = G + w * wp.outer(Xjm - Xi, gW)
        k += wp.int64(1)
    Fi = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    dG = G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]
    dE = E[0, 0] * E[1, 1] - E[0, 1] * E[1, 0]
    if wp.abs(dG) > 1.0e-6 * wp.abs(dE) and wp.abs(dG) > 1.0e-30:
        gi00 = G[1, 1] / dG
        gi01 = -G[0, 1] / dG
        gi10 = -G[1, 0] / dG
        gi11 = G[0, 0] / dG
        Fi[0, 0] = E[0, 0] * gi00 + E[0, 1] * gi10
        Fi[0, 1] = E[0, 0] * gi01 + E[0, 1] * gi11
        Fi[1, 0] = E[1, 0] * gi00 + E[1, 1] * gi10
        Fi[1, 1] = E[1, 0] * gi01 + E[1, 1] * gi11
    if dim_mode == 2:
        Fi[2, 2] = r_axi(xi[1], r_min) / wp.max(Xi[1], r_min)
    F[i] = Fi


@wp.func
def pe_pair(xi: wp.vec3, xj: wp.vec3, Xi: wp.vec3, Xj: wp.vec3, Fi: wp.mat33, Fj: wp.mat33):
    x_ij = xj - xi
    X_ij = Xj - Xi
    eps = 0.5 * (Fi + Fj) * X_ij - x_ij
    return x_ij, X_ij, eps


@wp.func
def pe_coeff(x_ij: wp.vec3, X_ij: wp.vec3, eps: wp.vec3, zeta: float, dx0: float, c: float,
             hM: float, rho_i: float, rho_j: float, wj: float, D_i: float, D_j: float):
    """k_ij / (grad W factor) and zeta_eff (SOLID._hg_visc_coeff)."""
    Xn = wp.max(wp.length(X_ij), 0.5 * dx0)
    z = zeta * wp.length(eps) / Xn
    r2 = wp.dot(x_ij, x_ij)
    kk = z * c * hM * rho_j * wj / (0.5 * (rho_i + rho_j)) / r2
    kk = kk * (1.0 - wp.max(D_i, D_j))
    return kk, z


@wp.kernel(enable_backward=False)
def pe_rate_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                   x: wp.array(dtype=wp.vec3), X: wp.array(dtype=wp.vec3),
                   F: wp.array(dtype=wp.mat33), V: wp.array(dtype=float),
                   m: wp.array(dtype=float), damage: wp.array(dtype=float),
                   mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                   cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float), h: float,
                   dim_mode: int, mmask: int, r_min: float, dx0: float, axi: int,
                   out: wp.array(dtype=float)):
    """out[0] = max_i sum_j k_ij |x_ij| |grad W_ij| (x the pair-radius factor in axisymmetry),
    over all pairs whatever the gate; out[1] = max zeta_eff; out[2] = max |x_ij - X_ij|."""
    i = wp.tid()
    xi = x[i]
    Xi = X[i]
    Fi = F[i]
    mi = mat_id[i]
    zeta = msp[mi, MSP_HG_ALPHA]
    rho_i = m[i] / V[i]
    ri = r_axi(xi[1], r_min)
    rate = float(0.0)
    zmax = float(0.0)
    dmax = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            Xjm = mir_c(X[j], code)
            Fjm = mir_cm(F[j], code)
            x_ij, X_ij, eps = pe_pair(xi, xjm, Xi, Xjm, Fi, Fjm)
            rn = wp.length(x_ij)
            if rn > 1.0e-9 and rn < h:
                c = 0.5 * (cm[mi, CM_C0] + cm[mat_id[j], CM_C0])
                kk, z = pe_coeff(x_ij, X_ij, eps, zeta, dx0, c, 0.5 * h, rho_i, m[j] / V[j],
                                 qw(V[j], x[j][1], dim_mode, r_min), damage[i], damage[j])
                rr = kk * rn * wp.length(kern_gW(-x_ij, h, dim_mode))
                if axi != 0:
                    rr = rr * wp.max(1.0, 0.5 * (ri + r_axi(xjm[1], r_min)) / ri)
                rate = rate + rr
                zmax = wp.max(zmax, z)
                dmax = wp.max(dmax, wp.length(x_ij - X_ij))
        k += wp.int64(1)
    wp.atomic_max(out, 0, rate)
    wp.atomic_max(out, 1, zmax)
    wp.atomic_max(out, 2, dmax)


@wp.kernel(enable_backward=False)
def pe_accel_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                    x: wp.array(dtype=wp.vec3), X: wp.array(dtype=wp.vec3),
                    F: wp.array(dtype=wp.mat33), yb: wp.array(dtype=wp.vec3),
                    V: wp.array(dtype=float), m: wp.array(dtype=float),
                    damage: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                    grp: wp.array(dtype=int), cm: wp.array2d(dtype=float),
                    msp: wp.array2d(dtype=float), h: float, dim_mode: int, mmask: int,
                    r_min: float, dx0: float, strict: int, axi_cx: int, axi_cr: int,
                    hg_a: wp.array(dtype=wp.vec3)):
    """The viscous form on the sub-step velocity yb, the gate evaluated on yb
    (SOLID._hg_visc_accel): an approaching pair (v.x < 0) is pushed apart."""
    i = wp.tid()
    xi = x[i]
    Xi = X[i]
    Fi = F[i]
    vi = yb[i]
    mi = mat_id[i]
    zeta = msp[mi, MSP_HG_ALPHA]
    rho_i = m[i] / V[i]
    ri = r_axi(xi[1], r_min)
    acc = wp.vec3(0.0, 0.0, 0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            Xjm = mir_c(X[j], code)
            Fjm = mir_cm(F[j], code)
            x_ij, X_ij, eps = pe_pair(xi, xjm, Xi, Xjm, Fi, Fjm)
            rn = wp.length(x_ij)
            if rn > 1.0e-9 and rn < h:
                vx = wp.dot(mir_c(yb[j], code) - vi, x_ij)
                ex = wp.dot(eps, x_ij)
                on = vx * ex <= 0.0
                if strict != 0:
                    on = vx * ex < 0.0
                if on:
                    c = 0.5 * (cm[mi, CM_C0] + cm[mat_id[j], CM_C0])
                    kk, z = pe_coeff(x_ij, X_ij, eps, zeta, dx0, c, 0.5 * h, rho_i,
                                     m[j] / V[j], qw(V[j], x[j][1], dim_mode, r_min),
                                     damage[i], damage[j])
                    a = (kk * vx) * kern_gW(-x_ij, h, dim_mode)
                    ratio = 0.5 * (ri + r_axi(xjm[1], r_min)) / ri
                    if axi_cx != 0:
                        a = wp.vec3(a[0] * ratio, a[1], a[2])
                    if axi_cr != 0:
                        a = wp.vec3(a[0], a[1] * ratio, a[2])
                    acc = acc + a
        k += wp.int64(1)
    hg_a[i] = acc
