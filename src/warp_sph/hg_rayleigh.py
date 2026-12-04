# -*- coding: utf-8 -*-
"""
Hourglass.form "rayleigh": the hourglass damper derived from a Rayleigh dissipation function.

The rate damper ("rate") acts on each pair with c_ij (delta_ij) e_ij, where
delta_ij = (v_j - v_i - G_bar_ij r_ji) . e_ij is the non-affine part of the pair velocity along
the pair direction e_ij = r_ji / |r_ji|, r_ji = x_j - x_i, G_bar_ij = (G_i + G_j)/2.  Its
dissipation rate is a sum of products (delta_ij)(Delta v_ij . e_ij) that has no definite sign
(CMAME review of the hourglass article, comment 6).

This form starts from the dissipation function

    R(v) = 1/4 sum_i sum_{j in N(i)} K_ij delta_ij^2 >= 0,

the double sum over the neighbour lists (axis images included), so that every pair counts once
with the factor 1/2.  delta_ij is linear in the velocities, because the SPH gradient
G_i = sum_k w_k (v_k - v_i) (x) (L_i grad W_ik) is linear in them; the force is f = -dR/dv, and
the power is sum_l v_l . f_l = -2R <= 0 for any particle arrangement, so that the damper never
adds energy, pair by pair.  sum_l f_l = 0 because delta is unchanged by a uniform translation.
Angular momentum is conserved only where delta vanishes for a rigid rotation, which the
uncorrected gradient does not give at a free surface.

f = -dR/dv has two parts:

- the direct part, f_i += K_ij delta_ij e_ij over the neighbours j of i;
- the adjoint of the gradient: with Q_p = 1/2 sum_{q in N(p)} K_pq delta_pq e_pq (x) r_qp,
  f_l += sum_{p in N(l)} [ w_l Q_p L_p grad W(x_p - x_l) - w_p Q_l L_l grad W(x_l - x_p) ].

It needs three passes per sub-step (gradient; delta, the direct part and Q; the adjoint part),
and the adjoint part reaches the neighbours of the neighbours.  The gradient is recomputed from
the velocity of each sub-step, as the derivation requires.  K_ij is the pair coefficient of the
rate damper made symmetric: K_ij = 1/2 (m_i c_ij + m_j c_ji) (1 - max(D_i, D_j)), with
m_i c_ij = alpha rho0 (c_p/h) (W_ij/W(dx0)) V_i w_j / V0.  The pairs and the gradient are those of
one material; molten pairs are skipped in K but kept in the gradient.  With
Solver.kernelCorrection "full", L_i is the regularised inverse of the moment matrix
E_i = sum_k w_k (x_k - x_i) (x) grad W_ik of the same pairs (Solver.lEigTol), formed once per step
because the positions do not move during the sub-steps; otherwise L_i = I.

Pairs and the gradient are restricted to one group: the material, and under Contact.bodies
"frictionless" also the body (rl_group_kernel), so that R has no term across a contact interface
and B stays the same linear operator in R and in the gradient.  Supported: one smoothing length,
no boundary particles; the solid step refuses the form otherwise.
"""
import warp as wp

from .constitutive.common import CM_RHO0, CM_TM, MSP_C_P, MSP_HG_ALPHA
from .kernel_math import spd_inverse_2x2
from .solid_step import (NB_MASK, NB_SHIFT, kern_gW, kern_W, mir_c, mir_cm, nbr_at, qw,
                         spd_inverse_3x3, zero33)


@wp.kernel(enable_backward=False)
def rl_group_kernel(mat_id: wp.array(dtype=int), body_id: wp.array(dtype=int), bgate: int,
                    nbody: int, grp: wp.array(dtype=int)):
    """The pair group of a particle: its material, and its body when bgate is set."""
    i = wp.tid()
    g = mat_id[i]
    if bgate != 0:
        g = g * nbody + body_id[i]
    grp[i] = g


@wp.kernel(enable_backward=False)
def rl_lmat_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                   x: wp.array(dtype=wp.vec3), V: wp.array(dtype=float),
                   grp: wp.array(dtype=int), h: float, dim_mode: int, mmask: int,
                   r_min: float, use_corr: int, tol: float, Lmat: wp.array(dtype=wp.mat33)):
    """L_i: identity, or the regularised inverse of the same-material moment matrix E_i."""
    i = wp.tid()
    if use_corr == 0:
        Lmat[i] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        return
    xi = x[i]
    E = zero33()
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            E = E + qw(V[j], x[j][1], dim_mode, r_min) * wp.outer(xjm - xi, kern_gW(xi - xjm, h, dim_mode))
        k += wp.int64(1)
    if dim_mode == 0:
        Lmat[i] = spd_inverse_3x3(E, tol)
    else:
        L2 = spd_inverse_2x2(wp.mat22(E[0, 0], E[0, 1], E[1, 0], E[1, 1]), tol)
        Lmat[i] = wp.mat33(L2[0, 0], L2[0, 1], 0.0, L2[1, 0], L2[1, 1], 0.0, 0.0, 0.0, 1.0)


@wp.kernel(enable_backward=False)
def rl_grad_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                   x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                   V: wp.array(dtype=float), grp: wp.array(dtype=int),
                   Lmat: wp.array(dtype=wp.mat33), h: float, dim_mode: int, mmask: int,
                   r_min: float, G: wp.array(dtype=wp.mat33)):
    """G_i = sum_k w_k (v_k - v_i) (x) (L_i grad W_ik) over the same-material neighbours."""
    i = wp.tid()
    xi = x[i]
    vi = v[i]
    Li = Lmat[i]
    g = zero33()
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            gW = Li * kern_gW(xi - xjm, h, dim_mode)
            g = g + qw(V[j], x[j][1], dim_mode, r_min) * wp.outer(mir_c(v[j], code) - vi, gW)
        k += wp.int64(1)
    G[i] = g


@wp.func
def rl_pair_K(xi: wp.vec3, xj: wp.vec3, Vi: float, Vj: float, wi: float, wj: float,
              rho0: float, cp: float, hg: float, D_i: float, D_j: float, h: float, V0: float,
              w0: float, dim_mode: int) -> float:
    """K_ij = 1/2 (m_i c_ij + m_j c_ji) (1 - max D), symmetric in i and j."""
    r = wp.length(xi - xj)
    W = kern_W(r, h, dim_mode)
    return hg * rho0 * (cp / h) * (W / w0) / V0 * 0.5 * (Vi * wj + Vj * wi) * (1.0 - wp.max(D_i, D_j))


@wp.kernel(enable_backward=False)
def rl_pass_a_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                     x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                     V: wp.array(dtype=float), m: wp.array(dtype=float),
                     G: wp.array(dtype=wp.mat33), damage: wp.array(dtype=float),
                     mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                     cm: wp.array2d(dtype=float),
                     msp: wp.array2d(dtype=float), temperature: wp.array(dtype=float),
                     h: float, V0: float, w0: float, dim_mode: int, mmask: int, r_min: float,
                     fA: wp.array(dtype=wp.vec3), Q: wp.array(dtype=wp.mat33),
                     R4: wp.array(dtype=float)):
    """delta_ij for every neighbour; the direct force K delta e, Q_i, and 1/4 sum_j K delta^2."""
    i = wp.tid()
    xi = x[i]
    vi = v[i]
    Gi = G[i]
    mi = mat_id[i]
    rho0 = cm[mi, CM_RHO0]
    cp = msp[mi, MSP_C_P]
    hg = msp[mi, MSP_HG_ALPHA]
    Tm = cm[mi, CM_TM]
    Vi = V[i]
    wi = qw(Vi, xi[1], dim_mode, r_min)
    f = wp.vec3(0.0, 0.0, 0.0)
    q = zero33()
    r4 = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            rv = xjm - xi
            r = wp.length(rv)
            molten = Tm > 0.0 and (temperature[i] >= Tm or temperature[j] >= Tm)
            if r < h and r > 1.0e-9 and not molten:
                ev = rv / r
                Gb = 0.5 * (Gi + mir_cm(G[j], code))
                d = wp.dot(mir_c(v[j], code) - vi - Gb * rv, ev)
                K = rl_pair_K(xi, xjm, Vi, V[j], wi, qw(V[j], x[j][1], dim_mode, r_min), rho0,
                              cp, hg, damage[i], damage[j], h, V0, w0, dim_mode)
                f = f + (K * d) * ev
                q = q + (0.5 * K * d) * wp.outer(ev, rv)
                r4 = r4 + 0.25 * K * d * d
        k += wp.int64(1)
    fA[i] = f
    Q[i] = q
    R4[i] = r4


@wp.kernel(enable_backward=False)
def rl_pass_b_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                     x: wp.array(dtype=wp.vec3), V: wp.array(dtype=float),
                     m: wp.array(dtype=float), grp: wp.array(dtype=int),
                     Lmat: wp.array(dtype=wp.mat33), Q: wp.array(dtype=wp.mat33),
                     fA: wp.array(dtype=wp.vec3), h: float, dim_mode: int, mmask: int,
                     r_min: float, a: wp.array(dtype=wp.vec3)):
    """The adjoint of the gradient, added to the direct force; a = f / m."""
    i = wp.tid()
    xi = x[i]
    wi = qw(V[i], xi[1], dim_mode, r_min)
    QLi = Q[i] * Lmat[i]
    f = fA[i]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        p = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[p] == grp[i]:
            xpm = mir_c(x[p], code)
            QLp = mir_cm(Q[p], code) * mir_cm(Lmat[p], code)
            f = f + wi * (QLp * kern_gW(xpm - xi, h, dim_mode))
            f = f - qw(V[p], x[p][1], dim_mode, r_min) * (QLi * kern_gW(xi - xpm, h, dim_mode))
        k += wp.int64(1)
    a[i] = f / m[i]


# ---------------------------------------------------------------------------------------------
# Backward Euler for the Rayleigh form (Hourglass.superTimeStepping.integrator "implicit"):
# (M + tau A) v+ = M v with A = B^T K B, symmetric and positive semi-definite, solved by
# conjugate gradients with the Jacobi preconditioner d_i = m_i + tau sum_j K_ij. The product
# A p = -f(p) uses the three passes above on p, which is valid because f is linear in the
# velocity. Backward Euler on a quadratic dissipation function never raises the kinetic energy,
# for any tau: with v+ = (M + tau A)^-1 M v, 1/2 v+.M v+ - 1/2 v.M v = -tau v+.A v+
# - 1/2 (v+ - v).M (v+ - v) <= 0. The reductions are in float64 on the device; scal holds
# [r.z, p.Sp, r.z(new), r.r, b.b] so that alpha and beta need no host synchronisation.
# ---------------------------------------------------------------------------------------------

@wp.kernel(enable_backward=False)
def rl_diag_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                   x: wp.array(dtype=wp.vec3), V: wp.array(dtype=float),
                   m: wp.array(dtype=float), damage: wp.array(dtype=float),
                   mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                   cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float),
                   temperature: wp.array(dtype=float), h: float, V0: float, w0: float,
                   dim_mode: int, mmask: int, r_min: float, tau: float,
                   d: wp.array(dtype=float)):
    """d_i = m_i + tau sum_j K_ij, the Jacobi preconditioner."""
    i = wp.tid()
    xi = x[i]
    mi = mat_id[i]
    rho0 = cm[mi, CM_RHO0]
    cp = msp[mi, MSP_C_P]
    hg = msp[mi, MSP_HG_ALPHA]
    Tm = cm[mi, CM_TM]
    Vi = V[i]
    wi = qw(Vi, xi[1], dim_mode, r_min)
    s = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if grp[j] == grp[i]:
            xjm = mir_c(x[j], code)
            r = wp.length(xjm - xi)
            molten = Tm > 0.0 and (temperature[i] >= Tm or temperature[j] >= Tm)
            if r < h and r > 1.0e-9 and not molten:
                s = s + rl_pair_K(xi, xjm, Vi, V[j], wi, qw(V[j], x[j][1], dim_mode, r_min),
                                  rho0, cp, hg, damage[i], damage[j], h, V0, w0, dim_mode)
        k += wp.int64(1)
    d[i] = m[i] + tau * s


@wp.kernel(enable_backward=False)
def cg_start_kernel(m: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                    d: wp.array(dtype=float), tau: float, r: wp.array(dtype=wp.vec3),
                    z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                    scal: wp.array(dtype=wp.float64)):
    """x0 = v: r = M v - (M v - tau m a(v)) = tau m a(v); z = r/d; p = z."""
    i = wp.tid()
    ri = (tau * m[i]) * a[i]
    zi = ri / d[i]
    r[i] = ri
    z[i] = zi
    p[i] = zi
    wp.atomic_add(scal, 0, wp.float64(wp.dot(ri, zi)))
    wp.atomic_add(scal, 3, wp.float64(wp.dot(ri, ri)))
    mv = m[i] * v[i]
    wp.atomic_add(scal, 4, wp.float64(wp.dot(mv, mv)))


@wp.kernel(enable_backward=False)
def cg_sp_kernel(m: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                 tau: float, Sp: wp.array(dtype=wp.vec3), scal: wp.array(dtype=wp.float64)):
    """S p = M p - tau m a(p), and p.Sp."""
    i = wp.tid()
    s = m[i] * p[i] - (tau * m[i]) * a[i]
    Sp[i] = s
    wp.atomic_add(scal, 1, wp.float64(wp.dot(p[i], s)))


@wp.kernel(enable_backward=False)
def cg_update_kernel(x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                     z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                     Sp: wp.array(dtype=wp.vec3), d: wp.array(dtype=float),
                     scal: wp.array(dtype=wp.float64)):
    """x += alpha p, r -= alpha Sp, z = r/d; adds r.z (new) and r.r."""
    i = wp.tid()
    alpha = float(0.0)
    if scal[1] > wp.float64(0.0):
        alpha = float(scal[0] / scal[1])
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * Sp[i]
    zi = ri / d[i]
    r[i] = ri
    z[i] = zi
    wp.atomic_add(scal, 2, wp.float64(wp.dot(ri, zi)))
    wp.atomic_add(scal, 3, wp.float64(wp.dot(ri, ri)))


@wp.kernel(enable_backward=False)
def cg_dir_kernel(z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                  scal: wp.array(dtype=wp.float64)):
    """p = z + beta p with beta = r.z(new) / r.z."""
    i = wp.tid()
    beta = float(0.0)
    if scal[0] > wp.float64(0.0):
        beta = float(scal[2] / scal[0])
    p[i] = z[i] + beta * p[i]


@wp.kernel(enable_backward=False)
def cg_roll_kernel(scal: wp.array(dtype=wp.float64)):
    """r.z <- r.z(new); clear p.Sp, r.z(new) and r.r for the next iteration."""
    scal[0] = scal[2]
    scal[1] = wp.float64(0.0)
    scal[2] = wp.float64(0.0)
    scal[3] = wp.float64(0.0)


@wp.kernel(enable_backward=False)
def cg_clear_kernel(scal: wp.array(dtype=wp.float64)):
    scal[1] = wp.float64(0.0)
    scal[2] = wp.float64(0.0)
    scal[3] = wp.float64(0.0)


# ---------------------------------------------------------------------------------------------
# Power iteration for the largest eigenvalue of the damper operator M^-1 A, in the mass inner
# product (Hourglass.superTimeStepping.count "measured"), for either form: the caller fills
# a = -M^-1 A w with the form's own operator. scal holds [w.M w, w.M (M^-1 A w)].
# ---------------------------------------------------------------------------------------------

@wp.kernel(enable_backward=False)
def pi_norm_kernel(m: wp.array(dtype=float), v: wp.array(dtype=wp.vec3),
                   scal: wp.array(dtype=wp.float64)):
    i = wp.tid()
    wp.atomic_add(scal, 0, wp.float64(m[i] * wp.dot(v[i], v[i])))


@wp.kernel(enable_backward=False)
def pi_scale_kernel(v: wp.array(dtype=wp.vec3), scal: wp.array(dtype=wp.float64),
                    w: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = float(scal[0])
    s = float(0.0)
    if n > 0.0:
        s = 1.0 / wp.sqrt(n)
    w[i] = s * v[i]


@wp.kernel(enable_backward=False)
def pi_quot_kernel(m: wp.array(dtype=float), w: wp.array(dtype=wp.vec3),
                   a: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                   scal: wp.array(dtype=wp.float64)):
    """lambda ~ w.M(-a) with |w|_M = 1; the next iterate is v = -a."""
    i = wp.tid()
    wp.atomic_add(scal, 1, wp.float64(-m[i] * wp.dot(w[i], a[i])))
    v[i] = -a[i]
