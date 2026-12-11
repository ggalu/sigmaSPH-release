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

vec6 = wp.types.vector(length=6, dtype=float)


@wp.func
def mir_sym2(g: wp.vec3, code: int) -> wp.vec3:
    """Mirror a 2D symmetric tensor stored as (xx, yy, xy)."""
    sy = float(1.0)
    if (code & 1) != 0:
        sy = -1.0
    return wp.vec3(g[0], g[1], sy * g[2])


@wp.func
def mir_sym3(g: vec6, code: int) -> vec6:
    """Mirror a 3D symmetric tensor stored as (xx, yy, zz, xy, xz, yz)."""
    sy = float(1.0)
    sz = float(1.0)
    if (code & 1) != 0:
        sy = -1.0
    if (code & 2) != 0:
        sz = -1.0
    return vec6(g[0], g[1], g[2], sy * g[3], sz * g[4], sy * sz * g[5])


@wp.func
def sym2_mul(g: wp.vec3, rv: wp.vec3) -> wp.vec3:
    """Multiply 2D symmetric tensor (xx, yy, xy) by vector rv (with z=0)."""
    return wp.vec3(g[0] * rv[0] + g[2] * rv[1], g[2] * rv[0] + g[1] * rv[1], 0.0)


@wp.func
def mir_cm2(M: wp.mat22, code: int) -> wp.mat22:
    """Mirror a 2x2 matrix under y-reflection (code & 1)."""
    sy = float(1.0)
    if (code & 1) != 0:
        sy = -1.0
    return wp.mat22(M[0, 0], sy * M[0, 1], sy * M[1, 0], M[1, 1])


@wp.func
def sym3_mul(g: vec6, rv: wp.vec3) -> wp.vec3:
    """Multiply 3D symmetric tensor (xx, yy, zz, xy, xz, yz) by vector rv."""
    return wp.vec3(
        g[0] * rv[0] + g[3] * rv[1] + g[4] * rv[2],
        g[3] * rv[0] + g[1] * rv[1] + g[5] * rv[2],
        g[4] * rv[0] + g[5] * rv[1] + g[2] * rv[2],
    )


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
def rl_pack_kernel(x: wp.array(dtype=wp.vec3), V: wp.array(dtype=float),
                   damage: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                   body_id: wp.array(dtype=int), bgate: int, nbody: int,
                   cm: wp.array2d(dtype=float), temp: wp.array(dtype=float),
                   dim_mode: int, r_min: float, grp: wp.array(dtype=int),
                   xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2)):
    """Pack per-particle (x, y, z, w), (V, D), and code = grp * 2 + molten."""
    i = wp.tid()
    xi = x[i]
    Vi = V[i]
    wi = qw(Vi, xi[1], dim_mode, r_min)
    mi = mat_id[i]
    g = mi
    if bgate != 0:
        g = g * nbody + body_id[i]
    Tm = cm[mi, CM_TM]
    molten = 0
    if Tm > 0.0 and temp[i] >= Tm:
        molten = 1
    grp[i] = g * 2 + molten
    xw[i] = wp.vec4(xi[0], xi[1], xi[2], wi)
    aux[i] = wp.vec2(Vi, damage[i])


@wp.kernel(enable_backward=False)
def rl_lmat_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                   xw: wp.array(dtype=wp.vec4), grp: wp.array(dtype=int), h: float,
                   dim_mode: int, mmask: int, use_corr: int, tol: float,
                   Lmat: wp.array(dtype=wp.mat33)):
    """L_i: identity, or the regularised inverse of the same-material moment matrix E_i."""
    i = wp.tid()
    if use_corr == 0:
        Lmat[i] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        return
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    gi = grp[i] >> 1
    E = zero33()
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[j] >> 1) == gi:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            E = E + xwj[3] * wp.outer(xjm - xi, kern_gW(xi - xjm, h, dim_mode))
        k += wp.int64(1)
    if dim_mode == 0:
        Lmat[i] = spd_inverse_3x3(E, tol)
    else:
        L2 = spd_inverse_2x2(wp.mat22(E[0, 0], E[0, 1], E[1, 0], E[1, 1]), tol)
        Lmat[i] = wp.mat33(L2[0, 0], L2[0, 1], 0.0, L2[1, 0], L2[1, 1], 0.0, 0.0, 0.0, 1.0)


@wp.kernel(enable_backward=False)
def rl_lmat_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                      xw: wp.array(dtype=wp.vec4), grp: wp.array(dtype=int), h: float,
                      dim_mode: int, mmask: int, use_corr: int, tol: float,
                      Lmat: wp.array(dtype=wp.mat22)):
    """2D/axi L_i: 2x2 identity or regularised inverse of E_i."""
    i = wp.tid()
    if use_corr == 0:
        Lmat[i] = wp.mat22(1.0, 0.0, 0.0, 1.0)
        return
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    gi = grp[i] >> 1
    e00 = float(0.0)
    e01 = float(0.0)
    e10 = float(0.0)
    e11 = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[j] >> 1) == gi:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            dx = xjm[0] - xi[0]
            dy = xjm[1] - xi[1]
            gw = kern_gW(xi - xjm, h, dim_mode)
            w = xwj[3]
            e00 += w * dx * gw[0]
            e01 += w * dx * gw[1]
            e10 += w * dy * gw[0]
            e11 += w * dy * gw[1]
        k += wp.int64(1)
    Lmat[i] = spd_inverse_2x2(wp.mat22(e00, e01, e10, e11), tol)


@wp.kernel(enable_backward=False)
def rl_grad_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                   xw: wp.array(dtype=wp.vec4), v: wp.array(dtype=wp.vec3),
                   grp: wp.array(dtype=int), Lmat: wp.array(dtype=wp.mat33),
                   h: float, dim_mode: int, mmask: int, G: wp.array(dtype=vec6)):
    """sym(G_i) = sym(sum_k w_k (v_k - v_i) (x) (L_i grad W_ik)) in 3D, stored as (xx, yy, zz, xy, xz, yz)."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    vi = v[i]
    Li = Lmat[i]
    gi = grp[i] >> 1
    gxx = float(0.0)
    gyy = float(0.0)
    gzz = float(0.0)
    gxy = float(0.0)
    gxz = float(0.0)
    gyz = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[j] >> 1) == gi:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            gW = Li * kern_gW(xi - xjm, h, dim_mode)
            dv = mir_c(v[j], code) - vi
            w = xwj[3]
            gxx += w * dv[0] * gW[0]
            gyy += w * dv[1] * gW[1]
            gzz += w * dv[2] * gW[2]
            gxy += 0.5 * w * (dv[0] * gW[1] + dv[1] * gW[0])
            gxz += 0.5 * w * (dv[0] * gW[2] + dv[2] * gW[0])
            gyz += 0.5 * w * (dv[1] * gW[2] + dv[2] * gW[1])
        k += wp.int64(1)
    G[i] = vec6(gxx, gyy, gzz, gxy, gxz, gyz)


@wp.kernel(enable_backward=False)
def rl_grad_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                      xw: wp.array(dtype=wp.vec4), v: wp.array(dtype=wp.vec3),
                      grp: wp.array(dtype=int), Lmat: wp.array(dtype=wp.mat22),
                      h: float, dim_mode: int, mmask: int, G: wp.array(dtype=wp.vec3)):
    """sym(G_i) in 2D/axisymmetry (v_z = 0), stored as (xx, yy, xy)."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    vi = v[i]
    Li = Lmat[i]
    gi = grp[i] >> 1
    gxx = float(0.0)
    gyy = float(0.0)
    gxy = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[j] >> 1) == gi:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            gw = kern_gW(xi - xjm, h, dim_mode)
            gW = Li * wp.vec2(gw[0], gw[1])
            dv = mir_c(v[j], code) - vi
            w = xwj[3]
            gxx += w * dv[0] * gW[0]
            gyy += w * dv[1] * gW[1]
            gxy += 0.5 * w * (dv[0] * gW[1] + dv[1] * gW[0])
        k += wp.int64(1)
    G[i] = wp.vec3(gxx, gyy, gxy)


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
                     xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2),
                     v: wp.array(dtype=wp.vec3), G: wp.array(dtype=vec6),
                     mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                     cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float),
                     h: float, V0: float, w0: float, dim_mode: int, mmask: int,
                     fA: wp.array(dtype=wp.vec3), Q: wp.array(dtype=wp.mat33),
                     R4: wp.array(dtype=float)):
    """3D pass A: delta_ij for every neighbour; direct force K delta e, Q_i, and 1/4 sum_j K delta^2."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    auxi = aux[i]
    Vi = auxi[0]
    Di = auxi[1]
    vi = v[i]
    Gi = G[i]
    mi = mat_id[i]
    Cm = msp[mi, MSP_HG_ALPHA] * cm[mi, CM_RHO0] * (msp[mi, MSP_C_P] / h) / (w0 * V0)
    grpi = grp[i]
    gi = grpi >> 1
    molt_i = grpi & 1
    f = wp.vec3(0.0, 0.0, 0.0)
    q = zero33()
    r4 = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        grpj = grp[j]
        if (grpj >> 1) == gi and (molt_i | (grpj & 1)) == 0:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            rv = xjm - xi
            r = wp.length(rv)
            if r < h and r > 1.0e-9:
                ev = rv / r
                Gb = 0.5 * (Gi + mir_sym3(G[j], code))
                d = wp.dot(mir_c(v[j], code) - vi - sym3_mul(Gb, rv), ev)
                auxj = aux[j]
                K = Cm * kern_W(r, h, dim_mode) * 0.5 * (Vi * xwj[3] + auxj[0] * wi) * (1.0 - wp.max(Di, auxj[1]))
                f = f + (K * d) * ev
                q = q + (0.5 * K * d) * wp.outer(ev, rv)
                r4 = r4 + 0.25 * K * d * d
        k += wp.int64(1)
    fA[i] = f
    Q[i] = q
    R4[i] = r4


@wp.kernel(enable_backward=False)
def rl_pass_a_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                        xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2),
                        v: wp.array(dtype=wp.vec3), G: wp.array(dtype=wp.vec3),
                        mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                        cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float),
                        h: float, V0: float, w0: float, dim_mode: int, mmask: int,
                        fA: wp.array(dtype=wp.vec3), Q: wp.array(dtype=wp.mat22),
                        R4: wp.array(dtype=float)):
    """2D/axi pass A with symmetric 3-float G, 2x2 Q, and packed xw/aux."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    auxi = aux[i]
    Vi = auxi[0]
    Di = auxi[1]
    vi = v[i]
    Gi = G[i]
    mi = mat_id[i]
    Cm = msp[mi, MSP_HG_ALPHA] * cm[mi, CM_RHO0] * (msp[mi, MSP_C_P] / h) / (w0 * V0)
    grpi = grp[i]
    gi = grpi >> 1
    molt_i = grpi & 1
    f = wp.vec3(0.0, 0.0, 0.0)
    q = wp.mat22(0.0, 0.0, 0.0, 0.0)
    r4 = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        grpj = grp[j]
        if (grpj >> 1) == gi and (molt_i | (grpj & 1)) == 0:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            rv = xjm - xi
            r = wp.length(rv)
            if r < h and r > 1.0e-9:
                ev = rv / r
                Gb = 0.5 * (Gi + mir_sym2(G[j], code))
                d = wp.dot(mir_c(v[j], code) - vi - sym2_mul(Gb, rv), ev)
                auxj = aux[j]
                K = Cm * kern_W(r, h, dim_mode) * 0.5 * (Vi * xwj[3] + auxj[0] * wi) * (1.0 - wp.max(Di, auxj[1]))
                f = f + (K * d) * ev
                q = q + (0.5 * K * d) * wp.outer(wp.vec2(ev[0], ev[1]), wp.vec2(rv[0], rv[1]))
                r4 = r4 + 0.25 * K * d * d
        k += wp.int64(1)
    fA[i] = f
    Q[i] = q
    R4[i] = r4


@wp.kernel(enable_backward=False)
def rl_pass_b_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                     xw: wp.array(dtype=wp.vec4), m: wp.array(dtype=float),
                     grp: wp.array(dtype=int), Lmat: wp.array(dtype=wp.mat33),
                     Q: wp.array(dtype=wp.mat33), fA: wp.array(dtype=wp.vec3),
                     h: float, dim_mode: int, mmask: int, a: wp.array(dtype=wp.vec3)):
    """The adjoint of the gradient, added to the direct force; a = f / m."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    gi = grp[i] >> 1
    QLi = Q[i] * Lmat[i]
    f = fA[i]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        p = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[p] >> 1) == gi:
            xwp = xw[p]
            xpm = mir_c(wp.vec3(xwp[0], xwp[1], xwp[2]), code)
            QLp = mir_cm(Q[p], code) * mir_cm(Lmat[p], code)
            gw = kern_gW(xi - xpm, h, dim_mode)
            f = f - wi * (QLp * gw) - xwp[3] * (QLi * gw)
        k += wp.int64(1)
    a[i] = f / m[i]


@wp.kernel(enable_backward=False)
def rl_pass_b_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                        xw: wp.array(dtype=wp.vec4), m: wp.array(dtype=float),
                        grp: wp.array(dtype=int), Lmat: wp.array(dtype=wp.mat22),
                        Q: wp.array(dtype=wp.mat22), fA: wp.array(dtype=wp.vec3),
                        h: float, dim_mode: int, mmask: int, a: wp.array(dtype=wp.vec3)):
    """2D/axi pass B with 2x2 Lmat and Q and packed xw."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    gi = grp[i] >> 1
    QLi = Q[i] * Lmat[i]
    fx = fA[i][0]
    fy = fA[i][1]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        p = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[p] >> 1) == gi:
            xwp = xw[p]
            xpm = mir_c(wp.vec3(xwp[0], xwp[1], xwp[2]), code)
            QLp = mir_cm2(Q[p], code) * mir_cm2(Lmat[p], code)
            gw = kern_gW(xi - xpm, h, dim_mode)
            gw2 = wp.vec2(gw[0], gw[1])
            dp = wi * (QLp * gw2) + xwp[3] * (QLi * gw2)
            fx -= dp[0]
            fy -= dp[1]
        k += wp.int64(1)
    mi_inv = 1.0 / m[i]
    a[i] = wp.vec3(fx * mi_inv, fy * mi_inv, 0.0)


@wp.kernel(enable_backward=False)
def rl_pass_a_cg_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                        xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2),
                        v: wp.array(dtype=wp.vec3), G: wp.array(dtype=vec6),
                        Lmat: wp.array(dtype=wp.mat33), mat_id: wp.array(dtype=int),
                        grp: wp.array(dtype=int), cm: wp.array2d(dtype=float),
                        msp: wp.array2d(dtype=float), h: float, V0: float, w0: float,
                        dim_mode: int, mmask: int, fA: wp.array(dtype=wp.vec3),
                        QL: wp.array(dtype=wp.mat33)):
    """3D CG variant of pass A with symmetric 6-float G and packed xw/aux."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    auxi = aux[i]
    Vi = auxi[0]
    Di = auxi[1]
    vi = v[i]
    Gi = G[i]
    mi = mat_id[i]
    Cm = msp[mi, MSP_HG_ALPHA] * cm[mi, CM_RHO0] * (msp[mi, MSP_C_P] / h) / (w0 * V0)
    grpi = grp[i]
    gi = grpi >> 1
    molt_i = grpi & 1
    f = wp.vec3(0.0, 0.0, 0.0)
    q = zero33()
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        grpj = grp[j]
        if (grpj >> 1) == gi and (molt_i | (grpj & 1)) == 0:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            rv = xjm - xi
            r = wp.length(rv)
            if r < h and r > 1.0e-9:
                ev = rv / r
                Gb = 0.5 * (Gi + mir_sym3(G[j], code))
                d = wp.dot(mir_c(v[j], code) - vi - sym3_mul(Gb, rv), ev)
                auxj = aux[j]
                K = Cm * kern_W(r, h, dim_mode) * 0.5 * (Vi * xwj[3] + auxj[0] * wi) * (1.0 - wp.max(Di, auxj[1]))
                f = f + (K * d) * ev
                q = q + (0.5 * K * d) * wp.outer(ev, rv)
        k += wp.int64(1)
    fA[i] = f
    QL[i] = q * Lmat[i]


@wp.kernel(enable_backward=False)
def rl_pass_a_cg_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                           xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2),
                           v: wp.array(dtype=wp.vec3), G: wp.array(dtype=wp.vec3),
                           Lmat: wp.array(dtype=wp.mat22), mat_id: wp.array(dtype=int),
                           grp: wp.array(dtype=int), cm: wp.array2d(dtype=float),
                           msp: wp.array2d(dtype=float), h: float, V0: float, w0: float,
                           dim_mode: int, mmask: int, fA: wp.array(dtype=wp.vec3),
                           QL: wp.array(dtype=wp.mat22)):
    """2D/axi CG variant of pass A with symmetric 3-float G, 2x2 Lmat/QL, and packed xw/aux."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    auxi = aux[i]
    Vi = auxi[0]
    Di = auxi[1]
    vi = v[i]
    Gi = G[i]
    mi = mat_id[i]
    Cm = msp[mi, MSP_HG_ALPHA] * cm[mi, CM_RHO0] * (msp[mi, MSP_C_P] / h) / (w0 * V0)
    grpi = grp[i]
    gi = grpi >> 1
    molt_i = grpi & 1
    f = wp.vec3(0.0, 0.0, 0.0)
    q = wp.mat22(0.0, 0.0, 0.0, 0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        grpj = grp[j]
        if (grpj >> 1) == gi and (molt_i | (grpj & 1)) == 0:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            rv = xjm - xi
            r = wp.length(rv)
            if r < h and r > 1.0e-9:
                ev = rv / r
                Gb = 0.5 * (Gi + mir_sym2(G[j], code))
                d = wp.dot(mir_c(v[j], code) - vi - sym2_mul(Gb, rv), ev)
                auxj = aux[j]
                K = Cm * kern_W(r, h, dim_mode) * 0.5 * (Vi * xwj[3] + auxj[0] * wi) * (1.0 - wp.max(Di, auxj[1]))
                f = f + (K * d) * ev
                q = q + (0.5 * K * d) * wp.outer(wp.vec2(ev[0], ev[1]), wp.vec2(rv[0], rv[1]))
        k += wp.int64(1)
    fA[i] = f
    QL[i] = q * Lmat[i]


@wp.kernel(enable_backward=False)
def rl_pass_b_sp_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                        xw: wp.array(dtype=wp.vec4), m: wp.array(dtype=float),
                        grp: wp.array(dtype=int), QL: wp.array(dtype=wp.mat33),
                        fA: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                        h: float, dim_mode: int, mmask: int, Sp: wp.array(dtype=wp.vec3),
                        scal: wp.array(dtype=wp.float64)):
    """Fused pass B + cg_sp: reads pre-multiplied QL, packed xw, single gradW."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    gi = grp[i] >> 1
    QLi = QL[i]
    f = fA[i]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        q = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[q] >> 1) == gi:
            xwq = xw[q]
            xqm = mir_c(wp.vec3(xwq[0], xwq[1], xwq[2]), code)
            QLq = mir_cm(QL[q], code)
            gw = kern_gW(xi - xqm, h, dim_mode)
            f = f - wi * (QLq * gw) - xwq[3] * (QLi * gw)
        k += wp.int64(1)
    tau = float(scal[5])
    pi = p[i]
    s = m[i] * pi - tau * f
    Sp[i] = s
    wp.atomic_add(scal, 1, wp.float64(wp.dot(pi, s)))


@wp.kernel(enable_backward=False)
def rl_pass_b_sp_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                           xw: wp.array(dtype=wp.vec4), m: wp.array(dtype=float),
                           grp: wp.array(dtype=int), QL: wp.array(dtype=wp.mat22),
                           fA: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                           h: float, dim_mode: int, mmask: int, Sp: wp.array(dtype=wp.vec3),
                           scal: wp.array(dtype=wp.float64)):
    """2D/axi fused pass B + cg_sp with 2x2 QL and packed xw."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    gi = grp[i] >> 1
    QLi = QL[i]
    fx = fA[i][0]
    fy = fA[i][1]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        q = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[q] >> 1) == gi:
            xwq = xw[q]
            xqm = mir_c(wp.vec3(xwq[0], xwq[1], xwq[2]), code)
            QLq = mir_cm2(QL[q], code)
            gw = kern_gW(xi - xqm, h, dim_mode)
            gw2 = wp.vec2(gw[0], gw[1])
            dp = wi * (QLq * gw2) + xwq[3] * (QLi * gw2)
            fx -= dp[0]
            fy -= dp[1]
        k += wp.int64(1)
    tau = float(scal[5])
    pi = p[i]
    mi_mass = m[i]
    s = wp.vec3(mi_mass * pi[0] - tau * fx, mi_mass * pi[1] - tau * fy, 0.0)
    Sp[i] = s
    wp.atomic_add(scal, 1, wp.float64(wp.dot(pi, s)))


@wp.kernel(enable_backward=False)
def rl_pass_b_sp_buf_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                            xw: wp.array(dtype=wp.vec4), m: wp.array(dtype=float),
                            grp: wp.array(dtype=int), QL: wp.array(dtype=wp.mat33),
                            fA: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                            h: float, dim_mode: int, mmask: int, Sp: wp.array(dtype=wp.vec3),
                            scal: wp.array(dtype=wp.float64), dot_buf: wp.array(dtype=float)):
    """Fused pass B + cg_sp writing p.Sp to dot_buf for tile reduction, packed xw."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    gi = grp[i] >> 1
    QLi = QL[i]
    f = fA[i]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        q = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[q] >> 1) == gi:
            xwq = xw[q]
            xqm = mir_c(wp.vec3(xwq[0], xwq[1], xwq[2]), code)
            QLq = mir_cm(QL[q], code)
            gw = kern_gW(xi - xqm, h, dim_mode)
            f = f - wi * (QLq * gw) - xwq[3] * (QLi * gw)
        k += wp.int64(1)
    tau = float(scal[5])
    pi = p[i]
    s = m[i] * pi - tau * f
    Sp[i] = s
    dot_buf[i] = wp.dot(pi, s)


@wp.kernel(enable_backward=False)
def rl_pass_b_sp_buf_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                               xw: wp.array(dtype=wp.vec4), m: wp.array(dtype=float),
                               grp: wp.array(dtype=int), QL: wp.array(dtype=wp.mat22),
                               fA: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                               h: float, dim_mode: int, mmask: int, Sp: wp.array(dtype=wp.vec3),
                               scal: wp.array(dtype=wp.float64), dot_buf: wp.array(dtype=float)):
    """2D/axi fused pass B + cg_sp with 2x2 QL and packed xw writing p.Sp to dot_buf."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    gi = grp[i] >> 1
    QLi = QL[i]
    fx = fA[i][0]
    fy = fA[i][1]
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        q = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[q] >> 1) == gi:
            xwq = xw[q]
            xqm = mir_c(wp.vec3(xwq[0], xwq[1], xwq[2]), code)
            QLq = mir_cm2(QL[q], code)
            gw = kern_gW(xi - xqm, h, dim_mode)
            gw2 = wp.vec2(gw[0], gw[1])
            dp = wi * (QLq * gw2) + xwq[3] * (QLi * gw2)
            fx -= dp[0]
            fy -= dp[1]
        k += wp.int64(1)
    tau = float(scal[5])
    pi = p[i]
    mi_mass = m[i]
    s = wp.vec3(mi_mass * pi[0] - tau * fx, mi_mass * pi[1] - tau * fy, 0.0)
    Sp[i] = s
    dot_buf[i] = wp.dot(pi, s)


@wp.kernel(enable_backward=False)
def cg_sum_tiled_kernel(buf: wp.array(dtype=float), scal: wp.array(dtype=wp.float64), idx: int):
    """Block-level tile reduction in float64 into scal[idx] (one atomic per 256-thread block)."""
    b = wp.tid()
    t = wp.tile_load(buf, shape=256, offset=b * 256, bounds_check=True)
    s = wp.tile_sum(wp.tile_astype(t, wp.float64))
    wp.tile_atomic_add(scal, s, offset=idx)


@wp.kernel(enable_backward=False)
def cg_rr_buf_kernel(r: wp.array(dtype=wp.vec3), buf: wp.array(dtype=float)):
    """Write |r_i|^2 to buf for tile reduction."""
    i = wp.tid()
    ri = r[i]
    buf[i] = wp.dot(ri, ri)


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
def rl_diag3_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                    xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2),
                    m: wp.array(dtype=float), Lmat: wp.array(dtype=wp.mat33),
                    mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                    cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float),
                    h: float, V0: float, w0: float, dim_mode: int, mmask: int,
                    tau: float, d3: wp.array(dtype=vec6)):
    """Inverse of the 3x3 diagonal block D_i = m_i I + tau sum_j K_ij c_ij^2 (e_ij (x) e_ij), symmetric 6-float."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    auxi = aux[i]
    Vi = auxi[0]
    Di = auxi[1]
    mi = mat_id[i]
    Cm = msp[mi, MSP_HG_ALPHA] * cm[mi, CM_RHO0] * (msp[mi, MSP_C_P] / h) / (w0 * V0)
    grpi = grp[i]
    gi = grpi >> 1
    molt_i = grpi & 1
    Li = Lmat[i]
    gs = wp.vec3(0.0, 0.0, 0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[j] >> 1) == gi:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            gs = gs + xwj[3] * (Li * kern_gW(xi - xjm, h, dim_mode))
        k += wp.int64(1)
    mi_mass = m[i]
    D = wp.mat33(mi_mass, 0.0, 0.0, 0.0, mi_mass, 0.0, 0.0, 0.0, mi_mass)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        grpj = grp[j]
        if (grpj >> 1) == gi and (molt_i | (grpj & 1)) == 0:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            rv = xjm - xi
            r = wp.length(rv)
            if r < h and r > 1.0e-9:
                ev = rv / r
                auxj = aux[j]
                K = Cm * kern_W(r, h, dim_mode) * 0.5 * (Vi * xwj[3] + auxj[0] * wi) * (1.0 - wp.max(Di, auxj[1]))
                c = 1.0 - 0.5 * wp.dot(gs, rv)
                D = D + (tau * K * c * c) * wp.outer(ev, ev)
        k += wp.int64(1)
    Dinv = wp.inverse(D)
    d3[i] = vec6(Dinv[0, 0], Dinv[1, 1], Dinv[2, 2], Dinv[0, 1], Dinv[0, 2], Dinv[1, 2])


@wp.kernel(enable_backward=False)
def rl_diag3_2d_kernel(nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int),
                       xw: wp.array(dtype=wp.vec4), aux: wp.array(dtype=wp.vec2),
                       m: wp.array(dtype=float), Lmat: wp.array(dtype=wp.mat22),
                       mat_id: wp.array(dtype=int), grp: wp.array(dtype=int),
                       cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float),
                       h: float, V0: float, w0: float, dim_mode: int, mmask: int,
                       tau: float, d3: wp.array(dtype=wp.vec3)):
    """2D/axi preconditioner inverse stored as symmetric (xx, yy, xy), packed xw/aux."""
    i = wp.tid()
    xwi = xw[i]
    xi = wp.vec3(xwi[0], xwi[1], xwi[2])
    wi = xwi[3]
    auxi = aux[i]
    Vi = auxi[0]
    Di = auxi[1]
    mi = mat_id[i]
    Cm = msp[mi, MSP_HG_ALPHA] * cm[mi, CM_RHO0] * (msp[mi, MSP_C_P] / h) / (w0 * V0)
    grpi = grp[i]
    gi = grpi >> 1
    molt_i = grpi & 1
    Li = Lmat[i]
    gsx = float(0.0)
    gsy = float(0.0)
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        if (grp[j] >> 1) == gi:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            gw = kern_gW(xi - xjm, h, dim_mode)
            gW = Li * wp.vec2(gw[0], gw[1])
            w = xwj[3]
            gsx += w * gW[0]
            gsy += w * gW[1]
        k += wp.int64(1)
    mi_mass = m[i]
    d00 = mi_mass
    d01 = float(0.0)
    d11 = mi_mass
    k = nstart[i]
    while k < nstart[i + 1]:
        e = nbr_at(nbr, k)
        j = e & NB_MASK
        code = (e >> NB_SHIFT) & mmask
        grpj = grp[j]
        if (grpj >> 1) == gi and (molt_i | (grpj & 1)) == 0:
            xwj = xw[j]
            xjm = mir_c(wp.vec3(xwj[0], xwj[1], xwj[2]), code)
            rv = xjm - xi
            r = wp.length(rv)
            if r < h and r > 1.0e-9:
                ev = rv / r
                auxj = aux[j]
                K = Cm * kern_W(r, h, dim_mode) * 0.5 * (Vi * xwj[3] + auxj[0] * wi) * (1.0 - wp.max(Di, auxj[1]))
                c = 1.0 - 0.5 * (gsx * rv[0] + gsy * rv[1])
                w_k = tau * K * c * c
                d00 += w_k * ev[0] * ev[0]
                d01 += w_k * ev[0] * ev[1]
                d11 += w_k * ev[1] * ev[1]
        k += wp.int64(1)
    det = d00 * d11 - d01 * d01
    inv_det = 1.0 / det
    d3[i] = wp.vec3(d11 * inv_det, d00 * inv_det, -d01 * inv_det)


@wp.kernel(enable_backward=False)
def cg_start3_kernel(m: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                     d3: wp.array(dtype=vec6), tau: float, r: wp.array(dtype=wp.vec3),
                     z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                     scal: wp.array(dtype=wp.float64)):
    """3D x0 = v: r = tau m a(v); z = D^-1 r (symmetric 6-float); p = z."""
    i = wp.tid()
    ri = (tau * m[i]) * a[i]
    zi = sym3_mul(d3[i], ri)
    r[i] = ri
    z[i] = zi
    p[i] = zi
    wp.atomic_add(scal, 0, wp.float64(wp.dot(ri, zi)))
    wp.atomic_add(scal, 3, wp.float64(wp.dot(ri, ri)))
    mv = m[i] * v[i]
    wp.atomic_add(scal, 4, wp.float64(wp.dot(mv, mv)))


@wp.kernel(enable_backward=False)
def cg_start3_2d_kernel(m: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                        d3: wp.array(dtype=wp.vec3), tau: float, r: wp.array(dtype=wp.vec3),
                        z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                        scal: wp.array(dtype=wp.float64)):
    """2D/axi x0 = v: r = tau m a(v); z = D^-1 r (symmetric 3-float); p = z."""
    i = wp.tid()
    ri = (tau * m[i]) * a[i]
    zi = sym2_mul(d3[i], ri)
    r[i] = ri
    z[i] = zi
    p[i] = zi
    wp.atomic_add(scal, 0, wp.float64(wp.dot(ri, zi)))
    wp.atomic_add(scal, 3, wp.float64(wp.dot(ri, ri)))
    mv = m[i] * v[i]
    wp.atomic_add(scal, 4, wp.float64(wp.dot(mv, mv)))


@wp.kernel(enable_backward=False)
def cg_start3_zero_kernel(m: wp.array(dtype=float), d3: wp.array(dtype=vec6),
                          x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                          z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                          scal: wp.array(dtype=wp.float64)):
    """3D x0 = 0 (x holds v on entry): r = M v; x = 0; z = D^-1 r (symmetric 6-float); p = z."""
    i = wp.tid()
    ri = m[i] * x[i]
    zi = sym3_mul(d3[i], ri)
    x[i] = wp.vec3(0.0, 0.0, 0.0)
    r[i] = ri
    z[i] = zi
    p[i] = zi
    wp.atomic_add(scal, 0, wp.float64(wp.dot(ri, zi)))
    rr = wp.float64(wp.dot(ri, ri))
    wp.atomic_add(scal, 3, rr)
    wp.atomic_add(scal, 4, rr)


@wp.kernel(enable_backward=False)
def cg_start3_zero_2d_kernel(m: wp.array(dtype=float), d3: wp.array(dtype=wp.vec3),
                             x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                             z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                             scal: wp.array(dtype=wp.float64)):
    """2D/axi x0 = 0 (x holds v on entry): r = M v; x = 0; z = D^-1 r (symmetric 3-float); p = z."""
    i = wp.tid()
    ri = m[i] * x[i]
    zi = sym2_mul(d3[i], ri)
    x[i] = wp.vec3(0.0, 0.0, 0.0)
    r[i] = ri
    z[i] = zi
    p[i] = zi
    wp.atomic_add(scal, 0, wp.float64(wp.dot(ri, zi)))
    rr = wp.float64(wp.dot(ri, ri))
    wp.atomic_add(scal, 3, rr)
    wp.atomic_add(scal, 4, rr)


@wp.kernel(enable_backward=False)
def cg_update3_buf_kernel(x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                          z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                          Sp: wp.array(dtype=wp.vec3), d3: wp.array(dtype=vec6),
                          scal: wp.array(dtype=wp.float64), dot_buf: wp.array(dtype=float)):
    """3D x += alpha p, r -= alpha Sp, z = D^-1 r (symmetric 6-float); writes r.z to dot_buf."""
    i = wp.tid()
    alpha = float(0.0)
    if scal[1] > wp.float64(0.0):
        alpha = float(scal[0] / scal[1])
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * Sp[i]
    zi = sym3_mul(d3[i], ri)
    r[i] = ri
    z[i] = zi
    dot_buf[i] = wp.dot(ri, zi)


@wp.kernel(enable_backward=False)
def cg_update3_buf_2d_kernel(x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                             z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                             Sp: wp.array(dtype=wp.vec3), d3: wp.array(dtype=wp.vec3),
                             scal: wp.array(dtype=wp.float64), dot_buf: wp.array(dtype=float)):
    """2D/axi x += alpha p, r -= alpha Sp, z = D^-1 r (symmetric 3-float); writes r.z to dot_buf."""
    i = wp.tid()
    alpha = float(0.0)
    if scal[1] > wp.float64(0.0):
        alpha = float(scal[0] / scal[1])
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * Sp[i]
    zi = sym2_mul(d3[i], ri)
    r[i] = ri
    z[i] = zi
    dot_buf[i] = wp.dot(ri, zi)


@wp.kernel(enable_backward=False)
def cg_update3_kernel(x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                      z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                      Sp: wp.array(dtype=wp.vec3), d3: wp.array(dtype=vec6),
                      scal: wp.array(dtype=wp.float64)):
    """3D x += alpha p, r -= alpha Sp, z = D^-1 r (symmetric 6-float); adds r.z (new) and r.r."""
    i = wp.tid()
    alpha = float(0.0)
    if scal[1] > wp.float64(0.0):
        alpha = float(scal[0] / scal[1])
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * Sp[i]
    zi = sym3_mul(d3[i], ri)
    r[i] = ri
    z[i] = zi
    wp.atomic_add(scal, 2, wp.float64(wp.dot(ri, zi)))
    wp.atomic_add(scal, 3, wp.float64(wp.dot(ri, ri)))


@wp.kernel(enable_backward=False)
def cg_update3_2d_kernel(x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
                         z: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                         Sp: wp.array(dtype=wp.vec3), d3: wp.array(dtype=wp.vec3),
                         scal: wp.array(dtype=wp.float64)):
    """2D/axi x += alpha p, r -= alpha Sp, z = D^-1 r (symmetric 3-float); adds r.z (new) and r.r."""
    i = wp.tid()
    alpha = float(0.0)
    if scal[1] > wp.float64(0.0):
        alpha = float(scal[0] / scal[1])
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * Sp[i]
    zi = sym2_mul(d3[i], ri)
    r[i] = ri
    z[i] = zi
    wp.atomic_add(scal, 2, wp.float64(wp.dot(ri, zi)))
    wp.atomic_add(scal, 3, wp.float64(wp.dot(ri, ri)))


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
    """r.z <- r.z(new); clear p.Sp, r.z(new), r.r and scal[6] for the next iteration."""
    scal[0] = scal[2]
    scal[1] = wp.float64(0.0)
    scal[2] = wp.float64(0.0)
    scal[3] = wp.float64(0.0)
    scal[6] = wp.float64(0.0)


@wp.kernel(enable_backward=False)
def cg_clear_kernel(scal: wp.array(dtype=wp.float64), tau: float):
    scal[1] = wp.float64(0.0)
    scal[2] = wp.float64(0.0)
    scal[3] = wp.float64(0.0)
    scal[5] = wp.float64(tau)


@wp.kernel(enable_backward=False)
def cg_init_ctrl_kernel(scal: wp.array(dtype=wp.float64), tau: float, tol2: float,
                        cg_iters: int, ctrl: wp.array(dtype=wp.int32)):
    """Initialise device-side CG loop control: ctrl[0] = continue flag, ctrl[1] = iters."""
    scal[1] = wp.float64(0.0)
    scal[2] = wp.float64(0.0)
    scal[5] = wp.float64(tau)
    bb = scal[4]
    rr = scal[3]
    ctrl[1] = 0
    if cg_iters > 0:
        if bb > wp.float64(0.0):
            ctrl[0] = 1
        else:
            ctrl[0] = 0
    else:
        if bb > wp.float64(0.0) and rr > wp.float64(tol2) * bb:
            ctrl[0] = 1
        else:
            ctrl[0] = 0
    scal[3] = wp.float64(0.0)


@wp.kernel(enable_backward=False)
def cg_step_ctrl_kernel(scal: wp.array(dtype=wp.float64), tol2: float,
                        cg_iters: int, ctrl: wp.array(dtype=wp.int32)):
    """Update device-side CG iteration count and loop condition after a 2-iter block."""
    it = ctrl[1] + 2
    ctrl[1] = it
    bb = scal[4]
    rr = scal[6]
    if cg_iters > 0:
        if it < cg_iters:
            ctrl[0] = 1
        else:
            ctrl[0] = 0
    else:
        if it < 200 and rr > wp.float64(tol2) * bb:
            ctrl[0] = 1
        else:
            ctrl[0] = 0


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
