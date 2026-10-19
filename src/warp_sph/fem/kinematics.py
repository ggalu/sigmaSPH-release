# -*- coding: utf-8 -*-
"""
Reissner-Mindlin shell kinematics for triangular elements using NVIDIA Warp functions.
Provides frame-invariant membrane, curvature, and transverse shear strain measures.
"""
from __future__ import annotations

import numpy as np
import warp as wp


# ---------------------------------------------------------------------------
# Small matrix helpers
# ---------------------------------------------------------------------------

@wp.func
def _mt(m: wp.mat22) -> wp.mat22:
    """Transpose of a 2x2 matrix built from components."""
    return wp.mat22(m[0, 0], m[1, 0], m[0, 1], m[1, 1])


@wp.func
def inverse_metric2(g11: float, g12: float, g22: float) -> wp.mat22:
    """Inverse of the symmetric 2x2 metric tensor [[g11, g12], [g12, g22]]."""
    det = g11 * g22 - g12 * g12
    inv_det = 1.0 / wp.max(det, 1.0e-30)
    return wp.mat22(g22 * inv_det, -g12 * inv_det, -g12 * inv_det, g11 * inv_det)


@wp.func
def current_frame(c1: wp.vec3, c2: wp.vec3) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Current orthonormal tangent frame (e1, e2) and unit normal n_c of the triangle."""
    e1 = c1 / wp.max(wp.length(c1), 1.0e-30)
    cross_c = wp.cross(c1, c2)
    n_c = cross_c / wp.max(wp.length(cross_c), 1.0e-30)
    e2 = wp.cross(n_c, e1)
    return e1, e2, n_c


@wp.func
def _current_grad_xi(c1: wp.vec3, c2: wp.vec3, g_inv: wp.mat22) -> tuple[wp.vec3, wp.vec3]:
    """Contravariant (dual) basis vectors grad_xi_a = sum_b g_inv[a, b] * c_b [1/m]."""
    gx1 = g_inv[0, 0] * c1 + g_inv[0, 1] * c2
    gx2 = g_inv[1, 0] * c1 + g_inv[1, 1] * c2
    return gx1, gx2


# ---------------------------------------------------------------------------
# Strain measures (frame-invariant: global dot products only)
# ---------------------------------------------------------------------------

@wp.func
def membrane_strain(
    c1: wp.vec3,
    c2: wp.vec3,
    a_orth: wp.mat22,
    ga_inv: wp.mat22,
) -> wp.mat22:
    """
    Green-Lagrange membrane strain in an orthonormal reference frame:
        eps_m = 0.5 * (A_orth * ga_inv * g_c * ga_inv * A_orth^T - I)
    Dimensionless and frame-invariant.
    """
    g11 = wp.dot(c1, c1)
    g12 = wp.dot(c1, c2)
    g22 = wp.dot(c2, c2)
    gc = wp.mat22(g11, g12, g12, g22)
    h_mat = a_orth * ga_inv  # H = A_orth * ga_inv
    return 0.5 * (h_mat * gc * _mt(h_mat) - wp.mat22(1.0, 0.0, 0.0, 1.0))


@wp.func
def curvature_strain(
    c1: wp.vec3,
    c2: wp.vec3,
    d0: wp.vec3,
    d1: wp.vec3,
    d2: wp.vec3,
    k0: wp.mat22,
) -> wp.mat22:
    """
    Change of curvature tensor kappa = sym(k) - k0, where:
        k_ab = sum_c (dd_c . e_b) * (grad_xi_c . e_a)
    Units: 1/m. Frame-invariant.
    """
    e1, e2, _ = current_frame(c1, c2)
    g11 = wp.dot(c1, c1)
    g12 = wp.dot(c1, c2)
    g22 = wp.dot(c2, c2)
    g_inv = inverse_metric2(g11, g12, g22)
    gx1, gx2 = _current_grad_xi(c1, c2, g_inv)

    dd1 = d1 - d0
    dd2 = d2 - d0

    k00 = wp.dot(dd1, e1) * wp.dot(gx1, e1) + wp.dot(dd2, e1) * wp.dot(gx2, e1)
    k01 = wp.dot(dd1, e2) * wp.dot(gx1, e1) + wp.dot(dd2, e2) * wp.dot(gx2, e1)
    k10 = wp.dot(dd1, e1) * wp.dot(gx1, e2) + wp.dot(dd2, e1) * wp.dot(gx2, e2)
    k11 = wp.dot(dd1, e2) * wp.dot(gx1, e2) + wp.dot(dd2, e2) * wp.dot(gx2, e2)

    return wp.mat22(
        k00 - k0[0, 0],
        0.5 * (k01 + k10) - k0[0, 1],
        0.5 * (k01 + k10) - k0[0, 1],
        k11 - k0[1, 1],
    )


@wp.func
def shear_strain(
    d0: wp.vec3,
    d1: wp.vec3,
    d2: wp.vec3,
    c1: wp.vec3,
    c2: wp.vec3,
    g0: wp.vec2,
) -> wp.vec2:
    """
    Transverse shear strain gamma_a = d_c . e_a - g0_a with centroid director d_c.
    Dimensionless and frame-invariant.
    """
    e1, e2, _ = current_frame(c1, c2)
    dc = (d0 + d1 + d2) * 0.3333333333333333
    return wp.vec2(wp.dot(dc, e1) - g0[0], wp.dot(dc, e2) - g0[1])


@wp.func
def is_degenerate(c1: wp.vec3, c2: wp.vec3) -> bool:
    """True if the current triangle is degenerate or flipped."""
    return wp.length(wp.cross(c1, c2)) < 1.0e-12


# ---------------------------------------------------------------------------
# Host-side precomputation of reference element geometry
# ---------------------------------------------------------------------------

def reference_element_data(
    ref_nodes: np.ndarray,  # (Nelem, 3, 3) reference node coordinates
    ref_dirs: np.ndarray,   # (Nelem, 3, 3) reference directors at nodes
) -> dict:
    """
    Precompute per-element reference quantities for frame-invariant shell kinematics.
    Returns dictionary of numpy arrays (float32):
        a_orth   (Nelem, 4)  reference frame matrix [[a1.E1, a2.E1], [a1.E2, a2.E2]]
        ga_inv   (Nelem, 4)  inverse reference metric inv(A_orth^T A_orth)
        k0       (Nelem, 4)  reference curvature tensor
        g0       (Nelem, 2)  reference transverse shear
        area     (Nelem,)    reference element area
        normal   (Nelem, 3)  reference unit normal
        l_char   (Nelem,)    characteristic element length (minimum altitude)
    """
    x0 = ref_nodes[:, 0]
    x1 = ref_nodes[:, 1]
    x2 = ref_nodes[:, 2]
    a1 = x1 - x0
    a2 = x2 - x0

    cross = np.cross(a1, a2)
    length = np.linalg.norm(cross, axis=1, keepdims=True)
    normal = cross / np.maximum(length, 1.0e-30)
    area = 0.5 * length[:, 0]

    # Reference orthonormal tangent frame E1, E2
    la1 = np.linalg.norm(a1, axis=1, keepdims=True)
    e1 = a1 / np.maximum(la1, 1.0e-30)
    n_a = normal
    e2 = np.cross(n_a, e1)

    # A_orth matrix: [[a1.E1, a2.E1], [a1.E2, a2.E2]]
    a1e1 = np.einsum("ij,ij->i", a1, e1)
    a2e1 = np.einsum("ij,ij->i", a2, e1)
    a1e2 = np.einsum("ij,ij->i", a1, e2)
    a2e2 = np.einsum("ij,ij->i", a2, e2)
    a_orth = np.stack([a1e1, a2e1, a1e2, a2e2], axis=1)

    # Reference metric g_a = A_orth^T A_orth and inverse
    g00 = a1e1 * a1e1 + a1e2 * a1e2
    g01 = a1e1 * a2e1 + a1e2 * a2e2
    g11 = a2e1 * a2e1 + a2e2 * a2e2
    det = g00 * g11 - g01 * g01
    inv_det = 1.0 / np.maximum(det, 1.0e-30)
    ga_inv = np.stack([g11 * inv_det, -g01 * inv_det, -g01 * inv_det, g00 * inv_det], axis=1)

    # Reference curvature k0
    d0 = ref_dirs[:, 0]
    d1 = ref_dirs[:, 1]
    d2 = ref_dirs[:, 2]
    dd1 = d1 - d0
    dd2 = d2 - d0

    gi0, gi1, gi2, gi3 = (ga_inv[:, i][:, None] for i in range(4))
    gx1 = gi0 * a1 + gi1 * a2
    gx2 = gi2 * a1 + gi3 * a2

    dd1e1 = np.einsum("ij,ij->i", dd1, e1)
    dd2e1 = np.einsum("ij,ij->i", dd2, e1)
    dd1e2 = np.einsum("ij,ij->i", dd1, e2)
    dd2e2 = np.einsum("ij,ij->i", dd2, e2)
    gx1e1 = np.einsum("ij,ij->i", gx1, e1)
    gx2e1 = np.einsum("ij,ij->i", gx2, e1)
    gx1e2 = np.einsum("ij,ij->i", gx1, e2)
    gx2e2 = np.einsum("ij,ij->i", gx2, e2)

    k00 = dd1e1 * gx1e1 + dd2e1 * gx2e1
    k01 = dd1e2 * gx1e1 + dd2e2 * gx2e1
    k10 = dd1e1 * gx1e2 + dd2e1 * gx2e2
    k11 = dd1e2 * gx1e2 + dd2e2 * gx2e2
    ks = 0.5 * (k01 + k10)
    k0 = np.stack([k00, ks, ks, k11], axis=1)

    # Reference transverse shear g0
    dc = (d0 + d1 + d2) / 3.0
    g0 = np.stack([np.einsum("ij,ij->i", dc, e1), np.einsum("ij,ij->i", dc, e2)], axis=1)

    # Characteristic length (minimum altitude): L_e = 2 * Area / max(edge_lengths)
    a3 = x2 - x1
    l1 = np.linalg.norm(a1, axis=1)
    l2 = np.linalg.norm(a2, axis=1)
    l3 = np.linalg.norm(a3, axis=1)
    max_edge = np.maximum(np.maximum(l1, l2), l3)
    l_char = 2.0 * area / np.maximum(max_edge, 1.0e-30)

    return {
        "a_orth": a_orth.astype(np.float32),
        "ga_inv": ga_inv.astype(np.float32),
        "k0": k0.astype(np.float32),
        "g0": g0.astype(np.float32),
        "area": area.astype(np.float32),
        "normal": normal.astype(np.float32),
        "l_char": l_char.astype(np.float32),
    }


def characteristic_element_length(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Calculate minimum altitude characteristic length L_e for a triangular mesh."""
    v0 = nodes[elements[:, 0]]
    v1 = nodes[elements[:, 1]]
    v2 = nodes[elements[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    e3 = v2 - v1
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    max_e = np.maximum(
        np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)),
        np.linalg.norm(e3, axis=1),
    )
    return (2.0 * area / np.maximum(max_e, 1.0e-30)).astype(np.float32)


def gauss_points_1d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Gauss-Legendre quadrature points and weights on [-1, 1] (n = 1..4).
    Normalized such that sum(weights) = 2.0.
    """
    table = {
        1: ([0.0], [2.0]),
        2: (
            [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
            [1.0, 1.0],
        ),
        3: (
            [-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)],
            [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0],
        ),
        4: (
            [
                -np.sqrt((3.0 + 2.0 * np.sqrt(6.0 / 5.0)) / 7.0),
                -np.sqrt((3.0 - 2.0 * np.sqrt(6.0 / 5.0)) / 7.0),
                np.sqrt((3.0 - 2.0 * np.sqrt(6.0 / 5.0)) / 7.0),
                np.sqrt((3.0 + 2.0 * np.sqrt(6.0 / 5.0)) / 7.0),
            ],
            [
                (18.0 - np.sqrt(30.0)) / 36.0,
                (18.0 + np.sqrt(30.0)) / 36.0,
                (18.0 + np.sqrt(30.0)) / 36.0,
                (18.0 - np.sqrt(30.0)) / 36.0,
            ],
        ),
    }
    if n not in table:
        raise ValueError(f"Gauss-Legendre point count must be in 1..4, got {n}")
    pts, wts = table[n]
    return np.asarray(pts, dtype=np.float32), np.asarray(wts, dtype=np.float32)
