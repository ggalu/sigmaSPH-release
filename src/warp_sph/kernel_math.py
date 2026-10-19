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

    return wp.mat22(
        w1 * n1[0] * n1[0] + w2 * n2[0] * n2[0],
        w1 * n1[0] * n1[1] + w2 * n2[0] * n2[1],
        w1 * n1[1] * n1[0] + w2 * n2[1] * n2[0],
        w1 * n1[1] * n1[1] + w2 * n2[1] * n2[1]
    )
