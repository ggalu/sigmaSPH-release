# -*- coding: utf-8 -*-
"""
Per-element internal force kernel generator for triangular Reissner-Mindlin shells.
Computes frame-invariant membrane, bending, and transverse shear resultants,
evaluates through-thickness Gauss quadrature with plane-stress elastoplasticity,
and accumulates exact virtual-work forces and moments onto nodes.
Includes dynamic thickness evolution derived from in-plane membrane strains.
"""
import warp as wp

from .kinematics import (
    is_degenerate,
    membrane_strain,
    curvature_strain,
    shear_strain,
    current_frame,
    inverse_metric2,
    _current_grad_xi,
    _mt,
)
from .materials import (
    STATE_SIZE,
    plane_stress_elastic_update,
    plane_stress_j2_update,
    plane_stress_johnson_cook_update,
)


# ---------------------------------------------------------------------------
# Virtual Work Variations for Bending and Transverse Shear
# ---------------------------------------------------------------------------

@wp.func
def _frame_variation(
    c1: wp.vec3,
    c2: wp.vec3,
    dc1: wp.vec3,
    dc2: wp.vec3,
    e1: wp.vec3,
    e2: wp.vec3,
    n: wp.vec3,
    A2: float,
    G: wp.mat22,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    """
    First-order variations (de1, de2, dgx1, dgx2) of the tangent frame and dual basis
    induced by edge variations (dc1, dc2).
    """
    L1 = wp.length(c1)
    de1 = (dc1 - e1 * wp.dot(e1, dc1)) / wp.max(L1, 1.0e-30)
    dv = wp.cross(dc1, c2) + wp.cross(c1, dc2)
    dn = (dv - n * wp.dot(n, dv)) / wp.max(A2, 1.0e-30)
    de2 = wp.cross(dn, e1) + wp.cross(n, de1)
    dg = wp.mat22(
        2.0 * wp.dot(dc1, c1),
        wp.dot(dc1, c2) + wp.dot(c1, dc2),
        wp.dot(dc2, c1) + wp.dot(c2, dc1),
        2.0 * wp.dot(dc2, c2),
    )
    dG = -(G * dg * G)
    dgx1 = dG[0, 0] * c1 + dG[0, 1] * c2 + G[0, 0] * dc1 + G[0, 1] * dc2
    dgx2 = dG[1, 0] * c1 + dG[1, 1] * c2 + G[1, 0] * dc1 + G[1, 1] * dc2
    return de1, de2, dgx1, dgx2


@wp.func
def _bend_term(
    dd: wp.vec3,
    gx: wp.vec3,
    dgx: wp.vec3,
    ea: wp.vec3,
    eb: wp.vec3,
    dea: wp.vec3,
    deb: wp.vec3,
) -> float:
    """Variation delta of one curvature term (dd . e_b) * (gx . e_a)."""
    return (
        wp.dot(dd, deb) * wp.dot(gx, ea)
        + wp.dot(dd, eb) * (wp.dot(dgx, ea) + wp.dot(gx, dea))
    )


@wp.func
def _bend_shear_pos_work(
    Mres: wp.mat22,
    Qres: wp.vec2,
    dd1: wp.vec3,
    dd2: wp.vec3,
    dc_dir: wp.vec3,
    c1: wp.vec3,
    c2: wp.vec3,
    e1: wp.vec3,
    e2: wp.vec3,
    n: wp.vec3,
    A2: float,
    G: wp.mat22,
    gx1: wp.vec3,
    gx2: wp.vec3,
    dc1: wp.vec3,
    dc2: wp.vec3,
) -> float:
    """
    Virtual work variation from bending and transverse shear for an edge perturbation (dc1, dc2).
    Evaluated along unit Cartesian directions to extract nodal force vectors.
    """
    de1, de2, dgx1, dgx2 = _frame_variation(c1, c2, dc1, dc2, e1, e2, n, A2, G)

    w = Mres[0, 0] * _bend_term(dd1, gx1, dgx1, e1, e1, de1, de1) \
      + Mres[0, 1] * _bend_term(dd1, gx1, dgx1, e2, e1, de2, de1) \
      + Mres[1, 0] * _bend_term(dd1, gx1, dgx1, e1, e2, de1, de2) \
      + Mres[1, 1] * _bend_term(dd1, gx1, dgx1, e2, e2, de2, de2)
    w += Mres[0, 0] * _bend_term(dd2, gx2, dgx2, e1, e1, de1, de1) \
       + Mres[0, 1] * _bend_term(dd2, gx2, dgx2, e2, e1, de2, de1) \
       + Mres[1, 0] * _bend_term(dd2, gx2, dgx2, e1, e2, de1, de2) \
       + Mres[1, 1] * _bend_term(dd2, gx2, dgx2, e2, e2, de2, de2)
    w += Qres[0] * wp.dot(dc_dir, de1) + Qres[1] * wp.dot(dc_dir, de2)
    return w


# ---------------------------------------------------------------------------
# Element Force Kernel Factory
# ---------------------------------------------------------------------------

def make_shell_element_force_kernel(
    n_elem: int,
    n_qp: int,
    plasticity_type: int = 0,
):
    """
    Build specialized element-force kernel for a mesh of `n_elem` triangles
    with `n_qp` through-thickness quadrature points.
    `plasticity_type`: 0 = Linear Elastic, 1 = Linear J2, 2 = Johnson-Cook.
    """

    @wp.kernel
    def shell_element_force_kernel(
        pos: wp.array(dtype=wp.vec3),
        dirs: wp.array(dtype=wp.vec3),
        elem_nodes: wp.array(dtype=wp.int32, shape=(n_elem * 3,)),
        ref_a_orth: wp.array(dtype=wp.float32, shape=(n_elem * 4,)),
        ref_ga_inv: wp.array(dtype=wp.float32, shape=(n_elem * 4,)),
        ref_k0: wp.array(dtype=wp.float32, shape=(n_elem * 4,)),
        ref_g0: wp.array(dtype=wp.float32, shape=(n_elem * 2,)),
        ref_area: wp.array(dtype=wp.float32, shape=(n_elem,)),
        initial_thickness: wp.array(dtype=wp.float32, shape=(n_elem,)),
        current_thickness: wp.array(dtype=wp.float32, shape=(n_elem,)),
        youngs: wp.array(dtype=wp.float32, shape=(n_elem,)),
        poisson: wp.array(dtype=wp.float32, shape=(n_elem,)),
        yield_stress: wp.array(dtype=wp.float32, shape=(n_elem,)),
        hardening: wp.array(dtype=wp.float32, shape=(n_elem,)),
        jc_a: wp.array(dtype=wp.float32, shape=(n_elem,)),
        jc_b: wp.array(dtype=wp.float32, shape=(n_elem,)),
        jc_n: wp.array(dtype=wp.float32, shape=(n_elem,)),
        jc_c: wp.array(dtype=wp.float32, shape=(n_elem,)),
        jc_eps0_dot: wp.array(dtype=wp.float32, shape=(n_elem,)),
        dt: float,
        qp_z_rel: wp.array(dtype=wp.float32, shape=(n_qp,)),
        qp_w: wp.array(dtype=wp.float32, shape=(n_qp,)),
        active: wp.array(dtype=wp.float32, shape=(n_elem,)),
        mat_state: wp.array(dtype=wp.float32),  # (n_elem * n_qp * STATE_SIZE,)
        node_force: wp.array(dtype=wp.vec3),
        node_moment: wp.array(dtype=wp.vec3),
        elem_eps: wp.array(dtype=wp.float32, shape=(n_elem * 4,)),
        elem_kap: wp.array(dtype=wp.float32, shape=(n_elem * 4,)),
        elem_gamma: wp.array(dtype=wp.float32, shape=(n_elem * 2,)),
        elem_vonmises: wp.array(dtype=wp.float32, shape=(n_elem,)),
        elem_plastic_strain: wp.array(dtype=wp.float32, shape=(n_elem,)),
        elem_energy: wp.array(dtype=wp.float32, shape=(n_elem,)),
        shear_factor: float,
    ):
        e = wp.tid()
        if active[e] < 0.5:
            return

        i0 = elem_nodes[e * 3 + 0]
        i1 = elem_nodes[e * 3 + 1]
        i2 = elem_nodes[e * 3 + 2]

        x0 = pos[i0]
        x1 = pos[i1]
        x2 = pos[i2]
        d0 = dirs[i0]
        d1 = dirs[i1]
        d2 = dirs[i2]

        c1 = x1 - x0
        c2 = x2 - x0

        if is_degenerate(c1, c2):
            return

        a_orth = wp.mat22(
            ref_a_orth[e * 4 + 0], ref_a_orth[e * 4 + 1],
            ref_a_orth[e * 4 + 2], ref_a_orth[e * 4 + 3],
        )
        ga_inv = wp.mat22(
            ref_ga_inv[e * 4 + 0], ref_ga_inv[e * 4 + 1],
            ref_ga_inv[e * 4 + 2], ref_ga_inv[e * 4 + 3],
        )
        k0 = wp.mat22(
            ref_k0[e * 4 + 0], ref_k0[e * 4 + 1],
            ref_k0[e * 4 + 1], ref_k0[e * 4 + 2],
        )
        g0 = wp.vec2(ref_g0[e * 2 + 0], ref_g0[e * 2 + 1])

        # Frame-invariant strains
        eps_m = membrane_strain(c1, c2, a_orth, ga_inv)
        kap = curvature_strain(c1, c2, d0, d1, d2, k0)
        gam = shear_strain(d0, d1, d2, c1, c2, g0)

        area = ref_area[e]
        h_curr = current_thickness[e]
        h0 = initial_thickness[e]
        E = youngs[e]
        nu = poisson[e]
        G = E / (2.0 * (1.0 + nu))
        sy = yield_stress[e]
        hard = hardening[e]

        # Material constants for Johnson-Cook
        A_jc = jc_a[e]
        B_jc = jc_b[e]
        n_jc = jc_n[e]
        C_jc = jc_c[e]
        e0_dot_jc = jc_eps0_dot[e]

        Nres = wp.mat22(0.0, 0.0, 0.0, 0.0)
        Mres = wp.mat22(0.0, 0.0, 0.0, 0.0)
        Qres = wp.vec2(0.0, 0.0)
        Ue = 0.0
        max_p_strain = 0.0
        avg_eps33_inc = 0.0

        for p in range(n_qp):
            # Gauss point location across current thickness z in [-h/2, h/2]
            xi_p = qp_z_rel[p]
            w_p = qp_w[p]
            z_p = xi_p * (0.5 * h_curr)

            eps_p = eps_m + z_p * kap

            si = (e * n_qp + p) * STATE_SIZE
            s0 = mat_state[si + 0]
            s1 = mat_state[si + 1]
            s2 = mat_state[si + 2]
            s3 = mat_state[si + 3]

            sigma = wp.mat22(0.0, 0.0, 0.0, 0.0)
            tau = wp.vec2(0.0, 0.0)
            eps33 = 0.0

            if plasticity_type == 0:
                sigma, tau, eps33 = plane_stress_elastic_update(eps_p, gam, E, nu, G, shear_factor)
                mat_state[si + 4] = eps33
            elif plasticity_type == 1:
                sigma, tau, eps33, s0, s1, s2, s3 = plane_stress_j2_update(
                    eps_p, gam, E, nu, G, shear_factor, sy, hard, s0, s1, s2, s3
                )
                mat_state[si + 0] = s0
                mat_state[si + 1] = s1
                mat_state[si + 2] = s2
                mat_state[si + 3] = s3
                mat_state[si + 4] = eps33
                if s0 > max_p_strain:
                    max_p_strain = s0
            else:
                sigma, tau, eps33, s0, s1, s2, s3 = plane_stress_johnson_cook_update(
                    eps_p, gam, E, nu, G, shear_factor, A_jc, B_jc, n_jc, C_jc, e0_dot_jc, dt, s0, s1, s2, s3
                )
                mat_state[si + 0] = s0
                mat_state[si + 1] = s1
                mat_state[si + 2] = s2
                mat_state[si + 3] = s3
                mat_state[si + 4] = eps33
                if s0 > max_p_strain:
                    max_p_strain = s0

            avg_eps33_inc += 0.5 * w_p * eps33

            Nres += w_p * sigma
            Mres += w_p * xi_p * sigma
            Qres += w_p * tau

            Ue += w_p * (
                0.5 * (sigma[0, 0] * eps_p[0, 0] + sigma[1, 1] * eps_p[1, 1] + 2.0 * sigma[0, 1] * eps_p[0, 1])
                + 0.5 * (tau[0] * gam[0] + tau[1] * gam[1])
            )

        # Scale resultants and energy by current thickness h_curr
        Nres = (0.5 * h_curr) * Nres
        Mres = (0.25 * h_curr * h_curr) * Mres
        Qres = (0.5 * h_curr) * Qres
        Ue = area * (0.5 * h_curr) * Ue

        # Dynamic thickness evolution derived from in-plane membrane strains
        h_new = wp.clamp(h_curr * (1.0 + avg_eps33_inc), 0.1 * h0, 3.0 * h0)
        current_thickness[e] = h_new

        # --- Nodal forces and director couples: exact virtual work ---
        dc = (d0 + d1 + d2) * 0.3333333333333333
        dd1 = d1 - d0
        dd2 = d2 - d0

        e1, e2, n_c = current_frame(c1, c2)
        g11 = wp.dot(c1, c1)
        g12 = wp.dot(c1, c2)
        g22 = wp.dot(c2, c2)
        Ginv = inverse_metric2(g11, g12, g22)
        gx1, gx2 = _current_grad_xi(c1, c2, Ginv)
        A2 = wp.length(wp.cross(c1, c2))

        # Membrane: T = H^T Nres H; s_alpha = sum_beta T_alpha_beta c_beta
        Hm = a_orth * ga_inv
        Tmat = _mt(Hm) * Nres * Hm
        t1_vec = Tmat[0, 0] * c1 + Tmat[0, 1] * c2
        t2_vec = Tmat[1, 0] * c1 + Tmat[1, 1] * c2

        # Bending and shear positional forces via directional evaluations
        z3 = wp.vec3(0.0, 0.0, 0.0)
        ux = wp.vec3(1.0, 0.0, 0.0)
        uy = wp.vec3(0.0, 1.0, 0.0)
        uz = wp.vec3(0.0, 0.0, 1.0)
        b1 = wp.vec3(
            _bend_shear_pos_work(Mres, Qres, dd1, dd2, dc, c1, c2, e1, e2, n_c, A2, Ginv, gx1, gx2, ux, z3),
            _bend_shear_pos_work(Mres, Qres, dd1, dd2, dc, c1, c2, e1, e2, n_c, A2, Ginv, gx1, gx2, uy, z3),
            _bend_shear_pos_work(Mres, Qres, dd1, dd2, dc, c1, c2, e1, e2, n_c, A2, Ginv, gx1, gx2, uz, z3),
        )
        b2 = wp.vec3(
            _bend_shear_pos_work(Mres, Qres, dd1, dd2, dc, c1, c2, e1, e2, n_c, A2, Ginv, gx1, gx2, z3, ux),
            _bend_shear_pos_work(Mres, Qres, dd1, dd2, dc, c1, c2, e1, e2, n_c, A2, Ginv, gx1, gx2, z3, uy),
            _bend_shear_pos_work(Mres, Qres, dd1, dd2, dc, c1, c2, e1, e2, n_c, A2, Ginv, gx1, gx2, z3, uz),
        )

        f1 = area * (t1_vec + b1)
        f2 = area * (t2_vec + b2)
        f0 = -(f1 + f2)

        # Director couples
        qe = Qres[0] * e1 + Qres[1] * e2
        ms = area * qe * 0.3333333333333333
        g1e1 = wp.dot(gx1, e1)
        g1e2 = wp.dot(gx1, e2)
        w1 = (Mres[0, 0] * g1e1 + Mres[1, 0] * g1e2) * e1 \
           + (Mres[0, 1] * g1e1 + Mres[1, 1] * g1e2) * e2
        g2e1 = wp.dot(gx2, e1)
        g2e2 = wp.dot(gx2, e2)
        w2 = (Mres[0, 0] * g2e1 + Mres[1, 0] * g2e2) * e1 \
           + (Mres[0, 1] * g2e1 + Mres[1, 1] * g2e2) * e2

        m0 = -area * (w1 + w2) + ms
        m1 = area * w1 + ms
        m2 = area * w2 + ms

        # Atomic accumulation of restoring forces onto nodes (negative gradient of U)
        wp.atomic_add(node_force, i0, -f0)
        wp.atomic_add(node_force, i1, -f1)
        wp.atomic_add(node_force, i2, -f2)
        wp.atomic_add(node_moment, i0, -m0)
        wp.atomic_add(node_moment, i1, -m1)
        wp.atomic_add(node_moment, i2, -m2)

        # Diagnostics: mid-plane von Mises stress
        s11_mid = Nres[0, 0] / wp.max(h_new, 1.0e-30)
        s22_mid = Nres[1, 1] / wp.max(h_new, 1.0e-30)
        s12_mid = Nres[0, 1] / wp.max(h_new, 1.0e-30)
        vmis = wp.sqrt(wp.max(s11_mid * s11_mid - s11_mid * s22_mid + s22_mid * s22_mid + 3.0 * s12_mid * s12_mid, 0.0))

        elem_eps[e * 4 + 0] = eps_m[0, 0]
        elem_eps[e * 4 + 1] = eps_m[0, 1]
        elem_eps[e * 4 + 2] = eps_m[1, 1]
        elem_eps[e * 4 + 3] = avg_eps33_inc

        elem_kap[e * 4 + 0] = kap[0, 0]
        elem_kap[e * 4 + 1] = kap[0, 1]
        elem_kap[e * 4 + 2] = kap[1, 1]
        elem_kap[e * 4 + 3] = 0.0

        elem_gamma[e * 2 + 0] = gam[0]
        elem_gamma[e * 2 + 1] = gam[1]
        elem_vonmises[e] = vmis
        elem_plastic_strain[e] = max_p_strain
        elem_energy[e] = Ue

    return shell_element_force_kernel
