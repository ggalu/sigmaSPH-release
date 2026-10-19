# -*- coding: utf-8 -*-
"""
Two-way Fluid-Structure Interaction (FSI) coupling between SPH particles and deformable shell FEM.
Uses dynamic NVIDIA Warp Mesh BVH (wp.Mesh.refit), acoustic-impedance penalty contact,
and exact momentum-conserving barycentric reaction force distribution onto shell vertices.
"""
from __future__ import annotations

from typing import Optional, Union
import numpy as np
import warp as wp


@wp.kernel
def evaluate_shell_particle_fsi_contact(
    mesh_id: wp.uint64,
    elem_nodes: wp.array(dtype=wp.int32),
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_m: wp.array(dtype=float),
    particle_a: wp.array(dtype=wp.vec3),
    shell_node_force: wp.array(dtype=wp.vec3),
    r_cut: float,
    r0: float,
    k_pen: float,
    xi_damp: float,
    mu_eff: float,
    mu_friction: float,
    dim_mode: int,
    one_sided: int,
    has_u: int,
    particle_u: wp.array(dtype=wp.vec3),
    dt: float,
    out_crossed: wp.array(dtype=int),
    out_contact_count: wp.array(dtype=int),
    out_total_fsi_force: wp.array(dtype=wp.vec3),
):
    """
    Evaluates two-way penalty contact between SPH particles and a deforming shell mesh.
    Computes fluid particle acceleration update and scatters equal-and-opposite reaction
    forces to the 3 triangle vertices using exact barycentric weights.
    """
    tid = wp.tid()
    p = particle_x[tid]
    m = particle_m[tid]

    if m <= 0.0 or wp.isnan(p[0]) or wp.isnan(p[1]) or wp.isnan(p[2]):
        return

    v = particle_v[tid]

    query = wp.mesh_query_point_sign_normal(mesh_id, p, r_cut)
    if query.result and query.face >= 0:
        cp = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
        n = wp.mesh_eval_face_normal(mesh_id, query.face)
        vs = wp.mesh_eval_velocity(mesh_id, query.face, query.u, query.v)

        r_vec = p - cp
        dn = wp.dot(r_vec, n)

        # Two-sided contact kinematics: effective outward normal facing the particle
        sgn = 1.0
        if dn < 0.0:
            sgn = -1.0
        n_eff = sgn * n
        abs_dn = wp.abs(dn)

        # One-sided contact (a closed shell that contains the fluid): the fluid side is the
        # inside of the mesh, which query.sign gives from the angle-weighted pseudo-normal of
        # the closest feature (negative inside).  n_eff is the normal pointing into the
        # fluid.  A particle found outside has crossed the shell; the penalty force, capped at
        # k_pen * r0, cannot stop a fast particle within r0, so it is put back on the contact
        # surface and the relative velocity into the shell is removed.  The change of the
        # particle momentum is returned to the shell, so that momentum is conserved.
        if one_sided != 0:
            e = r_vec
            if query.sign > 0.0:
                e = -r_vec
            sgn = 1.0
            if wp.dot(e, n) < 0.0:
                sgn = -1.0
            n_eff = sgn * n
            abs_dn = wp.length(r_vec)
            if query.sign > 0.0:
                abs_dn = -abs_dn
                p_new = cp + n_eff * r0
                v_rel0 = v - vs
                vn0 = wp.dot(v_rel0, n_eff)
                v_new = v
                if vn0 < 0.0:
                    v_new = v - vn0 * n_eff
                particle_x[tid] = p_new
                if has_u != 0:
                    # the integrator rebuilds x = x0 + u, so the displacement is carried by u
                    particle_u[tid] = particle_u[tid] + (p_new - p)
                particle_v[tid] = v_new
                if dt > 0.0:
                    f_shell0 = -m * (v_new - v) / dt
                    uu = query.u
                    vv = query.v
                    j0 = elem_nodes[query.face * 3 + 0]
                    j1 = elem_nodes[query.face * 3 + 1]
                    j2 = elem_nodes[query.face * 3 + 2]
                    wp.atomic_add(shell_node_force, j0, uu * f_shell0)
                    wp.atomic_add(shell_node_force, j1, vv * f_shell0)
                    wp.atomic_add(shell_node_force, j2, (1.0 - uu - vv) * f_shell0)
                    wp.atomic_add(out_total_fsi_force, 0, -f_shell0)
                wp.atomic_add(out_crossed, 0, 1)
                return

        delta = r0 - abs_dn
        if delta > 0.0:
            v_rel = v - vs
            vn = wp.dot(v_rel, n_eff)

            c_damp = 2.0 * xi_damp * wp.sqrt(m * k_pen)
            fn_mag = k_pen * delta - c_damp * vn
            if fn_mag < 0.0:
                fn_mag = 0.0

            fn = fn_mag * n_eff

            # Tangential relative shear damping / friction
            vt = v_rel - vn * n_eff
            dist_eff = wp.max(abs_dn, 0.1 * r0)
            ft = -mu_eff * vt / dist_eff

            if mu_friction > 0.0:
                ft_len = wp.length(ft)
                max_ft = mu_friction * fn_mag
                if ft_len > max_ft and ft_len > 1.0e-8:
                    ft = ft * (max_ft / ft_len)

            f_total = fn + ft

            if dim_mode == 1:
                f_total = wp.vec3(f_total[0], f_total[1], 0.0)

            # Acceleration update on fluid particle: a <- a + F / m
            particle_a[tid] = particle_a[tid] + f_total / m
            wp.atomic_add(out_contact_count, 0, 1)

            # Action-reaction: reaction force on shell at cp is -f_total
            f_shell = -f_total
            wp.atomic_add(out_total_fsi_force, 0, f_total)

            # Barycentric distribution to triangle vertices: x = u*x0 + v*x1 + (1-u-v)*x2 (Warp convention)
            u = query.u
            v_coord = query.v
            w0 = u
            w1 = v_coord
            w2 = 1.0 - u - v_coord

            face_idx = query.face
            i0 = elem_nodes[face_idx * 3 + 0]
            i1 = elem_nodes[face_idx * 3 + 1]
            i2 = elem_nodes[face_idx * 3 + 2]

            wp.atomic_add(shell_node_force, i0, w0 * f_shell)
            wp.atomic_add(shell_node_force, i1, w1 * f_shell)
            wp.atomic_add(shell_node_force, i2, w2 * f_shell)


class ShellFSICoupling:
    """Manages two-way SPH-shell interaction for a deformable shell structure."""

    def __init__(
        self,
        shell_mesh: wp.Mesh,
        elem_nodes: np.ndarray,  # (N_tri, 3) triangle indices
        shell_thickness: float,
        stiffness_factor: float = 1.0,
        damping_ratio: float = 0.5,
        friction: float = 0.0,
        viscosity: float = 0.0,
        one_sided: bool = False,
        device: Union[str, wp.Device] = "cuda:0",
    ):
        self.device = wp.get_device(device)
        self.mesh = shell_mesh
        self.thickness = float(shell_thickness)
        self.stiffness_factor = float(stiffness_factor)
        self.damping_ratio = float(damping_ratio)
        self.friction = float(friction)
        self.viscosity = float(viscosity)
        self.one_sided = bool(one_sided)

        self.elem_nodes_wp = wp.from_numpy(
            np.asarray(elem_nodes, dtype=np.int32).flatten(),
            dtype=wp.int32,
            device=self.device,
        )

        self.enabled = True
        self.contact_count = wp.zeros(1, dtype=int, device=self.device)
        self.crossed_count = wp.zeros(1, dtype=int, device=self.device)
        self.total_fsi_force = wp.zeros(1, dtype=wp.vec3, device=self.device)

    def set_mesh(self, shell_mesh, elem_nodes: Optional[np.ndarray]):
        """Replace the BVH mesh after elements were eroded.  `elem_nodes` lists the triangles
        of the new mesh in its face order, which is the order the kernel scatters the reaction
        force by; None, or no triangle, switches the coupling off.  The side of a particle is
        no longer known once the surface is open, so the one-sided projection is dropped."""
        self.one_sided = False
        if elem_nodes is None or len(elem_nodes) == 0:
            self.enabled = False
            return
        self.mesh = shell_mesh
        self.elem_nodes_wp = wp.from_numpy(np.asarray(elem_nodes, dtype=np.int32).flatten(),
                                           dtype=wp.int32, device=self.device)

    def evaluate(
        self,
        particle_x: wp.array(dtype=wp.vec3),
        particle_v: wp.array(dtype=wp.vec3),
        particle_m: wp.array(dtype=float),
        particle_a: wp.array(dtype=wp.vec3),
        shell_node_force: wp.array(dtype=wp.vec3),
        dx0: float,
        rho0: float,
        c0: float,
        h_sph: Optional[float] = None,
        dim_mode: int = 0,
        dt: float = 0.0,
        particle_u: Optional[wp.array] = None,
        **kwargs,
    ):
        """
        Evaluate two-way interaction between SPH particles and the shell.
        k_pen is impedance-matched: k_pen ~ rho0 * c0^2 * Area / r0.
        """
        if not self.enabled:
            return
        N = particle_x.shape[0]
        h_eff = h_sph if h_sph is not None else (2.0 * dx0)
        r0 = 0.5 * dx0 + 0.5 * self.thickness
        r_cut = max(1.5 * h_eff, 2.5 * r0)

        if dim_mode == 1:
            area_i = dx0
        elif dim_mode == 2:
            area_i = dx0
        else:
            area_i = dx0 * dx0

        k_pen_default = (rho0 * c0 * c0 * area_i) / max(1.0e-6, r0)
        k_pen = self.stiffness_factor * k_pen_default

        self.contact_count.zero_()
        self.crossed_count.zero_()
        self.total_fsi_force.zero_()

        wp.launch(
            kernel=evaluate_shell_particle_fsi_contact,
            dim=N,
            inputs=[
                self.mesh.id,
                self.elem_nodes_wp,
                particle_x,
                particle_v,
                particle_m,
                particle_a,
                shell_node_force,
                r_cut,
                r0,
                k_pen,
                self.damping_ratio,
                self.viscosity,
                self.friction,
                dim_mode,
                int(self.one_sided),
                0 if particle_u is None else 1,
                particle_x if particle_u is None else particle_u,
                float(dt),
                self.crossed_count,
                self.contact_count,
                self.total_fsi_force,
            ],
            device=self.device,
        )

    def get_diagnostics(self) -> dict:
        """Returns contact count and net FSI force vector."""
        return {
            "contact_count": int(self.contact_count.numpy()[0]),
            "crossed_count": int(self.crossed_count.numpy()[0]),
            "total_fsi_force": self.total_fsi_force.numpy()[0],
        }
