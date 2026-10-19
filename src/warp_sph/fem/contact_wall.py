# -*- coding: utf-8 -*-
"""
Rigid-plane penalty contact mechanics for thin-walled shell finite element nodes.
Supports arbitrary planar walls with half-thickness offset, normal penalty spring-dashpot,
and tangential Coulomb friction.
"""
from __future__ import annotations

from typing import Sequence, Union
import numpy as np
import warp as wp


@wp.kernel
def shell_rigid_wall_contact_kernel(
    node_pos: wp.array(dtype=wp.vec3),
    node_vel: wp.array(dtype=wp.vec3),
    node_mass: wp.array(dtype=float),
    node_thick: wp.array(dtype=float),
    wall_point: wp.vec3,
    wall_normal: wp.vec3,
    k_wall: float,
    xi_damp: float,
    mu_friction: float,
    node_force: wp.array(dtype=wp.vec3),
    out_contact_force: wp.array(dtype=wp.vec3),
    out_penetration: wp.array(dtype=float),
):
    """
    Evaluates penalty contact between shell nodes and a rigid planar half-space:
        {(x - wall_point) . wall_normal <= 0}
    Incorporates physical half-thickness offset:
        penetration delta = -( (x - wall_point) . wall_normal - 0.5 * h )
    """
    i = wp.tid()
    m = node_mass[i]
    if m <= 0.0:
        return

    x = node_pos[i]
    v = node_vel[i]
    h = node_thick[i]

    # Signed distance from wall to shell midsurface
    dist_mid = wp.dot(x - wall_point, wall_normal)

    # Penetration of outer shell surface (offset by h/2)
    delta = -(dist_mid - 0.5 * h)

    if delta > 0.0:
        vn = wp.dot(v, wall_normal)
        c_damp = 2.0 * xi_damp * wp.sqrt(m * k_wall)
        fn_mag = k_wall * delta - c_damp * vn
        if fn_mag < 0.0:
            fn_mag = 0.0

        fn = fn_mag * wall_normal

        # Tangential relative velocity
        vt = v - vn * wall_normal
        vt_len = wp.length(vt)

        ft = wp.vec3(0.0, 0.0, 0.0)
        if mu_friction > 0.0 and vt_len > 1.0e-6:
            ft = -mu_friction * fn_mag * (vt / vt_len)

        f_total = fn + ft

        # Accumulate onto node force
        wp.atomic_add(node_force, i, f_total)
        wp.atomic_add(out_contact_force, 0, f_total)

        if delta > out_penetration[0]:
            out_penetration[0] = delta


class RigidWallContact:
    """Manages rigid planar wall boundary conditions for shell nodes."""

    def __init__(
        self,
        point: Optional[Sequence[float]] = None,
        normal: Optional[Sequence[float]] = None,
        stiffness: float = 1.0e7,
        damping_ratio: float = 0.5,
        friction: float = 0.0,
        device: Union[str, wp.Device] = "cuda:0",
        wall_point: Optional[Sequence[float]] = None,
        wall_normal: Optional[Sequence[float]] = None,
        stiffness_factor: Optional[float] = None,
    ):
        pt = wall_point if wall_point is not None else (point if point is not None else (0.0, 0.0, 0.0))
        norm = wall_normal if wall_normal is not None else (normal if normal is not None else (0.0, 0.0, 1.0))
        stiff = (stiffness_factor * stiffness) if stiffness_factor is not None else stiffness

        self.device = wp.get_device(device)
        self.point = np.array(pt, dtype=np.float32)
        n = np.array(norm, dtype=np.float32)
        self.normal = n / max(float(np.linalg.norm(n)), 1.0e-12)
        self.stiffness = float(stiff)
        self.damping_ratio = float(damping_ratio)
        self.friction = float(friction)

        self.contact_force = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self.max_penetration = wp.zeros(1, dtype=float, device=self.device)

    def evaluate(
        self,
        node_pos: Optional[wp.array(dtype=wp.vec3)] = None,
        node_vel: Optional[wp.array(dtype=wp.vec3)] = None,
        node_mass: Optional[wp.array(dtype=float)] = None,
        node_thick: Optional[wp.array(dtype=float)] = None,
        node_force: Optional[wp.array(dtype=wp.vec3)] = None,
        node_x: Optional[wp.array(dtype=wp.vec3)] = None,
        node_v: Optional[wp.array(dtype=wp.vec3)] = None,
        node_m: Optional[wp.array(dtype=float)] = None,
        node_thickness: Optional[wp.array(dtype=float)] = None,
        dt: float = 0.0,
    ):
        """Evaluate penalty contact on all shell nodes against the wall."""
        pos = node_pos if node_pos is not None else node_x
        vel = node_vel if node_vel is not None else node_v
        mass = node_mass if node_mass is not None else node_m
        thick = node_thick if node_thick is not None else node_thickness

        self.contact_force.zero_()
        self.max_penetration.zero_()

        wp.launch(
            kernel=shell_rigid_wall_contact_kernel,
            dim=pos.shape[0],
            inputs=[
                pos,
                vel,
                mass,
                thick,
                wp.vec3(*self.point),
                wp.vec3(*self.normal),
                self.stiffness,
                self.damping_ratio,
                self.friction,
                node_force,
                self.contact_force,
                self.max_penetration,
            ],
            device=self.device,
        )

    def get_diagnostics(self) -> dict:
        """Returns contact force vector and max penetration depth."""
        return {
            "contact_force": self.contact_force.numpy()[0],
            "max_penetration": float(self.max_penetration.numpy()[0]),
        }
