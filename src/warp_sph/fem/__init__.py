# -*- coding: utf-8 -*-
"""
Finite Element Method (FEM) structural mechanics package for sigmaSPH.
Provides GPU-accelerated explicit thin-walled shell elements with plane-stress
elastoplasticity, rotary inertia scaling, rigid-wall penalty contact,
and two-way fluid-structure interaction (FSI) coupling.
"""
from .kinematics import (
    current_frame,
    inverse_metric2,
    membrane_strain,
    curvature_strain,
    shear_strain,
    reference_element_data,
    gauss_points_1d,
    characteristic_element_length,
)
from .materials import (
    plane_stress_elastic_update,
    plane_stress_j2_update,
    plane_stress_johnson_cook_update,
    extract_shell_material_constants,
    STATE_SIZE,
)
from .shell_element import make_shell_element_force_kernel
from .contact_wall import RigidWallContact
from .fsi_coupling import ShellFSICoupling
from .shell_body import (
    create_icosphere_mesh,
    create_plate_mesh,
    ShellBody,
    ShellManager,
)

__all__ = [
    "current_frame",
    "inverse_metric2",
    "membrane_strain",
    "curvature_strain",
    "shear_strain",
    "reference_element_data",
    "gauss_points_1d",
    "characteristic_element_length",
    "plane_stress_elastic_update",
    "plane_stress_j2_update",
    "plane_stress_johnson_cook_update",
    "extract_shell_material_constants",
    "STATE_SIZE",
    "make_shell_element_force_kernel",
    "RigidWallContact",
    "ShellFSICoupling",
    "create_icosphere_mesh",
    "create_plate_mesh",
    "ShellBody",
    "ShellManager",
]
