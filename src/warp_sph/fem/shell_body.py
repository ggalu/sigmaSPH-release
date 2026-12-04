# -*- coding: utf-8 -*-
"""
GPU-accelerated thin-walled elastoplastic shell structural body and manager for sigmaSPH.
Encapsulates:
  - Surface mesh loading and analytical primitive generators (icosphere, plate, sphere).
  - LS-DYNA rotary inertia scaling (I_i = 1/12 * m_i * Le^2) and nodal mass distribution.
  - Explicit central-difference leapfrog time integration with Rodrigues director updates.
  - Dynamic thickness evolution and material state history tracking.
  - Dynamic GPU BVH (wp.Mesh.refit()) lifecycle.
  - Integrated two-way SPH-shell FSI coupling and rigid wall penalty contact.
"""
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import warp as wp

from ..materials import (
    MaterialRecord,
    PLASTICITY_NONE,
    PLASTICITY_LINEAR,
    PLASTICITY_JOHNSON_COOK,
)
from ..material_library import has_library_material
from ..scene_loader import parse_material
from ..mesh_contact import load_obj_mesh, create_sphere_mesh
from .kinematics import reference_element_data, gauss_points_1d
from .materials import extract_shell_material_constants, STATE_SIZE
from .shell_element import make_shell_element_force_kernel
from .fsi_coupling import ShellFSICoupling
from .contact_wall import RigidWallContact


# ---------------------------------------------------------------------------
# Mesh Primitive Generators
# ---------------------------------------------------------------------------

def create_icosphere_mesh(
    radius: float = 0.1,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    subdivisions: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an isotropic triangular manifold mesh for a 3D sphere by subdividing
    an icosahedron. All face normals point outward and triangles have uniform area.
    """
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = [
        [-1.0,  phi, 0.0],
        [ 1.0,  phi, 0.0],
        [-1.0, -phi, 0.0],
        [ 1.0, -phi, 0.0],
        [0.0, -1.0,  phi],
        [0.0,  1.0,  phi],
        [0.0, -1.0, -phi],
        [0.0,  1.0, -phi],
        [ phi, 0.0, -1.0],
        [ phi, 0.0,  1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0,  1.0],
    ]
    verts = [v / np.linalg.norm(v) for v in verts]

    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]

    midpoint_cache = {}

    def get_midpoint(i1, i2):
        key = tuple(sorted((i1, i2)))
        if key in midpoint_cache:
            return midpoint_cache[key]
        v1 = verts[i1]
        v2 = verts[i2]
        mid = (v1 + v2) / 2.0
        mid = mid / np.linalg.norm(mid)
        idx = len(verts)
        verts.append(mid)
        midpoint_cache[key] = idx
        return idx

    for _ in range(subdivisions):
        new_faces = []
        for tri in faces:
            a, b, c = tri
            ab = get_midpoint(a, b)
            bc = get_midpoint(b, c)
            ca = get_midpoint(c, a)
            new_faces.extend([
                [a, ab, ca],
                [b, bc, ab],
                [c, ca, bc],
                [ab, bc, ca],
            ])
        faces = new_faces

    verts_np = np.asarray(verts, dtype=np.float32) * float(radius) + np.asarray(center, dtype=np.float32)
    faces_np = np.asarray(faces, dtype=np.int32).flatten()
    return verts_np, faces_np


def create_plate_mesh(
    size: Sequence[float] = (0.2, 0.2),
    center: Sequence[float] = (0.0, 0.0, 0.0),
    nx: int = 10,
    ny: int = 10,
    plane: str = "xy",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a flat rectangular triangular mesh in a coordinate plane.
    """
    sx, sy = size
    cx, cy, cz = center
    xs = np.linspace(-0.5 * sx, 0.5 * sx, nx + 1)
    ys = np.linspace(-0.5 * sy, 0.5 * sy, ny + 1)

    verts = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            if plane == "xy":
                verts.append([cx + xs[i], cy + ys[j], cz])
            elif plane == "xz":
                verts.append([cx + xs[i], cy, cz + ys[j]])
            else:  # yz
                verts.append([cx, cy + xs[i], cz + ys[j]])

    faces = []
    for j in range(ny):
        for i in range(nx):
            v0 = j * (nx + 1) + i
            v1 = v0 + 1
            v2 = (j + 1) * (nx + 1) + i
            v3 = v2 + 1
            faces.append([v0, v1, v3])
            faces.append([v0, v3, v2])

    verts_np = np.asarray(verts, dtype=np.float32)
    faces_np = np.asarray(faces, dtype=np.int32).flatten()
    return verts_np, faces_np


# ---------------------------------------------------------------------------
# Device Kinematic and Time-Integration Functions
# ---------------------------------------------------------------------------

@wp.func
def rodrigues_rotation(v: wp.vec3, omega_dt: wp.vec3) -> wp.vec3:
    """
    Rotate vector v by angle-axis vector omega_dt using Rodrigues' formula.
    Normalizes result to prevent director length drift.
    """
    theta = wp.length(omega_dt)
    if theta < 1.0e-8:
        rot = v + wp.cross(omega_dt, v)
        return rot / wp.max(wp.length(rot), 1.0e-8)

    k = omega_dt / theta
    cos_th = wp.cos(theta)
    sin_th = wp.sin(theta)
    k_cross_v = wp.cross(k, v)
    k_dot_v = wp.dot(k, v)
    rot = v * cos_th + k_cross_v * sin_th + k * k_dot_v * (1.0 - cos_th)
    return rot / wp.max(wp.length(rot), 1.0e-8)


@wp.kernel
def integrate_shell_nodes_kernel(
    dt: float,
    gravity: wp.vec3,
    pinned: wp.array(dtype=int),
    m: wp.array(dtype=float),
    I: wp.array(dtype=float),
    node_f: wp.array(dtype=wp.vec3),
    node_m: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    d: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
):
    """
    Explicit central-difference / symplectic time integration for shell nodes:
      v^{n+1} = v^n + dt * (f_node / m + gravity)
      x^{n+1} = x^n + dt * v^{n+1}
      tau = d x node_m
      omega^{n+1} = omega^n + dt * (tau / I)
      d^{n+1} = Rodrigues(d^n, omega^{n+1} * dt)
    """
    tid = wp.tid()
    if pinned[tid] == 1:
        v[tid] = wp.vec3(0.0, 0.0, 0.0)
        omega[tid] = wp.vec3(0.0, 0.0, 0.0)
        return

    m_i = m[tid]
    I_i = I[tid]

    # Translational update
    acc = node_f[tid] / m_i + gravity
    a[tid] = acc
    v_new = v[tid] + dt * acc
    v[tid] = v_new
    x[tid] = x[tid] + dt * v_new

    # Rotational update
    d_curr = d[tid]
    # Director restoring torque from accumulated moment couple
    tau = wp.cross(d_curr, node_m[tid])
    alpha = tau / I_i
    omega_new = omega[tid] + dt * alpha
    omega[tid] = omega_new

    omega_dt = omega_new * dt
    d[tid] = rodrigues_rotation(d_curr, omega_dt)


# ---------------------------------------------------------------------------
# ShellBody Class
# ---------------------------------------------------------------------------

@wp.kernel
def erode_elements_kernel(
    threshold: float,
    plastic_strain: wp.array(dtype=wp.float32),
    active: wp.array(dtype=wp.float32),
    strain_energy: wp.array(dtype=wp.float32),
    von_mises: wp.array(dtype=wp.float32),
    out_count: wp.array(dtype=int),
    out_energy: wp.array(dtype=float),
):
    """Switch off every active element whose plastic strain (the largest of its through-thickness
    points) has reached `threshold`.  Its stored strain energy leaves the structure and is
    summed in `out_energy`."""
    e = wp.tid()
    if active[e] > 0.5 and plastic_strain[e] >= threshold:
        active[e] = 0.0
        wp.atomic_add(out_count, 0, 1)
        wp.atomic_add(out_energy, 0, strain_energy[e])
        strain_energy[e] = 0.0
        von_mises[e] = 0.0


class ShellBody:
    """
    A discrete thin-walled elastoplastic shell structural body.
    """
    def __init__(
        self,
        spec: Dict[str, Any],
        materials: List[MaterialRecord],
        dx0: float = 0.005,
        device: str = "cuda:0",
    ):
        self.device = device
        self.spec = spec
        self.name = str(spec.get("name", "shell_body"))
        self.dx0 = float(dx0)

        # 1. Resolve material record
        mat_name = str(spec.get("material", "")).strip()
        mat_record: Optional[MaterialRecord] = None
        for m in materials:
            if m.name.lower() == mat_name.lower():
                mat_record = m
                break
        if mat_record is None and has_library_material(mat_name):
            mat_record = parse_material({"name": mat_name, "library": mat_name}, 0)
        if mat_record is None:
            raise ValueError(f"ShellBody '{self.name}': material '{mat_name}' not found in scene or library.")

        self.mat_record = mat_record
        self.constants = extract_shell_material_constants(mat_record)

        # 2. Geometry generation
        geom_spec = spec.get("mesh", {})
        prim = str(geom_spec.get("primitive", "icosphere")).lower()
        if prim == "icosphere":
            r = float(geom_spec.get("radius", 0.1))
            c = geom_spec.get("center", [0.0, 0.0, 0.0])
            subs = int(geom_spec.get("subdivisions", 3))
            verts_np, faces_np = create_icosphere_mesh(radius=r, center=c, subdivisions=subs)
        elif prim == "plate":
            sz = geom_spec.get("size", [0.2, 0.2])
            c = geom_spec.get("center", [0.0, 0.0, 0.0])
            nx = int(geom_spec.get("nx", 10))
            ny = int(geom_spec.get("ny", 10))
            plane = str(geom_spec.get("plane", "xy"))
            verts_np, faces_np = create_plate_mesh(size=sz, center=c, nx=nx, ny=ny, plane=plane)
        elif prim == "sphere":
            r = float(geom_spec.get("radius", 0.1))
            c = geom_spec.get("center", [0.0, 0.0, 0.0])
            nlat = int(geom_spec.get("num_latitudes", 16))
            nlon = int(geom_spec.get("num_longitudes", 24))
            verts_np, faces_np = create_sphere_mesh(radius=r, center=c, num_latitudes=nlat, num_longitudes=nlon)
        elif "file" in geom_spec or "path" in geom_spec or "mesh_file" in geom_spec:
            path = geom_spec.get("file", geom_spec.get("path", geom_spec.get("mesh_file")))
            p = Path(path)
            if not p.is_absolute() and not p.exists():
                cwd = Path.cwd().resolve()
                for base in list(cwd.parents):
                    if (base / p).exists():
                        p = (base / p).resolve()
                        break
            verts_np, faces_np = load_obj_mesh(p)
        elif "vertices" in spec and "faces" in spec:
            verts_np = np.asarray(spec["vertices"], dtype=np.float32)
            faces_np = np.asarray(spec["faces"], dtype=np.int32).flatten()
        else:
            raise ValueError(f"ShellBody '{self.name}': unrecognized mesh specification: {geom_spec}")

        self.num_nodes = len(verts_np)
        self.num_elements = len(faces_np) // 3
        self.elem_nodes_np = faces_np.reshape(-1, 3)

        # Thickness and Quadrature
        self.initial_thickness = float(spec.get("thickness", 0.002))
        self.n_qp = int(spec.get("n_qp", 3))
        self.shear_factor = float(spec.get("shearFactor", 5.0 / 6.0))

        # Initial velocity
        v_init = np.asarray(
            spec.get("initialVelocity", spec.get("velocity", [0.0, 0.0, 0.0])),
            dtype=np.float32,
        )

        # 3. Reference directors and element data
        # Average area-weighted face normals at vertices
        tris = self.elem_nodes_np
        v0 = verts_np[tris[:, 0]]
        v1 = verts_np[tris[:, 1]]
        v2 = verts_np[tris[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)

        nodal_normals = np.zeros_like(verts_np)
        for e in range(self.num_elements):
            fn = face_normals[e]
            nodal_normals[tris[e, 0]] += fn
            nodal_normals[tris[e, 1]] += fn
            nodal_normals[tris[e, 2]] += fn

        norm_lens = np.linalg.norm(nodal_normals, axis=1, keepdims=True)
        self.d0_np = nodal_normals / np.maximum(norm_lens, 1.0e-30)

        ref_nodes = verts_np[tris]
        ref_dirs = self.d0_np[tris]
        ref_data = reference_element_data(ref_nodes, ref_dirs)

        self.ref_data = ref_data
        self.ref_area_np = ref_data["area"]
        self.l_char_np = ref_data["l_char"]
        self.min_l_char = float(np.min(self.l_char_np))

        # 4. Mass and scaled rotary inertia assembly
        rho0 = self.constants["density"]
        elem_mass = rho0 * self.ref_area_np * self.initial_thickness

        nodal_mass = np.zeros(self.num_nodes, dtype=np.float32)
        nodal_l_char = np.full(self.num_nodes, 1.0e10, dtype=np.float32)
        for e in range(self.num_elements):
            m_share = elem_mass[e] / 3.0
            le = self.l_char_np[e]
            for ni in tris[e]:
                nodal_mass[ni] += m_share
                if le < nodal_l_char[ni]:
                    nodal_l_char[ni] = le

        # LS-DYNA rotary inertia scaling: I_i = 1/12 * m_i * Le^2
        nodal_I = (1.0 / 12.0) * nodal_mass * (nodal_l_char ** 2)

        self.nodal_mass_np = nodal_mass
        self.nodal_I_np = nodal_I

        # Pinned boundary conditions
        pinned_np = np.zeros(self.num_nodes, dtype=np.int32)
        pinned_indices = spec.get("pinnedNodes", [])
        for idx in pinned_indices:
            if 0 <= idx < self.num_nodes:
                pinned_np[idx] = 1

        # 5. Allocate Warp GPU buffers
        self.pos_wp = wp.from_numpy(verts_np, dtype=wp.vec3, device=device)
        self.pos0_wp = wp.from_numpy(verts_np, dtype=wp.vec3, device=device)
        self.dirs_wp = wp.from_numpy(self.d0_np, dtype=wp.vec3, device=device)
        self.dirs0_wp = wp.from_numpy(self.d0_np, dtype=wp.vec3, device=device)

        init_vels = np.tile(v_init, (self.num_nodes, 1)).astype(np.float32)
        self.v_wp = wp.from_numpy(init_vels, dtype=wp.vec3, device=device)
        self.omega_wp = wp.zeros(self.num_nodes, dtype=wp.vec3, device=device)
        self.a_wp = wp.zeros(self.num_nodes, dtype=wp.vec3, device=device)

        self.node_f_wp = wp.zeros(self.num_nodes, dtype=wp.vec3, device=device)
        self.node_m_wp = wp.zeros(self.num_nodes, dtype=wp.vec3, device=device)

        self.m_wp = wp.from_numpy(nodal_mass, dtype=wp.float32, device=device)
        self.I_wp = wp.from_numpy(nodal_I, dtype=wp.float32, device=device)
        self.pinned_wp = wp.from_numpy(pinned_np, dtype=wp.int32, device=device)

        # Element geometry buffers
        self.elem_nodes_wp = wp.from_numpy(faces_np, dtype=wp.int32, device=device)
        self.ref_a_orth_wp = wp.from_numpy(ref_data["a_orth"].flatten(), dtype=wp.float32, device=device)
        self.ref_ga_inv_wp = wp.from_numpy(ref_data["ga_inv"].flatten(), dtype=wp.float32, device=device)
        self.ref_k0_wp = wp.from_numpy(ref_data["k0"].flatten(), dtype=wp.float32, device=device)
        self.ref_g0_wp = wp.from_numpy(ref_data["g0"].flatten(), dtype=wp.float32, device=device)
        self.ref_area_wp = wp.from_numpy(ref_data["area"], dtype=wp.float32, device=device)

        # Thickness buffers
        h0_arr = np.full(self.num_elements, self.initial_thickness, dtype=np.float32)
        self.h0_wp = wp.from_numpy(h0_arr, dtype=wp.float32, device=device)
        self.h_curr_wp = wp.from_numpy(h0_arr.copy(), dtype=wp.float32, device=device)

        # Material buffers
        E_arr = np.full(self.num_elements, self.constants["E"], dtype=np.float32)
        nu_arr = np.full(self.num_elements, self.constants["nu"], dtype=np.float32)
        sy_arr = np.full(self.num_elements, self.constants["yield_stress"], dtype=np.float32)
        hard_arr = np.full(self.num_elements, self.constants["hardening"], dtype=np.float32)
        jc_a_arr = np.full(self.num_elements, self.constants["A"], dtype=np.float32)
        jc_b_arr = np.full(self.num_elements, self.constants["B"], dtype=np.float32)
        jc_n_arr = np.full(self.num_elements, self.constants["n_exp"], dtype=np.float32)
        jc_c_arr = np.full(self.num_elements, self.constants["C_rate"], dtype=np.float32)
        jc_eps0_arr = np.full(self.num_elements, self.constants["eps0_dot"], dtype=np.float32)

        self.youngs_wp = wp.from_numpy(E_arr, dtype=wp.float32, device=device)
        self.poisson_wp = wp.from_numpy(nu_arr, dtype=wp.float32, device=device)
        self.yield_stress_wp = wp.from_numpy(sy_arr, dtype=wp.float32, device=device)
        self.hardening_wp = wp.from_numpy(hard_arr, dtype=wp.float32, device=device)
        self.jc_a_wp = wp.from_numpy(jc_a_arr, dtype=wp.float32, device=device)
        self.jc_b_wp = wp.from_numpy(jc_b_arr, dtype=wp.float32, device=device)
        self.jc_n_wp = wp.from_numpy(jc_n_arr, dtype=wp.float32, device=device)
        self.jc_c_wp = wp.from_numpy(jc_c_arr, dtype=wp.float32, device=device)
        self.jc_eps0_dot_wp = wp.from_numpy(jc_eps0_arr, dtype=wp.float32, device=device)

        # Quadrature points
        pts_1d, wts_1d = gauss_points_1d(self.n_qp)
        self.qp_z_wp = wp.from_numpy(pts_1d, dtype=wp.float32, device=device)
        self.qp_w_wp = wp.from_numpy(wts_1d, dtype=wp.float32, device=device)
        self.active_wp = wp.from_numpy(np.ones(self.num_elements, dtype=np.float32), dtype=wp.float32, device=device)

        # State history: (num_elements * n_qp * STATE_SIZE)
        self.mat_state_wp = wp.zeros(self.num_elements * self.n_qp * STATE_SIZE, dtype=wp.float32, device=device)

        # Output / diagnostic buffers
        self.elem_eps_wp = wp.zeros(self.num_elements * 4, dtype=wp.float32, device=device)
        self.elem_kap_wp = wp.zeros(self.num_elements * 4, dtype=wp.float32, device=device)
        self.elem_gamma_wp = wp.zeros(self.num_elements * 2, dtype=wp.float32, device=device)
        self.elem_vmis_wp = wp.zeros(self.num_elements, dtype=wp.float32, device=device)
        self.elem_pstrain_wp = wp.zeros(self.num_elements, dtype=wp.float32, device=device)
        self.elem_energy_wp = wp.zeros(self.num_elements, dtype=wp.float32, device=device)

        # GPU BVH Mesh instantiation
        self.mesh = wp.Mesh(
            points=self.pos_wp,
            indices=self.elem_nodes_wp,
        )

        # Element erosion: an element is switched off when its plastic strain reaches the
        # threshold (deck key ShellBodies[].erosion.plasticStrain; absent or 0: no erosion)
        self.erosion_strain = float((spec.get("erosion") or {}).get("plasticStrain", 0.0))
        self.num_eroded = 0
        self.eroded_energy = 0.0
        self.active_faces_np = self.elem_nodes_np
        self._erosion_count = wp.zeros(1, dtype=int, device=device)
        self._erosion_energy = wp.zeros(1, dtype=float, device=device)

        # Compile specialized element force kernel
        p_type = self.constants["plasticity_type"]
        self.force_kernel = make_shell_element_force_kernel(
            n_elem=self.num_elements,
            n_qp=self.n_qp,
            plasticity_type=p_type,
        )

        # FSI Coupling
        contact_spec = spec.get("contact", {})
        stiff_fac = float(contact_spec.get("stiffnessFactor", 1.0))
        damp_ratio = float(contact_spec.get("dampingRatio", 0.5))
        fric = float(contact_spec.get("friction", 0.0))
        self.fsi = ShellFSICoupling(
            shell_mesh=self.mesh,
            elem_nodes=self.elem_nodes_np,
            shell_thickness=self.initial_thickness,
            stiffness_factor=stiff_fac,
            damping_ratio=damp_ratio,
            friction=fric,
            one_sided=(str(contact_spec.get("fluidSide", "both")).lower() == "inside"),
            device=device,
        )

        # Optional Rigid Wall Contact
        wall_spec = spec.get("wallContact", None)
        if wall_spec is not None:
            w_pt = wall_spec.get("point", [0.0, 0.0, 0.0])
            w_norm = wall_spec.get("normal", [0.0, 0.0, 1.0])
            w_fric = float(wall_spec.get("friction", 0.0))
            w_damp = float(wall_spec.get("dampingRatio", 0.7))
            w_fac = float(wall_spec.get("stiffnessFactor", 1.0))
            if "stiffness" in wall_spec:
                w_stiff = float(wall_spec["stiffness"])
            else:
                mean_area = float(np.mean(self.ref_area_np))
                k_bulk = float(self.constants.get("K", self.constants.get("E", 1.0e5) / 3.0))
                l_char = float(self.min_l_char)
                w_stiff = 0.1 * k_bulk * mean_area / max(l_char, 1.0e-6)
            self.wall_contact = RigidWallContact(
                wall_point=w_pt,
                wall_normal=w_norm,
                stiffness=w_stiff,
                friction=w_fric,
                damping_ratio=w_damp,
                stiffness_factor=w_fac,
                device=device,
            )
        else:
            self.wall_contact = None

    def compute_dt_shell(self, cfl: float = 0.8) -> float:
        """
        Compute explicit membrane Courant timestep limit: dt = CFL * Le / c_membrane.
        """
        c_m = self.constants["c_membrane"]
        return float(cfl * (self.min_l_char / c_m))

    def evaluate_internal_forces(self, dt: float):
        """
        Zero force and moment accumulators and evaluate internal structural forces.
        """
        if self.erosion_strain > 0.0:
            self._erode()
        self.node_f_wp.zero_()
        self.node_m_wp.zero_()

        wp.launch(
            kernel=self.force_kernel,
            dim=self.num_elements,
            inputs=[
                self.pos_wp,
                self.dirs_wp,
                self.elem_nodes_wp,
                self.ref_a_orth_wp,
                self.ref_ga_inv_wp,
                self.ref_k0_wp,
                self.ref_g0_wp,
                self.ref_area_wp,
                self.h0_wp,
                self.h_curr_wp,
                self.youngs_wp,
                self.poisson_wp,
                self.yield_stress_wp,
                self.hardening_wp,
                self.jc_a_wp,
                self.jc_b_wp,
                self.jc_n_wp,
                self.jc_c_wp,
                self.jc_eps0_dot_wp,
                dt,
                self.qp_z_wp,
                self.qp_w_wp,
                self.active_wp,
                self.mat_state_wp,
                self.node_f_wp,
                self.node_m_wp,
                self.elem_eps_wp,
                self.elem_kap_wp,
                self.elem_gamma_wp,
                self.elem_vmis_wp,
                self.elem_pstrain_wp,
                self.elem_energy_wp,
                self.shear_factor,
            ],
            device=self.device,
        )

    def _erode(self):
        """Erode the elements that reached the plastic-strain threshold in the previous step,
        and rebuild the contact mesh from the elements that remain.  The BVH cannot drop a
        triangle in place, so the mesh is rebuilt, and only on a step that eroded something.
        The nodal masses are kept: a node whose elements are all gone moves freely."""
        self._erosion_count.zero_()
        self._erosion_energy.zero_()
        wp.launch(erode_elements_kernel, dim=self.num_elements,
                  inputs=[self.erosion_strain, self.elem_pstrain_wp, self.active_wp,
                          self.elem_energy_wp, self.elem_vmis_wp,
                          self._erosion_count, self._erosion_energy],
                  device=self.device)
        n_new = int(self._erosion_count.numpy()[0])
        if n_new == 0:
            return
        self.num_eroded += n_new
        self.eroded_energy += float(self._erosion_energy.numpy()[0])
        keep = self.active_wp.numpy() > 0.5
        self.active_faces_np = self.elem_nodes_np[keep]
        if len(self.active_faces_np) > 0:
            self.mesh = wp.Mesh(points=self.pos_wp,
                                indices=wp.from_numpy(self.active_faces_np.astype(np.int32).flatten(),
                                                      dtype=wp.int32, device=self.device))
        self.fsi.set_mesh(self.mesh, self.active_faces_np)

    def evaluate_fsi(
        self,
        particle_x: wp.array(dtype=wp.vec3),
        particle_v: wp.array(dtype=wp.vec3),
        particle_m: wp.array(dtype=float),
        particle_a: wp.array(dtype=wp.vec3),
        dt: float,
        dx0: float,
        rho0: float,
        c0: float,
        dim_mode: int = 0,
        particle_u: Optional[wp.array] = None,
    ):
        """
        Evaluate two-way fluid-structure interaction between SPH particles and shell mesh.
        """
        self.fsi.evaluate(
            particle_x=particle_x,
            particle_v=particle_v,
            particle_m=particle_m,
            particle_a=particle_a,
            shell_node_force=self.node_f_wp,
            dt=dt,
            dx0=dx0,
            rho0=rho0,
            c0=c0,
            dim_mode=dim_mode,
            particle_u=particle_u,
        )

    def evaluate_wall_contact(self, dt: float):
        """
        Evaluate penalty contact with rigid wall planes if configured.
        """
        if self.wall_contact is not None:
            self.wall_contact.evaluate(
                node_x=self.pos_wp,
                node_v=self.v_wp,
                node_m=self.m_wp,
                node_thickness=self.h_curr_wp,
                node_force=self.node_f_wp,
                dt=dt,
            )

    def integrate(self, dt: float, gravity: Sequence[float] = (0.0, 0.0, 0.0)):
        """
        Advance shell nodal velocities, positions, angular velocities, and directors.
        Refits GPU BVH.
        """
        grav_vec = wp.vec3(float(gravity[0]), float(gravity[1]), float(gravity[2]))
        wp.launch(
            kernel=integrate_shell_nodes_kernel,
            dim=self.num_nodes,
            inputs=[
                dt,
                grav_vec,
                self.pinned_wp,
                self.m_wp,
                self.I_wp,
                self.node_f_wp,
                self.node_m_wp,
                self.pos_wp,
                self.v_wp,
                self.a_wp,
                self.dirs_wp,
                self.omega_wp,
            ],
            device=self.device,
        )
        # Update GPU BVH for collision queries in next step
        if len(self.active_faces_np) > 0:
            self.mesh.refit()

    def get_energies(self) -> Dict[str, float]:
        """
        Return kinetic energy (trans + rot) and strain energy.
        """
        v_np = self.v_wp.numpy()
        w_np = self.omega_wp.numpy()
        ke_trans = 0.5 * float(np.sum(self.nodal_mass_np * np.sum(v_np * v_np, axis=1)))
        ke_rot = 0.5 * float(np.sum(self.nodal_I_np * np.sum(w_np * w_np, axis=1)))
        strain_energy = float(np.sum(self.elem_energy_wp.numpy()))
        return {
            "kinetic_translational": ke_trans,
            "kinetic_rotational": ke_rot,
            "kinetic_total": ke_trans + ke_rot,
            "strain_energy": strain_energy,
            "total_energy": ke_trans + ke_rot + strain_energy,
        }

    def get_diagnostics(self) -> Dict[str, Any]:
        """
        Return peak stress, plastic strain, and current thickness extremes.
        """
        vmis_np = self.elem_vmis_wp.numpy()
        pstrain_np = self.elem_pstrain_wp.numpy()
        h_np = self.h_curr_wp.numpy()
        return {
            "max_von_mises": float(np.max(vmis_np)),
            "max_plastic_strain": float(np.max(pstrain_np)),
            "min_thickness": float(np.min(h_np)),
            "max_thickness": float(np.max(h_np)),
            "eroded_elements": self.num_eroded,
            "eroded_strain_energy": self.eroded_energy,
            "fsi": self.fsi.get_diagnostics(),
        }


# ---------------------------------------------------------------------------
# ShellManager Container Class
# ---------------------------------------------------------------------------

class ShellManager:
    """
    Manages all shell structural bodies declared in a simulation scene.
    Coordinates synchronous timestepping, force evaluation, FSI coupling, and integration.
    """
    def __init__(
        self,
        scene_data: Any,
        device: str = "cuda:0",
    ):
        self.device = device
        self.scene_data = scene_data
        self.bodies: List[ShellBody] = []

        shell_specs = getattr(scene_data, "shell_bodies", [])
        if not shell_specs and hasattr(scene_data, "raw_config"):
            shell_specs = scene_data.raw_config.get("ShellBodies", [])

        materials = getattr(scene_data, "materials", [])
        dx0 = getattr(scene_data, "dx0", 0.005)

        for spec in shell_specs:
            body = ShellBody(
                spec=spec,
                materials=materials,
                dx0=dx0,
                device=device,
            )
            self.bodies.append(body)

        if self.bodies:
            names = [b.name for b in self.bodies]
            print(f"warp_sph: ShellManager initialized with {len(self.bodies)} shell body/bodies: {', '.join(names)}")

    @property
    def has_bodies(self) -> bool:
        return len(self.bodies) > 0

    def compute_dt_shell(self, cfl: float = 0.8) -> float:
        """
        Return the global Courant timestep limit across all active shell bodies.
        """
        if not self.bodies:
            return float("inf")
        return min(b.compute_dt_shell(cfl) for b in self.bodies)

    def evaluate_internal_forces(self, dt: float):
        for b in self.bodies:
            b.evaluate_internal_forces(dt)

    def evaluate_fsi(
        self,
        particle_x: wp.array(dtype=wp.vec3),
        particle_v: wp.array(dtype=wp.vec3),
        particle_m: wp.array(dtype=float),
        particle_a: wp.array(dtype=wp.vec3),
        dt: float,
        dx0: float,
        rho0: float,
        c0: float,
        dim_mode: int = 0,
        particle_u: Optional[wp.array] = None,
    ):
        for b in self.bodies:
            b.evaluate_fsi(
                particle_x=particle_x,
                particle_v=particle_v,
                particle_m=particle_m,
                particle_a=particle_a,
                dt=dt,
                dx0=dx0,
                rho0=rho0,
                c0=c0,
                dim_mode=dim_mode,
                particle_u=particle_u,
            )

    def evaluate_wall_contact(self, dt: float):
        for b in self.bodies:
            b.evaluate_wall_contact(dt)

    def integrate(self, dt: float, gravity: Sequence[float] = (0.0, 0.0, 0.0)):
        for b in self.bodies:
            b.integrate(dt, gravity)

    def energy_terms(self) -> Dict[str, float]:
        ke_trans = 0.0
        ke_rot = 0.0
        strain_energy = 0.0
        eroded = 0.0
        for b in self.bodies:
            eroded += b.eroded_energy
            e = b.get_energies()
            ke_trans += e["kinetic_translational"]
            ke_rot += e["kinetic_rotational"]
            strain_energy += e["strain_energy"]
        return {
            "shell_ke_trans": ke_trans,
            "shell_ke_rot": ke_rot,
            "shell_ke_total": ke_trans + ke_rot,
            "shell_strain_energy": strain_energy,
            "shell_eroded_strain_energy": eroded,
            "shell_total_energy": ke_trans + ke_rot + strain_energy,
        }

    def get_diagnostics(self) -> List[Dict[str, Any]]:
        return [b.get_diagnostics() for b in self.bodies]
