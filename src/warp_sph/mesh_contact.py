# -*- coding: utf-8 -*-
"""
Mesh contact and two-way coupling using native NVIDIA Warp primitives.
Provides:
  - Surface mesh loading and geometric primitive generators (box, curved basin, cylinder).
  - MeshBody for static, kinematic, and 6-DOF rigid bodies with GPU BVH (wp.Mesh).
    A kinematic body translates at its constant `velocity`; the contact reaction on it
    is summed each step (`last_force`) with the work the drive puts in (`work`).
  - GPU-accelerated boundary contact evaluation kernel with normal penalty repulsion,
    viscous contact damping, and tangential friction.
  - Two-way momentum conservation with Newton-Euler 6-DOF symplectic rigid body dynamics.
"""
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import warp as wp


def load_obj_mesh(filepath: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load vertices and triangular faces from a Wavefront .obj file.
    Supports quad/polygon fan triangulation.
    """
    path = Path(filepath)
    if not path.exists():
        cwd = Path.cwd().resolve()
        for base in list(cwd.parents):
            if (base / path).exists():
                path = (base / path).resolve()
                break
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {filepath}")

    vertices = []
    triangles = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == "f":
                # Vertices in face: v/vt/vn -> take v - 1
                face_indices = []
                for p in parts[1:]:
                    idx_str = p.split("/")[0]
                    v_idx = int(idx_str) - 1
                    face_indices.append(v_idx)
                # Fan triangulation
                for k in range(1, len(face_indices) - 1):
                    triangles.append([face_indices[0], face_indices[k], face_indices[k + 1]])

    verts_np = np.asarray(vertices, dtype=np.float32)
    faces_np = np.asarray(triangles, dtype=np.int32).flatten()
    return verts_np, faces_np


def create_box_mesh(
    size: Optional[Sequence[float]] = None,
    min_pt: Optional[Sequence[float]] = None,
    max_pt: Optional[Sequence[float]] = None,
    inward: bool = False,
    open_top: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a triangle mesh for a rectangular box."""
    if min_pt is not None and max_pt is not None:
        x0, y0, z0 = min_pt
        x1, y1, z1 = max_pt
    elif min_pt is not None and size is not None:
        x0, y0, z0 = min_pt
        sx, sy, sz = size
        x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
    elif size is not None:
        sx, sy, sz = size
        x0, y0, z0 = -0.5 * sx, -0.5 * sy, -0.5 * sz
        x1, y1, z1 = 0.5 * sx, 0.5 * sy, 0.5 * sz
    else:
        raise ValueError("Either (min_pt, max_pt), (min_pt, size), or size must be specified for box mesh")

    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]
    ], dtype=np.float32)

    # 12 triangles (or 10 if open_top)
    faces = [
        # Front (-z)
        [0, 2, 1], [0, 3, 2],
        # Back (+z)
        [4, 5, 6], [4, 6, 7],
        # Bottom (-y)
        [0, 1, 5], [0, 5, 4],
        # Left (-x)
        [0, 4, 7], [0, 7, 3],
        # Right (+x)
        [1, 2, 6], [1, 6, 5],
    ]
    if not open_top:
        faces.extend([
            # Top (+y)
            [3, 6, 2], [3, 7, 6],
        ])

    if inward:
        faces = [[f[0], f[2], f[1]] for f in faces]
    return verts, np.array(faces, dtype=np.int32).flatten()


def create_curved_basin_mesh(
    radius: float,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    z_min: float = -0.1,
    z_max: float = 0.1,
    num_segments: int = 64,
    wall_height: float = 0.0,
    inward: bool = True,
    close_ends: bool = False,
    close_top: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a cylindrical concave basin (semi-cylinder opening upward along +y),
    with optional vertical side walls, optional end caps at z_min and z_max, and
    optional horizontal top ceiling (lid). Normals point inward by default.
    """
    thetas = np.linspace(-np.pi, 0.0, num_segments + 1)
    cx, cy, cz = center

    curve_xs = cx + radius * np.cos(thetas)
    curve_ys = cy + radius * np.sin(thetas)

    xs = []
    ys = []

    # Left vertical wall if requested
    if wall_height > 0.0:
        n_wall = max(2, num_segments // 4)
        wall_ys = np.linspace(cy + wall_height, cy, n_wall, endpoint=False)
        for wy in wall_ys:
            xs.append(cx - radius)
            ys.append(wy)

    # Curved bottom
    for k in range(len(thetas)):
        xs.append(curve_xs[k])
        ys.append(curve_ys[k])

    # Right vertical wall if requested
    if wall_height > 0.0:
        wall_ys = np.linspace(cy, cy + wall_height, n_wall)[1:]
        for wy in wall_ys:
            xs.append(cx + radius)
            ys.append(wy)

    # Top lid if requested: connecting top-right back to top-left
    if close_top:
        n_top = max(2, num_segments // 2)
        top_xs = np.linspace(cx + radius, cx - radius, n_top, endpoint=False)[1:]
        for tx in top_xs:
            xs.append(tx)
            ys.append(cy + wall_height)

    n_pts = len(xs)
    verts = []
    for i in range(n_pts):
        verts.append([xs[i], ys[i], z_min])
    for i in range(n_pts):
        verts.append([xs[i], ys[i], z_max])

    faces = []
    seg_count = n_pts if close_top else (n_pts - 1)
    for i in range(seg_count):
        v0 = i
        v1 = (i + 1) % n_pts
        v2 = n_pts + ((i + 1) % n_pts)
        v3 = n_pts + i
        if inward:
            faces.append([v0, v2, v1])
            faces.append([v0, v3, v2])
        else:
            faces.append([v0, v1, v2])
            faces.append([v0, v2, v3])

    if close_ends:
        c_min_idx = len(verts)
        verts.append([cx, cy + 0.5 * wall_height, z_min])
        c_max_idx = len(verts)
        verts.append([cx, cy + 0.5 * wall_height, z_max])

        for i in range(seg_count):
            i_next = (i + 1) % n_pts
            if inward:
                faces.append([c_min_idx, i, i_next])
                faces.append([c_max_idx, n_pts + i_next, n_pts + i])
            else:
                faces.append([c_min_idx, i_next, i])
                faces.append([c_max_idx, n_pts + i, n_pts + i_next])

    verts = np.array(verts, dtype=np.float32)
    return verts, np.array(faces, dtype=np.int32).flatten()


def create_cylinder_mesh(
    radius: float,
    height: float,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    axis: str = "y",
    num_segments: int = 32,
    inward: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a triangle mesh for a solid or hollow cylinder."""
    thetas = np.linspace(0, 2.0 * np.pi, num_segments, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    h_half = 0.5 * height
    verts = []
    cx, cy, cz = center

    if axis == "z":
        for i in range(num_segments):
            verts.append([cx + radius * cos_t[i], cy + radius * sin_t[i], cz - h_half])
        for i in range(num_segments):
            verts.append([cx + radius * cos_t[i], cy + radius * sin_t[i], cz + h_half])
    else:  # 'y'
        for i in range(num_segments):
            verts.append([cx + radius * cos_t[i], cy - h_half, cz + radius * sin_t[i]])
        for i in range(num_segments):
            verts.append([cx + radius * cos_t[i], cy + h_half, cz + radius * sin_t[i]])

    verts = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(num_segments):
        i_next = (i + 1) % num_segments
        v0 = i
        v1 = i_next
        v2 = num_segments + i_next
        v3 = num_segments + i
        if inward:
            faces.append([v0, v2, v1])
            faces.append([v0, v3, v2])
        else:
            faces.append([v0, v1, v2])
            faces.append([v0, v2, v3])

    return verts, np.array(faces, dtype=np.int32).flatten()


def create_sphere_mesh(
    radius: float = 0.1,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    num_latitudes: int = 16,
    num_longitudes: int = 24,
    inward: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a closed triangular manifold mesh for a 3D sphere.
    Vertices are distributed across spherical latitude rings from north pole (+y)
    to south pole (-y). Face windings point outward by default, or inward if inward=True.
    """
    cx, cy, cz = center
    n_lat = max(3, num_latitudes)
    n_lon = max(3, num_longitudes)

    thetas = np.linspace(0.0, np.pi, n_lat + 1)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)

    verts = [[cx, cy + radius, cz]]
    for i in range(1, n_lat):
        th = thetas[i]
        sin_th = np.sin(th)
        cos_th = np.cos(th)
        y = cy + radius * cos_th
        r_ring = radius * sin_th
        for j in range(n_lon):
            ph = phis[j]
            x = cx + r_ring * np.cos(ph)
            z = cz + r_ring * np.sin(ph)
            verts.append([x, y, z])

    south_pole_idx = len(verts)
    verts.append([cx, cy - radius, cz])

    faces = []
    # North pole cap
    for j in range(n_lon):
        j_next = (j + 1) % n_lon
        v0, v1, v2 = 0, 1 + j, 1 + j_next
        faces.append([v0, v2, v1] if not inward else [v0, v1, v2])

    # Intermediate latitude bands
    for i in range(1, n_lat - 1):
        ring0 = 1 + (i - 1) * n_lon
        ring1 = 1 + i * n_lon
        for j in range(n_lon):
            j_next = (j + 1) % n_lon
            a = ring0 + j
            b = ring0 + j_next
            c = ring1 + j_next
            d = ring1 + j
            faces.append([a, b, c] if not inward else [a, c, b])
            faces.append([a, c, d] if not inward else [a, d, c])

    # South pole cap
    last_ring = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        j_next = (j + 1) % n_lon
        v0 = last_ring + j
        v1 = south_pole_idx
        v2 = last_ring + j_next
        faces.append([v0, v2, v1] if not inward else [v0, v1, v2])

    verts_np = np.array(verts, dtype=np.float32)
    faces_np = np.array(faces, dtype=np.int32).flatten()
    return verts_np, faces_np


# ---------------------------------------------------------------------------
#  Warp Kernels
# ---------------------------------------------------------------------------

# the contact energy counters are float64 sums spread over CE_SLOTS memory slots, as the
# solver's counters are (solid_step.acc_slot), so that many particles in contact do not
# serialise on one address
CE_SLOTS = wp.constant(1024)


@wp.kernel
def evaluate_mesh_particle_contact(
    mesh_id: wp.uint64,
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_m: wp.array(dtype=float),
    particle_a: wp.array(dtype=wp.vec3),
    r_cut: float,
    r0: float,
    k_pen: float,
    k_per_r: float,
    xi_damp: float,
    mu_eff: float,
    mu_friction: float,
    body_cm: wp.vec3,
    is_rigid: int,
    dim_mode: int,
    out_body_f: wp.array(dtype=wp.vec3),
    out_body_tau: wp.array(dtype=wp.vec3),
    out_contact_count: wp.array(dtype=int),
    mark: int,
    out_contact_flag: wp.array(dtype=int),
    dt: float,
    ce_spring: wp.array(dtype=wp.float64),
    ce_diss: wp.array(dtype=wp.float64),
    ext_jh: wp.array2d(dtype=wp.float64),
):
    """
    Evaluates penalty contact forces between SPH particles and a wp.Mesh.
    Accumulates reaction force and torque onto the mesh body if rigid or kinematic.
    With mark set, flags each particle in contact (the shift leaves it in place).
    Adds the spring energy (1/2) k delta^2 of each particle in contact to ce_spring, and
    -dt (f - f_spring) . (v - v_s), the work of everything but the spring against the
    face's velocity (damping, tangential viscosity, friction, and the spring itself where
    the damping clips the normal force to zero), to ce_diss (CODE_DESCRIPTION 7).
    With k_per_r > 0 (the default stiffness in axisymmetry), k_pen is per unit radius and the
    stiffness of particle i is k_pen max(y_i, k_per_r): the area per radian of a particle is
    dx0 y_i, as its mass per radian rho0 dx0^2 y_i, so that k/m is that of 3D at every radius.
    Adds dt f and dt p x f, the impulse and the angular impulse about the origin that the
    contact gives the particle, to ext_jh (columns 0-2 and 3-5).  p is the position at which
    the force acts, so that with the stored half-step velocity the balance of Sum m x x v
    closes exactly (CODE_DESCRIPTION 6.11); static bodies are booked as the others.
    """
    tid = wp.tid()
    p = particle_x[tid]
    m = particle_m[tid]

    if m <= 0.0 or wp.isnan(p[0]) or wp.isnan(p[1]) or wp.isnan(p[2]):
        return

    v = particle_v[tid]
    k_i = k_pen
    if k_per_r > 0.0:
        k_i = k_pen * wp.max(p[1], k_per_r)

    query = wp.mesh_query_point_sign_normal(mesh_id, p, r_cut)
    if query.result and query.face >= 0:
        cp = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
        n = wp.mesh_eval_face_normal(mesh_id, query.face)
        vs = wp.mesh_eval_velocity(mesh_id, query.face, query.u, query.v)

        r_vec = p - cp
        dn = wp.dot(r_vec, n)
        # Outside a convex edge or vertex the closest point is on the edge, and the distance
        # along the normal of the face returned can be far smaller than the distance, or
        # negative: a particle beside a tool's cutting edge then counted as penetrating.  There
        # the contact acts along p - cp at the distance.  On the flat of a face the two agree
        # to round-off, which the tolerance leaves on the face normal.
        dist = wp.length(r_vec)
        if query.sign > 0.0 and dn < 0.9999 * dist:
            n = r_vec / dist
            dn = dist
        delta = r0 - dn

        if delta > 0.0:
            v_rel = v - vs
            vn = wp.dot(v_rel, n)

            # Critical contact damping
            c_damp = 2.0 * xi_damp * wp.sqrt(m * k_i)
            fn_mag = k_i * delta - c_damp * vn
            if fn_mag < 0.0:
                fn_mag = 0.0

            fn = fn_mag * n

            # Tangential relative shear
            vt = v_rel - vn * n
            dist_eff = wp.max(dn, 0.1 * r0)
            ft = -mu_eff * vt / dist_eff

            # Coulomb friction limit
            if mu_friction > 0.0:
                ft_len = wp.length(ft)
                max_ft = mu_friction * fn_mag
                if ft_len > max_ft and ft_len > 1.0e-8:
                    ft = ft * (max_ft / ft_len)

            f_total = fn + ft
            f_spring = (k_i * delta) * n

            # In 2D plane strain, suppress z contact force
            if dim_mode == 1:
                f_total = wp.vec3(f_total[0], f_total[1], 0.0)
                f_spring = wp.vec3(f_spring[0], f_spring[1], 0.0)

            slot = tid & (CE_SLOTS - 1)
            wp.atomic_add(ce_spring, slot, wp.float64(0.5 * k_i * delta * delta))
            wp.atomic_add(ce_diss, slot, wp.float64(-dt * wp.dot(f_total - f_spring, v_rel)))

            # Acceleration update on particle: a <- a + F / m
            particle_a[tid] = particle_a[tid] + f_total / m

            tq = wp.cross(p, f_total)
            for c in range(3):
                wp.atomic_add(ext_jh, slot, c, wp.float64(dt) * wp.float64(f_total[c]))
                wp.atomic_add(ext_jh, slot, 3 + c, wp.float64(dt) * wp.float64(tq[c]))

            wp.atomic_add(out_contact_count, 0, 1)
            if mark != 0:
                out_contact_flag[tid] = 1

            if is_rigid != 0:
                # Newton's third law: force on mesh
                f_mesh = -f_total
                wp.atomic_add(out_body_f, 0, f_mesh)
                tau_mesh = wp.cross(cp - body_cm, f_mesh)
                if dim_mode == 1:
                    # In plane strain, only z torque is active
                    tau_mesh = wp.vec3(0.0, 0.0, tau_mesh[2])
                wp.atomic_add(out_body_tau, 0, tau_mesh)


@wp.kernel
def flag_near_surface_kernel(mesh_id: wp.uint64, x: wp.array(dtype=wp.vec3),
                             m: wp.array(dtype=float), r_hold: float,
                             flag: wp.array(dtype=int)):
    """flag[i] = 1 for a particle within r_hold of the surface, on either side: the particles
    that the shift leaves in place next to a body with boundary particles and
    shiftInContact false."""
    i = wp.tid()
    if m[i] <= 0.0:
        return
    q = wp.mesh_query_point_sign_normal(mesh_id, x[i], r_hold)
    if q.result:
        cp = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
        if wp.length(x[i] - cp) < r_hold:
            flag[i] = 1


@wp.kernel
def update_mesh_transform_kernel(
    x_v0: wp.array(dtype=wp.vec3),
    X_cm: wp.vec3,
    q: wp.quat,
    V_cm: wp.vec3,
    omega: wp.vec3,
    out_points: wp.array(dtype=wp.vec3),
    out_velocities: wp.array(dtype=wp.vec3),
):
    """Update world-space vertex positions and velocities for a 6-DOF rigid body."""
    i = wp.tid()
    r = wp.quat_rotate(q, x_v0[i])
    p = X_cm + r
    v = V_cm + wp.cross(omega, r)
    out_points[i] = p
    out_velocities[i] = v


# ---------------------------------------------------------------------------
#  MeshBody & MeshContactManager Classes
# ---------------------------------------------------------------------------

class MeshBody:
    """A static, kinematic, or 6-DOF rigid body interacting with SPH particles."""

    def __init__(self, spec: Dict[str, Any], device: wp.Device):
        self.device = device
        self.name = str(spec.get("name", "mesh_body"))
        self.body_type = str(spec.get("type", "static")).lower()
        self.is_rigid = bool("rigid" in self.body_type or "6dof" in self.body_type)
        self.is_kinematic = bool("kinematic" in self.body_type and not self.is_rigid)

        # 1. Geometry resolution
        verts_np, faces_np = self._build_geometry(spec)
        self.num_vertices = len(verts_np)
        self.num_faces = len(faces_np) // 3
        self.indices_np = faces_np

        # Center of mass and reference vertices
        initial_pos = np.array(spec.get("position", [0.0, 0.0, 0.0]), dtype=np.float32)
        geom_center = np.mean(verts_np, axis=0) if self.is_rigid else np.zeros(3, dtype=np.float32)
        if np.linalg.norm(initial_pos) > 1e-6 and self.is_rigid:
            verts_np += initial_pos - geom_center
            geom_center = initial_pos
        elif self.is_kinematic:
            # a translation of the file or primitive coordinates; X_cm stays the origin
            verts_np += initial_pos

        self.X_cm = np.array(geom_center, dtype=np.float32)
        self.V_cm = np.array(spec.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float32)
        self.omega = np.array(spec.get("angular_velocity", [0.0, 0.0, 0.0]), dtype=np.float32)

        # Orientation quaternion [x, y, z, w]
        rot_spec = spec.get("rotation", [0.0, 0.0, 0.0, 1.0])
        if len(rot_spec) == 3:
            # Euler angles in degrees -> quaternion
            from scipy.spatial.transform import Rotation
            self.q = Rotation.from_euler("xyz", rot_spec, degrees=True).as_quat().astype(np.float32)
        elif len(rot_spec) == 4:
            self.q = np.array(rot_spec, dtype=np.float32)
            self.q /= max(1e-12, float(np.linalg.norm(self.q)))
        else:
            self.q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        # Reference body-frame coordinates
        self.x_v0_np = (verts_np - self.X_cm).astype(np.float32)
        self.x_v0 = wp.array(self.x_v0_np, dtype=wp.vec3, device=device)

        geom = spec.get("geometry", {})
        self.primitive = str(geom.get("primitive", "box")).lower()
        self.inward = bool(geom.get("inward", False) or spec.get("inward", False))
        self.radius = float(geom.get("radius", 0.0))
        if self.radius <= 0.0:
            bbox_half = 0.5 * np.ptp(verts_np, axis=0)
            self.radius = float(np.min(bbox_half)) if len(bbox_half) > 0 else 0.0

        # Mass & Inertia properties
        self.density = float(spec.get("density", 1000.0))
        mass_spec = spec.get("mass", None)
        if mass_spec is not None:
            self.mass = float(mass_spec)
        else:
            if self.primitive == "sphere" and self.radius > 0.0:
                vol = (4.0 / 3.0) * np.pi * (self.radius ** 3)
            elif self.primitive == "box":
                sz = geom.get("size", None)
                if sz is None:
                    bbox_sz = np.ptp(verts_np, axis=0)
                    vol = float(max(1e-6, np.prod(bbox_sz)))
                else:
                    vol = float(sz[0] * sz[1] * (sz[2] if len(sz) > 2 else 0.1))
            else:
                bbox_sz = np.ptp(verts_np, axis=0)
                vol = float(max(1e-6, np.prod(bbox_sz)))
            self.mass = float(self.density * vol)

        if self.primitive == "sphere" and self.radius > 0.0:
            # Analytical sphere inertia: I = 2/5 * M * R^2
            i_val = 0.4 * self.mass * (self.radius ** 2)
            self.I0 = np.diag([i_val, i_val, i_val]).astype(np.float32)
            self.inv_I0 = np.diag([1.0 / max(1e-8, i_val), 1.0 / max(1e-8, i_val), 1.0 / max(1e-8, i_val)]).astype(np.float32)
        else:
            # Diagonal inertia tensor estimate
            bbox = np.ptp(verts_np, axis=0)
            lx, ly, lz = float(bbox[0]), float(bbox[1]), float(max(bbox[2], 0.05))
            m = self.mass
            self.I0 = np.diag([
                (1.0 / 12.0) * m * (ly * ly + lz * lz),
                (1.0 / 12.0) * m * (lx * lx + lz * lz),
                (1.0 / 12.0) * m * (lx * lx + ly * ly),
            ]).astype(np.float32)
            self.inv_I0 = np.diag([1.0 / max(1e-6, self.I0[i, i]) for i in range(3)]).astype(np.float32)

        # Contact parameters
        self.friction = float(spec.get("friction", 0.0))
        self.contact_stiffness = float(spec.get("contact_stiffness", 0.0))
        self.contact_damping_ratio = float(spec.get("contact_damping_ratio", 0.7))
        self.viscosity = float(spec.get("viscosity", 0.0))
        # false: the particle shift does not move a particle in contact with this body
        self.shift_in_contact = bool(spec.get("shiftInContact", True))
        # "particles": boundary particles behind the surface (mesh_boundary.py, TODO item 49),
        # which act through the neighbour sums in place of the penalty contact
        self.wall_model = str(spec.get("wallModel", "penalty")).lower()
        if self.wall_model not in ("penalty", "particles"):
            raise ValueError(f"MeshBodies '{self.name}': wallModel {self.wall_model!r}, "
                             "expected \"penalty\" or \"particles\"")
        bo = spec.get("boundaryOrigin", None)
        self.boundary_origin = None if bo is None else np.asarray(bo, dtype=np.float64)
        self.num_boundary = 0
        self.color = np.array(spec.get("color", [0.45, 0.50, 0.55]), dtype=np.float32)
        self.wireframe = bool(spec.get("wireframe", False) or spec.get("wireframe_only", False))

        # Precompute structural feature edges for wireframe visualization
        self.edges_np = self._compute_feature_edges(spec.get("geometry", {}), verts_np, faces_np)

        # GPU Mesh instantiation
        self.points = wp.array(verts_np, dtype=wp.vec3, device=device)
        self.indices = wp.array(faces_np, dtype=int, device=device)
        if self.is_kinematic:
            self.velocities = wp.array(np.tile(self.V_cm, (self.num_vertices, 1)), dtype=wp.vec3, device=device)
        else:
            self.velocities = wp.zeros(self.num_vertices, dtype=wp.vec3, device=device)
        # kinematic body: the force on it at the last step, and the work its drive has put in
        self.last_force = np.zeros(3, dtype=np.float64)
        self.work = 0.0
        # its translation, summed in float64: V dt is ~1e-5 of the travel on a cutting deck
        self.travel = np.zeros(3, dtype=np.float64)

        self.mesh = wp.Mesh(
            points=self.points,
            indices=self.indices,
            velocities=self.velocities,
        )

        # GPU reduction buffers for rigid coupling
        self.body_f = wp.zeros(1, dtype=wp.vec3, device=device)
        self.body_tau = wp.zeros(1, dtype=wp.vec3, device=device)
        self.contact_count = wp.zeros(1, dtype=int, device=device)

    def _compute_feature_edges(self, geom: Dict[str, Any], verts_np: np.ndarray, faces_np: np.ndarray) -> np.ndarray:
        prim = str(geom.get("primitive", "box")).lower()
        if prim == "sphere":
            return np.zeros(0, dtype=np.int32)
        elif prim in ("basin", "curved_basin", "u_tank"):
            zs = verts_np[:, 2]
            z_min = float(np.min(zs))
            z_max = float(np.max(zs))
            tol = 1e-4
            idx_min = [i for i in np.where(np.abs(zs - z_min) < tol)[0]]
            idx_max = [i for i in np.where(np.abs(zs - z_max) < tol)[0]]
            close_ends = bool(geom.get("close_ends", False))
            close_top = bool(geom.get("close_top", False) or geom.get("lid", False))
            if close_ends:
                idx_min = [i for i in idx_min if i < len(verts_np) - 2]
                idx_max = [i for i in idx_max if i < len(verts_np) - 2]
            n = min(len(idx_min), len(idx_max))
            edges = []
            rim_count = n if close_top else (n - 1)
            for i in range(rim_count):
                edges.append((idx_min[i], idx_min[(i + 1) % n]))
                edges.append((idx_max[i], idx_max[(i + 1) % n]))
            stride = max(1, n // 16)
            for i in range(0, n, stride):
                edges.append((idx_min[i], idx_max[i]))
            if not close_top:
                if (n - 1) % stride != 0:
                    edges.append((idx_min[-1], idx_max[-1]))
                edges.append((idx_min[0], idx_max[0]))
                edges.append((idx_min[-1], idx_max[-1]))
                if close_ends:
                    edges.append((idx_min[0], idx_min[-1]))
                    edges.append((idx_max[0], idx_max[-1]))
            return np.array(edges, dtype=np.int32).flatten()
        else:
            tris = faces_np.reshape(-1, 3)
            edge_to_tris = {}
            for t_idx, tri in enumerate(tris):
                for k in range(3):
                    e = tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3]))))
                    edge_to_tris.setdefault(e, []).append(t_idx)
            v0 = verts_np[tris[:, 0]]
            v1 = verts_np[tris[:, 1]]
            v2 = verts_np[tris[:, 2]]
            normals = np.cross(v1 - v0, v2 - v0)
            norm = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.where(norm > 1e-12, normals / np.maximum(norm, 1e-12), 0.0)
            cos_thresh = np.cos(np.radians(15.0))
            fe = []
            for e, adj in edge_to_tris.items():
                if len(adj) == 1:
                    fe.append(e)
                elif len(adj) == 2:
                    n1, n2 = normals[adj[0]], normals[adj[1]]
                    dot = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
                    if dot < cos_thresh:
                        fe.append(e)
            if len(fe) < 12:
                return np.array(list(edge_to_tris.keys()), dtype=np.int32).flatten()
            return np.array(fe, dtype=np.int32).flatten()

    def _build_geometry(self, spec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        mesh_file = spec.get("mesh_file", spec.get("meshFile", None))
        if mesh_file is not None:
            p = Path(mesh_file)
            if not p.is_absolute() and not p.exists():
                cwd = Path.cwd().resolve()
                for base in list(cwd.parents):
                    if (base / p).exists():
                        p = (base / p).resolve()
                        break
            if not p.exists():
                raise FileNotFoundError(f"MeshBodies '{self.name}': mesh_file {mesh_file!r} not found "
                                        f"(relative to the working directory {os.getcwd()!r})")
            return load_obj_mesh(p)

        geom = spec.get("geometry", {})
        prim = str(geom.get("primitive", "box")).lower()
        inward = bool(geom.get("inward", False) or spec.get("inward", False))

        if prim == "box":
            size = geom.get("size", None)
            min_pt = geom.get("min", None)
            max_pt = geom.get("max", None)
            open_top = bool(geom.get("open_top", False) or spec.get("open_top", False))
            if size is None and min_pt is None and max_pt is None:
                size = [0.2, 0.2, 0.2]
            return create_box_mesh(size=size, min_pt=min_pt, max_pt=max_pt, inward=inward, open_top=open_top)
        elif prim in ("basin", "curved_basin", "u_tank"):
            radius = float(geom.get("radius", 1.0))
            center = geom.get("center", [0.0, radius, 0.0])
            z_min = float(geom.get("z_min", -0.1))
            z_max = float(geom.get("z_max", 0.1))
            num_segments = int(geom.get("num_segments", 64))
            wall_height = float(geom.get("wall_height", 0.0))
            close_ends = bool(geom.get("close_ends", False) or spec.get("close_ends", False))
            close_top = bool(geom.get("close_top", False) or spec.get("close_top", False) or geom.get("lid", False) or spec.get("lid", False))
            return create_curved_basin_mesh(
                radius=radius,
                center=center,
                z_min=z_min,
                z_max=z_max,
                num_segments=num_segments,
                wall_height=wall_height,
                inward=True if "inward" not in geom else bool(geom["inward"]),
                close_ends=close_ends,
                close_top=close_top,
            )
        elif prim == "cylinder":
            radius = float(geom.get("radius", 0.5))
            height = float(geom.get("height", 1.0))
            center = geom.get("center", [0.0, 0.0, 0.0])
            axis = str(geom.get("axis", "y")).lower()
            num_segments = int(geom.get("num_segments", 32))
            return create_cylinder_mesh(
                radius=radius,
                height=height,
                center=center,
                axis=axis,
                num_segments=num_segments,
                inward=inward,
            )
        elif prim == "sphere":
            radius = float(geom.get("radius", 0.1))
            center = geom.get("center", [0.0, 0.0, 0.0])
            num_latitudes = int(geom.get("num_latitudes", 16))
            num_longitudes = int(geom.get("num_longitudes", 24))
            return create_sphere_mesh(
                radius=radius,
                center=center,
                num_latitudes=num_latitudes,
                num_longitudes=num_longitudes,
                inward=inward,
            )
        else:
            # Fallback to small unit cube
            return create_box_mesh(size=[0.2, 0.2, 0.2], inward=inward)

    def integrate(self, dt: float, gravity: np.ndarray, dim_mode: int, container_box: Optional[Tuple[np.ndarray, np.ndarray]] = None):
        """Advance 6-DOF / 3-DOF rigid body equations of motion by dt, apply boundary constraints, and refit mesh."""
        if not self.is_rigid:
            return

        f_hydro = self.body_f.numpy()[0]
        tau_hydro = self.body_tau.numpy()[0]

        # In 2D plane strain, lock out-of-plane z motion
        if dim_mode == 1:
            f_hydro[2] = 0.0
            tau_hydro[0] = 0.0
            tau_hydro[1] = 0.0

        m = self.mass
        f_total = f_hydro + m * gravity
        tau_total = tau_hydro

        if dim_mode == 1:
            f_total[2] = 0.0
            tau_total[0] = 0.0
            tau_total[1] = 0.0

        # Linear symplectic Euler update
        self.V_cm += (f_total / m) * dt
        self.X_cm += self.V_cm * dt

        # Boundary containment against container box
        if container_box is not None:
            c_min, c_max = container_box
            r = getattr(self, "radius", 0.0)
            if r <= 0.0:
                bbox = np.ptp(self.x_v0_np, axis=0)
                r = 0.5 * float(np.min(bbox)) if len(bbox) > 0 else 0.0

            # Floor (y = c_min[1])
            y_floor = c_min[1] + r
            if self.X_cm[1] < y_floor:
                self.X_cm[1] = y_floor
                if self.V_cm[1] < 0.0:
                    self.V_cm[1] = -0.1 * self.V_cm[1]
                # Ground Coulomb friction damping on horizontal tangential velocity
                fric_factor = max(0.0, 1.0 - 5.0 * dt * self.friction)
                self.V_cm[0] *= fric_factor
                self.V_cm[2] *= fric_factor
                self.omega *= fric_factor

            # Ceiling (y = c_max[1])
            y_ceil = c_max[1] - r
            if self.X_cm[1] > y_ceil:
                self.X_cm[1] = y_ceil
                if self.V_cm[1] > 0.0:
                    self.V_cm[1] = -0.1 * self.V_cm[1]

            # Left wall (x = c_min[0])
            x_left = c_min[0] + r
            if self.X_cm[0] < x_left:
                self.X_cm[0] = x_left
                if self.V_cm[0] < 0.0:
                    self.V_cm[0] = -0.1 * self.V_cm[0]

            # Right wall (x = c_max[0])
            x_right = c_max[0] - r
            if self.X_cm[0] > x_right:
                self.X_cm[0] = x_right
                if self.V_cm[0] > 0.0:
                    self.V_cm[0] = -0.1 * self.V_cm[0]

            # Front and back walls (z), in 3D only: in plane strain z is locked, and a domain
            # thinner in z than the body would otherwise move its centre.
            if dim_mode not in (1, 2):
                z_front = c_min[2] + r
                if self.X_cm[2] < z_front:
                    self.X_cm[2] = z_front
                    if self.V_cm[2] < 0.0:
                        self.V_cm[2] = -0.1 * self.V_cm[2]

                z_back = c_max[2] - r
                if self.X_cm[2] > z_back:
                    self.X_cm[2] = z_back
                    if self.V_cm[2] > 0.0:
                        self.V_cm[2] = -0.1 * self.V_cm[2]

        # Angular integration
        qx, qy, qz, qw = self.q
        # Rotation matrix R(q)
        R = np.array([
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ], dtype=np.float32)

        I_world = R @ self.I0 @ R.T
        inv_I_world = R @ self.inv_I0 @ R.T

        if dim_mode == 1:
            # 2D plane strain: only rotation about z
            I_zz = float(self.I0[2, 2])
            self.omega[0] = 0.0
            self.omega[1] = 0.0
            self.omega[2] += (tau_total[2] / max(1e-6, I_zz)) * dt
        else:
            gyro = np.cross(self.omega, I_world @ self.omega)
            alpha = inv_I_world @ (tau_total - gyro)
            self.omega += alpha * dt

        # Quaternion update: dq = 0.5 * omega_quat * q
        w_quat = np.array([self.omega[0], self.omega[1], self.omega[2], 0.0], dtype=np.float32)
        # Quaternion product w_quat * q
        dq_x = 0.5 * (w_quat[0] * qw + w_quat[1] * qz - w_quat[2] * qy + w_quat[3] * qx)
        dq_y = 0.5 * (-w_quat[0] * qz + w_quat[1] * qw + w_quat[2] * qx + w_quat[3] * qy)
        dq_z = 0.5 * (w_quat[0] * qy - w_quat[1] * qx + w_quat[2] * qw + w_quat[3] * qz)
        dq_w = 0.5 * (-w_quat[0] * qx - w_quat[1] * qy - w_quat[2] * qz + w_quat[3] * qw)

        self.q += np.array([dq_x, dq_y, dq_z, dq_w], dtype=np.float32) * dt
        self.q /= max(1e-12, float(np.linalg.norm(self.q)))

        # Update GPU vertex positions and velocities
        wp.launch(
            kernel=update_mesh_transform_kernel,
            dim=self.num_vertices,
            inputs=[
                self.x_v0,
                wp.vec3(*self.X_cm),
                wp.quat(*self.q),
                wp.vec3(*self.V_cm),
                wp.vec3(*self.omega),
                self.mesh.points,
                self.mesh.velocities,
            ],
            device=self.device,
        )

        # Refit GPU BVH
        self.mesh.refit()

        # Reset accumulators for next step
        self.body_f.zero_()
        self.body_tau.zero_()
        self.contact_count.zero_()

    def advance_kinematic(self, dt: float, dim_mode: int):
        """Translate a kinematic body by V dt, after recording the contact force on it and the
        work its drive puts in, F_tool . V dt with the sign of the work done on the particles."""
        if not self.is_kinematic:
            return
        f = self.body_f.numpy()[0].astype(np.float64)
        if dim_mode == 1:
            f[2] = 0.0
        self.last_force = f
        self.work -= float(np.dot(f, self.V_cm.astype(np.float64))) * dt
        self.travel += self.V_cm.astype(np.float64) * dt
        self.X_cm = self.travel.astype(np.float32)
        wp.launch(
            kernel=update_mesh_transform_kernel,
            dim=self.num_vertices,
            inputs=[
                self.x_v0,
                wp.vec3(*self.X_cm),
                wp.quat(0.0, 0.0, 0.0, 1.0),
                wp.vec3(*self.V_cm),
                wp.vec3(0.0, 0.0, 0.0),
                self.mesh.points,
                self.mesh.velocities,
            ],
            device=self.device,
        )
        self.mesh.refit()
        self.body_f.zero_()
        self.body_tau.zero_()
        self.contact_count.zero_()


# with wallModel "particles" and shiftInContact false: the distance from the surface, in dx0,
# within which the shift leaves a particle in place (CODE_DESCRIPTION 4.6)
PARTICLES_HOLD = 1.0
# with wallModel "particles": the envelope r0 of the penalty backstop, in dx0.  The material
# stands dx0/2 off the face, outside it, so the backstop acts only on a particle that the
# boundary particles let come closer or cross the face (plan section 3.6)
BACKSTOP_R0 = 0.25


def wall_box_spec(sd: Any) -> Dict[str, Any]:
    """The walls of Domain.boundary "reflect" (CODE_DESCRIPTION 6.16): a static inward box with
    boundary particles whose faces stand half a spacing outside the planes one support radius
    inside the domain, start + h - dx0/2 and end - h + dx0/2. The particle centres then stop at
    those planes, where the reflecting walls of the code before 2026-10-18 held them. In plane
    strain and axisymmetry the box reaches far beyond the particle layer in z, so that its z
    faces stay out of reach. The axis of an axisymmetric deck and a symmetry plane (Domain.
    symmetryPlanes) are not walls: there the lower face lies far below, out of reach."""
    s = np.asarray(sd.domain_start, dtype=np.float64)
    e = np.asarray(sd.domain_end, dtype=np.float64)
    h, dx0 = float(sd.h), float(sd.dx0)
    lo = s + h - 0.5 * dx0
    hi = e - h + 0.5 * dx0
    far = 10.0 * float(np.max(e - s))
    if int(sd.dim_mode) != 0:
        lo[2], hi[2] = s[2] - far, e[2] + far
    if int(sd.dim_mode) == 2 or bool(getattr(sd, "sym_y", False)):
        lo[1] = s[1] - far
    if bool(getattr(sd, "sym_z", False)):
        lo[2] = s[2] - far
    return {"name": "walls", "type": "static", "wallModel": "particles", "wireframe": True,
            "geometry": {"primitive": "box", "min": lo.tolist(), "max": hi.tolist(),
                         "inward": True}}


class MeshContactManager:
    """Manages all mesh bodies and particle-mesh contact evaluation."""

    def __init__(self, scene_data: Any, device: wp.Device):
        self.device = device
        self.bodies: List[MeshBody] = []

        cfg = getattr(scene_data, "raw_config", {}) or {}
        mesh_specs = cfg.get("MeshBodies", [])
        if not mesh_specs and hasattr(scene_data, "mesh_bodies"):
            mesh_specs = scene_data.mesh_bodies
        mesh_specs = list(mesh_specs)
        if getattr(scene_data, "boundary_type", "open") == "reflect":
            # the walls are boundary particles behind an inward box, after the deck's own
            # bodies so that their indices are unchanged (CODE_DESCRIPTION 6.16)
            mesh_specs.append(wall_box_spec(scene_data))

        for spec in mesh_specs:
            body = MeshBody(spec, device)
            self.bodies.append(body)

        self.has_bodies = len(self.bodies) > 0
        self.kinematic_bodies = [b for b in self.bodies if b.is_kinematic]
        # Particles in contact with a body of shiftInContact false are flagged in contact_flag
        # each step, and the solid step holds them out of the shift: a shift into the contact
        # envelope moves a particle without work, and the spring then pushes it out with work.
        self.blocks_shift = any(not b.shift_in_contact for b in self.bodies)
        self.contact_flag = None
        self._no_flag = wp.zeros(1, dtype=int, device=device)
        # the spring energy of the penalty contact at the last evaluation (all bodies, the
        # backstops included) and the energy its other terms have dissipated (CODE_DESCRIPTION 7)
        self.ce_spring = wp.zeros(CE_SLOTS, dtype=wp.float64, device=device)
        self.ce_diss = wp.zeros(CE_SLOTS, dtype=wp.float64, device=device)
        # the impulse and the angular impulse about the origin that the penalty contacts have
        # given the particles since the start, summed over all bodies (contact_impulse)
        self.ext_jh = wp.zeros((CE_SLOTS, 6), dtype=wp.float64, device=device)
        if self.has_bodies:
            names = [b.name for b in self.bodies]
            print(f"warp_sph: MeshContactManager initialized with {len(self.bodies)} body/bodies: {', '.join(names)}")

        # Identify container box bounds if a static inward box body exists
        self.container_box = None
        for b in self.bodies:
            if (not b.is_rigid) and (not b.is_kinematic) and getattr(b, "inward", False) and b.primitive == "box":
                pts = b.x_v0_np + b.X_cm
                self.container_box = (np.min(pts, axis=0), np.max(pts, axis=0))
                break
        # Otherwise rigid bodies are kept inside the domain box, under "open" and "reflect" alike
        # (CODE_DESCRIPTION 4.6).  Until 2026-10-18 this tested boundary == "reflecting", a value
        # the loader never produces, so no deck had the fallback.
        if self.container_box is None and hasattr(scene_data, "domain_start") and hasattr(scene_data, "domain_end"):
            self.container_box = (np.array(scene_data.domain_start, dtype=np.float32),
                                  np.array(scene_data.domain_end, dtype=np.float32))

    def contact_energy(self) -> Tuple[float, float]:
        """The penalty contact's spring energy at the last evaluation and the energy its
        damping, tangential and friction terms have dissipated so far (CODE_DESCRIPTION 7)."""
        return float(self.ce_spring.numpy().sum()), float(self.ce_diss.numpy().sum())

    def contact_impulse(self) -> Tuple[np.ndarray, np.ndarray]:
        """The impulse J and the angular impulse H about the origin that the penalty contacts
        of all bodies, the backstops of boundary-particle bodies included, have given the
        particles since the start.  The reaction of boundary particles is not in them."""
        t = self.ext_jh.numpy().sum(axis=0)
        return t[0:3].copy(), t[3:6].copy()

    def evaluate_contact(
        self,
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        m: wp.array(dtype=float),
        a: wp.array(dtype=wp.vec3),
        dt: float,
        dx0: float,
        h: float,
        rho0: float,
        c0: float,
        dim_mode: int,
        gravity: np.ndarray,
    ):
        """Evaluate penalty contact between SPH particles and all mesh bodies."""
        if not self.has_bodies:
            return

        N = x.shape[0]
        r0 = 0.5 * dx0
        r_cut = max(1.5 * h, 2.0 * r0)

        # Baseline acoustic impedance contact stiffness
        # k_pen ~ rho0 * c0^2 * A_i / r0. In axisymmetry the area per radian is dx0 y_i, as the
        # mass per radian is rho0 dx0^2 y_i: area_i is then per unit radius, and the kernel
        # multiplies by max(y_i, dx0/2) (k_per_r). The former A_i = dx0 made the wall 1/y_i
        # (y_i in metres) times too stiff for the mass, and the Taylor bar failed at first
        # contact (2026-12-04). A deck's contact_stiffness is used as given, also in axisymmetry.
        if dim_mode == 1:
            area_i = dx0
        elif dim_mode == 2:
            area_i = dx0  # per radian and unit radius
        else:
            area_i = dx0 * dx0
        r_axi = 0.5 * dx0 if dim_mode == 2 else 0.0

        k_pen_default = (rho0 * c0 * c0 * area_i) / max(1e-6, r0)

        if self.blocks_shift:
            if self.contact_flag is None or self.contact_flag.shape[0] != N:
                self.contact_flag = wp.zeros(N, dtype=int, device=self.device)
            else:
                self.contact_flag.zero_()
        # the spring energy is a state: that of this evaluation's positions
        self.ce_spring.zero_()

        for body in self.bodies:
            if body.wall_model == "particles":
                # its boundary particles act through the neighbour sums (mesh_boundary.py);
                # body_f and body_tau already hold their reaction (BoundaryParticles.reaction)
                if not body.shift_in_contact:
                    # the shift reads the boundary particles as material, so it closes a gap
                    # that opens behind a moving face (the tool's clearance) and the wall then
                    # pushes the particles out with work taken from e_int: the particles
                    # within dx0 of the surface are held out of the shift
                    wp.launch(flag_near_surface_kernel, dim=N, device=self.device,
                              inputs=[body.mesh.id, x, m, PARTICLES_HOLD * dx0, self.contact_flag])
                r0_b = BACKSTOP_R0 * dx0
                k_b = body.contact_stiffness if body.contact_stiffness > 0.0 \
                    else rho0 * c0 * c0 * area_i / r0_b
                kr_b = r_axi if body.contact_stiffness <= 0.0 else 0.0
                wp.launch(
                    kernel=evaluate_mesh_particle_contact, dim=N, device=self.device,
                    inputs=[body.mesh.id, x, v, m, a, r_cut, r0_b, k_b, kr_b,
                            body.contact_damping_ratio, body.viscosity, body.friction,
                            wp.vec3(*body.X_cm), int(body.is_rigid or body.is_kinematic),
                            dim_mode, body.body_f, body.body_tau, body.contact_count, 0,
                            self._no_flag, dt, self.ce_spring, self.ce_diss, self.ext_jh])
                if body.is_rigid:
                    body.integrate(dt, gravity, dim_mode, container_box=self.container_box)
                elif body.is_kinematic:
                    body.advance_kinematic(dt, dim_mode)
                continue
            k_pen = body.contact_stiffness if body.contact_stiffness > 0.0 else k_pen_default
            k_per_r = r_axi if body.contact_stiffness <= 0.0 else 0.0
            xi_damp = body.contact_damping_ratio
            mu_friction = body.friction
            mu_eff = body.viscosity

            wp.launch(
                kernel=evaluate_mesh_particle_contact,
                dim=N,
                inputs=[
                    body.mesh.id,
                    x,
                    v,
                    m,
                    a,
                    r_cut,
                    r0,
                    k_pen,
                    k_per_r,
                    xi_damp,
                    mu_eff,
                    mu_friction,
                    wp.vec3(*body.X_cm),
                    int(body.is_rigid or body.is_kinematic),
                    dim_mode,
                    body.body_f,
                    body.body_tau,
                    body.contact_count,
                    int(not body.shift_in_contact),
                    self.contact_flag if not body.shift_in_contact else self._no_flag,
                    dt,
                    self.ce_spring,
                    self.ce_diss,
                    self.ext_jh,
                ],
                device=self.device,
            )

            if body.is_rigid:
                body.integrate(dt, gravity, dim_mode, container_box=self.container_box)
            elif body.is_kinematic:
                body.advance_kinematic(dt, dim_mode)

        # Dynamic sphere-to-sphere collision resolution
        rigid_spheres = [b for b in self.bodies if b.is_rigid and getattr(b, "radius", 0.0) > 0.0]
        n_spheres = len(rigid_spheres)
        if n_spheres > 1:
            collision_occurred = False
            for i in range(n_spheres):
                b_i = rigid_spheres[i]
                for k in range(i + 1, n_spheres):
                    b_k = rigid_spheres[k]
                    delta_x = b_i.X_cm - b_k.X_cm
                    dist = float(np.linalg.norm(delta_x))
                    min_dist = b_i.radius + b_k.radius
                    if dist < min_dist:
                        collision_occurred = True
                        n = delta_x / max(dist, 1e-6)
                        overlap = min_dist - dist
                        b_i.X_cm += 0.5 * overlap * n
                        b_k.X_cm -= 0.5 * overlap * n
                        v_rel = b_i.V_cm - b_k.V_cm
                        vn = float(np.dot(v_rel, n))
                        if vn < 0.0:
                            m_i, m_k = b_i.mass, b_k.mass
                            impulse = -(1.0 + 0.2) * vn * (m_i * m_k) / (m_i + m_k)
                            b_i.V_cm += (impulse / m_i) * n
                            b_k.V_cm -= (impulse / m_k) * n
            if collision_occurred:
                for b in rigid_spheres:
                    wp.launch(
                        kernel=update_mesh_transform_kernel,
                        dim=b.num_vertices,
                        inputs=[
                            b.x_v0,
                            wp.vec3(*b.X_cm),
                            wp.quat(*b.q),
                            wp.vec3(*b.V_cm),
                            wp.vec3(*b.omega),
                            b.mesh.points,
                            b.mesh.velocities,
                        ],
                        device=self.device,
                    )
                    b.mesh.refit()
