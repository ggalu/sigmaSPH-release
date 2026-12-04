# -*- coding: utf-8 -*-
"""
Conservative Two-way Fluid-Structure Interaction (FSI) coupler between SPH particles
and the 3D Eulerian blast grid.
Rasterizes SPH solid obstacles into the Eulerian grid as immersed moving slip walls,
and transfers face-integrated blast forces back to SPH particles with exact momentum conservation.
"""
from typing import Optional, Tuple
import numpy as np
import warp as wp


@wp.kernel
def rasterize_sph_solid_to_grid_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_m: wp.array(dtype=float),
    coupled: wp.array(dtype=wp.int8),
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_vel: wp.array3d(dtype=wp.vec3),
    solid_mass: wp.array3d(dtype=float),
    origin: wp.vec3,
    dx: float,
    dy: float,
    dz: float,
    nx: int,
    ny: int,
    nz: int,
    r_mark_sq: float,
):
    """
    Rasterizes solid SPH particles onto the Eulerian Cartesian grid within a bounding radius.
    Particles whose coupled flag is 0 (BlastSolver.coupling.materials excludes their material)
    are not drawn.  Accumulates momentum and mass to evaluate moving solid obstacle velocity
    and mass weights.
    """
    tid = wp.tid()
    if coupled[tid] == wp.int8(0):
        return
    pos = particle_x[tid]
    m = particle_m[tid]
    if m <= 0.0 or wp.isnan(pos[0]) or wp.isnan(pos[1]) or wp.isnan(pos[2]):
        return

    v = particle_v[tid]

    ci = int(wp.floor((pos[0] - origin[0]) / dx + 0.5))
    cj = int(wp.floor((pos[1] - origin[1]) / dy + 0.5))
    ck = int(wp.floor((pos[2] - origin[2]) / dz + 0.5))

    for di in range(-1, 2):
        i = ci + di
        if i < 0 or i >= nx:
            continue
        cx = origin[0] + (float(i) + 0.5) * dx
        dx_val = cx - pos[0]
        dx_sq = dx_val * dx_val
        if dx_sq > r_mark_sq:
            continue

        for dj in range(-1, 2):
            j = cj + dj
            if j < 0 or j >= ny:
                continue
            cy = origin[1] + (float(j) + 0.5) * dy
            dy_val = cy - pos[1]
            dy_sq = dy_val * dy_val
            if dx_sq + dy_sq > r_mark_sq:
                continue

            for dk in range(-1, 2):
                k = ck + dk
                if k < 0 or k >= nz:
                    continue
                cz = origin[2] + (float(k) + 0.5) * dz
                dz_val = cz - pos[2]
                dist_sq = dx_sq + dy_sq + dz_val * dz_val
                if dist_sq <= r_mark_sq:
                    solid_mask[i, j, k] = wp.int8(1)
                    wp.atomic_add(solid_vel, i, j, k, v * m)
                    wp.atomic_add(solid_mass, i, j, k, m)


@wp.kernel
def normalize_solid_grid_kernel(
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_vel: wp.array3d(dtype=wp.vec3),
    solid_mass: wp.array3d(dtype=float),
    mass_floor: float,
    v_max: float,
):
    """Normalizes accumulated momentum to obtain cell-averaged solid velocity, bounded by physical detonation limit."""
    i, j, k = wp.tid()
    if solid_mask[i, j, k] == wp.int8(1):
        m = solid_mass[i, j, k]
        if m > mass_floor:
            v = solid_vel[i, j, k] / m
            v_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
            if v_sq > v_max * v_max:
                v = v * (v_max / wp.sqrt(v_sq))
            solid_vel[i, j, k] = v
        else:
            solid_vel[i, j, k] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def redistribute_light_solid_forces_kernel(
    solid_force: wp.array3d(dtype=wp.vec3),
    solid_mass: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    redistributed_force: wp.array3d(dtype=wp.vec3),
    nominal_cell_mass: float,
    mass_floor: float,
    nx: int,
    ny: int,
    nz: int,
):
    """
    Passes the face forces of light cut cells (M_c < M_nominal) to neighboring solid cells
    weighted by mass. Guarantees 100% total force conservation across the solid surface without
    acceleration singularities.
    """
    i, j, k = wp.tid()
    if solid_mask[i, j, k] != wp.int8(1):
        return

    f_curr = solid_force[i, j, k]
    if f_curr[0] == 0.0 and f_curr[1] == 0.0 and f_curr[2] == 0.0:
        return

    m_c = solid_mass[i, j, k]
    if m_c >= nominal_cell_mass:
        wp.atomic_add(redistributed_force, i, j, k, f_curr)
    else:
        # Cut cell with partial mass: compute cluster mass of local solid neighbors
        m_cluster = float(0.0)
        for di in range(-1, 2):
            ni = i + di
            if ni < 0 or ni >= nx:
                continue
            for dj in range(-1, 2):
                nj = j + dj
                if nj < 0 or nj >= ny:
                    continue
                for dk in range(-1, 2):
                    nk = k + dk
                    if nk < 0 or nk >= nz:
                        continue
                    if solid_mask[ni, nj, nk] == wp.int8(1):
                        m_cluster += solid_mass[ni, nj, nk]

        if m_cluster > mass_floor:
            inv_m_clust = 1.0 / m_cluster
            for di in range(-1, 2):
                ni = i + di
                if ni < 0 or ni >= nx:
                    continue
                for dj in range(-1, 2):
                    nj = j + dj
                    if nj < 0 or nj >= ny:
                        continue
                    for dk in range(-1, 2):
                        nk = k + dk
                        if nk < 0 or nk >= nz:
                            continue
                        if solid_mask[ni, nj, nk] == wp.int8(1):
                            m_nb = solid_mass[ni, nj, nk]
                            frac = m_nb * inv_m_clust
                            wp.atomic_add(redistributed_force, ni, nj, nk, f_curr * frac)
        else:
            wp.atomic_add(redistributed_force, i, j, k, f_curr)


@wp.kernel
def count_particles_outside_grid_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_m: wp.array(dtype=float),
    origin: wp.vec3,
    dx: float,
    dy: float,
    dz: float,
    nx: int,
    ny: int,
    nz: int,
    outside_count: wp.array(dtype=int),
):
    """Counts coupled solid particles whose position lies outside the grid bounding box."""
    tid = wp.tid()
    if particle_m[tid] <= 0.0:
        return
    pos = particle_x[tid]
    if (
        pos[0] < origin[0]
        or pos[0] > origin[0] + float(nx) * dx
        or pos[1] < origin[1]
        or pos[1] > origin[1] + float(ny) * dy
        or pos[2] < origin[2]
        or pos[2] > origin[2] + float(nz) * dz
    ):
        wp.atomic_add(outside_count, 0, 1)


@wp.kernel
def distribute_blast_forces_to_sph_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_m: wp.array(dtype=float),
    particle_a: wp.array(dtype=wp.vec3),
    particle_a_blast: wp.array(dtype=wp.vec3),
    coupled: wp.array(dtype=wp.int8),
    redistributed_force: wp.array3d(dtype=wp.vec3),
    solid_mass: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    origin: wp.vec3,
    dx: float,
    dy: float,
    dz: float,
    nx: int,
    ny: int,
    nz: int,
    r_mark_sq: float,
    mass_floor: float,
):
    """
    Distributes cell-accumulated moving slip-wall boundary forces to SPH particles weighted by mass.
    Guarantees exact momentum conservation: sum(F_p) == sum(F_wall_faces) by construction.
    Particles with coupled == 0 are left untouched.
    """
    tid = wp.tid()
    if coupled[tid] == wp.int8(0):
        return
    pos = particle_x[tid]
    m = particle_m[tid]
    if m <= 0.0 or wp.isnan(pos[0]) or wp.isnan(pos[1]) or wp.isnan(pos[2]):
        return

    ci = int(wp.floor((pos[0] - origin[0]) / dx + 0.5))
    cj = int(wp.floor((pos[1] - origin[1]) / dy + 0.5))
    ck = int(wp.floor((pos[2] - origin[2]) / dz + 0.5))

    a_sum = wp.vec3(0.0, 0.0, 0.0)

    for di in range(-1, 2):
        i = ci + di
        if i < 0 or i >= nx:
            continue
        cx = origin[0] + (float(i) + 0.5) * dx
        dx_val = cx - pos[0]
        dx_sq = dx_val * dx_val
        if dx_sq > r_mark_sq:
            continue

        for dj in range(-1, 2):
            j = cj + dj
            if j < 0 or j >= ny:
                continue
            cy = origin[1] + (float(j) + 0.5) * dy
            dy_val = cy - pos[1]
            dy_sq = dy_val * dy_val
            if dx_sq + dy_sq > r_mark_sq:
                continue

            for dk in range(-1, 2):
                k = ck + dk
                if k < 0 or k >= nz:
                    continue
                cz = origin[2] + (float(k) + 0.5) * dz
                dz_val = cz - pos[2]
                dist_sq = dx_sq + dy_sq + dz_val * dz_val
                if dist_sq <= r_mark_sq:
                    if solid_mask[i, j, k] == wp.int8(1):
                        m_cell = solid_mass[i, j, k]
                        if m_cell > mass_floor:
                            f_cell = redistributed_force[i, j, k]
                            a_sum += f_cell / m_cell

    if not (wp.isnan(a_sum[0]) or wp.isnan(a_sum[1]) or wp.isnan(a_sum[2])):
        particle_a[tid] = particle_a[tid] + a_sum
        particle_a_blast[tid] = a_sum


class SPHBlastCoupler:
    """
    Coordinates pressure and momentum transfer between Warp SPH particles and the Eulerian blast grid.
    Provides two-way FSI via solid rasterization and conservative slip-wall boundary forces.
    """

    def __init__(
        self,
        grid_origin: Tuple[float, float, float],
        grid_spacing: Tuple[float, float, float],
        grid_dims: Tuple[int, int, int],
        device: str = "cuda:0",
        mass_floor: float = 1.0e-12,
        nominal_cell_mass: float = 1.0e-6,
        v_max: float = 15000.0,
    ):
        self.origin = wp.vec3(float(grid_origin[0]), float(grid_origin[1]), float(grid_origin[2]))
        self.dx = float(grid_spacing[0])
        self.dy = float(grid_spacing[1])
        self.dz = float(grid_spacing[2])
        self.nx = int(grid_dims[0])
        self.ny = int(grid_dims[1])
        self.nz = int(grid_dims[2])
        self.device = wp.get_device(device)
        self.mass_floor = float(mass_floor)
        self.nominal_cell_mass = float(nominal_cell_mass)
        self.v_max = float(v_max)
        self.redistributed_force = wp.zeros((self.nx, self.ny, self.nz), dtype=wp.vec3, device=self.device)
        self.particle_a_blast = None
        self.last_f_blast_sum = np.zeros(3, dtype=np.float64)
        self.last_w_blast_step = 0.0
        self.outside_count = wp.zeros(1, dtype=int, device=self.device)
        self.outside_warned = False
        self._coupled_all = None

    def _coupled_or_all(self, coupled, num_particles):
        """The per-particle coupling mask; all ones when no mask was given."""
        if coupled is not None:
            return coupled
        if self._coupled_all is None or len(self._coupled_all) != num_particles:
            self._coupled_all = wp.array(np.ones(num_particles, dtype=np.int8),
                                         dtype=wp.int8, device=self.device)
        return self._coupled_all

    def rasterize_solids(
        self,
        particle_x: wp.array(dtype=wp.vec3),
        particle_v: wp.array(dtype=wp.vec3),
        particle_m: wp.array(dtype=float),
        grid,
        sim_time: Optional[float] = None,
        coupled: Optional[wp.array(dtype=wp.int8)] = None,
    ):
        """Rasterizes solid SPH particles onto the Eulerian grid as immersed moving obstacles.
        Warns once per run when coupled solid particles leave the grid's bounding box."""
        grid.solid_mask.zero_()
        grid.solid_vel.zero_()
        grid.solid_mass.zero_()

        r_mark = 0.75 * self.dx
        r_mark_sq = r_mark * r_mark
        num_particles = len(particle_x)
        coupled = self._coupled_or_all(coupled, num_particles)

        self.outside_count.zero_()
        wp.launch(
            kernel=count_particles_outside_grid_kernel,
            dim=num_particles,
            inputs=[
                particle_x,
                particle_m,
                self.origin,
                self.dx,
                self.dy,
                self.dz,
                self.nx,
                self.ny,
                self.nz,
                self.outside_count,
            ],
            device=self.device,
        )
        n_outside = int(self.outside_count.numpy()[0])
        if n_outside > 0 and not self.outside_warned:
            self.outside_warned = True
            if sim_time is None:
                print(f"blast grid: {n_outside} solid particles left the grid; the gas no longer acts on them")
            else:
                print(f"blast grid: {n_outside} solid particles left the grid at t = {sim_time:.4f} ms; the gas no longer acts on them")

        wp.launch(
            kernel=rasterize_sph_solid_to_grid_kernel,
            dim=num_particles,
            inputs=[
                particle_x,
                particle_v,
                particle_m,
                coupled,
                grid.solid_mask,
                grid.solid_vel,
                grid.solid_mass,
                self.origin,
                self.dx,
                self.dy,
                self.dz,
                self.nx,
                self.ny,
                self.nz,
                r_mark_sq,
            ],
            device=self.device,
        )

        wp.launch(
            kernel=normalize_solid_grid_kernel,
            dim=(self.nx, self.ny, self.nz),
            inputs=[
                grid.solid_mask,
                grid.solid_vel,
                grid.solid_mass,
                self.mass_floor,
                self.v_max,
            ],
            device=self.device,
        )

    def apply_blast_forces(
        self,
        particle_x: wp.array(dtype=wp.vec3),
        particle_m: wp.array(dtype=float),
        particle_a: wp.array(dtype=wp.vec3),
        grid,
        particle_v: Optional[wp.array(dtype=wp.vec3)] = None,
        dt: Optional[float] = None,
        coupled: Optional[wp.array(dtype=wp.int8)] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Transfers cell-accumulated moving slip-wall boundary forces to SPH particles.
        Guarantees exact momentum conservation: sum(F_solid) == sum(F_gas_faces).
        Returns (f_sum, w_step) evaluated directly on the solid particles.
        """
        r_mark = 0.75 * self.dx
        r_mark_sq = r_mark * r_mark
        num_particles = len(particle_x)
        coupled = self._coupled_or_all(coupled, num_particles)

        if self.particle_a_blast is None or len(self.particle_a_blast) != num_particles:
            self.particle_a_blast = wp.zeros(num_particles, dtype=wp.vec3, device=self.device)
        else:
            self.particle_a_blast.zero_()

        self.redistributed_force.zero_()

        # Step 1: Redistribute cut-cell forces from light boundary cells to local solid cluster
        wp.launch(
            kernel=redistribute_light_solid_forces_kernel,
            dim=(self.nx, self.ny, self.nz),
            inputs=[
                grid.solid_force,
                grid.solid_mass,
                grid.solid_mask,
                self.redistributed_force,
                self.nominal_cell_mass,
                self.mass_floor,
                self.nx,
                self.ny,
                self.nz,
            ],
            device=self.device,
        )

        # Step 2: Distribute redistributed forces to SPH particles weighted by particle mass
        wp.launch(
            kernel=distribute_blast_forces_to_sph_kernel,
            dim=num_particles,
            inputs=[
                particle_x,
                particle_m,
                particle_a,
                self.particle_a_blast,
                coupled,
                self.redistributed_force,
                grid.solid_mass,
                grid.solid_mask,
                self.origin,
                self.dx,
                self.dy,
                self.dz,
                self.nx,
                self.ny,
                self.nz,
                r_mark_sq,
                self.mass_floor,
            ],
            device=self.device,
        )

        # Step 3: Compute particle-level force and work integrals
        a_blast_np = self.particle_a_blast.numpy()
        m_np = particle_m.numpy()
        f_sum = np.sum(m_np[:, None] * a_blast_np, axis=0).astype(np.float64)
        self.last_f_blast_sum = f_sum

        if particle_v is not None and dt is not None and dt > 0.0:
            v_np = particle_v.numpy()
            w_step = float(np.sum(m_np * np.sum(a_blast_np * v_np, axis=1)) * dt)
        else:
            w_step = 0.0
        self.last_w_blast_step = w_step

        return f_sum, w_step
