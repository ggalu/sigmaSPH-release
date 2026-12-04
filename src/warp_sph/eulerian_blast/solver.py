# -*- coding: utf-8 -*-
"""
EulerianBlastSolver: High-level 3D compressible Eulerian shock/blast solver in NVIDIA Warp.
Coordinates Cartesian grid state, 3D MUSCL / SSP-RK2 time marching, multi-material mixture thermodynamics,
JWL programmed detonation, conservative moving slip-wall FSI, and structured VTK snapshots.
"""
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import warp as wp

from .blast_grid import BlastGrid3D
from .blast_kernels import (
    compute_primitives_kernel,
    compute_flux_divergence_kernel,
    rk_update_kernel,
    compute_max_speed_kernel,
    conservative_cell_covering_kernel,
    count_uncovered_demands_kernel,
    conservative_cell_uncovering_kernel,
    apply_covering_uncovering_deltas_kernel,
)
from .vtk_writer import StructuredVtkWriter


# Calibrated JWL parameters for standard military explosives
JWL_PRESETS = {
    "PBX9404": {
        "rho0": 1840.0,        # kg/m^3
        "A": 852.4e9,          # Pa
        "B": 18.02e9,          # Pa
        "R1": 4.6,
        "R2": 1.3,
        "omega": 0.38,
        "D": 8800.0,           # m/s
        "E0": 10.2e9,          # J/m^3
        "p0_unreacted": 1.0e5, # Pa
        "c0_unreacted": 2500.0,# m/s
        "vmin": 0.1,
    },
    "TNT": {
        "rho0": 1630.0,
        "A": 371.2e9,
        "B": 3.23e9,
        "R1": 4.15,
        "R2": 0.95,
        "omega": 0.30,
        "D": 6930.0,
        "E0": 7.0e9,
        "p0_unreacted": 1.0e5,
        "c0_unreacted": 2000.0,
        "vmin": 0.1,
    },
    "COMPB": {
        "rho0": 1717.0,
        "A": 524.23e9,
        "B": 7.68e9,
        "R1": 4.2,
        "R2": 1.1,
        "omega": 0.34,
        "D": 7980.0,
        "E0": 8.5e9,
        "p0_unreacted": 1.0e5,
        "c0_unreacted": 2300.0,
        "vmin": 0.1,
    },
    "HE8701_MM_GPA_MS": {
        "rho0": 1.68e-06,       # kg/mm^3
        "A": 854.0,             # GPa
        "B": 6.2,               # GPa
        "R1": 4.6,
        "R2": 1.35,
        "omega": 0.38,
        "D": 8800.0,            # mm/ms = m/s
        "E0": 8.50,             # GPa = rho0 * e0
        "p0_unreacted": 1.01325e-4, # GPa (1 atm)
        "c0_unreacted": 2500.0, # mm/ms
        "vmin": 0.1,
    },
    "PBX9404_MM_GPA_MS": {
        "rho0": 1.84e-06,       # kg/mm^3
        "A": 852.4,             # GPa
        "B": 18.02,             # GPa
        "R1": 4.6,
        "R2": 1.3,
        "omega": 0.38,
        "D": 8800.0,            # mm/ms = m/s
        "E0": 10.2,             # GPa = rho0 * e0;  e0 = E0/rho0 = 5.5435e6 mm^2/ms^2,
                                # the e0 of the SPH-route cylinder deck to the digit.
                                # Its sqrt(2 e0) is 3330 mm/ms; tools/gurney_check.py
                                # compares against the published Gurney velocity, the
                                # 13 % lower 2900 mm/ms
        "p0_unreacted": 1.01325e-4, # GPa (1 atm)
        "c0_unreacted": 2500.0, # mm/ms
        "vmin": 0.1,
    },
}


@wp.kernel
def scale_vector_field_kernel(field: wp.array3d(dtype=wp.vec3), factor: float):
    i, j, k = wp.tid()
    field[i, j, k] = field[i, j, k] * factor


class EulerianBlastSolver:
    """
    3D compressible blast solver driving explosive shock waves on a Cartesian grid.
    """

    def __init__(
        self,
        nx: int = 100,
        ny: int = 100,
        nz: int = 100,
        dx: float = 0.01,
        dy: Optional[float] = None,
        dz: Optional[float] = None,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        gamma_air: float = 1.4,
        rho_air: float = 1.225,
        p_air: float = 101325.0,
        explosive_preset: str = "PBX9404",
        det_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        det_time: float = 0.0,
        cfl: float = 0.35,
        device: Union[str, object] = "cuda:0",
        output_dir: Optional[Union[str, Path]] = None,
        boundary_conditions: Optional[Dict[str, str]] = None,
        gas_face_consistency: bool = False,
        gas_face_consistency_headroom_gate: Optional[float] = None,
    ):
        wp.init()
        self.device = wp.get_device(device)
        self.grid = BlastGrid3D(nx, ny, nz, dx, dy, dz, origin, device=self.device)

        self.gamma_air = float(gamma_air)
        self.rho_air = float(rho_air)
        self.p_air = float(p_air)
        self.cfl = float(cfl)

        # Dimensionless / relative floors scaled to reference state
        self.rho_floor = 1.0e-5 * self.rho_air
        self.p_floor = 1.0e-5 * self.p_air
        self.e_floor = self.p_floor / ((self.gamma_air - 1.0) * self.rho_air)
        self.E_floor = self.rho_floor * self.e_floor

        c_air = (self.gamma_air * self.p_air / self.rho_air) ** 0.5
        self.eps_denom = 1.0e-6 * self.rho_air * c_air

        # Domain boundary conditions (0 = transmissive, 1 = reflective)
        bc_map = {
            "transmissive": 0, "outflow": 0, "open": 0, "none": 0,
            "reflective": 1, "symmetry": 1, "wall": 1, "slip": 1,
        }
        bcs = boundary_conditions or {}
        self.bc_x_min = bc_map.get(str(bcs.get("x_min", "transmissive")).lower(), 0)
        self.bc_x_max = bc_map.get(str(bcs.get("x_max", "transmissive")).lower(), 0)
        self.bc_y_min = bc_map.get(str(bcs.get("y_min", "transmissive")).lower(), 0)
        self.bc_y_max = bc_map.get(str(bcs.get("y_max", "transmissive")).lower(), 0)
        self.bc_z_min = bc_map.get(str(bcs.get("z_min", "transmissive")).lower(), 0)
        self.bc_z_max = bc_map.get(str(bcs.get("z_max", "transmissive")).lower(), 0)

        self.time = 0.0
        self.step_count = 0
        self.frame_count = 0

        # Load explosive parameters with strict validation
        if explosive_preset in JWL_PRESETS:
            self.he_params = dict(JWL_PRESETS[explosive_preset])
        else:
            raise ValueError(
                f"EulerianBlastSolver: unknown explosive preset '{explosive_preset}'. "
                f"Available presets: {list(JWL_PRESETS.keys())}"
            )

        # Physical stagnation energy ceiling to prevent low-density contact overheating
        e_he_det = float(self.he_params.get("E0", 8.5)) / max(float(self.he_params.get("rho0", 1.8e-6)), 1e-12)
        det_vel = float(self.he_params.get("D", 8800.0))
        e_shock_max = 2.5 * 2.0 / ((self.gamma_air + 1.0) ** 2) * (det_vel ** 2)
        self.e_max = float(max(5.0 * e_he_det, e_shock_max, 1000.0 * self.e_floor))
        self.max_wave_speed = float(3.0 * det_vel)

        # Gas-face kinetic-energy consistency limiter on the momentum part of the MUSCL-HLLC
        # gas faces (TODO item 77, remedy 1): default off. The headroom gate must not miss any
        # firing face: the limiter also needs the budgets of hot product-gas cells next to the
        # walls (their stage-start headroom reaches the CJ scale rho0 * e0 = E0 and above), so
        # the default sits two orders of magnitude above E0 plus the ambient-air internal
        # energy density; the corner test asserts gated_out == 0 at this default.
        self.gas_face_consistency = 1 if gas_face_consistency else 0
        if gas_face_consistency_headroom_gate is None:
            self.gas_face_headroom_gate = 100.0 * (float(self.he_params.get("E0", 0.0))
                                                   + self.p_air / (self.gamma_air - 1.0))
        else:
            self.gas_face_headroom_gate = float(gas_face_consistency_headroom_gate)

        self.det_pos = wp.vec3(float(det_pos[0]), float(det_pos[1]), float(det_pos[2]))
        self.det_time = float(det_time)
        self.burn_width = 2.5 * self.grid.dx

        # VTK snapshot writer
        self.vtk_writer = None
        if output_dir is not None:
            self.vtk_writer = StructuredVtkWriter(output_dir=output_dir, file_stem="blast")

        # Initialize background air state
        self.reset_to_ambient_air()

    def reset_to_ambient_air(self):
        """Initializes all grid cells with ambient quiescent air."""
        e_air = self.p_air / ((self.gamma_air - 1.0) * self.rho_air)
        E_air = self.rho_air * e_air

        shape = (self.grid.nx, self.grid.ny, self.grid.nz)
        h_rho = np.full(shape, self.rho_air, dtype=np.float32)
        h_E = np.full(shape, E_air, dtype=np.float32)
        h_zero = np.zeros(shape, dtype=np.float32)

        self.grid.rho.assign(h_rho)
        self.grid.rhou.assign(h_zero)
        self.grid.rhov.assign(h_zero)
        self.grid.rhow.assign(h_zero)
        self.grid.E.assign(h_E)
        self.grid.rho_phi.assign(h_zero)

        self.total_outflow_energy = 0.0
        self._update_primitives(self.time)

    def add_spherical_charge(
        self,
        center: Tuple[float, float, float],
        radius: float,
        preset: Optional[str] = None,
    ):
        """Places a spherical high explosive charge in the grid."""
        if preset is not None:
            if preset in JWL_PRESETS:
                self.he_params = dict(JWL_PRESETS[preset])
            else:
                raise ValueError(f"Unknown explosive preset '{preset}'. Available: {list(JWL_PRESETS.keys())}")

        cx, cy, cz = center
        r_charge = float(radius)

        h_rho = self.grid.rho.numpy()
        h_E = self.grid.E.numpy()
        h_rho_phi = self.grid.rho_phi.numpy()

        x0, y0, z0 = self.grid.origin
        dx, dy, dz = self.grid.dx, self.grid.dy, self.grid.dz

        x_coords = x0 + (np.arange(self.grid.nx) + 0.5) * dx
        y_coords = y0 + (np.arange(self.grid.ny) + 0.5) * dy
        z_coords = z0 + (np.arange(self.grid.nz) + 0.5) * dz

        X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing="ij")
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2)

        mask = dist <= r_charge

        rho_he = self.he_params["rho0"]
        e_he = self.he_params["E0"] / rho_he
        E_he = rho_he * e_he

        h_rho[mask] = rho_he
        h_E[mask] = E_he
        h_rho_phi[mask] = rho_he

        self.grid.rho.assign(h_rho)
        self.grid.E.assign(h_E)
        self.grid.rho_phi.assign(h_rho_phi)

        self.total_outflow_energy = 0.0
        self._update_primitives(self.time)

    def add_cylindrical_charge(
        self,
        x_range: Tuple[float, float],
        radius: float,
        preset: Optional[str] = None,
    ):
        """Places a cylindrical high explosive charge centered on the X axis."""
        if preset is not None:
            if preset in JWL_PRESETS:
                self.he_params = dict(JWL_PRESETS[preset])
            else:
                raise ValueError(f"Unknown explosive preset '{preset}'. Available: {list(JWL_PRESETS.keys())}")

        x_min, x_max = x_range
        r_charge = float(radius)

        h_rho = self.grid.rho.numpy()
        h_E = self.grid.E.numpy()
        h_rho_phi = self.grid.rho_phi.numpy()

        x0, y0, z0 = self.grid.origin
        dx, dy, dz = self.grid.dx, self.grid.dy, self.grid.dz

        x_coords = x0 + (np.arange(self.grid.nx) + 0.5) * dx
        y_coords = y0 + (np.arange(self.grid.ny) + 0.5) * dy
        z_coords = z0 + (np.arange(self.grid.nz) + 0.5) * dz

        X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing="ij")
        r_dist = np.sqrt(Y ** 2 + Z ** 2)

        mask = (X >= x_min) & (X <= x_max) & (r_dist <= r_charge)

        rho_he = self.he_params["rho0"]
        e_he = self.he_params["E0"] / rho_he
        E_he = rho_he * e_he

        h_rho[mask] = rho_he
        h_E[mask] = E_he
        h_rho_phi[mask] = rho_he

        self.grid.rho.assign(h_rho)
        self.grid.E.assign(h_E)
        self.grid.rho_phi.assign(h_rho_phi)

        self._update_primitives(self.time)

    def _update_primitives(self, current_time: float):
        """Launches primitives calculation kernel on the GPU."""
        wp.launch(
            kernel=compute_primitives_kernel,
            dim=(self.grid.nx, self.grid.ny, self.grid.nz),
            inputs=[
                self.grid.rho,
                self.grid.rhou,
                self.grid.rhov,
                self.grid.rhow,
                self.grid.E,
                self.grid.rho_phi,
                self.grid.u,
                self.grid.v,
                self.grid.w,
                self.grid.p,
                self.grid.e_int,
                self.grid.c_sound,
                self.grid.burn_fraction,
                self.grid.phi_he,
                self.grid.solid_mask,
                self.grid.solid_vel,
                self.rho_air,
                self.p_air,
                self.rho_floor,
                self.p_floor,
                self.e_floor,
                self.e_max,
                self.grid.origin_vec,
                self.grid.dx,
                self.grid.dy,
                self.grid.dz,
                float(current_time),
                self.det_pos,
                self.det_time,
                float(self.he_params["D"]),
                self.burn_width,
                float(self.he_params["rho0"]),
                float(self.he_params["A"]),
                float(self.he_params["B"]),
                float(self.he_params["R1"]),
                float(self.he_params["R2"]),
                float(self.he_params["omega"]),
                float(self.he_params["vmin"]),
                float(self.he_params["p0_unreacted"]),
                float(self.he_params["c0_unreacted"]),
                self.gamma_air,
                self.grid.clamp_stats,
            ],
            device=self.device,
        )

    def get_clamp_stats(self) -> Tuple[int, float, int, int, int, float]:
        """Returns (count_lower, energy_lower, count_upper, count_vel, limiter_events, limiter_energy).
        energy_lower is an energy density summed over cells (multiply by the cell volume);
        limiter_energy is already an energy."""
        stats = self.grid.clamp_stats.numpy()
        return int(stats[0]), float(stats[1]), int(stats[2]), int(stats[3]), int(stats[4]), float(stats[5])

    def reset_clamp_stats(self):
        """Resets clamp diagnostic counters."""
        self.grid.clamp_stats.zero_()

    def get_clamp_categories(self) -> dict:
        """Removed on 2026-11-03: the lower-clamp categories (clamp_stats entries 6..15) were
        unreachable in the present kernel and the momentum face split replaced them.
        Use get_clamp_face_split() (entries 60..70, get_clamp_stats() for the totals)."""
        raise NotImplementedError(
            "the clamp categories were retired on 2026-11-03 (TODO item 77, "
            "reports/blast_energy_face_split_2026-11-03.md section 2); use "
            "get_clamp_face_split() and get_clamp_stats()")

    def get_clamp_wall_detail(self) -> dict:
        """Removed on 2026-11-03: the wall_dense binnings (clamp_stats entries 16..45) were
        unreachable in the present kernel and the momentum face split replaced them.
        Use get_clamp_face_split() (entries 60..70, get_clamp_stats() for the totals)."""
        raise NotImplementedError(
            "the clamp wall detail was retired on 2026-11-03 (TODO item 77, "
            "reports/blast_energy_face_split_2026-11-03.md section 2); use "
            "get_clamp_face_split() and get_clamp_stats()")

    def get_clamp_face_split(self) -> dict:
        """Momentum face split of the lower-clamp events at cells with a solid face
        neighbour (the wall-adjacent events), from clamp_stats entries 60..70:
        {"wall_momentum": (3,) sum over events of beta*dt*res of the wall faces,
         "gas_momentum":    (3,) the same for the gas faces (total residual minus wall),
         "handover_momentum": (3,) sum of (1 - f) * m handed to the solid by the
                               momentum hand-over (all hand-over events, entry 66..68),
         "ke_change":  sum of the kinetic energy density change of the stage,
         "count":      number of wall-adjacent lower-clamp events}.
        The momenta are momentum densities summed over events and stages (multiply by
        the cell volume for an impulse); §4.6.2, runs/blast_energy_attribution_2026-11-03."""
        stats = self.grid.clamp_stats.numpy()
        return {
            "wall_momentum": tuple(float(v) for v in stats[60:63]),
            "gas_momentum": tuple(float(v) for v in stats[63:66]),
            "handover_momentum": tuple(float(v) for v in stats[66:69]),
            "ke_change": float(stats[70]),
            "count": int(stats[69]),
        }

    def get_face_consistency_stats(self) -> dict:
        """Gas-face kinetic-energy consistency limiter (TODO item 77, remedy 1) from
        clamp_stats entries 72..80:
        {"count":      faces whose momentum part was scaled, summed over both adjacent
                       cell threads and both RK stages,
         "max_one_minus": the largest fraction of one face's momentum input withheld,
         "withheld_momentum": (3,) the (1 - s) * beta * dt * F / dn momentum density the
                       limiter withheld, per axis,
         "withheld_kinetic":  the kinetic energy density that withheld momentum would
                       have added,
         "gated_out":  faces that would have been scaled but were rejected by the
                       headroom gate. This is the calibration guard for the gate: it
                       must stay 0, otherwise the gate misses limiter firings,
         "headroom_sum", "gated_firings": the mean stage-start headroom of the accepted
                       firings is their quotient.
        Requires the limiter enabled (BlastSolver.faceConsistency.enabled)."""
        stats = self.grid.clamp_stats.numpy()
        max_one_minus = float(stats[80])
        return {
            "count": int(stats[72]),
            "max_one_minus": max_one_minus,
            "withheld_momentum": tuple(float(v) for v in stats[73:76]),
            "withheld_kinetic": float(stats[76]),
            "gated_out": int(stats[77]),
            "headroom_sum": float(stats[78]),
            "gated_firings": int(stats[79]),
        }

    def compute_timestep(self) -> float:
        """Computes stable acoustic CFL time step across the grid."""
        self.grid.max_signal_speed.fill_(0.0)
        wp.launch(
            kernel=compute_max_speed_kernel,
            dim=(self.grid.nx, self.grid.ny, self.grid.nz),
            inputs=[
                self.grid.u,
                self.grid.v,
                self.grid.w,
                self.grid.c_sound,
                self.grid.solid_mask,
                self.grid.dx,
                self.grid.dy,
                self.grid.dz,
                self.max_wave_speed,
                self.grid.max_signal_speed,
            ],
            device=self.device,
        )
        max_speed = float(self.grid.max_signal_speed.numpy()[0])
        if max_speed <= 1.0e-6:
            max_speed = (self.p_air / self.rho_air) ** 0.5 / min(self.grid.dx, self.grid.dy, self.grid.dz)
        dt = self.cfl / max_speed
        return dt

    def step(self, dt: Optional[float] = None) -> float:
        """
        Executes one full SSP-RK2 time integration step with 3D MUSCL reconstruction
        and conservative slip-wall boundary force accumulation.
        """
        if dt is None:
            dt = self.compute_timestep()

        dim = (self.grid.nx, self.grid.ny, self.grid.nz)

        # 0. Strictly conservative cell covering and uncovering redistribution
        self.grid.delta_rho.zero_()
        self.grid.delta_rhou.zero_()
        self.grid.delta_rhov.zero_()
        self.grid.delta_rhow.zero_()
        self.grid.delta_E.zero_()
        self.grid.delta_rho_phi.zero_()
        self.grid.donor_count.zero_()
        self.grid.uncovered_donors.zero_()

        # Step 0a: Covered fluid cells displace their state into fluid neighbors
        wp.launch(
            kernel=conservative_cell_covering_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.rhou,
                self.grid.rhov,
                self.grid.rhow,
                self.grid.E,
                self.grid.rho_phi,
                self.grid.solid_mask,
                self.grid.solid_mask_prev,
                self.grid.delta_rho,
                self.grid.delta_rhou,
                self.grid.delta_rhov,
                self.grid.delta_rhow,
                self.grid.delta_E,
                self.grid.delta_rho_phi,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
            ],
            device=self.device,
        )

        # Step 0b: Newly uncovered cells register demand with active fluid neighbors
        wp.launch(
            kernel=count_uncovered_demands_kernel,
            dim=dim,
            inputs=[
                self.grid.solid_mask,
                self.grid.solid_mask_prev,
                self.grid.donor_count,
                self.grid.uncovered_donors,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
            ],
            device=self.device,
        )

        # Step 0c: Active fluid neighbors donate equal shares to newly uncovered neighbors
        wp.launch(
            kernel=conservative_cell_uncovering_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.rhou,
                self.grid.rhov,
                self.grid.rhow,
                self.grid.E,
                self.grid.rho_phi,
                self.grid.solid_mask,
                self.grid.solid_mask_prev,
                self.grid.donor_count,
                self.grid.uncovered_donors,
                self.grid.delta_rho,
                self.grid.delta_rhou,
                self.grid.delta_rhov,
                self.grid.delta_rhow,
                self.grid.delta_E,
                self.grid.delta_rho_phi,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
            ],
            device=self.device,
        )

        # Step 0d: Apply accumulated deltas conserving mass, momentum, and energy
        wp.launch(
            kernel=apply_covering_uncovering_deltas_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.rhou,
                self.grid.rhov,
                self.grid.rhow,
                self.grid.E,
                self.grid.rho_phi,
                self.grid.delta_rho,
                self.grid.delta_rhou,
                self.grid.delta_rhov,
                self.grid.delta_rhow,
                self.grid.delta_E,
                self.grid.delta_rho_phi,
                self.grid.solid_mask,
                self.grid.solid_mask_prev,
                self.rho_air,
                self.p_air,
                self.gamma_air,
                self.rho_floor,
            ],
            device=self.device,
        )

        # Recompute primitive variables after covering/uncovering exchange
        self._update_primitives(self.time)

        # Clear accumulated solid forces and boundary outflow power for this time step
        self.grid.solid_force.zero_()
        self.grid.outflow_power.zero_()

        # Save U^n to U_0
        wp.copy(dest=self.grid.rho_0, src=self.grid.rho)
        wp.copy(dest=self.grid.rhou_0, src=self.grid.rhou)
        wp.copy(dest=self.grid.rhov_0, src=self.grid.rhov)
        wp.copy(dest=self.grid.rhow_0, src=self.grid.rhow)
        wp.copy(dest=self.grid.E_0, src=self.grid.E)
        wp.copy(dest=self.grid.rho_phi_0, src=self.grid.rho_phi)

        # ------------------------------------------------------------------- #
        # Stage 1: Evaluate R(U^n), U^(1) = U^n + dt * R(U^n)
        # ------------------------------------------------------------------- #
        wp.launch(
            kernel=compute_flux_divergence_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.u,
                self.grid.v,
                self.grid.w,
                self.grid.p,
                self.grid.e_int,
                self.grid.c_sound,
                self.grid.phi_he,
                self.grid.solid_mask,
                self.grid.solid_vel,
                self.grid.solid_force,
                self.grid.res_rho,
                self.grid.res_rhou,
                self.grid.res_rhov,
                self.grid.res_rhow,
                self.grid.res_E,
                self.grid.res_E_wall,
                self.grid.res_rhou_wall,
                self.grid.res_rhov_wall,
                self.grid.res_rhow_wall,
                self.grid.res_rho_phi,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
                self.grid.dx,
                self.grid.dy,
                self.grid.dz,
                self.p_air,
                self.rho_floor,
                self.p_floor,
                self.eps_denom,
                self.gamma_air,
                float(self.he_params["rho0"]),
                float(self.he_params["A"]),
                float(self.he_params["B"]),
                float(self.he_params["R1"]),
                float(self.he_params["R2"]),
                float(self.he_params["omega"]),
                float(self.he_params["vmin"]),
                float(self.he_params["D"]),
                self.grid.burn_fraction,
                float(self.he_params.get("p0_unreacted", self.p_air)),
                float(self.he_params.get("e0_unreacted", 0.0)),
                self.bc_x_min,
                self.bc_x_max,
                self.bc_y_min,
                self.bc_y_max,
                self.bc_z_min,
                self.bc_z_max,
                dt,
                self.e_floor,
                1.0,
                self.gas_face_consistency,
                self.gas_face_headroom_gate,
                self.grid.outflow_power,
                self.grid.clamp_stats,
            ],
            device=self.device,
        )

        wp.launch(
            kernel=rk_update_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.rhou,
                self.grid.rhov,
                self.grid.rhow,
                self.grid.E,
                self.grid.rho_phi,
                self.grid.rho_0,
                self.grid.rhou_0,
                self.grid.rhov_0,
                self.grid.rhow_0,
                self.grid.E_0,
                self.grid.rho_phi_0,
                self.grid.res_rho,
                self.grid.res_rhou,
                self.grid.res_rhov,
                self.grid.res_rhow,
                self.grid.res_E,
                self.grid.res_E_wall,
                self.grid.res_rhou_wall,
                self.grid.res_rhov_wall,
                self.grid.res_rhow_wall,
                self.grid.res_rho_phi,
                dt,
                0.0,
                1.0,
                self.rho_floor,
                self.e_floor,
                self.e_max,
                float(self.he_params["D"]),
                self.grid.clamp_stats,
                self.grid.solid_mask,
                self.grid.solid_mask_prev,
                self.grid.solid_vel,
                float(self.he_params["rho0"]),
                float(self.he_params["omega"]),
                self.grid.p,
                self.grid.e_int,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
                self.grid.solid_force,
                self.grid.dx,
                self.grid.dy,
                self.grid.dz,
                1.0,
            ],
            device=self.device,
        )

        # Update primitives for stage 2
        self._update_primitives(self.time + dt)

        # ------------------------------------------------------------------- #
        # Stage 2: Evaluate R(U^(1)), U^(n+1) = 0.5 * U^n + 0.5 * (U^(1) + dt * R(U^(1)))
        # ------------------------------------------------------------------- #
        wp.launch(
            kernel=compute_flux_divergence_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.u,
                self.grid.v,
                self.grid.w,
                self.grid.p,
                self.grid.e_int,
                self.grid.c_sound,
                self.grid.phi_he,
                self.grid.solid_mask,
                self.grid.solid_vel,
                self.grid.solid_force,
                self.grid.res_rho,
                self.grid.res_rhou,
                self.grid.res_rhov,
                self.grid.res_rhow,
                self.grid.res_E,
                self.grid.res_E_wall,
                self.grid.res_rhou_wall,
                self.grid.res_rhov_wall,
                self.grid.res_rhow_wall,
                self.grid.res_rho_phi,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
                self.grid.dx,
                self.grid.dy,
                self.grid.dz,
                self.p_air,
                self.rho_floor,
                self.p_floor,
                self.eps_denom,
                self.gamma_air,
                float(self.he_params["rho0"]),
                float(self.he_params["A"]),
                float(self.he_params["B"]),
                float(self.he_params["R1"]),
                float(self.he_params["R2"]),
                float(self.he_params["omega"]),
                float(self.he_params["vmin"]),
                float(self.he_params["D"]),
                self.grid.burn_fraction,
                float(self.he_params.get("p0_unreacted", self.p_air)),
                float(self.he_params.get("e0_unreacted", 0.0)),
                self.bc_x_min,
                self.bc_x_max,
                self.bc_y_min,
                self.bc_y_max,
                self.bc_z_min,
                self.bc_z_max,
                dt,
                self.e_floor,
                0.5,
                self.gas_face_consistency,
                self.gas_face_headroom_gate,
                self.grid.outflow_power,
                self.grid.clamp_stats,
            ],
            device=self.device,
        )

        wp.launch(
            kernel=rk_update_kernel,
            dim=dim,
            inputs=[
                self.grid.rho,
                self.grid.rhou,
                self.grid.rhov,
                self.grid.rhow,
                self.grid.E,
                self.grid.rho_phi,
                self.grid.rho_0,
                self.grid.rhou_0,
                self.grid.rhov_0,
                self.grid.rhow_0,
                self.grid.E_0,
                self.grid.rho_phi_0,
                self.grid.res_rho,
                self.grid.res_rhou,
                self.grid.res_rhov,
                self.grid.res_rhow,
                self.grid.res_E,
                self.grid.res_E_wall,
                self.grid.res_rhou_wall,
                self.grid.res_rhov_wall,
                self.grid.res_rhow_wall,
                self.grid.res_rho_phi,
                dt,
                0.5,
                0.5,
                self.rho_floor,
                self.e_floor,
                self.e_max,
                float(self.he_params["D"]),
                self.grid.clamp_stats,
                self.grid.solid_mask,
                self.grid.solid_mask_prev,
                self.grid.solid_vel,
                float(self.he_params["rho0"]),
                float(self.he_params["omega"]),
                self.grid.p,
                self.grid.e_int,
                self.grid.nx,
                self.grid.ny,
                self.grid.nz,
                self.grid.solid_force,
                self.grid.dx,
                self.grid.dy,
                self.grid.dz,
                2.0,
            ],
            device=self.device,
        )

        # Time-average the two-stage accumulated solid forces (0.5 * (F_stage1 + F_stage2))
        wp.launch(
            kernel=scale_vector_field_kernel,
            dim=dim,
            inputs=[self.grid.solid_force, 0.5],
            device=self.device,
        )

        # Accumulate boundary outflow energy (time-averaged across the two stages)
        self.total_outflow_energy += 0.5 * float(self.grid.outflow_power.numpy()[0]) * dt

        self.time += dt
        self.step_count += 1
        self._update_primitives(self.time)

        return dt

    def write_snapshot(self) -> Path:
        """Writes current grid state to a structured VTK ImageData (.vti) snapshot."""
        if self.vtk_writer is None:
            raise RuntimeError("StructuredVtkWriter not configured (output_dir was None).")

        # Pull arrays to host
        h_rho = self.grid.rho.numpy()
        h_p = self.grid.p.numpy()
        h_u = self.grid.u.numpy()
        h_v = self.grid.v.numpy()
        h_w = self.grid.w.numpy()
        h_phi = self.grid.phi_he.numpy()
        h_burn = self.grid.burn_fraction.numpy()
        h_solid = self.grid.solid_mask.numpy().astype(np.int32)

        scalars = {
            "density": h_rho,
            "pressure": h_p,
            "phi_he": h_phi,
            "burn_fraction": h_burn,
            "solid_mask": h_solid,
        }
        vectors = {
            "velocity": (h_u, h_v, h_w),
        }

        vti_path = self.vtk_writer.write_frame(
            frame_idx=self.frame_count,
            sim_time=self.time,
            nx=self.grid.nx,
            ny=self.grid.ny,
            nz=self.grid.nz,
            origin=self.grid.origin,
            spacing=(self.grid.dx, self.grid.dy, self.grid.dz),
            scalars=scalars,
            vectors=vectors,
        )
        self.frame_count += 1
        return vti_path
