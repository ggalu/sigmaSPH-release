# -*- coding: utf-8 -*-
"""
Cartesian grid data structure and GPU memory allocation for the 3D Eulerian blast solver.
"""
from dataclasses import dataclass
from typing import Tuple, Union
import numpy as np
import warp as wp


@dataclass
class BlastGrid3D:
    """
    3D Cartesian grid container allocating device arrays for compressible Euler variables.
    """
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float
    origin: Tuple[float, float, float]
    device: object

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        dx: float,
        dy: float = None,
        dz: float = None,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        device: Union[str, object] = "cuda:0",
    ):
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.dx = float(dx)
        self.dy = float(dy if dy is not None else dx)
        self.dz = float(dz if dz is not None else dx)
        self.origin = (float(origin[0]), float(origin[1]), float(origin[2]))
        self.origin_vec = wp.vec3(self.origin[0], self.origin[1], self.origin[2])
        self.device = wp.get_device(device)

        shape = (self.nx, self.ny, self.nz)

        # 1. Conserved variables U: [rho, rho*u, rho*v, rho*w, E, rho*phi]
        self.rho = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rhou = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rhov = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rhow = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.E = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rho_phi = wp.zeros(shape=shape, dtype=float, device=self.device)

        # Intermediate stage buffers for SSP-Runge-Kutta time marching
        self.rho_0 = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rhou_0 = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rhov_0 = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rhow_0 = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.E_0 = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.rho_phi_0 = wp.zeros(shape=shape, dtype=float, device=self.device)

        # Flux residuals (R = - div F)
        self.res_rho = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_rhou = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_rhov = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_rhow = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_E = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_E_wall = wp.zeros(shape=shape, dtype=float, device=self.device)
        # Wall-face part of the momentum residuals (diagnostic face split, §4.6.2)
        self.res_rhou_wall = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_rhov_wall = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_rhow_wall = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.res_rho_phi = wp.zeros(shape=shape, dtype=float, device=self.device)

        # 2. Primitive variables & physical diagnostics W
        self.u = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.v = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.w = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.p = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.e_int = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.c_sound = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.burn_fraction = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.phi_he = wp.zeros(shape=shape, dtype=float, device=self.device)

        # 3. Immersed boundary solid obstacle variables for two-way FSI
        self.solid_mask = wp.zeros(shape=shape, dtype=wp.int8, device=self.device)
        self.solid_mask_prev = wp.zeros(shape=shape, dtype=wp.int8, device=self.device)
        self.solid_vel = wp.zeros(shape=shape, dtype=wp.vec3, device=self.device)
        self.solid_mass = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.solid_force = wp.zeros(shape=shape, dtype=wp.vec3, device=self.device)

        # 4. Conservative cell covering / uncovering redistribution work buffers
        self.delta_rho = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.delta_rhou = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.delta_rhov = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.delta_rhow = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.delta_E = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.delta_rho_phi = wp.zeros(shape=shape, dtype=float, device=self.device)
        self.donor_count = wp.zeros(shape=shape, dtype=wp.int32, device=self.device)
        self.uncovered_donors = wp.zeros(shape=shape, dtype=wp.int32, device=self.device)

        # Reduction scalar holders for acoustic CFL time-step calculation
        self.max_signal_speed = wp.zeros(shape=1, dtype=float, device=self.device)

        # Diagnostic clamp statistics: [count_lower, energy_lower, count_upper, count_vel, limiter_events, limiter_energy,
        # (entries 0-5; 0-3 are booked by the Runge-Kutta stage only, the primitive update has its own 81-84);
        # entries 6-45 held the lower-clamp categories and the wall_dense binnings, retired
        # 2026-11-03 as unreachable and superseded by the face split (reports/TODO.md item 77);
        # then the momentum hand-over (count, removed kinetic energy density) for wall cells whose
        # deficit is cleared by reducing the momentum density instead of adding energy,
        # then the residual hand-over clamps split into three categories (count, energy) each:
        # total energy already below the internal-energy floor (c < 0), fallback f = b/2a with no
        # root (c >= 0, discriminant < 0), and root found but still clamped (c >= 0, discriminant >= 0),
        # then the no-root diagnostic (energy through wall faces, energy through gas faces,
        # kinetic-energy change of the stage, internal-energy headroom at the stage start,
        # wall-outflow-exceeds-headroom count, kinetic-gain-exceeds-headroom count,
        # then the momentum face split at wall-adjacent lower-clamp events (momentum density
        # in-flux of the stage through wall faces x/y/z, through gas faces x/y/z, event count,
        # kinetic-energy density change of the stage; the momentum handed to the solid by the
        # hand-over x/y/z is at 66-68),
        # then the gas-face kinetic-energy consistency limiter (event count, withheld momentum
        # density x/y/z, withheld kinetic-energy density, firings gated out by the headroom
        # gate, sum of the fired headrooms, gated self count; entries 72-79, plus entry 80,
        # the largest fraction (1 - s) of one face's momentum input withheld by the limiter),
        # then the primitive-update clamps (lower count, lower energy density, upper count,
        # velocity clamp count; entries 81-84)]
        self.clamp_stats = wp.zeros(shape=96, dtype=float, device=self.device)

        # Transmissive boundary outflow power buffer
        self.outflow_power = wp.zeros(shape=1, dtype=float, device=self.device)

    @property
    def total_cells(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def bounds_min(self) -> Tuple[float, float, float]:
        return self.origin

    @property
    def bounds_max(self) -> Tuple[float, float, float]:
        return (
            self.origin[0] + self.nx * self.dx,
            self.origin[1] + self.ny * self.dy,
            self.origin[2] + self.nz * self.dz,
        )
