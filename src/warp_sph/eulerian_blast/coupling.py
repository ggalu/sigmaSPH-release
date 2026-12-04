# -*- coding: utf-8 -*-
"""
BlastCoupling: the coupling between the SPH solid step and the 3D Eulerian blast CFD solver.

A deck with the "BlastSolver" card and "enabled": true builds this object in
WarpSPHSolver._init_blast_solver; without the card the eulerian_blast package is never
imported.  The class holds the EulerianBlastSolver and the SPHBlastCoupler, reads the
grid, air, output, charge and boundary-condition cards, builds the per-particle
"coupled" mask from BlastSolver.coupling.materials, rasterises the initial solid state,
and advances the CFD step and the FSI force transfer inside every SPH step.  The SPH
code touches it through three calls only: compute_timestep (the CFD time-step limit),
advance (rasterise, CFD step, blast forces onto the particles) and book (the impulse and
work the blast forces put on the solids).
"""
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import warp as wp

from ..solver import DeckRefusedError          # warp_sph/solver.py, the deck refusal type
from .fsi_coupler import SPHBlastCoupler
from .solver import EulerianBlastSolver        # eulerian_blast/solver.py, the CFD driver


class BlastCoupling:
    """The CFD solver, the FSI coupler and their per-step advance, built from the
    "BlastSolver" deck card around a loaded WarpSPHSolver."""

    def __init__(self, sph, b_cfg):
        cfg = getattr(sph.scene_data, "raw_config", {}) or {}

        if sph.dim_mode != 0:
            raise DeckRefusedError("BlastSolver is only implemented for 3D simulations "
                                   "(planeStrain and axisymmetric are refused)")
        out_card = cfg.get("Output", {}) or {}
        if out_card.get("restart", False):
            raise DeckRefusedError("BlastSolver does not currently support restart files")
        # MeshBodies, ShellBodies and Constraints beside an enabled BlastSolver are
        # refused earlier, in WarpSPHSolver.__init__ (solver.py), before the mesh
        # and shell managers are built: the coupling rasterises and loads SPH
        # particles only (see tests/test_eulerian_blast.py,
        # test_blast_uncoupled_feature_refusal).

        grid_cfg = b_cfg.get("grid", {})
        if "cells" not in grid_cfg:
            raise ValueError("BlastSolver.grid must explicitly specify 'cells': [nx, ny, nz]")
        if "spacing" not in grid_cfg:
            raise ValueError("BlastSolver.grid must explicitly specify 'spacing': [dx, dy, dz]")
        origin = tuple(grid_cfg.get("origin", [0.0, 0.0, 0.0]))
        spacing = tuple(grid_cfg["spacing"])
        cells = tuple(grid_cfg["cells"])
        cfl = float(grid_cfg.get("cfl", 0.35))

        air_cfg = b_cfg.get("air", {})
        gamma_air = float(air_cfg.get("gamma", 1.4))
        rho_air = float(air_cfg.get("density", 1.225e-9))
        p_air = float(air_cfg.get("pressure", 1.01325e-4))

        out_cfg = b_cfg.get("output", {})
        output_dir = None
        self.vtk_interval = None
        if out_cfg.get("vtk", False):
            # every run starts inside its own run directory, so the VTK files go into a
            # plain directory of the current working directory
            output_dir = str(Path(out_cfg.get("outputDir", "cfd_blast")))
            self.vtk_interval = int(out_cfg.get("interval", 10))

        charge_cfg = b_cfg.get("charge", {})
        preset = charge_cfg.get("preset", "HE8701_MM_GPA_MS")
        det_pos = tuple(charge_cfg.get("detonationPosition", [0.0, 0.0, 0.0]))
        det_time = float(charge_cfg.get("detonationTime", 0.0))

        bcs = b_cfg.get("boundaryConditions", {})

        fc_cfg = b_cfg.get("faceConsistency", {}) or {}
        face_consistency = bool(fc_cfg.get("enabled", False))
        fc_gate = fc_cfg.get("headroomGate", None)

        self.solver = EulerianBlastSolver(
            nx=int(cells[0]),
            ny=int(cells[1]),
            nz=int(cells[2]),
            dx=float(spacing[0]),
            dy=float(spacing[1]),
            dz=float(spacing[2]),
            origin=origin,
            gamma_air=gamma_air,
            rho_air=rho_air,
            p_air=p_air,
            explosive_preset=preset,
            det_pos=det_pos,
            det_time=det_time,
            cfl=cfl,
            device=sph.device,
            output_dir=output_dir,
            boundary_conditions=bcs,
            gas_face_consistency=face_consistency,
            gas_face_consistency_headroom_gate=(None if fc_gate is None else float(fc_gate)),
        )

        charge_type = charge_cfg.get("type", "cylinder")
        if charge_type == "cylinder":
            x_range = tuple(charge_cfg.get("xRange", [0.0, 60.0]))
            radius = float(charge_cfg.get("radius", 36.0))
            self.solver.add_cylindrical_charge(x_range=x_range, radius=radius, preset=preset)
        elif charge_type == "sphere":
            center = tuple(charge_cfg.get("center", [0.0, 0.0, 0.0]))
            radius = float(charge_cfg.get("radius", 10.0))
            self.solver.add_spherical_charge(center=center, radius=radius, preset=preset)

        cell_vol = spacing[0] * spacing[1] * spacing[2]
        coupling_cfg = b_cfg.get("coupling", {}) or {}
        rho_solids = [float(m.get("density0", 1.0e-6))
                      for m in cfg.get("Materials", []) if "density0" in m]
        rho_solid_ref = min(rho_solids) if rho_solids else 7.83e-6
        nominal_cell_mass = float(float(coupling_cfg.get("referenceDensity", rho_solid_ref)) * cell_vol)
        det_vel = float(self.solver.he_params.get("D", 8800.0))

        self.coupler = SPHBlastCoupler(
            grid_origin=origin,
            grid_spacing=spacing,
            grid_dims=cells,
            device=sph.device,
            mass_floor=1.0e-5 * rho_air * cell_vol,
            nominal_cell_mass=nominal_cell_mass,
            v_max=1.5 * det_vel,
        )

        # BlastSolver.coupling.materials: the materials whose particles are drawn onto the
        # grid and receive the gas forces (default: all of the deck's Materials[]).  The
        # mask stays aligned with the particle order: _particle_arrays takes it into the
        # re-sort gather through sph.blast_coupled.
        self.coupled = self._build_coupled(sph, coupling_cfg.get("materials"))
        sph.blast_coupled = self.coupled

        self.last_f_sum = None
        self.last_w_step = 0.0
        self.w_blast = 0.0

        self.coupler.rasterize_solids(
            particle_x=sph.x,
            particle_v=sph.v,
            particle_m=sph.m,
            grid=self.solver.grid,
            sim_time=self.solver.time,
            coupled=self.coupled,
        )
        wp.copy(dest=self.solver.grid.solid_mask_prev, src=self.solver.grid.solid_mask)
        self.solver._update_primitives(self.solver.time)

        self.write_snapshot()
        print(f"warp_sph: coupled Eulerian blast CFD solver initialized "
              f"({cells[0]}x{cells[1]}x{cells[2]} cells, preset {preset})")

    def _build_coupled(self, sph, materials):
        """The per-particle int8 mask of the coupled materials, in the present particle
        order.  Without BlastSolver.coupling.materials every particle is coupled."""
        if materials is None:
            ones = np.ones(sph.num_particles, dtype=np.int8)
            return wp.array(ones, dtype=wp.int8, device=sph.device)
        names = [str(m.get("name", "")).lower() for m in
                 (getattr(sph.scene_data, "raw_config", {}) or {}).get("Materials", [])]
        unknown = [nm for nm in materials if str(nm).lower() not in names]
        if unknown:
            raise DeckRefusedError(
                "BlastSolver.coupling.materials names "
                + ", ".join(repr(nm) for nm in unknown)
                + "; the deck declares " + (", ".join(names) if names else "no materials"))
        ids = sorted(names.index(str(nm).lower()) for nm in materials)
        mat_np = np.asarray(sph.mat_ids.numpy(), dtype=np.int64)
        coupled_np = np.isin(mat_np, ids).astype(np.int8)
        return wp.array(coupled_np, dtype=wp.int8, device=sph.device)

    def compute_timestep(self) -> float:
        """The CFD acoustic time-step limit of the present grid state."""
        return self.solver.compute_timestep()

    def advance(self, sph, dt):
        """Rasterise the solids, step the CFD by dt, and add the blast forces to sph.a.
        Stores f_sum and w_step for book(sph, dt) of the same step."""
        self.coupler.rasterize_solids(
            particle_x=sph.x,
            particle_v=sph.v,
            particle_m=sph.m,
            grid=self.solver.grid,
            sim_time=sph.time,
            coupled=self.coupled,
        )
        self.solver.step(dt=dt)
        f_sum, w_step = self.coupler.apply_blast_forces(
            particle_x=sph.x,
            particle_m=sph.m,
            particle_a=sph.a,
            grid=self.solver.grid,
            particle_v=sph.v,
            dt=dt,
            coupled=self.coupled,
        )
        self.last_f_sum = f_sum
        self.last_w_step = w_step

    def book(self, sph, dt):
        """The impulse and work booking of the blast forces of the step just advanced."""
        if self.last_f_sum is not None:
            sph.impulse_ext += self.last_f_sum * dt
            self.w_blast += self.last_w_step

    def energy_terms(self):
        """(-W_blast, the four CFD rows) for WarpSPHSolver.energy_terms: the store value
        for "-W_blast work of explosive blast forces" and the ("CFD blast ...", value)
        instrument rows."""
        store_value = 0.0 - float(self.w_blast)
        vol_cell = self.solver.grid.dx * self.solver.grid.dy * self.solver.grid.dz
        fluid_mask = (self.solver.grid.solid_mask.numpy() == 0)
        e_cfd_gas = float(np.sum(self.solver.grid.E.numpy()[fluid_mask]) * vol_cell)
        e_cfd_outflow = float(self.solver.total_outflow_energy)
        w_cfd_metal = float(self.w_blast)
        instr = [("CFD blast gas total energy", e_cfd_gas),
                 ("CFD blast boundary outflow energy", e_cfd_outflow),
                 ("CFD blast work delivered to metal", w_cfd_metal),
                 ("CFD blast energy balance: E_gas + W_blast + E_outflow",
                  e_cfd_gas + w_cfd_metal + e_cfd_outflow)]
        return store_value, instr

    def write_snapshot(self):
        """One VTK frame of the grid, when the deck asked for VTK output."""
        if self.solver.vtk_writer is not None:
            self.solver.write_snapshot()

    def close(self):
        """The final VTK frame of the run, written when the solver closes its output."""
        if self.solver.vtk_writer is not None:
            self.solver.write_snapshot()
