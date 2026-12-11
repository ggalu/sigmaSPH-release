# -*- coding: utf-8 -*-
"""
WarpSPHSolver: the SPH solver in NVIDIA Warp, one step implementation (solid_step.SolidStep).

This module reads the deck's parameters, builds the mesh-contact and shell managers, refuses a
deck the step does not implement (DeckRefusedError) or a key it does not read (deck_check.py),
writes the NetCDF and deck output, and reports dump(), energy_terms() and the statistics.  The
step itself, with the particle state it reads, its specialised kernels and its driver, is the
class solid_step.SolidStep, which WarpSPHSolver inherits (CODE_DESCRIPTION 4.1).
"""
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np
import warp as wp

from .materials import (
    EOS_MIE_GRUNEISEN,
    EOS_HJC,
    EOS_JWL,
    EOS_LDF,
)
from .scene_loader import SceneData, load_json_scene
from .deck_check import DeckRefusedError  # noqa: F401  (re-exported)
from . import solid_step as ss
from .solid_step import NonFiniteStateError, ScalarHolder  # noqa: F401  (re-exported)


# The NetCDF fields of Output.rpicDiagnostics, in the order of kernel_math.correction_diag
RDIAG_FIELDS = ("corr_beta", "corr_lmin", "corr_kmin", "corr_kappaK", "corr_ratio",
                "corr_nn", "corr_omega", "corr_gnorm")


class WarpSPHSolver(ss.SolidStep):
    """The solver: reads the deck, builds the mesh and shell managers, refuses a deck the
    step does not implement, writes the output, and reports dump(), energy_terms() and the
    statistics.  The time step itself is solid_step.SolidStep, which this class inherits."""

    def __init__(
        self,
        scene: Union[str, Path, SceneData],
        device: str = "cuda:0",
        hash_grid_dim: Optional[int] = None,
        neighbour_list_only: bool = False,
    ):
        wp.init()
        # A deck whose smoothing length differs between particles is accepted only to build
        # the neighbour list (_build_neighbour_list), which is all of it that is implemented
        # (plans/PLAN_variable_smoothing_length_2026-10-20.md); the step then refuses to run.
        self.neighbour_list_only = bool(neighbour_list_only)
        self.device = wp.get_device(device)

        self.scene_name = Path(scene).name if isinstance(scene, (str, Path)) else "deck"
        if isinstance(scene, (str, Path)):
            self.scene_data: SceneData = load_json_scene(str(scene))
        elif isinstance(scene, SceneData):
            self.scene_data = scene
        else:
            raise TypeError(f"Expected scene as str, Path, or SceneData, got {type(scene)}")

        sd = self.scene_data

        # The Eulerian blast coupling rasterises SPH particles onto its grid and
        # loads the gas force back onto particles only (eulerian_blast/coupling.py).
        # A deck that carries bodies outside the particle arrays beside an enabled
        # BlastSolver is refused here, before any manager is built, because such a
        # body would run with a gas that neither feels it nor moves it, silently.
        _cfg = getattr(sd, "raw_config", {}) or {}
        _blast_cfg = _cfg.get("BlastSolver")
        if _blast_cfg and _blast_cfg.get("enabled", False):
            _conflicts = {
                "MeshBodies": "BlastSolver is not coupled to mesh bodies "
                              "(MeshBodies, any wallModel): the coupling loads and "
                              "rasterises SPH particles only, so a mesh body would "
                              "neither feel the gas nor move it",
                "ShellBodies": "BlastSolver is not coupled to shell bodies "
                               "(ShellBodies): the coupling loads and rasterises SPH "
                               "particles only, so shell nodes would neither feel "
                               "the gas nor move it",
                "Constraints": "BlastSolver has not been tested with displacement "
                               "constraints (Constraints): the gas force enters the "
                               "particle acceleration that the constraint grips then "
                               "project, and the bookkeeping of that combination is "
                               "unverified",
            }
            for _card, _message in _conflicts.items():
                if _cfg.get(_card):
                    raise DeckRefusedError(_message)

        self.num_particles = sd.num_particles
        self.dim_mode = sd.dim_mode
        self.h = float(sd.h)
        self.dx0 = float(sd.dx0)
        self.c0 = float(sd.c0)
        self.rho0 = float(sd.density0)
        self.gamma_eos = float(sd.gamma_eos)
        self.viscosity = float(sd.viscosity)
        self.cfl = float(sd.cfl)
        self.delta_sph = float(sd.delta_sph)
        self.allow_negative_pressure = bool(sd.allow_negative_pressure)
        self.axi_r_min = float(sd.axi_r_min)
        self.z_layer = float(sd.z_layer)
        self.sym_y = bool(sd.sym_y)
        self.sym_z = bool(sd.sym_z)
        self.l_eig_tol = 1.0e-4

        # Hourglass & Viscosities
        self.hourglass_alpha = float(sd.hourglass_alpha)
        self.hg_sts_mode = sd.hg_sts_mode
        self.hg_sts_stages = sd.hg_sts_stages
        self.hg_subcycle = bool(self.hg_sts_mode == "subcycle")
        self.axi_conservative_x = bool(sd.axi_conservative_x)
        self.axi_conservative_r = bool(sd.axi_conservative_r)
        self.axi_image_radius = sd.axi_image_radius
        self.hg_current_stages = 1
        self.viscous_energy = 0.0
        self.viscous_work = 0.0
        self.hourglass_energy = 0.0
        self.bulk_q = float(sd.bulk_q)
        self.av_alpha = float(sd.av_alpha)
        self.av_beta = float(sd.av_beta)
        self.av_eps = float(sd.av_eps)

        # Erosion
        self.erosion_mode = sd.erosion_mode
        self.erosion_min_v = float(sd.erosion_min_v)
        self.erosion_max_v = float(sd.erosion_max_v)


        # PST parameters
        self.pst_enabled = bool(sd.pst_enabled)
        self.pst_r = float(sd.pst_r)
        self.pst_n = int(sd.pst_n)
        self.pst_max_shift = float(sd.pst_max_shift)
        self.pst_lambda_lo = float(sd.pst_lambda_lo)
        self.pst_lambda_hi = float(sd.pst_lambda_hi)
        self.pst_ale_momentum = bool(sd.pst_ale_momentum)

        # Boundary conditions
        self.boundary_type = sd.boundary_type
        self.domain_start = wp.vec3(
            float(sd.domain_start[0]),
            float(sd.domain_start[1]),
            float(sd.domain_start[2]),
        )
        self.domain_end = wp.vec3(
            float(sd.domain_end[0]),
            float(sd.domain_end[1]),
            float(sd.domain_end[2]),
        )
        self.gravity = wp.vec3(
            float(sd.gravity[0]),
            float(sd.gravity[1]),
            float(sd.gravity[2]),
        )
        self.ramp_time = float(sd.ramp_time)

        # Check if solid physics are active
        # A hypoElastic deck is a solid deck even when its only material has no strength
        # (dambreak2d_solid_tait): Taichi chooses the solver by Solver.type, not by material.
        self.has_solids = (str(sd.solver_type) == "hypoElastic"
                           or any(m.is_solid or m.eos_type in (EOS_MIE_GRUNEISEN, EOS_HJC, EOS_JWL,
                                                               EOS_LDF)
                                  for m in sd.materials))
        # A deltaPlusSPH deck runs with the conventions of Taichi's DSPH solver
        # (SolidStep._init_step, CODE_DESCRIPTION 4.1).
        self.is_dsph = str(sd.solver_type) == "deltaPlusSPH"

        # Time parameters
        self.duration = float(sd.duration)
        self.max_steps = int(sd.max_steps)
        if sd.step_size is not None and sd.step_size > 0.0:
            dt0 = float(sd.step_size)
        else:
            dt0 = self.cfl * self.h / self.c0
        self.dt = dt0
        self.dt_max = dt0
        self.dt_cfl = dt0
        self.time = 0.0
        self.step_count = 0
        self.mesh_contact_mgr = None
        self.shell_mgr = None

        # Mesh Bodies & Boundary Contact
        from .mesh_contact import MeshContactManager
        self.mesh_contact_mgr = MeshContactManager(self.scene_data, self.device)

        # Shell Bodies & FEM Structural Dynamics
        from .fem import ShellManager
        self.shell_mgr = ShellManager(self.scene_data, self.device)
        if self.shell_mgr.has_bodies:
            dt_shell0 = self.shell_mgr.compute_dt_shell(self.cfl)
            self.dt = min(self.dt, dt_shell0)
            self.dt_max = min(self.dt_max, dt_shell0)

        # The one step implementation (solid_step.SolidStep).  A deck with a feature it does
        # not implement is refused here, with the list (CODE_DESCRIPTION 4.1).
        reasons = self._unsupported_reasons()
        if reasons:
            raise DeckRefusedError(f"{self.scene_name}: the solver does not implement "
                                   + "; ".join(reasons))
        self._check_deck("solid")
        self._init_state(hash_grid_dim)
        self._init_step()
        self.blast = None
        self._init_blast_solver()

        # A weakly compressible fluid needs a sound speed well above the flow speed: at
        # Mach 0.1 the density varies by about 1%, at 0.5 and above the Tait pressure
        # (exponent 7) runs away on a shock (sphere_water_impact_3d at 75 mm/ms with
        # c0 = 100 mm/ms diverged within 0.5 ms).  The initial speed is only a lower bound
        # of the impact speed, which is why the limit asked for here is 0.2.  The Riemann
        # solver resolves the shock itself, so the warning is not given with it.
        v_start = float(np.max(np.linalg.norm(self.v.numpy(), axis=1))) if self.num_particles else 0.0
        if self.c0 > 0.0 and v_start > 0.2 * self.c0 and not self.riemann_solver:
            print(f"warp_sph: WARNING: initial particle speed {v_start:.4g} is {v_start / self.c0:.2f} of "
                  f"the sound speed c0 = {self.c0:.4g}; a weakly compressible fluid wants at most "
                  f"about 0.1-0.2, and a shock may run away.  Raise c0 or add artificial viscosity.")

    def _init_blast_solver(self):
        """Build the CFD coupling (eulerian_blast/coupling.py, BlastCoupling) when the deck
        carries an enabled BlastSolver card; self.blast stays None without it, so a deck
        without the card never imports eulerian_blast."""
        cfg = getattr(self.scene_data, "raw_config", {}) or {}
        b_cfg = cfg.get("BlastSolver")
        if not b_cfg or not b_cfg.get("enabled", False):
            self.blast = None
            return
        from .eulerian_blast.coupling import BlastCoupling
        self.blast = BlastCoupling(self, b_cfg)
        dt_cfd0 = self.blast.compute_timestep()
        self.dt = min(self.dt, dt_cfd0)
        self.dt_max = min(self.dt_max, dt_cfd0)

    @property
    def blast_solver(self):
        """The EulerianBlastSolver of the coupling, for driver scripts and the tests."""
        return self.blast.solver if self.blast is not None else None

    @property
    def blast_coupler(self):
        """The SPHBlastCoupler of the coupling, for driver scripts and the tests."""
        return self.blast.coupler if self.blast is not None else None

    @property
    def w_blast(self):
        """The accumulated work the blast forces put on the solids (0.0 without a coupling)."""
        return self.blast.w_blast if self.blast is not None else 0.0

    def _check_deck(self, path: str):
        """Stop on a deck key that the chosen path does not honour (deck_check.py)."""
        if not self.scene_data.raw_config:
            return
        from .deck_check import check_deck
        check_deck(self.scene_data.raw_config, path, self.scene_name)

    # ------------------------------------------------------------------ #
    #  Particle dump and NetCDF trajectory
    # ------------------------------------------------------------------ #
    def dump(self) -> Dict[str, np.ndarray]:
        """The per-particle state, in the scene's particle order, under the keys of the
        Taichi ParticleSystem.dump(), so that netcdf_writer.py writes the same variables
        for both solvers.  The solid path re-sorts its arrays during a run; `orig_id`
        maps them back, so particle k of every frame is particle k of the scene."""
        sd = self.scene_data
        N = self.num_particles
        oid = self.orig_id.numpy() if hasattr(self, "orig_id") else np.arange(N)

        def g(a):
            b = a.numpy()
            out = np.empty_like(b)
            out[oid] = b
            return out
        p = g(self.p)
        out = {"position": g(self.x), "velocity": g(self.v), "divergence": g(self.divergence),
               "lam": g(self.lam), "pressure": p,
               "object_id": np.asarray(sd.object_ids, dtype=np.int32),
               "density": g(self.m) / g(self.V)}
        if self.has_solids:
            # total Cauchy stress -p I + s and the von Mises stress of s, as Taichi's dump
            s = g(self.s)
            sig = -p[:, None, None] * np.eye(3, dtype=np.float32)[None] + s
            for k, (a, b) in {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1),
                              "xz": (0, 2), "yz": (1, 2)}.items():
                out["sigma_" + k] = sig[:, a, b]
            out["von_mises"] = np.sqrt(1.5 * np.einsum("kij,kij->k", s, s))
            # no particle is ever removed here (erosion "cap" only clamps the volume)
            out["eroded"] = np.zeros(N, dtype=np.int32)
            # the declared entries with an output name (eps_plastic, damage, damage_t, jc_omega,
            # porosity, flaw_eps_min, ef_scale, ...; constitutive/registry.py, plan 2.6)
            for f in self.output_fields:
                b = self.output_numpy(f)
                o = np.empty_like(b)
                o[oid] = b
                out[f.name] = o
            out["e_int"] = g(self.e_int)
            out["temperature"] = g(self.temp)
            if getattr(self, "jwl_on", False):
                out["burn_f"] = g(self.burn_f)
            if getattr(self, "ortho_on", False):
                out["p_c"] = g(self.p_c)
                # the frame and the damage vector are slots of hsv (constitutive/registry.py);
                # a material without the orthotropic damage has a zero vector, as before
                def gn(b):
                    out_ = np.empty_like(b)
                    out_[oid] = b
                    return out_
                fr = gn(self.entry_numpy("mat_frame"))
                od = gn(self.ortho_damage_host())
                out["mat_frame"] = fr
                out["fibre_dir"] = fr[:, :, 0]
                out["ortho_damage"] = od
                # High-level composite damage categories
                out["d_fibre"] = np.maximum(od[:, 0], od[:, 1])
                out["d_matrix"] = np.maximum(od[:, 2], od[:, 3])
                out["d_delam"] = od[:, 4]
                out["d_shear"] = np.maximum(od[:, 5], np.maximum(od[:, 6], od[:, 7]))
                # Detailed directional modes
                out["d_1t"] = od[:, 0]
                out["d_1c"] = od[:, 1]
                out["d_2t"] = od[:, 2]
                out["d_2c"] = od[:, 3]
                out["d_3t"] = od[:, 4]
                out["d_12"] = od[:, 5]
                out["d_23"] = od[:, 6]
                out["d_31"] = od[:, 7]
        if getattr(self, "var_h", False):
            # the per-particle smoothing length, which netcdf_writer writes when present
            out["h"] = g(self.h_p)
        if getattr(self, "rpic_diag", False):
            # Output.rpicDiagnostics: the correction's diagnostics of the last gradient pass
            d = g(self.rdiag)
            for k, name in enumerate(RDIAG_FIELDS):
                out[name] = d[:, k]
        return out

    @property
    def temperature(self):
        """Current per-particle temperature array (Kelvin)."""
        return self.temp

    def _nc_entry_fields(self):
        """The scalar output fields of the declared entries, written as NetCDF variables of the
        same name when the first dump holds them."""
        return [f.name for f in getattr(self, "output_fields", ()) if f.entry.ncomp == 1]

    def enable_netcdf(self, path: Union[str, Path], every_steps: int,
                      every_time: Optional[float] = None):
        """Write `path` (AMBER NetCDF, netcdf_writer.py) every `every_steps` steps,
        counted from zero, so that the first frame is the state at t = 0, as the Taichi
        runner does with Output.interval x Time.stepsPerRenderUpdate.  With `every_time`
        (Output.timeInterval) the steps are ignored, and a frame is written at the first
        step whose start time reaches the next multiple k * every_time, k = 0, 1, 2, ...;
        a step longer than every_time skips the multiples it passes.  A frame holds the
        state at the start of the step it precedes, with its time.  Upon termination
        (close_output), a final frame is written at the end of the last timestep."""
        from .netcdf_writer import NetCDFTrajectoryWriter
        sd = self.scene_data
        size = np.asarray(sd.domain_end, dtype=float) - np.asarray(sd.domain_start, dtype=float)
        extra = [(n, n) for n in RDIAG_FIELDS] if getattr(self, "rpic_diag", False) else []
        self._nc = NetCDFTrajectoryWriter(str(path), size, self.has_solids, self.dim_mode != 0,
                                          extra_fields=extra,
                                          entry_fields=self._nc_entry_fields())
        self._nc_every = max(1, int(every_steps))
        self._nc_every_t = float(every_time) if every_time else None
        self._nc_next_t = 0.0
        self._nc_last_step = -1

    def _frame_due(self) -> bool:
        """Whether the step about to be taken is preceded by a NetCDF frame (enable_netcdf)."""
        dt_out = getattr(self, "_nc_every_t", None)
        if dt_out is None:
            return self.step_count % self._nc_every == 0
        # a relative tolerance, so that a time a rounding below k * dt_out still counts
        if self.time < self._nc_next_t - 1.0e-9 * dt_out:
            return False
        self._nc_next_t = (math.floor(self.time / dt_out + 1.0e-9) + 1) * dt_out
        return True

    def _write_trajectory_frame(self):
        """Append one frame to the NetCDF trajectory and the surface mesh trajectory,
        if active and not already recorded at the current step count."""
        if getattr(self, "_nc", None) is not None:
            if getattr(self, "_nc_last_step", None) != self.step_count:
                self._nc.write(self.dump(), self.time)
                self._nc_last_step = self.step_count
                rs = getattr(self, "_restart", None)
                if rs is not None and (self._nc.frames_written - 1) % self._restart_every == 0:
                    rs.write()
                if getattr(self, "_mesh_out", None) is not None:
                    self._mesh_out.write(self.step_count)

    def enable_restart(self, path: Union[str, Path], every_frames: int = 1):
        """Write the restart file `path` (restart.py) with every `every_frames`-th NetCDF
        frame, the first included: the state at the start of the step the frame precedes."""
        if self.blast is not None:
            raise DeckRefusedError("BlastSolver does not currently support writing restart files")
        from .restart import RestartWriter
        self._restart = RestartWriter(path, self)
        self._restart_every = max(1, int(every_frames))
        print(f"warp_sph: restart file {path}, with every {self._restart_every}. NetCDF frame")

    def load_restart(self, path: Union[str, Path], frame: int = -1) -> float:
        """Continue from frame `frame` (default the last) of the restart file `path`
        (restart.py); returns its time.  Call it before enable_deck_output, so that the first
        trajectory frame and metrics row are those of the restored state."""
        if self.blast is not None:
            raise DeckRefusedError("BlastSolver does not currently support continuing from restart files")
        from .restart import load_restart
        return load_restart(self, path, frame)

    def enable_metrics(self, path: Union[str, Path], every_steps: int):
        """Write the global metrics (energy stores, the parts of IE, linear and angular
        momentum) to the CSV file `path` every `every_steps` steps, counted from zero, so that
        the first row is the state at t = 0 (metrics_log.MetricsLog)."""
        from .metrics_log import MetricsLog
        self._metrics = MetricsLog(self, str(path), every_steps)

    def enable_deck_output(self, stem: str, netcdf: bool = True, metrics: bool = True,
                           metrics_every: Optional[int] = None) -> Optional[str]:
        """Switch on what the deck's Output block asks for that this solver can write.

        The global metrics go to `<stem>_metrics.csv`, a row every Output.metricsInterval
        steps (default 100; `metrics_every` overrides it), unless the deck sets
        Output.metrics false or `metrics` is false.  Output.netcdf writes `<stem>_warp.nc`
        (the suffix keeps it apart from the Taichi runner's `<stem>.nc`), a frame every
        Output.interval x Time.stepsPerRenderUpdate steps, or every Output.timeInterval of
        simulated time when the deck gives it, unless `netcdf` is false.  Returns the NetCDF
        file name, or None when it is not written."""
        cfg = self.scene_data.raw_config
        out = cfg.get("Output", {}) or {}
        if metrics and out.get("metrics", True):
            every_m = int(metrics_every or out.get("metricsInterval") or 100)
            self.enable_metrics(f"{stem}_metrics.csv", every_m)
        if out.get("probes"):
            from .probe_log import ProbeLog
            self._probes = ProbeLog(self, f"{stem}_probes.csv", out["probes"],
                                    int(out.get("probesInterval") or 5))
        if not netcdf or not out.get("netcdf", False):
            return None
        every = int(out.get("interval") or 1) * int(cfg.get("Time", {}).get("stepsPerRenderUpdate") or 1)
        path = f"{stem}_warp.nc"
        if out.get("relaxationNetcdf", False) and getattr(self, "relax_pending", False):
            # the passes of Shifting.initialRelaxation, written at the first step
            self._relax_nc_path = f"{stem}_relaxation_warp.nc"
            print(f"warp_sph: relaxation passes to {self._relax_nc_path}")
        every_t = out.get("timeInterval")
        if every_t is not None:
            every_t = float(every_t)
            if not every_t > 0.0:
                raise ValueError("Output.timeInterval must be positive")
        self.enable_netcdf(path, every, every_t)
        if out.get("restart", False):
            self.enable_restart(f"{stem}_restart.nc", int(out.get("restartEvery") or 1))
        if every_t is not None:
            print(f"warp_sph: NetCDF trajectory {path}, a frame every {every_t:g} of simulated time")
        else:
            print(f"warp_sph: NetCDF trajectory {path}, a frame every {every} steps")
        if out.get("mesh", True):
            from .mesh_writer import MeshTrajectoryWriter, mesh_sources_of
            sources = mesh_sources_of(self)
            if sources:
                mesh_dir = out.get("meshDir") or f"{stem}_mesh"
                self._mesh_out = MeshTrajectoryWriter(mesh_dir, sources)
                print(f"warp_sph: mesh trajectory {mesh_dir}/mesh.pvd, one .vtp with each NetCDF frame")
        return path

    def _relaxation_writer(self):
        """hook(k, residual) writing pass k of the relaxation, with each particle's residual,
        to the file enable_deck_output named for Output.relaxationNetcdf; None without it."""
        path = getattr(self, "_relax_nc_path", None)
        if path is None:
            return None
        from .netcdf_writer import NetCDFTrajectoryWriter
        sd = self.scene_data
        size = np.asarray(sd.domain_end, dtype=float) - np.asarray(sd.domain_start, dtype=float)
        w = NetCDFTrajectoryWriter(str(path), size, self.has_solids, self.dim_mode != 0,
                                   extra_fields=[("relax_residual", "relax_residual")],
                                   entry_fields=self._nc_entry_fields())
        self._relax_nc = w

        def hook(k, residual, final=False):
            d = self.dump()
            oid = self.orig_id.numpy()
            res = np.empty(self.num_particles, dtype=np.float32)
            res[oid] = self.relax_res.numpy()
            d["relax_residual"] = res
            w.write(d, float(k))
            if final:
                w.close()
        return hook

    def close_output(self):
        """Flush and close all trajectory and metrics outputs. If NetCDF trajectory output
        is active, a final frame is written for the state at the end of the last timestep
        unless that state was already written."""
        if getattr(self, "_metrics", None) is not None:
            self._metrics.close()
            self._metrics = None
        if getattr(self, "_probes", None) is not None:
            self._probes.close()
            self._probes = None
        if getattr(self, "_nc", None) is not None:
            self._write_trajectory_frame()
            self._nc.close()
            self._nc = None
        if getattr(self, "_restart", None) is not None:
            self._restart.close()
            self._restart = None
        if getattr(self, "_mesh_out", None) is not None:
            self._mesh_out.close()
            self._mesh_out = None
        if self.blast is not None:
            self.blast.close()

    def step(self):
        """Execute one time step (_advance), after writing the NetCDF frame it precedes, and
        write the metrics row of the state it reaches (metrics_log.py).  Before the first
        step, a deck with Shifting.initialRelaxation is relaxed against the shift
        (SolidStep._relax_initial_configuration), so that the frame at t = 0, the first
        metrics row and the run start from the relaxed positions."""
        if getattr(self, "relax_pending", False):
            self.relax_pending = False
            self._relax_initial_configuration(self._relaxation_writer())
        log = getattr(self, "_metrics", None)
        if log is not None and log.last_step < 0:
            log.row()       # the state the run starts from, after the relaxation
        probes = getattr(self, "_probes", None)
        if probes is not None and probes.last_step < 0:
            probes.row()
        if getattr(self, "_nc", None) is not None and self._frame_due():
            self._write_trajectory_frame()
        self._advance()
        if self.blast is not None and self.blast.vtk_interval is not None:
            if self.step_count % self.blast.vtk_interval == 0:
                self.blast.write_snapshot()
        if log is not None and self.step_count % log.every == 0:
            log.row()
        if probes is not None and self.step_count % probes.every == 0:
            probes.row()

    def get_constraint_data(self) -> List[Dict[str, Any]]:
        """Return the latest force and displacement for each constraint."""
        if self.constraint_count == 0:
            return []
        f = self.constraint_forces.numpy()[:self.constraint_count]
        u = self.constraint_disps.numpy()[:self.constraint_count]
        data = []
        for k in range(self.constraint_count):
            name = self.constraints_list[k].get("name", f"constraint_{k}")
            data.append({
                "index": k,
                "name": name,
                "displacement": u[k],
                "force": f[k],
            })
        return data

    def compute_kinetic_energy(self) -> float:
        self.ke_total.fill_(0.0)
        wp.launch(
            kernel=ss.compute_kinetic_energy_kernel,
            dim=self.num_particles,
            inputs=[self.m, self.v, self.ke_total],
            device=self.device,
        )
        return float(self.ke_total.numpy()[0])

    def energy_terms(self, gs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The tracked energies, in float64 and in the deck's units, for the balance that
        run_warp.py prints at the end of a run (console.EnergyBalance).  As in the Taichi
        solid budget (CODE_DESCRIPTION §7):

        "stores", whose sum the solver conserves: total = KE + IE + HE + WD + PE - LW.  HE
        is the kinetic energy the hourglass damper removed, banked rather than put into
        e_int; WD is the work of the delta-SPH density diffusion, +Int Sum V p D dt, taken
        out of e_int and banked the same way only with Diffusion.workIntoIE false (the default is true;
        with true it stays in e_int, as in Taichi, and is listed under "inside_ie"); PE = -Sum m g.x when gravity is on; LW is the integrator's leftover,
        Sum (1/2) m dt^2 (|a - g|^2 - |g|^2) over the steps, energy the symplectic step
        added to KE beyond the work of the forces, and so entered negatively; with the
        sub-stepped damper it includes the damper-kick cross term Sum m (dt/2) a . dv_D,
        which is also listed on its own under "instruments".  W_BC, when
        the deck has displacement constraints, is the energy they put in (the kinetic
        energy their overwrite of the constrained velocities adds), also entered negatively,
        so that the total is conserved and W_BC is read as the energy the grips supplied.
        W_tool, when the deck has kinematic mesh bodies, is the work their drives put in,
        Sum -F_body . V dt (mesh_contact.MeshBody.advance_kinematic), entered negatively like
        W_BC.  CE and CD, when the deck has mesh bodies, are the penalty contact's (and the
        backstops') spring energy (1/2) k delta^2 at the last evaluation and the energy its
        other terms have dissipated, -Sum dt (f - f_spring) . (v - v_face)
        (mesh_contact.evaluate_mesh_particle_contact); both are entered positively.  A rigid
        body's own kinetic and potential energy is not counted.

        "inside_ie", (label, value, depth) rows that take IE apart and must not be added
        to the total: the pair force's work conjugate (ie_pair) with the artificial
        viscosity's share of it (VW, positive into IE), the ALE transport of e_int
        (ie_ale) as advection + diffusion + conservative fix-up, the advection's shares
        from mirror images and across materials, and the recoverable elastic energy SE,
        p^2 V / (2 K_unload) + s:s V / (4 G) (solid_step.elastic_energy_kernel).
        Over a run from t = 0, Delta IE = ie_sources = ie_pair + ie_ale - (WD if it is
        taken out) up to round-off.

        "instruments", (label, value) rows that are parts of a store and are not added
        again: the damper-kick cross term inside LW, when the damper is sub-stepped.

        KE, IE and PE come from global_sums(), formed on the device in float64; `gs` passes
        sums already formed for the present state, so that they are not formed twice."""
        self._sync_energies()
        if gs is None:
            gs = self.global_sums()
        stores, inside, instr = {}, [], []
        stores["KE kinetic"] = gs["KE"]
        stores["IE internal"] = gs["IE"]
        stores["HE hourglass damper"] = float(self.hourglass_energy)
        g = np.array([self.gravity[0], self.gravity[1], self.gravity[2]], dtype=np.float64)
        if np.any(g != 0.0):
            stores["PE gravity"] = float(-(gs["mx"] @ g))
        hgx = float(self._acc(self.hgx_acc)[0])
        stores["-LW integrator leftover"] = 0.0 - (float(self._acc(self.lw_acc)[0]) + hgx)
        if self.hg_sts:
            instr.append(("of which in -LW: damper-kick cross term", 0.0 - hgx))
        ie = self._acc(self.ie_acc)
        split = self._acc(self.ale_split)
        inside.append(("pair-force work (ie_pair)", float(ie[0]), 1))
        if self.viscosity > 0.0 or self.av_on:
            inside.append(("of which artificial viscosity (VW)", 0.0 - float(self.viscous_energy), 2))
        if self.transport_e:
            inside += [("ALE transport of e (ie_ale)", float(ie[1]), 1),
                       ("advection", float(ie[2]), 2),
                       ("diffusion", float(ie[3]), 2)]
            if self.ale_e_cons:
                inside.append(("conservative fix-up", float(ie[4]), 2))
            inside += [("of which from mirror images (adv. + diff.)", float(split[0]), 2),
                       ("of which advection across materials", float(split[1]), 2)]
        wd = float(self._acc(self.wd_acc)[0])
        ie_src = float(ie[0]) + float(ie[1])
        if self.wd_out:
            stores["WD delta-SPH diffusion work"] = wd
            ie_src -= wd
        else:
            inside.append(("delta-SPH diffusion pressure work WD (e_int not changed by it)", wd, 1))
        se = wp.zeros(2, dtype=wp.float64, device=self.device)
        wp.launch(ss.elastic_energy_kernel, dim=self.num_particles, device=self.device,
                  inputs=[self.V, self.m, self.s, self.p, self.e_int, self.mu_max,
                          self.mat_ids, self.cm, self.cm_off[0], self.cm_off[2], self.hsv, self.frame0, self.dmg0, se])
        se_v, se_d = (float(x) for x in se.numpy())
        inside += [("recoverable elastic energy (SE)", se_v + se_d, 1),
                   ("volumetric, p^2 V / (2 K_unload)", se_v, 2),
                   ("deviatoric, s:s V / (4 G)", se_d, 2)]
        if getattr(self, "constraint_count", 0) > 0:
            stores["-W_BC work of the displacement constraints"] = 0.0 - float(self.bc_work.numpy()[0])
        kin = self.mesh_contact_mgr.kinematic_bodies if self.mesh_contact_mgr is not None else []
        if kin:
            stores["-W_tool work of the kinematic mesh bodies"] = 0.0 - sum(b.work for b in kin)
        if self.mesh_contact_mgr is not None and self.mesh_contact_mgr.has_bodies:
            ce, cd = self.mesh_contact_mgr.contact_energy()
            stores["CE contact spring energy"] = ce
            stores["CD contact damping dissipated"] = cd
        if self.blast is not None:
            wstore, blast_instr = self.blast.energy_terms()
            stores["-W_blast work of explosive blast forces"] = wstore
            instr.extend(blast_instr)
        order = ["KE", "IE", "HE", "WD", "CE", "CD", "PE", "-LW", "-W_BC", "-W_tool", "-W_blast"]
        stores = {k: stores[k] for k in sorted(stores, key=lambda k: order.index(k.split()[0]))}
        out = {"stores": stores, "inside_ie": inside, "instruments": instr}
        # what the path counters say IE has gained: ie_pair + ie_ale - (WD taken out)
        out["ie_sources"] = ie_src
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            out["shell"] = self.shell_mgr.energy_terms()
        return out

    def global_sums(self) -> Dict[str, Any]:
        """The sums over the particles of the present state, formed in float64 on the device
        (solid_step.global_sums_kernel) and read with one transfer: the mass "M", the first
        moment "mx" = Sum m x, the linear momentum "P", "KE", "IE" = Sum m e, the angular
        momentum about the origin "L_O" = Sum m x x v, and "mxx" = Sum m |x|^2.  In an
        axisymmetric deck the masses are per radian (§6.12), and so are the sums.  The velocity
        is the stored half-step velocity (§6.11)."""
        if getattr(self, "_gs_acc", None) is None:
            self._gs_acc = wp.zeros(ss.GS_NCOMP * ss.ACC_SLOTS, dtype=wp.float64, device=self.device)
            self._gs_tot = wp.zeros(ss.GS_NCOMP, dtype=wp.float64, device=self.device)
        self._gs_acc.zero_()
        wp.launch(ss.global_sums_kernel, dim=self.num_particles, device=self.device,
                  inputs=[self.m, self.x, self.v, self.e_int, self._gs_acc])
        wp.launch(ss.acc_reduce_kernel, dim=ss.GS_NCOMP, device=self.device,
                  inputs=[self._gs_acc, self._gs_tot])
        t = self._gs_tot.numpy()
        return {"M": float(t[0]), "mx": t[1:4].copy(), "P": t[4:7].copy(), "KE": float(t[7]),
                "IE": float(t[8]), "L_O": t[9:12].copy(), "mxx": float(t[12])}

    @staticmethod
    def _acc(arr) -> np.ndarray:
        """The totals of a slotted float64 counter (ss.acc_slot), one per component."""
        return arr.numpy().reshape(-1, ss.ACC_SLOTS).sum(axis=1)

    def _sync_energies(self):
        self.hourglass_energy = float(self._acc(self.he_acc)[0])
        self.viscous_energy = float(self._acc(self.visc_acc)[0])

    def gnog_work(self) -> float:
        """The work Sum dt m v . ahat of the penalty acceleration of Hourglass.form "gnogA" over the
        steps (gnog_apply_kernel), at the velocity before the kick.  No store of energy_terms books
        it, so that it appears in the change of their total.  Zero with the rate damper."""
        if getattr(self, "gnog_w_acc", None) is None:
            return 0.0
        return float(self._acc(self.gnog_w_acc)[0])

    def ale_momentum_work(self) -> float:
        """The work of the ALE transport of momentum (Shifting.aleMomentum), Sum dt m v . a_ALE
        over the steps, banked with each step's own dt as the damper's work is: the kinetic energy that
        the transport adds at first order in dt.  No store of energy_terms books it, so that it
        appears in the change of their total (CODE_DESCRIPTION 7).  Zero without shifting or
        without the key."""
        return float(self._acc(self.ale_w_acc)[0])

    def get_stats(self) -> Dict[str, Any]:
        self._sync_energies()
        ke = self.compute_kinetic_energy()
        rho_arr = self.m.numpy() / self.V.numpy()
        p_arr = self.p.numpy()
        v_arr = self.v.numpy()
        v_mag = np.linalg.norm(v_arr, axis=-1)
        dmg_arr = self.damage.numpy()

        return {
            "step": self.step_count,
            "time": self.time,
            "dt": self.dt,
            "ke": ke,
            "hg_energy": self.hourglass_energy,
            "visc_energy": self.viscous_energy,
            "visc_work": self.viscous_work,
            "rho_min": float(np.min(rho_arr)),
            "rho_max": float(np.max(rho_arr)),
            "p_max": float(np.max(p_arr)),
            "v_max": float(np.max(v_mag)),
            "damage_max": float(np.max(dmg_arr)) if self.has_solids else 0.0,
            "particles": self.num_particles,
        }

    def run(
        self,
        steps: Optional[int] = None,
        duration: Optional[float] = None,
        callback: Optional[Callable[["WarpSPHSolver"], None]] = None,
        print_interval: int = 50,
    ):
        target_steps = steps if steps is not None else self.max_steps
        target_time = self.time + duration if duration is not None else self.duration

        while self.step_count < target_steps and self.time < target_time:
            self.step()

            if callback is not None:
                callback(self)

            if print_interval > 0 and (
                self.step_count % print_interval == 0 or self.step_count == 1
            ):
                stats = self.get_stats()
                dmg_str = f" | dmg={stats['damage_max']:.3f}" if self.has_solids else ""
                rho_min = stats['rho_min']
                rho_max = stats['rho_max']
                if rho_min < 0.1 or rho_max > 1.0e5:
                    rho_str = f"[{rho_min:.3e}, {rho_max:.3e}]"
                else:
                    rho_str = f"[{rho_min:.1f}, {rho_max:.1f}]"

                ep_max = float(self.eps_p.numpy().max()) if self.has_solids else 0.0
                ep_str = f" | eps_p={ep_max:.4f}" if self.has_solids else ""
                hg_str = f" | HE={self.hourglass_energy:.3e} (s={self.hg_current_stages})" if getattr(self, "hg_on", False) else ""
                ve_str = f" | VE={self.viscous_energy:.3e}" if (self.viscosity > 0.0 or self.av_alpha > 0.0 or self.av_beta > 0.0) else ""
                c_str = ""
                if self.constraint_count > 0:
                    cdata = self.get_constraint_data()
                    c_str = f" | Fx0={cdata[0]['force'][0]:.2e}"

                print(
                    f"Step {stats['step']:5d} | "
                    f"t={stats['time']:9.5f} | "
                    f"dt={stats['dt']:9.3e} | "
                    f"KE={stats['ke']:9.4f} | "
                    f"rho={rho_str} | "
                    f"p_max={stats['p_max']:9.3f} | "
                    f"v_max={stats['v_max']:7.3f}"
                    f"{ep_str}"
                    f"{dmg_str}"
                    f"{hg_str}"
                    f"{ve_str}"
                    f"{c_str}"
                )
