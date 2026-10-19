# -*- coding: utf-8 -*-
"""
WarpSPHSolver: the SPH solver in NVIDIA Warp, one step implementation (solid_step.SolidStep).

This module reads the deck's parameters, builds the mesh-contact and shell managers, refuses a
deck the step does not implement (DeckRefusedError) or a key it does not read (deck_check.py),
writes the NetCDF and deck output, and reports dump(), energy_terms() and the statistics.  The
step itself, with the particle state it reads, its specialised kernels and its driver, is the
class solid_step.SolidStep, which WarpSPHSolver inherits (CODE_DESCRIPTION 4.1).
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np
import warp as wp

from .materials import (
    EOS_MIE_GRUNEISEN,
    EOS_HJC,
    EOS_JWL,
    DAMAGE_NONE,
    DAMAGE_JOHNSON_COOK,
    DAMAGE_COCKS_ASHBY,
)
from .scene_loader import SceneData, load_json_scene
from . import solid_step as ss
from .solid_step import NonFiniteStateError, ScalarHolder  # noqa: F401  (re-exported)


class DeckRefusedError(ValueError):
    """A deck with a feature that the solver does not implement."""


class WarpSPHSolver(ss.SolidStep):
    """The solver: reads the deck, builds the mesh and shell managers, refuses a deck the
    step does not implement, writes the output, and reports dump(), energy_terms() and the
    statistics.  The time step itself is solid_step.SolidStep, which this class inherits."""

    def __init__(
        self,
        scene: Union[str, Path, SceneData],
        device: str = "cuda:0",
        hash_grid_dim: Optional[int] = None,
    ):
        wp.init()
        self.device = wp.get_device(device)

        self.scene_name = Path(scene).name if isinstance(scene, (str, Path)) else "deck"
        if isinstance(scene, (str, Path)):
            self.scene_data: SceneData = load_json_scene(str(scene))
        elif isinstance(scene, SceneData):
            self.scene_data = scene
        else:
            raise TypeError(f"Expected scene as str, Path, or SceneData, got {type(scene)}")

        sd = self.scene_data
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
                           or any(m.is_solid or m.eos_type in (EOS_MIE_GRUNEISEN, EOS_HJC, EOS_JWL)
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

        # A weakly compressible fluid needs a sound speed well above the flow speed: at
        # Mach 0.1 the density varies by about 1%, at 0.5 and above the Tait pressure
        # (exponent 7) runs away on a shock (sphere_water_impact_3d at 75 mm/ms with
        # c0 = 100 mm/ms diverged within 0.5 ms).  The initial speed is only a lower bound
        # of the impact speed, which is why the limit asked for here is 0.2.
        v_start = float(np.max(np.linalg.norm(self.v.numpy(), axis=1))) if self.num_particles else 0.0
        if self.c0 > 0.0 and v_start > 0.2 * self.c0:
            print(f"warp_sph: WARNING: initial particle speed {v_start:.4g} is {v_start / self.c0:.2f} of "
                  f"the sound speed c0 = {self.c0:.4g}; a weakly compressible fluid wants at most "
                  f"about 0.1-0.2, and a shock may run away.  Raise c0 or add artificial viscosity.")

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
            out["eps_plastic"] = g(self.eps_p)
            # no particle is ever removed here (erosion "cap" only clamps the volume)
            out["eroded"] = np.zeros(N, dtype=np.int32)
            kinds = {m.damage_type for m in sd.materials}
            if kinds - {DAMAGE_NONE}:
                out["damage"] = g(self.damage)
            if DAMAGE_COCKS_ASHBY in kinds:
                out["porosity"] = g(self.porosity)
            if DAMAGE_JOHNSON_COOK in kinds:
                out["jc_omega"] = g(self.omega)
            if self.gk_on:
                out["damage_t"] = g(self.damage_t)
                out["flaw_eps_min"] = g(self.flaw_eps_min)
            out["e_int"] = g(self.e_int)
            out["temperature"] = g(self.temp)
            if getattr(self, "jwl_on", False):
                out["burn_f"] = g(self.burn_f)
        return out

    @property
    def temperature(self):
        """Current per-particle temperature array (Kelvin)."""
        return self.temp

    def enable_netcdf(self, path: Union[str, Path], every_steps: int):
        """Write `path` (AMBER NetCDF, netcdf_writer.py) every `every_steps` steps,
        counted from zero, so that the first frame is the state at t = 0, as the Taichi
        runner does with Output.interval x Time.stepsPerRenderUpdate.  A frame holds the
        state at the start of the step it precedes, with its time."""
        from .netcdf_writer import NetCDFTrajectoryWriter
        sd = self.scene_data
        size = np.asarray(sd.domain_end, dtype=float) - np.asarray(sd.domain_start, dtype=float)
        self._nc = NetCDFTrajectoryWriter(str(path), size, self.has_solids, self.dim_mode != 0)
        self._nc_every = max(1, int(every_steps))

    def enable_deck_output(self, stem: str) -> Optional[str]:
        """Switch on what the deck's Output block asks for that this solver can write:
        Output.netcdf, to `<stem>_warp.nc` (the suffix keeps it apart from the Taichi
        runner's `<stem>.nc`), a frame every Output.interval x Time.stepsPerRenderUpdate
        steps.  Returns the file name, or None when the deck does not ask for it."""
        cfg = self.scene_data.raw_config
        out = cfg.get("Output", {}) or {}
        if not out.get("netcdf", False):
            return None
        every = int(out.get("interval") or 1) * int(cfg.get("Time", {}).get("stepsPerRenderUpdate") or 1)
        path = f"{stem}_warp.nc"
        self.enable_netcdf(path, every)
        print(f"warp_sph: NetCDF trajectory {path}, a frame every {every} steps")
        if out.get("mesh", True):
            from .mesh_writer import MeshTrajectoryWriter, mesh_sources_of
            sources = mesh_sources_of(self)
            if sources:
                mesh_dir = out.get("meshDir") or f"{stem}_mesh"
                self._mesh_out = MeshTrajectoryWriter(mesh_dir, sources)
                print(f"warp_sph: mesh trajectory {mesh_dir}/mesh.pvd, one .vtp with each NetCDF frame")
        return path

    def close_output(self):
        if getattr(self, "_nc", None) is not None:
            self._nc.close()
            self._nc = None
        if getattr(self, "_mesh_out", None) is not None:
            self._mesh_out.close()
            self._mesh_out = None

    def step(self):
        """Execute one time step (_advance), after writing the NetCDF frame it precedes."""
        if getattr(self, "_nc", None) is not None and self.step_count % self._nc_every == 0:
            self._nc.write(self.dump(), self.time)
            # the mesh frame belongs to the NetCDF frame just written (mesh_writer.py)
            if getattr(self, "_mesh_out", None) is not None:
                self._mesh_out.write(self.step_count)
        self._advance()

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

    def energy_terms(self) -> Dict[str, Any]:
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
        again: the damper-kick cross term inside LW, when the damper is sub-stepped."""
        self._sync_energies()
        m = self.m.numpy().astype(np.float64)
        v = self.v.numpy().astype(np.float64)
        stores, inside, instr = {}, [], []
        stores["KE kinetic"] = float(0.5 * np.sum(m * np.einsum("ij,ij->i", v, v)))
        stores["IE internal"] = float(np.sum(m * self.e_int.numpy()))
        stores["HE hourglass damper"] = float(self.hourglass_energy)
        g = np.array([self.gravity[0], self.gravity[1], self.gravity[2]], dtype=np.float64)
        if np.any(g != 0.0):
            stores["PE gravity"] = float(-(m * (self.x.numpy().astype(np.float64) @ g)).sum())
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
                          self.mat_ids, self.matc, se])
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
        order = ["KE", "IE", "HE", "WD", "CE", "CD", "PE", "-LW", "-W_BC", "-W_tool"]
        stores = {k: stores[k] for k in sorted(stores, key=lambda k: order.index(k.split()[0]))}
        out = {"stores": stores, "inside_ie": inside, "instruments": instr}
        # what the path counters say IE has gained: ie_pair + ie_ale - (WD taken out)
        out["ie_sources"] = ie_src
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            out["shell"] = self.shell_mgr.energy_terms()
        return out

    @staticmethod
    def _acc(arr) -> np.ndarray:
        """The totals of a slotted float64 counter (ss.acc_slot), one per component."""
        return arr.numpy().reshape(-1, ss.ACC_SLOTS).sum(axis=1)

    def _sync_energies(self):
        self.hourglass_energy = float(self.he_acc.numpy()[0])
        self.viscous_energy = float(self._acc(self.visc_acc)[0])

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
                hg_str = f" | HE={self.hourglass_energy:.3e} (s={self.hg_current_stages})" if self.hourglass_alpha > 0.0 else ""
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
