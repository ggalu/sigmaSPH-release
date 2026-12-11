# -*- coding: utf-8 -*-
"""
Restart files: the complete state of a solid run between two steps, so that a run can be
continued from a written frame and reach the same particle state, bit for bit, as the run
that wrote it (CODE_DESCRIPTION.md §2.3).

What the state is was measured on 2026-10-26 (reports/efp_investigations_2026-10/efp_investigations_2026-10.md Part X §10.2,
Stage 0a): every device array and host value of the solver was copied after n1 steps into a
fresh solver, and each per-particle array was in turn replaced by NaN to see whether the next
n2 steps read it.  On the flyer plate, the detonation slab and the 3D EFP quarter (410,685
particles, re-sorted every 20 steps) the particle state the next step reads is x, x0, u, v, a,
pst_shift, s, V, V_lo, e_int, temp, eps_p, burn_f, damage and de_int, together with the deck
constants (m, h_p, lev_p, t_light, the material and body ids) and the device order of the
particles (orig_id).  The arrays in `SCRATCH` are overwritten before they are read in every
step.  Rather than store only the measured set, the file holds every per-particle array of the
solver except `SCRATCH`: the arrays of features those three decks do not use (damage, HJC,
porosity, the flaw and random fields) are then stored whenever a deck allocates them, without
having to be found first.  The arrays are written in device order and in their own dtypes,
because the sums of a step and the stable radix sort of the re-sort depend on that order; a
restart from the scene order of the trajectory frames is not bit-identical.

Of the host values, `time` and `dt` (read as dt_old by the next step) are float64 here, where
the trajectory stores time as float32; `step_count` sets the re-sort cadence; and
`relax_pending` must be False after a restart, since a fresh solver would otherwise relax the
restored particles again before its first step.  The energy counters are restored as well, so
that the ledger continues.  They are float64 sums formed with atomic additions into slots, and
on a deck with more particles than slots the order of the additions is not fixed: two runs of
the same deck agree in the particle state but not in the last digits of KE, HE and LW.  A
restart therefore reproduces the counters to rounding only.

Static mesh bodies, among them the wall box of Domain.boundary "reflect", and the boundary
particles behind them carry no state from one step to the next apart from their energy counters
and the crossing count, which are written with the other counters.  Decks whose state also lives
outside the particle arrays (rigid and kinematic mesh bodies, shell bodies, displacement
constraints) are refused, until that state is written too.
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

# Per-particle arrays that every step writes before it reads them (the NaN test above, on all
# three decks): gradients, rates and diagnostics of the step.
SCRATCH = frozenset((
    "L", "grad_v", "dsig", "lam", "lam_grad", "divergence", "d_eps_rate", "d_eps_prod",
    "ale_e_rate", "hg_a", "hg_yb", "von_mises", "av_mu_max", "de_visc", "relax_res",
    "d_pc", "d_ortho_damage", "rdiag", "gnog_da",
    # the shift's hold flag on decks with mesh contact, formed by or_flag_kernel before every
    # shift; it is allocated at the first shift, so a solver that has not stepped yet lacks it,
    # and files that held it could not be loaded (found 2026-10-30)
    "shift_hold",
    # the separate ALE rates of the history before the generic transport (constitutive Stage 4),
    # which files written before it hold
    "d_jcf", "d_por", "d_hjc",
))

# Host values that change during a run.  The configuration (cfl, the damper's stages, R, ...)
# is taken from the deck the restart is loaded with, so that a run can be continued with a
# changed key.
HOST_FLOAT = ("time", "dt", "dt_cfl", "viscous_work", "viscous_energy", "hourglass_energy")
OPTIONAL_HOST_FLOAT = ("hg_tau_prev", "hg_tau_acc")
HOST_INT = ("step_count", "hg_sts_last", "hg_current_stages", "levels_sorted")

# The float64 energy counters (slotted), restored so that the ledger continues.
COUNTERS = ("he_acc", "lw_acc", "ie_acc", "wd_acc", "visc_acc", "hgx_acc", "ale_split",
            "bc_work", "ale_w_acc", "gnog_w_acc")
# Counters added after restart files were first written (ale_w_acc on 2026-10-29): a file
# without one is read with the counter at zero, and the load says so.
OPTIONAL_COUNTERS = ("ale_w_acc", "gnog_w_acc")

# Per-particle model arrays that the solver allocated for every particle before the declared
# storage of the constitutive interface (plans/PLAN_constitutive_interface_2026-10-30.md, Stage 3)
# and now only where a material's model declares them (constitutive/registry.py).
UNDECLARED_LEGACY = frozenset(("omega", "mu_max", "porosity", "sigma_h_peak", "p_c"))


def unsupported_reasons(solver):
    """Why a restart of this solver's deck cannot be written or read; empty if it can."""
    r = []
    mgr = getattr(solver, "mesh_contact_mgr", None)
    if mgr is not None and getattr(mgr, "has_bodies", False):
        moving = [b.name for b in mgr.bodies if b.is_rigid or b.is_kinematic]
        if moving:
            r.append("rigid or kinematic mesh bodies (their poses are not written): "
                     + ", ".join(moving))
    sh = getattr(solver, "shell_mgr", None)
    if sh is not None and getattr(sh, "has_bodies", False):
        r.append("shell bodies (their nodes are not written)")
    if getattr(solver, "constraint_count", 0) > 0:
        r.append("displacement constraints (their recorders are not written)")
    return r


def counter_arrays(solver):
    """(name, array) of the float64 counters a restart holds, those of the static mesh bodies
    and of the boundary particles included."""
    out = [(n, getattr(solver, n)) for n in COUNTERS if getattr(solver, n, None) is not None]
    mgr = getattr(solver, "mesh_contact_mgr", None)
    if mgr is not None:
        out += [("mesh_ce_spring", mgr.ce_spring), ("mesh_ce_diss", mgr.ce_diss)]
    bnd = getattr(solver, "bnd", None)
    if bnd is not None:
        out.append(("bnd_crossed", bnd.crossed))
    return out


def state_arrays(solver):
    """(name, array) of every per-particle array a restart holds, in a fixed order."""
    return sorted((n, a) for n, a in solver._particle_arrays() if n not in SCRATCH)


def _commit():
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(root), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class RestartWriter:
    """Appends the solver's state to `path` (NETCDF4, a frame per write())."""

    def __init__(self, path, solver):
        reasons = unsupported_reasons(solver)
        if reasons:
            raise ValueError("restart files are not implemented for decks with "
                             + "; ".join(reasons))
        import netCDF4
        self.path = str(path)
        self.solver = solver
        N = solver.num_particles
        ds = netCDF4.Dataset(self.path, "w", format="NETCDF4")
        ds.title = "sigmaSPH Warp restart"
        ds.scene = getattr(solver, "scene_name", "")
        ds.commit = _commit()
        ds.num_particles = N
        ds.createDimension("frame", None)
        ds.createDimension("atom", N)
        ds.createDimension("c2", 2)
        ds.createDimension("c3", 3)
        self.names = []
        chunk = min(N, 1 << 20)
        for name, a in state_arrays(solver):
            b = a.numpy()
            for dim_size in b.shape[1:]:
                dim_name = "c%d" % dim_size
                if dim_name not in ds.dimensions:
                    ds.createDimension(dim_name, dim_size)
            dims = ("frame", "atom") + tuple("c%d" % n for n in b.shape[1:])
            ds.createVariable(name, b.dtype, dims,
                              chunksizes=(1, chunk) + tuple(b.shape[1:]))
            self.names.append(name)
        ds.arrays = " ".join(self.names)
        for name in HOST_FLOAT + OPTIONAL_HOST_FLOAT:
            ds.createVariable(name, "f8", ("frame",))
        for name in HOST_INT:
            ds.createVariable(name, "i8", ("frame",))
        ds.createVariable("impulse_ext", "f8", ("frame", "c3"))
        for name, a in counter_arrays(solver):
            ds.createDimension("slots_" + name, a.shape[0])
            ds.createVariable(name, a.numpy().dtype, ("frame", "slots_" + name))
        self.ds = ds
        self.frames = 0

    def write(self):
        s, ds, k = self.solver, self.ds, self.frames
        rows = dict(s._particle_arrays())
        for name in self.names:
            ds[name][k] = rows[name].numpy()
        for name in HOST_FLOAT + OPTIONAL_HOST_FLOAT:
            ds[name][k] = float(getattr(s, name, 0.0))
        for name in HOST_INT:
            ds[name][k] = int(getattr(s, name))
        ds["impulse_ext"][k] = np.asarray(getattr(s, "impulse_ext", np.zeros(3)), dtype=np.float64)
        for name, a in counter_arrays(s):
            ds[name][k, :] = a.numpy()
        ds.sync()
        self.frames += 1

    def close(self):
        if self.ds is not None:
            self.ds.close()
            self.ds = None


def frame_times(path):
    """The times of the frames of a restart file."""
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return np.asarray(ds["time"][:], dtype=np.float64)


def load_restart(solver, path, frame=-1):
    """Put frame `frame` of the restart file `path` into `solver`, which must be built from the
    deck that wrote it, or from a deck that differs only in keys that leave the particle set
    and the allocated arrays unchanged.  Returns the time of the frame."""
    reasons = unsupported_reasons(solver)
    if reasons:
        raise ValueError("restart files are not implemented for decks with " + "; ".join(reasons))
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        n_frames = ds.dimensions["frame"].size
        k = frame if frame >= 0 else n_frames + frame
        if not 0 <= k < n_frames:
            raise ValueError(f"{path} has {n_frames} frames; frame {frame} does not exist")
        if int(ds.num_particles) != solver.num_particles:
            raise ValueError(f"{path} holds {int(ds.num_particles)} particles, the deck "
                             f"{solver.num_particles}")
        want = [n for n, _ in state_arrays(solver)]
        stored = str(ds.arrays).split()
        # a vector or matrix entry is held in slots of hsv, one array per component
        # (mat_frame_0 ... mat_frame_8); a file written before (constitutive Stage 3) holds it
        # as one array of shape (N, 3, 3) or (N, 8), whose components are taken in row-major
        # order, the order of the slots (constitutive/common.py load_mat33)
        split = {}
        for n in want:
            mt = re.match(r"^(.+)_(\d+)$", n)
            if n not in stored and mt and mt.group(1) in stored:
                split[n] = (mt.group(1), int(mt.group(2)))
        missing = [n for n in want if n not in stored and n not in split]
        # the converse: an entry the deck now allocates because it shares a block with an entry
        # the deck's models declare (p_c beside mu_max), which a file written before did not
        # hold; it keeps its initial value, zero
        absent = [n for n in missing if n in UNDECLARED_LEGACY]
        if absent:
            print(f"restart: {path}: {absent} not in the file; left at their initial value")
        missing = [n for n in missing if n not in absent]
        extra = [n for n in stored if n not in want and n not in {b for b, _ in split.values()}
                 and n not in SCRATCH]
        # model state that files written before the declared storage (constitutive Stage 3)
        # held for every particle, whether or not a material used the model; a deck whose
        # models do not declare it no longer allocates it, and the stored array, which no
        # kernel wrote, is skipped if it is zero
        skipped = [n for n in extra if n in UNDECLARED_LEGACY
                   and not np.any(np.asarray(ds[n][k]))]
        if skipped:
            print(f"restart: {path}: skipping {skipped}, which the deck's models do not declare "
                  "and which are zero in the file")
        extra = [n for n in extra if n not in skipped]
        if missing or extra:
            raise ValueError(f"{path} does not match the deck's arrays: missing {missing}, "
                             f"not allocated by the deck {extra}")
        rows = dict(solver._particle_arrays())
        for name in want:
            if name in absent:
                continue
            a = rows[name]
            if name in split:
                base, c = split[name]
                b = np.asarray(ds[base][k]).reshape(solver.num_particles, -1)[:, c]
            else:
                b = np.asarray(ds[name][k])
            if b.shape[0] != a.shape[0]:
                raise ValueError(f"{path}: {name} has {b.shape[0]} entries, the deck {a.shape[0]}")
            a.assign(b)
        for name in HOST_FLOAT:
            setattr(solver, name, float(ds[name][k]))
        for name in OPTIONAL_HOST_FLOAT:
            if name in ds.variables:
                setattr(solver, name, float(ds[name][k]))
        for name in HOST_INT:
            v = int(ds[name][k])
            setattr(solver, name, bool(v) if name == "levels_sorted" else v)
        solver.impulse_ext = np.asarray(ds["impulse_ext"][k], dtype=np.float64)
        for name, a in counter_arrays(solver):
            if name not in ds.variables:
                if name in OPTIONAL_COUNTERS:
                    a.zero_()
                    print(f"restart: {path} has no counter {name}; it starts at zero")
                    continue
                raise ValueError(f"{path} has no counter {name}")
            a.assign(np.asarray(ds[name][k, :]))
        t = float(ds["time"][k])
    # the restored particles are not relaxed again (SolidStep._relax_initial_configuration)
    solver.relax_pending = False
    solver._sync_energies()
    wp.synchronize_device(solver.device)
    return t
