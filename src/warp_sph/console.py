# -*- coding: utf-8 -*-
"""
Console output of the runners: the messages go to a log file, the terminal shows a status table.

Warp writes a line for every module it loads, and its native code writes CUDA errors and
warnings straight to the file descriptors 1 and 2, past Python's sys.stdout.  To keep those
lines off the terminal, redirect_messages() points both descriptors at a log file and returns a
separate stream on the original terminal.  Everything else, the solver's own prints included,
then lands in the log; only what is written to the returned stream reaches the terminal.

settings_frame() returns a framed summary of the dissipation of a deck: the solver path, the
pair pressure (Riemann solver or plain), Monaghan's and the bulk viscosity, the Morris
viscosity, the delta-SPH diffusion, the hourglass damper per material, and the contact
between bodies.  The runners write it to the terminal after the solver is built.

StatusPrinter writes one row every `every` steps: the step, the elapsed wall-clock time, the
simulated time, dt, dt divided by the acoustic limit dt_CFL = CFL h / c_max (the solver's
`dt_cfl`), and the kinetic and internal energy summed over the particles.  dt/dt_CFL is 1 when
the sound speed sets the step and below 1 when another limit does (the acceleration criterion
or the hourglass damper's cap).
"""
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def redirect_messages(log_path):
    """Send file descriptors 1 and 2 to log_path; return a line-buffered stream on the terminal."""
    sys.stdout.flush()
    sys.stderr.flush()
    term = os.fdopen(os.dup(1), "w", buffering=1)
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    # line buffering keeps Python's lines in order with those of the native code
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    def excepthook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        sys.stderr.write(text)
        term.write(text)
        term.write(f"(messages in {log_path})\n")

    sys.excepthook = excepthook
    return term


def settings_frame(solver, width=78):
    """The solver, viscosity and hourglass settings of `solver`, in a box of `width` columns."""
    sd = solver.scene_data
    on = lambda b: "on" if b else "off"
    geom = {0: "3D", 1: "plane strain", 2: "axisymmetric"}.get(int(sd.dim_mode), "?")
    used = sorted(set(int(k) for k in np.unique(np.asarray(sd.mat_ids))))
    mats = [sd.materials[k] for k in used]
    rows = []
    kc_str = "off"
    if int(solver.kernel_correction) == 4:
        kc_str = "contractive"
    elif int(solver.kernel_correction) == 3:
        kc_str = "congruence"
    elif int(solver.kernel_correction) == 2:
        kc_str = "rpic"
    elif int(solver.kernel_correction) == 1:
        kc_str = "full"
    if solver.is_dsph:
        rows.append(("solver", f"deltaPlusSPH fluid step, {geom}"))
    else:
        rows.append(("solver", f"{sd.solver_type} solid step, {geom}"))
        rows.append(("kernel correction", kc_str))
    if solver.riemann_solver:
        lim = [f"{m.name} eta {solver._riemann_limiter_eta(m):g}" for m in mats
               if solver._riemann_limiter_eta(m) > 0.0]
        rows.append(("pair pressure", "pairwise acoustic Riemann solver"
                     + (", limiter: " + ", ".join(lim) if lim else ", no limiter")))
    else:
        rows.append(("pair pressure", "p_i + p_j (no Riemann solver)"))
    if solver.av_alpha > 0.0 or solver.av_beta > 0.0:
        rows.append(("Monaghan viscosity", f"alpha {solver.av_alpha:g}, beta {solver.av_beta:g}, "
                                           f"epsilon {solver.av_eps:g}"))
    else:
        rows.append(("Monaghan viscosity", "off"))
    rows.append(("bulk viscosity", f"C_Q {solver.bulk_q:g}, length {sd.bulk_len}"
                 if solver.bulk_q > 0.0 else "off"))
    rows.append(("Morris viscosity", f"{solver.viscosity:g}" if solver.viscosity > 0.0 else "off"))
    rows.append(("delta-SPH diffusion", f"delta {sd.delta_sph:g}, pairs {sd.delta_pairs}"
                 if sd.delta_sph > 0.0 else "off"))
    hg = [(m.name, solver._hg_alpha(m)) for m in mats]
    if any(a > 0.0 for _, a in hg):
        rows.append(("hourglass damper", f"sub-stepping {solver.hg_sts_mode}"))
        for name, a in hg:
            rows.append(("", f"{name}: alpha {a:g}" if a > 0.0 else f"{name}: off"))
    else:
        rows.append(("hourglass damper", "off"))
    if not solver.is_dsph:
        ct = sd.contact_bodies
        if ct == "frictionless":
            ct += (", velocity gradient and volume rate within own body"
                   if getattr(sd, "contact_gate_kinematics", False)
                   else ", velocity gradient and volume rate over all bodies")
        if sd.contact_max_volume_ratio > 0.0:
            ct += f", volume-ratio cut {sd.contact_max_volume_ratio:g}"
        rows.append(("contact of bodies", ct))
    key_w = max(len(k) for k, _ in rows)
    inner = width - 4
    lines = ["\u250c" + "\u2500" * (width - 2) + "\u2510",
             "\u2502 " + "solver and dissipation settings".ljust(inner) + " \u2502",
             "\u251c" + "\u2500" * (width - 2) + "\u2524"]
    for k, val in rows:
        text = f"{k.ljust(key_w)}  {val}"
        while len(text) > inner:
            cut = text.rfind(" ", 0, inner)
            cut = cut if cut > key_w + 2 else inner
            lines.append("\u2502 " + text[:cut].ljust(inner) + " \u2502")
            text = " " * (key_w + 2) + text[cut:].lstrip()
        lines.append("\u2502 " + text.ljust(inner) + " \u2502")
    lines.append("\u2514" + "\u2500" * (width - 2) + "\u2518")
    raw_cfg = getattr(sd, "raw_config", None)
    if isinstance(raw_cfg, dict):
        from .deck_check import warnings as deck_warnings
        codes = [code for code, _ in deck_warnings(raw_cfg, "solid")]
        if codes:
            # one line in the run; `tools/study.py check <deck>` prints the full text
            lines.append(f"deck warnings: {', '.join(codes)} (details: tools/study.py check <deck>)")
    return "\n".join(lines) + "\n"


class StatusPrinter:
    """Prints the status table to `stream`; call it after every step."""

    HEADER = (f"{'step':>8} {'wall [s]':>9} {'time':>11} {'dt':>10} {'dt/dt_CFL':>9} "
              f"{'KE':>11} {'IE':>11}")

    def __init__(self, solver, stream, every=100):
        self.solver = solver
        self.stream = stream
        self.every = max(1, int(every))
        self.t0 = time.perf_counter()
        self.last = -1
        stream.write(self.HEADER + "\n")

    def internal_energy(self):
        s = self.solver
        return float(np.sum(s.m.numpy().astype(np.float64) * s.e_int.numpy()))

    def row(self):
        s = self.solver
        self.last = s.step_count
        wall = time.perf_counter() - self.t0
        ratio = s.dt / s.dt_cfl if s.dt_cfl > 0.0 else float("nan")
        log = getattr(s, "_metrics", None)
        if log is not None and log.last_step == s.step_count:
            # the metrics row of this step has the same sums
            ke, ie = log.last_ke, log.last_ie
        else:
            ke, ie = s.compute_kinetic_energy(), self.internal_energy()
        ie_str = f"{ie:11.4e}" if ie is not None else f"{'-':>11}"
        self.stream.write(f"{s.step_count:8d} {wall:9.1f} {s.time:11.4e} {s.dt:10.3e} "
                          f"{ratio:9.3f} {ke:11.4e} {ie_str}\n")

    def __call__(self, solver=None):
        if self.solver.step_count % self.every == 0:
            self.row()

    def finish(self):
        """The last row, unless the run stopped on a printed step."""
        if self.solver.step_count != self.last:
            self.row()


class EnergyBalance:
    """The energy balance of a run: the tracked energies at the start and at the end.

    The initial values are read when the object is made, before the first step.
    report() writes one table.  Its first block holds the stores whose sum the solver
    conserves (KE + IE + HE + WD + PE - LW, with - W_BC and - W_tool where the deck has grips
    or kinematic mesh bodies, and CE + CD where it has mesh bodies; solver.energy_terms) and
    their sum; the
    second takes IE apart (pair-force work, the ALE transport of e_int and its parts, the
    elastic energy), rows that are inside IE and are not added again.  Every change is
    given as a percentage of |E0|, the initial sum of the stores.  A third block lists
    parts of the stores that are worth seeing on their own (the damper-kick cross term
    inside LW).  What the change of the sum leaves unexplained is the residual: the
    shift's transport of the deviatoric stress and the gaps of the axisymmetric measure,
    for which there are no counters.
    """

    def __init__(self, solver):
        self.solver = solver
        self.t0 = solver.time
        self.initial = solver.energy_terms()

    def report(self, stream):
        s = self.solver
        a, b = self.initial, s.energy_terms()
        E0, E1 = sum(a["stores"].values()), sum(b["stores"].values())
        # A deck that starts at rest with no internal energy (a tensile test driven by its
        # grips) has E0 = 0, and no percentage can be taken of it.
        big = max([abs(v) for v in list(a["stores"].values()) + list(b["stores"].values())]
                  + [1.0e-300])
        no_ref = abs(E0) <= 1.0e-12 * big
        scale = abs(E0)
        rows_in = [(("  " * d) + "- " + k, a0, v)
                   for (k, v, d), (_, a0, _) in zip(b["inside_ie"], a["inside_ie"])]
        rows_ins = [(k, a0, v) for (k, v), (_, a0) in zip(b["instruments"], a["instruments"])]
        tname = "total E = " + " + ".join(k.split()[0] for k in a["stores"]).replace("+ -", "- ")
        names = list(a["stores"]) + [tname]
        names += [r[0] for r in rows_in + rows_ins]
        w = max(len(k) for k in names) + 2
        line = "-" * (w + 50)

        def pct(d):
            return f"{'--':>11}" if no_ref else f"{100.0 * d / scale:+10.4f}%"

        def row(name, x0, x1):
            return f"{name:<{w}}{x0:13.5e}{x1:13.5e}{x1 - x0:+13.5e}{pct(x1 - x0)}"

        head = (f"\nEnergy balance, t = {self.t0:.6g} -> {s.time:.6g} ({s.step_count} steps), "
                "in the deck's units; ")
        head += ("no initial energy present, percentage change not computed" if no_ref
                 else f"changes in % of |E0| = {abs(E0):.5e}")
        out = [head, line,
               f"{'':<{w}}{'initial':>13}{'final':>13}{'change':>13}{'% of |E0|':>11}", line]
        for k in a["stores"]:
            out.append(row(k, a["stores"][k], b["stores"].get(k, 0.0)))
        out += [line, row(tname, E0, E1), line]
        if rows_in:
            out.append("IE taken apart (inside IE, not added again):")
            out += [row(*r) for r in rows_in]
            ie0, ie1 = a["stores"].get("IE internal"), b["stores"].get("IE internal")
            if ie0 is not None and "ie_sources" in b:
                d_split = b["ie_sources"] - a["ie_sources"]
                label = "  check: change of IE - (ie_pair + ie_ale"
                label += " - WD)" if any(k.startswith("WD") for k in b["stores"]) else ")"
                out.append(f"{label:<{w}}"
                           f"{'':>26}{(ie1 - ie0) - d_split:+13.5e}"
                           f"{pct((ie1 - ie0) - d_split)}")
            out.append(line)
        if rows_ins:
            out.append("parts of the stores (not added again):")
            out += [row(*r) for r in rows_ins]
            out.append(line)
        if no_ref:
            out.append(f"total E: initial {E0:.6e}, final {E1:.6e}, change {E1 - E0:+.4e}; "
                       "no initial energy present, percentage change not computed")
        else:
            out.append(f"total E: initial {E0:.6e}, final {E1:.6e}, "
                       f"change {E1 - E0:+.4e} = {100.0 * (E1 - E0) / scale:+.4f}% of |E0|")
        stream.write("\n".join(out) + "\n")

    def summary_dict(self):
        """Return a JSON-serializable dict of initial, final, and closure energy balance stores."""
        s = self.solver
        a, b = self.initial, s.energy_terms()
        E0, E1 = sum(a["stores"].values()), sum(b["stores"].values())
        big = max([abs(v) for v in list(a["stores"].values()) + list(b["stores"].values())]
                  + [1.0e-300])
        no_ref = abs(E0) <= 1.0e-12 * big
        closure_pct = None if no_ref else 100.0 * (E1 - E0) / abs(E0)
        return {
            "E0": float(E0),
            "E1": float(E1),
            "delta_E": float(E1 - E0),
            "closure_pct_E0": None if closure_pct is None else float(closure_pct),
            "stores_initial": {k.split()[0]: float(v) for k, v in a["stores"].items()},
            "stores_final": {k.split()[0]: float(v) for k, v in b["stores"].items()},
        }


def _git_commit_info():
    try:
        repo_root = Path(__file__).resolve().parents[2]
        res = subprocess.run(
            ["git", "-C", str(repo_root), "describe", "--always", "--dirty"],
            capture_output=True, text=True, timeout=2.0,
        )
        dirty_res = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=2.0,
        )
        commit = res.stdout.strip() if res.returncode == 0 else None
        dirty = bool(dirty_res.stdout.strip()) if dirty_res.returncode == 0 else None
        return commit, dirty
    except Exception:
        return None, None


def _gpu_name(solver):
    try:
        dev = getattr(solver, "device", None)
        if dev is None:
            return None
        return getattr(dev, "name", None) or str(dev)
    except Exception:
        return None


def write_run_summary(
    solver,
    balance,
    stem,
    *,
    status="completed",
    wall_time_s=0.0,
    dt_min=None,
    dt_max=None,
    min_dt_cfl_ratio=None,
    he_decrease_warnings=0,
    error=None,
    target_time=None,
    target_steps=None,
    step_limit_from_option=False,
):
    """Write `<stem>_summary.json` into the current working directory.

    A run that ended without an exception is labelled by what stopped it: "completed" when it
    reached target_time (the deck's Time.duration, or the start time plus --duration),
    "truncated_max_steps" when the deck's Time.maxSteps stopped it first (the silent truncation of
    CODE_DESCRIPTION 2.2), "stopped_at_step_option" when a --max-steps option did, and
    "stopped_early" otherwise (the viewer window closed).  Both targets count from the start of
    the original run, as the runners do, so a continued run is labelled the same way."""
    if status == "completed" and target_time is not None:
        if solver.time < float(target_time) * (1.0 - 1e-9):
            if target_steps is not None and solver.step_count >= int(target_steps):
                status = "stopped_at_step_option" if step_limit_from_option else "truncated_max_steps"
            else:
                status = "stopped_early"
    commit, git_dirty = _git_commit_info()
    payload = {
        "stem": str(stem),
        "status": status,
        "commit": commit,
        "git_dirty": git_dirty,
        "gpu": _gpu_name(solver),
        "num_particles": int(solver.num_particles),
        "steps": int(solver.step_count),
        "sim_time": float(solver.time),
        "target_time": None if target_time is None else float(target_time),
        "target_steps": None if target_steps is None else int(target_steps),
        "wall_time_s": float(wall_time_s),
        "dt_min": None if dt_min is None else float(dt_min),
        "dt_max": None if dt_max is None else float(dt_max),
        "min_dt_cfl_ratio": None if min_dt_cfl_ratio is None else float(min_dt_cfl_ratio),
        "he_decrease_warnings": int(he_decrease_warnings),
        "energy_balance": balance.summary_dict() if balance is not None else None,
        "error": error,
    }
    out_path = Path(f"{stem}_summary.json")
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
