# -*- coding: utf-8 -*-
"""
Console output of the runners: the messages go to a log file, the terminal shows a status table.

Warp writes a line for every module it loads, and its native code writes CUDA errors and
warnings straight to the file descriptors 1 and 2, past Python's sys.stdout.  To keep those
lines off the terminal, redirect_messages() points both descriptors at a log file and returns a
separate stream on the original terminal.  Everything else, the solver's own prints included,
then lands in the log; only what is written to the returned stream reaches the terminal.

StatusPrinter writes one row every `every` steps: the step, the elapsed wall-clock time, the
simulated time, dt, dt divided by the acoustic limit dt_CFL = CFL h / c_max (the solver's
`dt_cfl`), and the kinetic and internal energy summed over the particles.  dt/dt_CFL is 1 when
the sound speed sets the step and below 1 when another limit does (the acceleration criterion
or the hourglass damper's cap).
"""
import os
import sys
import time
import traceback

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
        ie = self.internal_energy()
        ie_str = f"{ie:11.4e}" if ie is not None else f"{'-':>11}"
        self.stream.write(f"{s.step_count:8d} {wall:9.1f} {s.time:11.4e} {s.dt:10.3e} "
                          f"{ratio:9.3f} {s.compute_kinetic_energy():11.4e} {ie_str}\n")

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
