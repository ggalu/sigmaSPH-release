# -*- coding: utf-8 -*-
"""
Plot the evolution of the conserved quantities of a run from its global metrics file
`<scene>_metrics.csv`, which run_warp.py and run_warp_simulation.py write by default
(src/warp_sph/metrics_log.py; CODE_DESCRIPTION §2.3).

The question it answers.  On a free body with no external actions, the total energy, the
linear momentum and the angular momentum are conserved by the continuous equations.  The
discrete solver conserves the linear momentum exactly, the angular momentum only
approximately (the pair force is not central, §6.5), and the energy up to the terms of the
ledger (§7).  The figures show how far each quantity moves during the run, and, for the
energy, which store the change goes into.

Called from the command line, the tool opens two interactive windows (matplotlib's toolbar
zooms and pans; a click on a legend entry hides or shows its curve):

  Energy     a. the stores of the ledger (KE, IE, HE, WD, CE, CD, PE, -LW, -W_BC, -W_tool,
                whichever the run has and that do not stay zero) and their sum E_total, in
                the deck's units;
             b. the change of each store and of E_total, (X - X0) / E_ref, which shows where
                the energy goes;
             c. the change of the total alone, (E - E0) / E_ref, the conservation error.
             E_ref is |E0|.  A run that starts without energy (a tensile test driven by its
             grips) has E0 = 0, and E_ref is then the largest sum of |stores| reached in the
             run, so that the error is measured against the energy that has passed through.
  Momentum   a. the components of the linear momentum P = Sum m v;
             b. its change |P - P0| relative to sqrt(2 M KE0), the momentum scale of the
                initial motion (M omega R_g for a rigid rotation, |P0| for a translation);
             c. the components of the angular momentum L about the mass centre;
             d. its change, (L - L0) / |L0|, signed along L0.
             Components that stay zero (Pz and Lx, Ly in plane strain) are left out.  When a
             run starts at rest, or without rotation, the scale does not exist and panels b
             and d show the absolute changes instead.  An axisymmetric run has only the axial
             momentum Px, per radian, and no angular momentum.

With several files the curves of each file share one colour, the components of a vector are
told apart by the line style (solid, dashed, dotted for the components shown), and the energy figure shows only
E_total and its change.  The tool also prints, per file, the initial and final value and the
largest relative change of each conserved quantity.

What it does not establish.  The momenta are those of the SPH particles alone: grips
(mW_BC), kinematic mesh bodies (mW_tool), contact (CE, CD) and gravity (PE) act on them from
outside, so on such a run P and L change on purpose, and the figure says so in its title.  The
inline hourglass damper's work is not booked in HE (TODO item 55), so that its loss appears
as a drift of E_total.  A relative change below about 1e-7 is float32 round-off.  The time
resolution is that of the file, Output.metricsInterval steps.

Usage:
    python tools/plot_metrics.py 04-01_spinning_beam_elastic_metrics.csv --omega 5
    python tools/plot_metrics.py a_metrics.csv b_metrics.csv           # compare runs
    python tools/plot_metrics.py run_metrics.csv --save run --no-show  # run_energy.png, run_momentum.png
Without a display (an SSH session) the figures are saved instead of shown.
"""
import argparse
import math
import os

import numpy as np

COLOURS = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]
STORES = ["KE", "IE", "HE", "WD", "CE", "CD", "PE", "mLW", "mW_BC", "mW_tool"]
LABEL = {"mLW": "−LW", "mW_BC": "−W_BC", "mW_tool": "−W_tool"}
EXTERNAL = {"mW_BC": "grips", "mW_tool": "kinematic mesh bodies", "CE": "contact",
            "PE": "gravity"}
STYLES = ["-", "--", ":"]


def significant(comps):
    """The components that are not round-off: larger than 1e-9 of the largest component."""
    big = max(float(np.max(np.abs(v))) for v in comps.values())
    keep = {c: v for c, v in comps.items() if float(np.max(np.abs(v))) > 1.0e-9 * big}
    return keep or dict(list(comps.items())[-1:])


class Run:
    """One metrics file, with the derived series the figures need."""

    def __init__(self, path, omega):
        self.path = path
        self.name = os.path.basename(path).replace("_metrics.csv", "")
        d = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
        if d.size < 2:
            raise SystemExit(f"{path}: fewer than two rows, nothing to plot")
        self.d = d
        self.t = d["t"] * omega / (2.0 * math.pi) if omega else d["t"]
        self.stores = [s for s in STORES if self.nonzero(s)]   # stores that stay zero are left out
        self.external = [EXTERNAL[c] for c in EXTERNAL if self.nonzero(c)]
        self.axi = not self.has("Lz") and not self.has("Py")

        E = d["E_total"]
        self.E0 = float(E[0])
        if self.E0 != 0.0:
            self.E_ref, self.E_ref_name = abs(self.E0), "|E0|"
        else:
            tot = sum(np.abs(d[s]) for s in self.stores)
            self.E_ref, self.E_ref_name = float(np.max(tot)) or 1.0, "max Σ|store|"
        self.dE = (E - self.E0) / self.E_ref

        # the scales of the initial motion, as in metrics_log.py
        comps = ["x"] if self.axi else ["x", "y", "z"]
        P = np.stack([d["P" + c] for c in comps], axis=1)
        self.P = significant({c: d["P" + c] for c in comps})
        self.P_scale = math.sqrt(2.0 * float(d["M"][0]) * float(d["KE"][0]))
        dP = np.linalg.norm(P - P[0], axis=1)
        if self.P_scale > 0.0:
            self.dP, self.dP_label = dP / self.P_scale, "|P − P0| / √(2 M KE0)"
        else:
            self.P_scale, self.dP, self.dP_label = 1.0, dP, "|P − P0|"
        self.L = {}
        if not self.axi:
            L = np.stack([d["L" + c] for c in ("x", "y", "z")], axis=1)
            self.L = significant({c: d["L" + c] for c in ("x", "y", "z")})
            n0 = float(np.linalg.norm(L[0]))
            dL = L - L[0]
            if n0 > 1.0e-6 * self.P_scale * float(d["Rg"][0]):
                sign = np.where(dL @ L[0] < 0.0, -1.0, 1.0)
                self.L_scale = n0
                self.dL, self.dL_label = sign * np.linalg.norm(dL, axis=1) / n0, "(L − L0) / |L0|"
            else:
                self.L_scale = 1.0
                self.dL, self.dL_label = np.linalg.norm(dL, axis=1), "|L − L0|"

    def has(self, c):
        return c in self.d.dtype.names and np.any(np.isfinite(self.d[c]))

    def nonzero(self, c):
        return self.has(c) and np.any(self.d[c] != 0.0)

    def summary(self):
        d = self.d
        rows = [("E_total", d["E_total"][0], d["E_total"][-1], np.max(np.abs(self.dE)),
                 f"of {self.E_ref_name}")]
        for c, v in self.P.items():
            rows.append((f"P{c}", v[0], v[-1], np.max(np.abs(v - v[0])) / self.P_scale,
                         self.dP_label.replace("|P − P0|", f"|P{c} − P{c}0|")))
        for c, v in self.L.items():
            rows.append((f"L{c}", v[0], v[-1], np.max(np.abs(v - v[0])) / self.L_scale,
                         self.dL_label.replace("(L − L0)", f"|L{c} − L{c}0|")
                         .replace("|L − L0|", f"|L{c} − L{c}0|")))
        rows.append(("M", d["M"][0], d["M"][-1],
                     np.max(np.abs(d["M"] - d["M"][0])) / d["M"][0], "relative"))
        out = [f"{self.path}: {len(d)} rows, t = {d['t'][0]:.4g} to {d['t'][-1]:.4g}"]
        if self.external:
            out.append("  external actions: " + ", ".join(self.external)
                       + " (P and L of the particles are not conserved)")
        out.append(f"  {'quantity':<9}{'initial':>14}{'final':>14}{'largest change':>16}  measure")
        for q, a, b, m, how in rows:
            out.append(f"  {q:<9}{a:14.6e}{b:14.6e}{m:16.3e}  {how}")
        return "\n".join(out)


def legend_toggle(fig):
    """A click on a legend entry hides or shows its curve."""
    lookup = {}
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        for entry, line in zip(leg.get_lines(), [h for h in ax.get_lines() if not h.get_label().startswith("_")]):
            entry.set_picker(6)
            lookup[entry] = line

    def on_pick(event):
        line = lookup.get(event.artist)
        if line is None:
            return
        line.set_visible(not line.get_visible())
        event.artist.set_alpha(1.0 if line.get_visible() else 0.25)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)


def title(fig, runs, what):
    ext = sorted({e for r in runs for e in r.external})
    head = what + (f": {runs[0].name}" if len(runs) == 1 else f": {len(runs)} runs")
    if ext and what == "Momentum":
        head += "\nexternal actions present (" + ", ".join(ext) + "): P and L are not conserved"
    fig.suptitle(head, fontsize=11)


def energy_figure(plt, runs, xlabel):
    single = len(runs) == 1
    n = 3 if single else 2
    fig, axs = plt.subplots(n, 1, figsize=(9, 3.0 * n + 1), sharex=True, num="Energy")
    title(fig, runs, "Energy")
    if single:
        r = runs[0]
        for k, s in enumerate(r.stores):
            # beyond six stores the colours repeat with a dashed line
            c, ls = COLOURS[k % len(COLOURS)], STYLES[(k // len(COLOURS)) % 2]
            axs[0].plot(r.t, r.d[s], color=c, ls=ls, lw=1.2, label=LABEL.get(s, s))
            axs[1].plot(r.t, (r.d[s] - r.d[s][0]) / r.E_ref, color=c, ls=ls, lw=1.2,
                        label=LABEL.get(s, s))
        axs[0].plot(r.t, r.d["E_total"], color="black", lw=1.6, label="E_total")
        axs[1].plot(r.t, r.dE, color="black", lw=1.6, label="E_total")
        axs[2].plot(r.t, r.dE, color="black", lw=1.4, label="E_total")
        axs[0].set_ylabel("energy")
        axs[1].set_ylabel(f"(X − X0) / {r.E_ref_name}")
        axs[2].set_ylabel(f"(E − E0) / {r.E_ref_name}")
        axs[0].legend(fontsize=8, ncol=2)
        axs[1].legend(fontsize=8, ncol=2)
    else:
        for i, r in enumerate(runs):
            c = COLOURS[i % len(COLOURS)]
            axs[0].plot(r.t, r.d["E_total"], color=c, lw=1.3, label=r.name)
            axs[1].plot(r.t, r.dE, color=c, lw=1.3, label=r.name)
        axs[0].set_ylabel("E_total")
        axs[1].set_ylabel("(E − E0) / E_ref")
        axs[0].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
    axs[-1].set_xlabel(xlabel)
    fig.tight_layout()
    legend_toggle(fig)
    return fig


def momentum_figure(plt, runs, xlabel):
    single = len(runs) == 1
    with_L = any(r.L for r in runs)
    n = 4 if with_L else 2
    fig, axs = plt.subplots(n, 1, figsize=(9, 2.6 * n + 1), sharex=True, num="Momentum")
    title(fig, runs, "Momentum")
    for i, r in enumerate(runs):
        for k, (c_, v) in enumerate(r.P.items()):
            col = COLOURS[k] if single else COLOURS[i % len(COLOURS)]
            ls = "-" if single else STYLES[k]
            axs[0].plot(r.t, v, color=col, ls=ls, lw=1.2,
                        label=f"P{c_}" if single else f"{r.name} P{c_}")
        axs[1].plot(r.t, r.dP, color="black" if single else COLOURS[i % len(COLOURS)], lw=1.2,
                    label=None if single else r.name)
        if with_L and r.L:
            for k, (c_, v) in enumerate(r.L.items()):
                col = COLOURS[k] if single else COLOURS[i % len(COLOURS)]
                ls = "-" if single else STYLES[k]
                axs[2].plot(r.t, v, color=col, ls=ls, lw=1.2,
                            label=f"L{c_}" if single else f"{r.name} L{c_}")
            axs[3].plot(r.t, r.dL, color="black" if single else COLOURS[i % len(COLOURS)], lw=1.2,
                        label=None if single else r.name)
    labels = ["P (axial, per radian)" if all(r.axi for r in runs) else "P", runs[0].dP_label]
    if with_L:
        labels += ["L about the mass centre", next(r.dL_label for r in runs if r.L)]
    for ax, lab in zip(axs, labels):
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, ncol=2)
    axs[-1].set_xlabel(xlabel)
    fig.tight_layout()
    legend_toggle(fig)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metrics", nargs="+", help="metrics files (<scene>_metrics.csv)")
    ap.add_argument("--omega", type=float, default=None,
                    help="angular velocity, to plot against revolutions omega t / 2 pi")
    ap.add_argument("--save", default=None, metavar="PREFIX",
                    help="also write PREFIX_energy.png and PREFIX_momentum.png")
    ap.add_argument("--no-show", action="store_true",
                    help="do not open the interactive windows (saves the figures)")
    args = ap.parse_args()

    import matplotlib
    show = not args.no_show
    if show and os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("no display: the figures are saved instead of shown")
        show = False
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [Run(p, args.omega) for p in args.metrics]
    for r in runs:
        print(r.summary())
    xlabel = "revolutions ω t / 2π" if args.omega else "t"
    figs = {"energy": energy_figure(plt, runs, xlabel),
            "momentum": momentum_figure(plt, runs, xlabel)}
    prefix = args.save
    if prefix is None and not show:
        prefix = os.path.splitext(args.metrics[0])[0]
    if prefix is not None:
        for k, fig in figs.items():
            fig.savefig(f"{prefix}_{k}.png", dpi=130)
            print(f"{prefix}_{k}.png")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
