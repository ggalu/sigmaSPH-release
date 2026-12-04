#!/usr/bin/env python3
"""
E2: the clamped elastic cantilever in its first bending mode.

Reads the tip record that tools/cantilever_e2.py writes (tip.csv: time, the geometric tip
deflection y_tip, the centroid of the particles within one spacing of the current free end, and
the energy stores) for each run directory, and measures:

- the drift of the mean position of the tip: its running mean over one Timoshenko period, at
  the start and the end of the run; the oscillation is measured about that running mean
  (half a period at each end of the record is left out);
- the period, from the upward zero crossings of the tip displacement (linear interpolation
  between samples), averaged over all whole periods after the first; its spread is the standard
  deviation of the single periods;
- the period and the damping ratio by a least-squares fit of a damped sinusoid with a linear
  drift, u = A exp(-zeta w t) sin(w t + phi) + c0 + c1 t, to the raw tip signal after the first
  half period (the main result; started from the FFT peak); the zero-crossing period and the
  maxima-based decrement below are kept as cross-checks, and they fail when the signal carries
  high-frequency content;
- the logarithmic decrement per period, delta = ln(A_k / A_{k+1}) between successive maxima of
  the tip displacement (each maximum located by a parabola through the largest sample and its
  two neighbours), given as the mean over the run and as a least-squares slope of ln A_k
  against k; the equivalent damping ratio is zeta = delta / sqrt(4 pi^2 + delta^2);
- the energy: the share of the initial energy E0 = KE(0) that is in HE (banked by the
  hourglass damper) and in -LW (the integrator) at the end, and the residual of the balance.

The period is compared with Timoshenko (0.623879 s) and Euler-Bernoulli (0.619041 s) from
tools/cantilever_reference.py. The tip displacement is drawn against time for all runs given.

Usage: python figures/e2_cantilever.py <out.pdf> <label>=<run_dir> ...
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#9400D3", "#009E73", "#56B4E9", "#E69F00", "#0072B2", "#E51E10"]
T_TIM, T_EB = 0.623879, 0.619041


def measure(run):
    d = np.genfromtxt(os.path.join(run, "tip.csv"), delimiter=",", names=True)
    t = d["t"]
    uraw = d["y_tip"] - d["y_tip"][0] if "y_tip" in d.dtype.names else d["u_tip"]
    fr = os.path.join(run, "tip_frames.nc")
    n_window = None
    if os.path.exists(fr):
        # the tip from the full particle state, in a window whose edge lies half way between two
        # layers (current x > x_end(0) - 1.5 dx0): the window of tip.csv (x > L - 2 dx0) has its
        # edge on a layer, so rows of particles cross it when the end section rotates, and the
        # mean jumps; this window holds the last two layers at every instant
        from netCDF4 import Dataset
        dd = Dataset(fr)
        dx = json.load(open(os.path.join(run, "tip_summary.json")))["dx0"]
        tt = np.asarray(dd.variables["time"][:])
        X0 = np.asarray(dd.variables["coordinates"][0])
        edge = X0[:, 0].max() - 1.5 * dx
        ys, ns, ss = [], [], []
        for k in range(len(tt)):
            X = np.asarray(dd.variables["coordinates"][k])
            w = X[:, 0] > edge
            ys.append(X[w, 1].mean()); ns.append(int(w.sum()))
            # interior slab 0.8 m < x < 0.9 m (current positions): particle shifting only
            # rearranges particles within the section there, while at the free end it moves
            # particles in and out of any window; the slab's deflection is the mode shape at
            # x = 0.85 m times the tip's, phi(0.85)/phi(1) = 0.774 for the first mode
            sl = (X[:, 0] > 0.8) & (X[:, 0] < 0.9)
            ss.append(X[sl, 1].mean())
        t = tt
        u_tip_frames = np.asarray(ys) - ys[0]
        uraw = np.asarray(ss) - ss[0]
        n_window = (min(ns), max(ns))
    # the oscillation about its running mean over one period: a slow drift of the mean position
    # (seen in the runs) would otherwise bias the zero crossings and the maxima
    dts = np.median(np.diff(t))
    w = max(3, int(round(T_TIM / dts)))
    ker = np.ones(w) / w
    mean = np.convolve(uraw, ker, mode="same")
    edge = w // 2
    valid = np.zeros(len(t), bool)
    valid[edge:len(t) - edge] = True
    u = np.where(valid, uraw - mean, 0.0)
    up = np.flatnonzero((u[:-1] < 0.0) & (u[1:] >= 0.0))
    tz = t[up] - u[up] * (t[up + 1] - t[up]) / (u[up + 1] - u[up])
    per = np.diff(tz)
    peaks = []
    for k in range(1, len(u) - 1):
        if u[k] > 0 and u[k] >= u[k - 1] and u[k] > u[k + 1]:
            a, b, c = u[k - 1], u[k], u[k + 1]
            den = a - 2 * b + c
            peaks.append(b - 0.125 * (a - c) ** 2 / den if den != 0 else b)
    # keep one maximum per period: the largest between two upward zero crossings
    A = []
    edges = np.concatenate([[t[0]], tz, [t[-1]]])
    for i in range(len(edges) - 1):
        m = (t >= edges[i]) & (t < edges[i + 1]) & (u > 0)
        if m.sum() >= 3:
            k = np.flatnonzero(m)[np.argmax(u[m])]
            if 0 < k < len(u) - 1:
                a, b, c = u[k - 1], u[k], u[k + 1]
                den = a - 2 * b + c
                A.append(b - 0.125 * (a - c) ** 2 / den if den != 0 else b)
    A = np.array(A)
    dec = np.log(A[:-1] / A[1:]) if len(A) > 1 else np.array([np.nan])
    slope = -np.polyfit(np.arange(len(A)), np.log(A), 1)[0] if len(A) > 2 else np.nan
    # least-squares fit of a damped sinusoid with a linear drift to the raw tip signal, after the
    # first half period: u = A exp(-zeta w t) sin(w_d t + phi) + c0 + c1 t; robust against the
    # high-frequency content that makes zero crossings and single maxima unreliable
    from scipy.optimize import curve_fit
    fm = t > 0.5 * T_TIM
    tf, uf = t[fm], uraw[fm] - uraw[fm].mean()
    spec = np.abs(np.fft.rfft(uf * np.hanning(len(uf))))
    freqs = np.fft.rfftfreq(len(uf), np.median(np.diff(tf)))
    f0 = freqs[1:][np.argmax(spec[1:])]
    model = lambda tt, A, z, w, ph, c0, c1: A * np.exp(-z * w * tt) * np.sin(w * tt + ph) + c0 + c1 * tt
    p0 = [0.5 * (uf.max() - uf.min()), 0.0, 2 * np.pi * f0, 0.0, 0.0, 0.0]
    best = None
    for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        p0[3] = ph
        try:
            pp, cov = curve_fit(model, tf, uf, p0=p0, maxfev=20000)
        except RuntimeError:
            continue
        rms = np.sqrt(np.mean((model(tf, *pp) - uf) ** 2))
        if best is None or rms < best[2]:
            best = (pp, cov, rms)
    pp, cov, rms = best
    sd = np.sqrt(np.diag(cov))
    T_fit = 2 * np.pi / abs(pp[2])
    zeta_fit = pp[1]
    E0 = d["E_total"][0]
    res = {"n_window": n_window, "samples": int(len(t)), "T_fit_s": float(T_fit), "T_fit_sd_s": float(T_fit * sd[2] / abs(pp[2])),
           "T_fit_vs_Timoshenko": float(T_fit / T_TIM - 1), "zeta_fit_sine": float(zeta_fit),
           "zeta_fit_sine_sd": float(sd[1]), "delta_fit_sine": float(2 * np.pi * zeta_fit),
           "amplitude_fit_m": float(abs(pp[0])), "fit_rms_m": float(rms),
           "fft_peak_Hz": float(f0),
           "drift_of_mean_m": float(mean[valid][-1] - mean[valid][0]),
           "mean_start_m": float(mean[valid][0]), "mean_end_m": float(mean[valid][-1]),
           "periods_measured": int(len(per)), "T_mean_s": float(per.mean()) if len(per) else None,
           "T_std_s": float(per.std()) if len(per) else None,
           "T_vs_Timoshenko": float(per.mean() / T_TIM - 1) if len(per) else None,
           "first_max_m": float(A[0]) if len(A) else None, "last_max_m": float(A[-1]) if len(A) else None,
           "maxima": int(len(A)), "log_decrement_mean": float(np.nanmean(dec)),
           "log_decrement_fit": float(slope),
           "zeta_fit": float(slope / math.sqrt(4 * math.pi ** 2 + slope ** 2)) if np.isfinite(slope) else None,
           "t_end_s": float(t[-1]), "E0_J": float(E0),
           "HE_end_over_E0": float(d["HE"][-1] / E0), "mLW_end_over_E0": float(d["-LW"][-1] / E0)
           if "-LW" in d.dtype.names else float(d["LW"][-1] / E0) if "LW" in d.dtype.names else None,
           "residual_end_over_E0": float(d["E_total"][-1] / E0 - 1)}
    fr = os.path.join(run, "tip_frames.nc")
    if os.path.exists(fr):
        # particles that stand beyond the free end (x > L + dx0), and the largest distance any
        # particle has moved from the lattice site it started at, normal to the beam axis and
        # beyond its section (a particle outside the deformed section), from the full state
        from netCDF4 import Dataset
        dd = Dataset(fr)
        sm = json.load(open(os.path.join(run, "tip_summary.json")))
        dx, L = sm["dx0"], 1.0
        o0 = np.argsort(np.asarray(dd.variables["id"][0]))
        X0 = np.asarray(dd.variables["coordinates"][0])[o0]
        nfr = len(dd.variables["time"])
        stray, out_sec = [], []
        for k in range(nfr):
            o = np.argsort(np.asarray(dd.variables["id"][k]))
            X = np.asarray(dd.variables["coordinates"][k])[o]
            stray.append(int((X[:, 0] > L + dx).sum()))
            # outside the section: |z| beyond the half width plus one spacing
            out_sec.append(int((np.abs(X[:, 2]) > 0.05 + dx).sum()))
        res_extra = {"frames": nfr, "beyond_end_max": int(max(stray)), "beyond_end_last": stray[-1],
                     "outside_section_max": int(max(out_sec)), "outside_section_last": out_sec[-1]}
    else:
        res_extra = {}
    s = json.load(open(os.path.join(run, "tip_summary.json")))
    res.update(res_extra)
    res.update({k: s[k] for k in ("particles", "dx0", "across_y", "steps", "wall_s", "stopped",
                                  "commit", "gpu", "date")})
    return t, u, res


def main():
    out, pairs = sys.argv[1], [a.rsplit("=", 1) for a in sys.argv[2:]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    allres = {}
    for k, (lab, run) in enumerate(pairs):
        t, u, r = measure(run)
        allres[lab] = dict(r, run=run)
        ax.plot(t / T_TIM, 1e3 * u, color=C[k % 6], lw=0.8, label=lab)
    ax.set_xlabel(r"$t / T_\mathrm{Timoshenko}$"); ax.set_ylabel("tip displacement [mm]")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out)
    with open(os.path.splitext(out)[0] + "_data.json", "w") as f:
        json.dump(allres, f, indent=1)
    for lab, r in allres.items():
        print(f"{lab}: FIT T = {r['T_fit_s']:.5f} +- {r['T_fit_sd_s']:.1e} s ({r['T_fit_vs_Timoshenko']:+.3%} vs Timoshenko), "
              f"zeta = {r['zeta_fit_sine']:.2e} +- {r['zeta_fit_sine_sd']:.1e} (delta {r['delta_fit_sine']:.2e}), "
              f"A {1e3*r['amplitude_fit_m']:.3f} mm, rms {1e3*r['fit_rms_m']:.3f} mm; window {r['n_window']}, {r['samples']} samples")
        print(f"   {lab}: drift {1e3*r['drift_of_mean_m']:+.3f} mm; T = {r['T_mean_s']:.5f} s ({r['T_vs_Timoshenko']:+.3%} vs Timoshenko, sd {r['T_std_s']:.1e}), "
              f"delta = {r['log_decrement_fit']:.4g} (mean {r['log_decrement_mean']:.4g}), zeta = {r['zeta_fit']:.3g}, "
              f"A0 {1e3*r['first_max_m']:.3f} mm -> {1e3*r['last_max_m']:.3f} mm over {r['maxima']} maxima; "
              f"HE/E0 {r['HE_end_over_E0']:.3g}, residual {r['residual_end_over_E0']:+.3g}; "
              f"{r['particles']} particles, {r['steps']} steps, {r['wall_s']} s; "
              f"beyond end (max/last) {r.get('beyond_end_max','-')}/{r.get('beyond_end_last','-')}, "
              f"outside section {r.get('outside_section_max','-')}/{r.get('outside_section_last','-')}")


if __name__ == "__main__":
    main()
