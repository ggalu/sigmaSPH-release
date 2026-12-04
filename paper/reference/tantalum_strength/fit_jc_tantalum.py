#!/usr/bin/env python3
"""
Johnson-Cook constants for the tantalum of E3, from two sources at hand:

- A, B, n from the quasi-static compression test of the H.C. Starck Tri-lab plate (Buchheit et al.,
  SAND2014-17645, Fig. 3.5, centre, through-thickness, 0.001/s, 20 C), read from the 300 dpi raster
  (buchheit2014_fig3.5_center_TT.csv); A fixed at 190 MPa, the measured onset of yield (tension
  160-190 MPa, compression about 195 MPa), B and n fitted up to a true strain of 0.6.
- C and m from the multiscale strength model of Becker et al. (LLNL-TR-417075, 2009, "version 2";
  Eqs. 1-7 and 11, Table 1), evaluated at zero pressure and at the saturated dislocation density of its
  Eq. 7, as its own Fig. 3 does: sigma_e = M [tau_a + phi_A tau_hat + tau* (tau_p + phi_T tau_hat)],
  phi_A = 1, phi_T = 0, tau_hat = beta b G0 sqrt(rho), v = eps_dot M / (eta rho b),
  tau* = (tau_Therm^5 + tau_Drag^5)^(1/5).
  C (first variant, not used) is the least-squares slope of sigma/sigma(1e-3/s) against ln(eps_dot/1e-3) at 293 K over the
  range named on the command line (default 1e3 to 1e6 /s); it is not credible, because the model's
  quasi-static saturated strength (102 MPa) lies far below the test and the model's rate sensitivity
  is stated by its authors to be too high. The C used is anchored on absolute strengths: the model's
  saturated strength at 1e3-1e5 /s (the plastic rates of the spall zone are 5e3-2.3e4 /s) against the
  measured curve at a strain of 0.5. m is fitted to
  sigma(T)/sigma(293 K) = 1 - T*^m at 1e4 /s over 293-1000 K (the range of the model's MD data),
  T* = (T - 293)/(Tm - 293), Tm = 3269 K as in the library card.
Becker et al. state that the model's rate sensitivity is "significantly greater than in the
experiments" at low rates and its temperature sensitivity smaller; the fit inherits both.

Usage: python fit_jc_tantalum.py [rate_lo rate_hi]
"""
import sys
import numpy as np
from scipy.optimize import curve_fit

# Becker et al. (2009), Table 1
b, tau_a, tau_p0, c0, v0t = 2.86e-10, 15.0, 525.0, 2000.0, 1e-9
a0, a_t, b0, b_t, chi0, chi1 = 2.3643, 1127.0, 0.2757, 2548.0, 37.166, 0.03075
phiA, phiT, eta, rho0s, epsN, S0, n_s = 1.0, 0.0, 1.0, 1.1266e11, 1.0, 650.0, 0.59
beta, G0, M = 0.4, 69000.0, 3.08


def sigma_sat(rate, T):
    rho = rho0s * (rate / epsN + S0) ** n_s                      # Eq. 7
    v = rate * M / (eta * rho * b)                                # Eq. 1
    e = b0 + T / b_t
    t_th = a0 * np.exp(T / a_t) * (np.exp(e * np.log(v / c0 + v0t)) - np.exp(e * np.log(v0t)))  # Eq. 4
    x = min(v / c0, 0.999999)
    t_dr = max(chi0 * (x - chi1) / np.sqrt(1 - x * x), 0.0)      # Eq. 5
    ts = (t_th ** 5 + t_dr ** 5) ** 0.2                           # Eq. 6
    that = beta * b * G0 * np.sqrt(rho)                           # Eq. 11, P = 0 (MPa)
    return M * (tau_a + phiA * that + ts * (tau_p0 + phiT * that))   # Eq. 2


def main():
    lo, hi = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (1e3, 1e6)
    T0, Tm, e0 = 293.0, 3269.0, 1e-3
    s_qs = sigma_sat(e0, T0)
    print(f"Becker model, saturated, 293 K: sigma(1e-3/s) = {s_qs:.0f} MPa")
    for r in (1e-3, 1e0, 1e3, 1e4, 1e5, 1e6, 1e7):
        print(f"  rate {r:8.0e}/s: sigma = {sigma_sat(r, T0):7.0f} MPa, ratio {sigma_sat(r, T0)/s_qs:.3f}")
    rates = np.logspace(np.log10(lo), np.log10(hi), 30)
    ratio = np.array([sigma_sat(r, T0) / s_qs for r in rates])
    x = np.log(rates / e0)
    C = float(np.sum((ratio - 1) * x) / np.sum(x * x))           # through (0, 1)
    print(f"C = {C:.4f} (fit of sigma/sigma_qs = 1 + C ln(rate/1e-3) over {lo:g}-{hi:g} /s, through the origin); "
          f"rms {np.sqrt(np.mean((1 + C * x - ratio) ** 2)):.3f}")
    # C anchored on absolute strengths: the model's saturated strength at the impact rates against
    # the measured quasi-static curve at large strain (Buchheit, A + B eps^n at eps = 0.5), because the
    # model's own quasi-static saturated strength (102 MPa) lies far below the test (440 MPa at 0.5)
    A_, B_, n_ = 190.0, 358.9, 0.495
    s_meas = A_ + B_ * 0.5 ** n_
    r2 = np.logspace(3, 5, 30)
    ra = np.array([sigma_sat(r, T0) / s_meas for r in r2])
    x2 = np.log(r2 / e0)
    C2 = float(np.sum((ra - 1) * x2) / np.sum(x2 * x2))
    print(f"C = {C2:.4f} anchored: model sigma_sat(rate, 293 K) / measured sigma(eps = 0.5) = {s_meas:.0f} MPa "
          f"over 1e3-1e5 /s; at 1e3, 1e4, 1e5: model {sigma_sat(1e3,T0):.0f}, {sigma_sat(1e4,T0):.0f}, "
          f"{sigma_sat(1e5,T0):.0f} MPa, JC {s_meas*(1+C2*np.log(1e3/e0)):.0f}, {s_meas*(1+C2*np.log(1e4/e0)):.0f}, "
          f"{s_meas*(1+C2*np.log(1e5/e0)):.0f} MPa")
    Ts = np.linspace(T0, 1000.0, 30)
    rt = np.array([sigma_sat(1e4, T) / sigma_sat(1e4, T0) for T in Ts])
    ts = (Ts - T0) / (Tm - T0)
    m, _ = curve_fit(lambda t, m: 1 - t ** m, ts[1:], rt[1:], p0=[0.5])
    print(f"m = {m[0]:.3f} (fit of sigma(T)/sigma(293 K) = 1 - T*^m at 1e4/s, 293-1000 K); "
          f"rms {np.sqrt(np.mean((1 - ts[1:] ** m[0] - rt[1:]) ** 2)):.3f}")
    for T in (293, 500, 700, 1000, 1500, 2000):
        print(f"  T {T:5.0f} K: model ratio {sigma_sat(1e4, T)/sigma_sat(1e4, T0):.3f}, JC {1 - ((T - T0)/(Tm - T0)) ** m[0]:.3f}")


if __name__ == "__main__":
    main()
