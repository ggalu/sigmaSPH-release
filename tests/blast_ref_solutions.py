# -*- coding: utf-8 -*-
"""
Exact and reference solutions for the Eulerian blast CFD benchmarks of
tests/test_eulerian_blast_physics.py. NumPy and SciPy only, no GPU and no Warp:
the reference must be independent of the scheme it checks. What is here:

    riemann_star, riemann_exact          exact Riemann solution (ideal gas)
    incident_shock_state                 star state of a diaphragm problem
    reflected_shock_state                state behind a shock reflected at a wall
    jwl_cj                               Chapman-Jouguet state of a JWL preset
    sedov_shock_radius, sedov_fit_exponent,
    sedov_fit_lambda, sedov_blast_energy  point explosion, published solution

The Sedov normalisation is R(t) = (Lambda E t^2 / rho0)^(1/3). The energy of a
Sod hot spot, a sphere of radius R_c at pressure p_c in ambient gas of pressure
p_a, is E = 4 pi R_c^3 (p_c - p_a) / (3 (gamma - 1)).
"""
import numpy as np
from scipy.optimize import brentq


# --------------------------------------------------------------------------- #
#  Exact Riemann solution of the ideal-gas Euler equations, states at rest
# --------------------------------------------------------------------------- #
def _f_and_df(g, p, rho_k, p_k):
    """f_k(p) and df_k/dp of Toro (2015) eq. (4.2), exact derivatives."""
    if p <= p_k:
        c_k = np.sqrt(g * p_k / rho_k)
        z = (g - 1.0) / (2.0 * g)
        f = 2.0 * c_k / (g - 1.0) * ((p / p_k) ** z - 1.0)
        df = 2.0 * c_k / (g - 1.0) * z / p * (p / p_k) ** z
    else:
        A = 2.0 / ((g + 1.0) * rho_k)
        B = (g - 1.0) * p_k / (g + 1.0)
        s = np.sqrt(A / (B + p))
        f = (p - p_k) * s
        df = s * (1.0 - (p - p_k) / (2.0 * (B + p)))
    return f, df


def _rho_star_side(g, p, rho_k, p_k):
    """Density adjacent to the contact on side k for star pressure p."""
    if p <= p_k:
        return rho_k * (p / p_k) ** (1.0 / g)
    return rho_k * ((g + 1.0) * p + (g - 1.0) * p_k) / ((g - 1.0) * p + (g + 1.0) * p_k)


def riemann_star(g, rho_l, p_l, rho_r, p_r, itmax=200):
    """Star pressure and velocity, both initial states at rest (Newton on f_L+f_R)."""
    p = 0.5 * (p_l + p_r)
    for _ in range(itmax):
        f_l, df_l = _f_and_df(g, p, rho_l, p_l)
        f_r, df_r = _f_and_df(g, p, rho_r, p_r)
        F = f_l + f_r
        dF = max(df_l + df_r, 1.0e-300)
        pt = p - F / dF
        if pt <= 0.0:
            pt = 0.5 * p
        if abs(pt - p) <= 1.0e-13 * p:
            p = pt
            break
        p = pt
    f_l, _ = _f_and_df(g, p, rho_l, p_l)
    f_r, _ = _f_and_df(g, p, rho_r, p_r)
    u_star = 0.5 * (f_r - f_l)
    return dict(p_star=float(p), u_star=float(u_star),
                rho_l_star=_rho_star_side(g, p, rho_l, p_l),
                rho_r_star=_rho_star_side(g, p, rho_r, p_r))


def riemann_exact(g, rho_l, p_l, rho_r, p_r, x0, t, x):
    """
    Exact solution at time t of the Riemann problem with left state (rho_l, 0, p_l)
    and right state (rho_r, 0, p_r) at x0, sampled at positions x. Returns (rho, u, p).
    """
    x = np.asarray(x, dtype=float)
    st = riemann_star(g, rho_l, p_l, rho_r, p_r)
    ps, us = st["p_star"], st["u_star"]
    c_l = np.sqrt(g * p_l / rho_l)
    c_r = np.sqrt(g * p_r / rho_r)
    z = (g - 1.0) / (2.0 * g)
    xi = (x - x0) / t
    rho = np.full_like(x, rho_r)
    u = np.zeros_like(x)
    p = np.full_like(x, p_r)

    # Right wave first: everything left of it is the star state, then refined.
    if ps > p_r:  # right shock
        rho_rs = st["rho_r_star"]
        S = us * rho_rs / (rho_rs - rho_r)
        m = xi < S
        rho[m], u[m], p[m] = rho_rs, us, ps
    else:  # right rarefaction, tail at +c_r, head at u* + c*_r
        c_rs = c_r * (ps / p_r) ** z
        head = us + c_rs
        m = xi < head
        rho[m], u[m], p[m] = st["rho_r_star"], us, ps
        m = (xi >= head) & (xi < c_r)
        ratio = 2.0 / (g + 1.0) + (g - 1.0) / (g + 1.0) * xi[m] / c_r
        rho[m] = rho_r * ratio ** (2.0 / (g - 1.0))
        u[m] = -2.0 * c_r * (1.0 - ratio) / (g - 1.0)
        p[m] = p_r * ratio ** (2.0 * g / (g - 1.0))

    # Left wave: overwrites the star region to the left of the contact at x0 + u* t.
    if ps > p_l:  # left shock
        rho_ls = st["rho_l_star"]
        S = us * rho_ls / (rho_ls - rho_l)
        m = (xi > S) & (xi <= us)
        rho[m], u[m], p[m] = rho_ls, us, ps
        m = xi <= S
        rho[m], u[m], p[m] = rho_l, 0.0, p_l
    else:  # left rarefaction, head at -c_l, tail at u* - c*_l
        c_ls = c_l * (ps / p_l) ** z
        tail = us - c_ls
        m = (xi > tail) & (xi <= us)
        rho[m], u[m], p[m] = st["rho_l_star"], us, ps
        m = (xi >= -c_l) & (xi <= tail)
        ratio = 2.0 / (g + 1.0) - (g - 1.0) / (g + 1.0) * xi[m] / c_l
        rho[m] = rho_l * ratio ** (2.0 / (g - 1.0))
        u[m] = 2.0 * c_l * (1.0 - ratio) / (g - 1.0)
        p[m] = p_l * ratio ** (2.0 * g / (g - 1.0))
        m = xi < -c_l
        rho[m], u[m], p[m] = rho_l, 0.0, p_l
    return rho, u, p


def incident_shock_state(g, rho_l, p_l, rho_r, p_r):
    """State 2 behind the incident shock of the diaphragm problem (state on the
    side of the driven gas): its p_star and u_star and the density to the right."""
    st = riemann_star(g, rho_l, p_l, rho_r, p_r)
    st["c2"] = np.sqrt(g * st["p_star"] / st["rho_r_star"])
    return st


# --------------------------------------------------------------------------- #
#  Perfect-gas shock reflection at a wall
# --------------------------------------------------------------------------- #
def reflected_shock_state(g, rho2, p2, u2):
    """
    State 3 behind the shock reflected at a wall. Gas in state 2 (density rho2,
    pressure p2) moves at speed u2 towards the wall; the reflected shock runs
    back into it fast enough to bring the gas to rest. The particle velocity
    induced behind a shock of Mach number M in gas at rest is
    u_p / c = 2 (M^2 - 1) / ((g + 1) M), which is inverted for M here.
    """
    c2 = np.sqrt(g * p2 / rho2)

    def up_over_c(M):
        return 2.0 * (M * M - 1.0) / ((g + 1.0) * M)

    M = brentq(lambda M: up_over_c(M) - u2 / c2, 1.0 + 1.0e-12, 1.0e6,
               xtol=1.0e-14, rtol=8.9e-16)
    p3 = p2 * (1.0 + 2.0 * g / (g + 1.0) * (M * M - 1.0))
    rho3 = rho2 * (g + 1.0) * M * M / ((g - 1.0) * M * M + 2.0)
    return dict(p3=float(p3), rho3=float(rho3), M=float(M), S_r=float(M * c2))


# --------------------------------------------------------------------------- #
#  Chapman-Jouguet state of a JWL preset
# --------------------------------------------------------------------------- #
def _jwl_f_v(v, A, B, R1, R2, omega):
    return (A * (1.0 - omega / (R1 * v)) * np.exp(-R1 * v)
            + B * (1.0 - omega / (R2 * v)) * np.exp(-R2 * v))


def jwl_cj(preset):
    """
    Chapman-Jouguet state of a JWL preset along the Rayleigh line of the
    prescribed detonation velocity D, from the unreacted state
    (rho0, E0 / rho0, p0_unreacted). The Rayleigh line p(v) = p_ray(v) and the
    Hugoniot p = f(v) + omega rho0 e / v with e(v) from the energy jump are
    intersected for the relative volume v = rho0 / rho; the root with v nearest
    one is the CJ state. Units follow the preset (mm, GPa, ms for HE8701).
    """
    rho0 = float(preset["rho0"]); A = float(preset["A"]); B = float(preset["B"])
    R1 = float(preset["R1"]); R2 = float(preset["R2"]); om = float(preset["omega"])
    D = float(preset["D"]); E0 = float(preset["E0"])
    p0 = float(preset.get("p0_unreacted", 0.0)); vmin = float(preset.get("vmin", 0.1))
    e0 = E0 / rho0

    def p_ray(v):
        return p0 + rho0 * D * D * (1.0 - v)

    def e_ray(v):
        return e0 + 0.5 * (p_ray(v) + p0) * (1.0 - v) / rho0

    def resid(v):
        return p_ray(v) - (_jwl_f_v(v, A, B, R1, R2, om) + om * rho0 * e_ray(v) / v)

    lo = max(vmin * 1.01, 0.05)
    vs = np.linspace(1.0 - 1.0e-9, lo, 4000)
    rs = np.array([resid(v) for v in vs])
    v = None
    for i in range(len(vs) - 1):
        if rs[i] == 0.0 or rs[i] * rs[i + 1] < 0.0:
            v = brentq(resid, vs[i + 1], vs[i], xtol=1.0e-14)
            break
    if v is None:
        raise RuntimeError("jwl_cj: no Hugoniot-Rayleigh root found on the Rayleigh line")
    p_cj = float(p_ray(v))
    return dict(v=float(v), rho_cj=rho0 / v, p_cj=p_cj,
                u_cj=float(D * (1.0 - v)), e_cj=float(e_ray(v)))

# --------------------------------------------------------------------------- #
#  Sedov point explosion in 3D: published similarity solution
# --------------------------------------------------------------------------- #
# R(t) = lambda_3 (E t^2 / rho0)^(1/5) with the exponent fixed at 2/5 by
# dimensional analysis in three dimensions ([E t^2 / rho0] = L^5) and lambda_3
# the published similarity constant of the exact solution (Taylor 1950;
# von Neumann 1950; Lazar'ias, Bennett & Hood 1974). The constant is taken
# from that literature rather than recomputed, because the similarity ODE of
# the point explosion passes through a sonic critical point that makes an
# own integration of the same equation a fragile reference; the measured
# dependence R ~ t^(2/5) and the fit of the constant in the stage tests are
# the checks.
SEDOV_LAMBDA_3D = {1.4: 1.033, 5.0 / 3.0: 1.003}


def sedov_shock_radius(t, E=1.0, rho0=1.0, g=1.4):
    """Published shock radius lambda_3 (E t^2 / rho0)^(1/5) of a 3D point
    explosion."""
    C = SEDOV_LAMBDA_3D[float(g)]
    return C * (np.asarray(t, dtype=float) ** 2 * E / rho0) ** (1.0 / 5.0)


def sedov_fit_exponent(t, R, t_min=0.0):
    """Least-squares exponent of R against t over the window t >= t_min."""
    t = np.asarray(t, dtype=float); R = np.asarray(R, dtype=float)
    m = t >= t_min
    return float(np.polyfit(np.log(t[m]), np.log(R[m]), 1)[0])


def sedov_fit_lambda(t, R, E=1.0, rho0=1.0, t_min=0.0):
    """
    Least-squares constant lambda_3 of R = lambda_3 (E t^2 / rho0)^(1/5) over
    the window t >= t_min, and the residuals of R against the fit in percent.
    """
    t = np.asarray(t, dtype=float); R = np.asarray(R, dtype=float)
    m = t >= t_min
    tau = (t[m] ** 2 * E / rho0) ** (1.0 / 5.0)
    C = float(np.sum(R[m] * tau) / np.sum(tau * tau))
    res = 100.0 * (R[m] - C * tau) / R[m]
    return C, float(np.max(np.abs(res)))


def sedov_blast_energy(R_c, p_c, p_a, g):
    """Energy of a Sod hot spot: sphere of radius R_c at p_c in gas at p_a."""
    return 4.0 * np.pi * R_c ** 3 * (p_c - p_a) / (3.0 * (g - 1.0))
