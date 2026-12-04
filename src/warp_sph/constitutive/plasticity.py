# -*- coding: utf-8 -*-
"""
Plasticity and Strength Return Mapping Subroutines.

Implements:
- Elastic (no return mapping)
- Linear J2 radial return with isotropic hardening
- Johnson-Cook radial return via bracketed Newton-bisection
- Holmquist-Johnson-Cook (HJC) pressure- and rate-dependent strength return mapping
- Zerilli-Armstrong radial return via bracketed Newton-bisection
- Low density foam (LAMÉ 4.26) cap return at the skeleton yield stress
"""
import warp as wp
from .common import (
    zero33,
    frob2,
    HSV_LDF_DEV,
    HSV_LDF_EV,
    HSV_PAIR,
    HSV_FP_P,
    CM_G,
    CM_T0,
    CM_TM,
    LDF_EPSA,
    ldf_sig_bar,
    ldf_switch,
    FP_PHI0,
    FP_A0,
    FP_A1,
    FP_A2,
    FP_B0,
    FP_B1,
    FP_B2,
    FP_BETA,
    FP_P0,
    FP_K,
    HJS_A,
    HJS_B,
    HJS_C,
    HJS_EPS0,
    HJS_FC,
    HJS_GK_ON,
    HJS_N,
    HJS_SMAX,
    HJS_T,
    JC_A,
    JC_B,
    JC_C,
    JC_EPS0,
    JC_M,
    JC_N,
    LIN_A,
    LIN_B,
    ZA_C0,
    ZA_C1,
    ZA_C2,
    ZA_C3,
    ZA_C4,
    ZA_C5,
    ZA_EPS0,
    ZA_N,
)


@wp.func
def _jc_residual(
    d: float,
    vm: float,
    G: float,
    A: float,
    B: float,
    n: float,
    C: float,
    eps0_dot: float,
    m_temp: float,
    eps_p: float,
    dt: float,
):
    eps_tot = eps_p + d
    sig_strain = A
    dsig_strain = float(0.0)
    if eps_tot > 0.0 and B > 0.0 and n > 0.0:
        sig_strain = sig_strain + B * wp.pow(eps_tot, n)
        if eps_tot > 1.0e-12:
            dsig_strain = n * B * wp.pow(eps_tot, n - 1.0)
    rate = float(1.0)
    if dt > 0.0 and eps0_dot > 0.0:
        rate = (d / dt) / eps0_dot
    m_rate = float(1.0)
    dm_rate = float(0.0)
    if rate > 1.0 and C > 0.0:
        m_rate = 1.0 + C * wp.log(rate)
        dm_rate = C / wp.max(1.0e-12, d)
    sig_y = sig_strain * m_rate * m_temp
    dsig_y = (dsig_strain * m_rate + sig_strain * dm_rate) * m_temp
    return vm - 3.0 * G * d - sig_y, -3.0 * G - dsig_y


@wp.func
def jc_radial_return(
    s_trial: wp.mat33,
    G: float,
    A: float,
    B: float,
    n: float,
    C: float,
    eps0_dot: float,
    T0: float,
    Tm: float,
    m: float,
    eps_p: float,
    temp: float,
    dt: float,
):
    """MAT002_johnson_cook.jc_radial_return: bracketed Newton-bisection on the
    consistency condition, T* frozen at the step start. Returns (s_new, d_eps_p)."""
    s_new = s_trial
    d_eps = float(0.0)
    if G > 0.0 and A > 0.0:
        vm = wp.sqrt(1.5 * frob2(s_trial))
        m_temp = float(1.0)
        if Tm > T0 and temp > T0:
            t_star = wp.min(1.0, wp.max(0.0, (temp - T0) / (Tm - T0)))
            m_temp = wp.max(0.0, 1.0 - wp.pow(t_star, m))
        sig_strain0 = A
        if eps_p > 0.0 and B > 0.0 and n > 0.0:
            sig_strain0 = sig_strain0 + B * wp.pow(eps_p, n)
        sig_y0 = sig_strain0 * m_temp
        if vm > sig_y0:
            if sig_y0 <= 0.0:
                s_new = zero33()
                d_eps = vm / (3.0 * G)
            else:
                lo = float(0.0)
                hi = (vm - sig_y0) / (3.0 * G)
                d_ref = float(0.0)
                if dt > 0.0 and eps0_dot > 0.0 and C > 0.0:
                    d_ref = dt * eps0_dot
                if d_ref > 0.0 and d_ref < hi:
                    g_ref, dg_ref = _jc_residual(d_ref, vm, G, A, B, n, C, eps0_dot, m_temp, eps_p, dt)
                    if g_ref > 0.0:
                        lo = d_ref
                    else:
                        hi = d_ref
                d_eps = hi
                if lo > 0.0:
                    d_eps = lo
                done = int(0)
                for _it in range(40):
                    if done == 0:
                        g, dg = _jc_residual(d_eps, vm, G, A, B, n, C, eps0_dot, m_temp, eps_p, dt)
                        if g > 0.0:
                            lo = d_eps
                        else:
                            hi = d_eps
                        if wp.abs(g) <= 1.0e-6 * vm or hi - lo <= 1.0e-6 * hi:
                            done = 1
                        else:
                            d_new = d_eps - g / dg
                            if not (d_new > lo and d_new < hi):
                                if lo > 0.0:
                                    d_new = wp.sqrt(lo * hi)
                                else:
                                    d_new = 0.5 * hi
                            if wp.abs(d_new - d_eps) <= 1.0e-6 * d_eps:
                                done = 1
                            d_eps = d_new
                sig_y_final = wp.max(0.0, vm - 3.0 * G * d_eps)
                s_new = s_trial * (sig_y_final / vm)
    return s_new, d_eps


@wp.func
def j2_radial_return(s_trial: wp.mat33, G: float, sy: float, H: float, eps_p: float):
    """MAT001_linear_plasticity.j2_radial_return."""
    s_new = s_trial
    d_eps = float(0.0)
    if G > 0.0:
        vm = wp.sqrt(1.5 * frob2(s_trial))
        if sy <= 0.0:
            s_new = zero33()
            d_eps = vm / (3.0 * G)
        else:
            sigma_y = sy + H * eps_p
            if vm > sigma_y and (3.0 * G + H) > 0.0:
                d_eps = (vm - sigma_y) / (3.0 * G + H)
                s_new = s_trial * ((sigma_y + H * d_eps) / vm)
    return s_new, d_eps


@wp.func
def hjc_yield_stress(
    p: float,
    D: float,
    eps_rate: float,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
) -> float:
    """MAT003 hjc_yield_stress."""
    fc = cm[mi, off + HJS_FC]
    A = cm[mi, off + HJS_A]
    ps = p / fc
    rate = 1.0 + cm[mi, off + HJS_C] * wp.log(wp.max(1.0, eps_rate / cm[mi, off + HJS_EPS0]))
    sig = float(0.0)
    if ps >= 0.0:
        sig = (A * (1.0 - D) + cm[mi, off + HJS_B] * wp.pow(ps, cm[mi, off + HJS_N])) * rate
    else:
        sig = wp.max(0.0, A * (1.0 - D) + A * ps * fc / cm[mi, off + HJS_T]) * rate
    return fc * wp.min(sig, cm[mi, off + HJS_SMAX])


@wp.func
def za_flow_stress(
    ep: float,
    d: float,
    dt: float,
    temp: float,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
    s_g: float,
):
    """Zerilli-Armstrong flow stress and its derivative in the increment d:
    sigma_y = s_g [C0 + (C1 + C2 sqrt(ep)) exp(-C3 T + C4 T ln r) + C5 ep^n], with ep the
    plastic strain at the end of the increment, r = max(1, (d/dt)/eps0) and T the absolute
    temperature.  C1 = 0 gives the fcc form, C2 = 0 the bcc form."""
    C1 = cm[mi, off + ZA_C1]
    C2 = cm[mi, off + ZA_C2]
    C4T = cm[mi, off + ZA_C4] * temp
    C5 = cm[mi, off + ZA_C5]
    n = cm[mi, off + ZA_N]
    eps0 = cm[mi, off + ZA_EPS0]
    lnr = float(0.0)
    dlnr = float(0.0)
    if dt > 0.0 and eps0 > 0.0 and d > dt * eps0:
        lnr = wp.log((d / dt) / eps0)
        dlnr = 1.0 / d
    th = wp.exp(-cm[mi, off + ZA_C3] * temp + C4T * lnr)
    sq = float(0.0)
    dsq = float(0.0)
    if ep > 0.0:
        sq = wp.sqrt(ep)
        if ep > 1.0e-12:
            dsq = 0.5 / sq
    hard = float(0.0)
    dhard = float(0.0)
    if ep > 0.0 and C5 > 0.0 and n > 0.0:
        hard = C5 * wp.pow(ep, n)
        if ep > 1.0e-12:
            dhard = n * C5 * wp.pow(ep, n - 1.0)
    therm = C1 + C2 * sq
    sig = cm[mi, off + ZA_C0] + therm * th + hard
    dsig = C2 * dsq * th + therm * th * C4T * dlnr + dhard
    return s_g * sig, s_g * dsig


@wp.func
def za_radial_return(
    s_trial: wp.mat33,
    G: float,
    eps_p: float,
    rate_prev: float,
    temp: float,
    dt: float,
    cm: wp.array2d(dtype=float),
    mi: int,
    off: int,
    s_g: float,
):
    """Zerilli-Armstrong radial return: the consistency condition vm - 3 G d = sigma_y(ep + d, d/dt)
    solved by bracketed Newton-bisection, as jc_radial_return solves it, with T frozen at the step
    start.  The plastic strain rate of the last step, rate_prev, gives the first trial increment.
    Returns (s_new, d_eps_p, sigma_y), sigma_y being the flow stress at the end of the step."""
    s_new = s_trial
    d_eps = float(0.0)
    vm = wp.sqrt(1.5 * frob2(s_trial))
    sig_y0, _ds0 = za_flow_stress(eps_p, 0.0, dt, temp, cm, mi, off, s_g)
    sig_y = sig_y0
    if G > 0.0 and vm > sig_y0:
        if sig_y0 <= 0.0:
            s_new = zero33()
            d_eps = vm / (3.0 * G)
        else:
            lo = float(0.0)
            hi = (vm - sig_y0) / (3.0 * G)
            d_eps = 0.5 * hi
            d_prev = rate_prev * dt
            if d_prev > 0.0 and d_prev < hi:
                d_eps = d_prev
            done = int(0)
            for _it in range(40):
                if done == 0:
                    sy, dsy = za_flow_stress(eps_p + d_eps, d_eps, dt, temp, cm, mi, off, s_g)
                    g = vm - 3.0 * G * d_eps - sy
                    if g > 0.0:
                        lo = d_eps
                    else:
                        hi = d_eps
                    if wp.abs(g) <= 1.0e-6 * vm or hi - lo <= 1.0e-6 * hi:
                        done = 1
                    else:
                        d_new = d_eps - g / (-3.0 * G - dsy)
                        if not (d_new > lo and d_new < hi):
                            if lo > 0.0:
                                d_new = wp.sqrt(lo * hi)
                            else:
                                d_new = 0.5 * hi
                        if wp.abs(d_new - d_eps) <= 1.0e-6 * d_eps:
                            done = 1
                        d_eps = d_new
            sig_y = wp.max(0.0, vm - 3.0 * G * d_eps)
            s_new = s_trial * (sig_y / vm)
    return s_new, d_eps, sig_y


# --------------------------------------------------------------------------- #
#  Generic Subroutine Interface (§3)
# --------------------------------------------------------------------------- #
@wp.func
def ustrength_elastic(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    dot_eps_dev: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """Pure elastic response (§3 uniform interface): deviatoric stress unchanged, plastic increment zero."""
    return s_trial, float(0.0)


@wp.func
def ustrength_linear(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    dot_eps_dev: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """Linear J2 radial return with isotropic hardening and damage softening (§3 uniform interface)."""
    G = cm[mat_id, CM_G]
    s_d = wp.max(0.0, 1.0 - damage)
    if s_d <= 0.0:
        if G > 0.0:
            vm_t = wp.sqrt(1.5 * frob2(s_trial))
            return zero33(), vm_t / (3.0 * G)
        return zero33(), float(0.0)
    s_g = s_d * sy_scale
    sy = s_g * cm[mat_id, off + LIN_A]
    H = s_g * cm[mat_id, off + LIN_B]
    return j2_radial_return(s_trial, G, sy, H, eps_p)


@wp.func
def ustrength_johnson_cook(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    dot_eps_dev: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """Johnson-Cook radial return with thermal, rate and damage softening (§3 uniform interface)."""
    G = cm[mat_id, CM_G]
    s_d = wp.max(0.0, 1.0 - damage)
    if s_d <= 0.0:
        if G > 0.0:
            vm_t = wp.sqrt(1.5 * frob2(s_trial))
            return zero33(), vm_t / (3.0 * G)
        return zero33(), float(0.0)
    s_g = s_d * sy_scale
    A = s_g * cm[mat_id, off + JC_A]
    B = s_g * cm[mat_id, off + JC_B]
    n = cm[mat_id, off + JC_N]
    C = cm[mat_id, off + JC_C]
    eps0 = cm[mat_id, off + JC_EPS0]
    T0 = cm[mat_id, CM_T0]
    Tm = cm[mat_id, CM_TM]
    m = cm[mat_id, off + JC_M]
    return jc_radial_return(s_trial, G, A, B, n, C, eps0, T0, Tm, m, eps_p, temp, dt)


@wp.func
def ustrength_hjc(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    dot_eps_dev: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """HJC strength return map at specified pressure and damage (§3 uniform interface)."""
    G = cm[mat_id, CM_G]
    p_y = p_prev
    D_y = damage
    if cm[mat_id, off + HJS_GK_ON] > 0.5:
        p_y = wp.max(p_y, 0.0)
        D_y = 1.0 - (1.0 - D_y) * (1.0 - damage_t)
    sy = hjc_yield_stress(p_y, D_y, dot_eps_dev, cm, mat_id, off)
    if sy > 0.0:
        return j2_radial_return(s_trial, G, sy, 0.0, eps_p)
    elif G > 0.0:
        vm_t = wp.sqrt(1.5 * frob2(s_trial))
        return zero33(), vm_t / (3.0 * G)
    return s_trial, float(0.0)


@wp.func
def ustrength_zerilli_armstrong(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    dot_eps_dev: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """Zerilli-Armstrong radial return with damage softening (§3 uniform interface).  Writes the
    model's two history entries: the flow stress at the end of the step (slot0, output
    "flow_stress") and the plastic strain rate of the step (slot0 + 1), which starts the next
    step's iteration."""
    G = cm[mat_id, CM_G]
    s_d = wp.max(0.0, 1.0 - damage)
    if s_d <= 0.0:
        hsv[slot0, p_id] = 0.0
        hsv[slot0 + 1, p_id] = 0.0
        if G > 0.0:
            vm_t = wp.sqrt(1.5 * frob2(s_trial))
            return zero33(), vm_t / (3.0 * G)
        return zero33(), float(0.0)
    s_new, d_eps, sig_y = za_radial_return(s_trial, G, eps_p, hsv[slot0 + 1, p_id], temp, dt,
                                           cm, mat_id, off, s_d * sy_scale)
    hsv[slot0, p_id] = sig_y
    rate = float(0.0)
    if dt > 0.0:
        rate = d_eps / dt
    hsv[slot0 + 1, p_id] = rate
    return s_new, d_eps


@wp.func
def ustrength_low_density_foam(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    dot_eps_dev: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """Low density foam return map (§3 uniform interface, LAMÉ 4.26).  The yield stress of the
    von Mises return is 1.5 (sig_bar - p_skel): the pressure the return map holds constant is the
    total pressure, so subtracting the skeleton part p_skel of the last step and multiplying by
    3 / 2 puts the deviatoric stress of a uniaxial-strain crush on the plateau sig_bar of the
    manual at once.  p_skel is p_prev (last step's total pressure) minus the air pressure the
    equation of state wrote into pair, so it is exact.  The map writes the model's two history
    entries (sig_bar, output "foam_sig_bar", and p_skel, output "foam_p_skel"), accumulates the
    deviatoric strain ldf_dev that switches A on in sig_bar, and reads the volumetric strain
    ldf_ev the equation of state wrote last step."""
    G = cm[mat_id, CM_G]
    ldf_dev = hsv[HSV_LDF_DEV, p_id] + dt * dot_eps_dev
    hsv[HSV_LDF_DEV, p_id] = ldf_dev
    h = ldf_switch(ldf_dev, cm[mat_id, off + LDF_EPSA])
    sig_bar = sy_scale * ldf_sig_bar(h, hsv[HSV_LDF_EV, p_id], cm, mat_id, off)
    p_skel = p_prev - hsv[HSV_PAIR, p_id]
    hsv[slot0, p_id] = sig_bar
    hsv[slot0 + 1, p_id] = p_skel
    sy = 1.5 * wp.max(0.0, sig_bar - p_skel)
    if sy > 0.0:
        return j2_radial_return(s_trial, G, sy, 0.0, eps_p)
    elif G > 0.0:
        vm_t = wp.sqrt(1.5 * frob2(s_trial))
        return zero33(), vm_t / (3.0 * G)
    return s_trial, float(0.0)


@wp.func
def ustrength_foam_plasticity(
    dt: float,
    s_trial: wp.mat33,
    eps_p: float,
    damage: float,
    damage_t: float,
    temp: float,
    p_prev: float,
    tr_d: float,
    sy_scale: float,
    cm: wp.array2d(dtype=float),
    mat_id: int,
    off: int,
    hsv: wp.array2d(dtype=float),
    slot0: int,
    p_id: int,
) -> tuple[wp.mat33, float]:
    """Foam plasticity 3D return map (LAMÉ 4.27, Neilsen et al. 2006).
    Integrates volumetric strain e_kk, updates maximum solid volume fraction phi, forms the
    elastic trial pressure p_tr = p_prev - K dt tr(D) (compression-positive), and returns
    (s, p) to the ellipsoidal yield surface with mixed associated/radial flow direction.
    Writes p^{n+1} to HSV_FP_P for ueos_foam_plasticity to read in pressure_damage_kernel."""
    G = cm[mat_id, CM_G]
    K = cm[mat_id, off + FP_K]
    phi0 = cm[mat_id, off + FP_PHI0]
    ekk = hsv[slot0, p_id] + dt * tr_d
    hsv[slot0, p_id] = ekk
    phi_prev = wp.max(hsv[slot0 + 1, p_id], phi0)
    phi = wp.min(1.0, wp.max(phi_prev, phi0 * wp.exp(-ekk)))
    hsv[slot0 + 1, p_id] = phi

    s_d = wp.max(0.0, 1.0 - damage)
    if s_d <= 0.0:
        hsv[HSV_FP_P, p_id] = 0.0
        hsv[slot0 + 2, p_id] = 0.0
        hsv[slot0 + 3, p_id] = 0.0
        if G > 0.0:
            vm_t = wp.sqrt(1.5 * frob2(s_trial))
            return zero33(), vm_t / (3.0 * G)
        return zero33(), float(0.0)

    scale = s_d * sy_scale
    a = scale * (cm[mat_id, off + FP_A0] + cm[mat_id, off + FP_A1] * wp.pow(phi, cm[mat_id, off + FP_A2]))
    B0 = scale * cm[mat_id, off + FP_B0]
    b_comp = scale * (cm[mat_id, off + FP_B0] + cm[mat_id, off + FP_B1] * wp.pow(phi, cm[mat_id, off + FP_B2]))
    p_off = cm[mat_id, off + FP_P0]
    beta = cm[mat_id, off + FP_BETA]

    s_cur = s_trial
    p = p_prev - K * dt * tr_d
    b = B0
    if p - p_off >= 0.0:
        b = b_comp

    vm = wp.sqrt(1.5 * frob2(s_cur))
    f = (vm * vm) / (a * a) + ((p - p_off) * (p - p_off)) / (b * b) - 1.0
    d_eps_eq = float(0.0)

    if f > 0.0:
        done = int(0)
        for _it in range(50):
            if done == 0:
                if f <= 1.0e-6:
                    done = 1
                else:
                    df_ds = (3.0 / (a * a)) * s_cur
                    df_dtr = -2.0 * (p - p_off) / (3.0 * b * b)
                    n_a = wp.sqrt(frob2(df_ds) + 3.0 * df_dtr * df_dtr)
                    ga_dev = df_ds / wp.max(n_a, 1.0e-30)
                    ga_iso = df_dtr / wp.max(n_a, 1.0e-30)

                    n_r = wp.sqrt(frob2(s_cur) + 3.0 * p * p)
                    gr_dev = ga_dev
                    gr_iso = ga_iso
                    if n_r > 1.0e-30:
                        gr_dev = s_cur / n_r
                        gr_iso = -p / n_r

                    g_dev_raw = (1.0 - beta) * ga_dev + beta * gr_dev
                    g_iso_raw = (1.0 - beta) * ga_iso + beta * gr_iso
                    n_g = wp.sqrt(frob2(g_dev_raw) + 3.0 * g_iso_raw * g_iso_raw)
                    g_dev = g_dev_raw / wp.max(n_g, 1.0e-30)
                    g_iso = g_iso_raw / wp.max(n_g, 1.0e-30)
                    g_kk = 3.0 * g_iso

                    s_dot_g = wp.trace(s_cur * g_dev)
                    denom = (6.0 * G / (a * a)) * s_dot_g - (2.0 * K * (p - p_off) / (b * b)) * g_kk
                    if denom <= 1.0e-30:
                        done = 1
                    else:
                        dgam = f / denom
                        s_cur = s_cur - 2.0 * G * dgam * g_dev
                        p = p + K * dgam * g_kk
                        d_eps_eq = d_eps_eq + wp.sqrt(2.0 / 3.0) * dgam
                        b = B0
                        if p - p_off >= 0.0:
                            b = b_comp
                        vm = wp.sqrt(1.5 * frob2(s_cur))
                        f = (vm * vm) / (a * a) + ((p - p_off) * (p - p_off)) / (b * b) - 1.0

    hsv[HSV_FP_P, p_id] = p
    hsv[slot0 + 2, p_id] = a
    hsv[slot0 + 3, p_id] = b
    return s_cur, d_eps_eq
