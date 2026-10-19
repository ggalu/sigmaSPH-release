# -*- coding: utf-8 -*-
"""
The host-side material cards of the Holmquist-Johnson-Cook concrete and of its
Grady-Kipp tension card: validation of the deck entries, the derived constants, the
column offsets of the HJC block of the EOS table, and the Benz-Asphaug flaw assignment.

These are the plain-Python parts of the Taichi solver's `material_models` package
(EOS004_hjc, MAT003_hjc, DAM002_hjc, DAM003_grady_kipp, on master), copied with their
bodies unchanged so that the Warp solver derives the same constants without importing
Taichi.  The device functions of those modules have their Warp counterparts in
`solid_step.py`.  The physics and the choices behind each card are described in the
docstrings of the original modules and in reports/CODE_DESCRIPTION.md §6.4, §6.6
and §6.7.
"""
import math

import numpy as np


def _get(entry, *names, default=None):
    for n in names:
        v = entry.get(n)
        if v is not None:
            return v
    return default


# --- EOS004: the HJC compaction equation of state --------------------------------

# Column offsets in the EOS table, after the 25 shared ones.
_EHJC_PC = 25       # crush pressure P_c
_EHJC_MUC = 26      # crush volumetric strain mu_c
_EHJC_K = 27        # elastic bulk modulus K = P_c / mu_c (derived)
_EHJC_PL = 28       # locking pressure P_l
_EHJC_MUPL = 29     # volumetric strain at P_l, mu_pl (the tables' "U_lock")
_EHJC_MUL = 30      # grain-density locking strain mu_L (derived)
_EHJC_K1 = 31
_EHJC_K2 = 32
_EHJC_K3 = 33
_EHJC_T = 34        # tensile strength T (positive)
_EHJC_KLOCK = 35    # slope of the crush line, (P_l - P_c)/(mu_pl - mu_c) (derived)
_EHJC_K1MU = 36     # fully dense unloading modulus per unit mu, K1/(1 + mu_L) (derived)
_EHJC_MUPB = 37     # plastic volumetric strain at B, mu_pl - P_l/K1' (derived)
HJC_EOS_COLS_END = 38


def _bc_pressure(x, K1, K2, K3):
    return x * (K1 + x * (K2 + x * K3))


def _bc_slope(x, K1, K2, K3):
    return K1 + x * (2.0 * K2 + 3.0 * x * K3)


def derive_hjc_eos(entry, rho0, where, row, error_cls=ValueError):
    """
    Validate the HJC eos card, derive K, K_lock, mu_L, K1' and mu_p(B), and fill the
    row.  Returns (K, K_fast, c_eos): the elastic bulk modulus, the stiffest slope the
    curve reaches before full density (max(K, K1'), which is what the static CFL must
    be sized on, since a crushed particle unloads at K1'), and sqrt(K/rho0).
    """
    try:
        pc = float(_get(entry, "HJC_PCRUSH", "crushPressure"))
        muc = float(_get(entry, "HJC_MUCRUSH", "crushStrain"))
        pl = float(_get(entry, "HJC_PLOCK", "lockPressure"))
        mupl = float(_get(entry, "HJC_MULOCK", "lockStrain"))
        K1 = float(_get(entry, "HJC_K1", "K1"))
        K2 = float(_get(entry, "HJC_K2", "K2"))
        K3 = float(_get(entry, "HJC_K3", "K3"))
        T = float(_get(entry, "HJC_T", "tensileStrength"))
    except (TypeError, ValueError):
        raise error_cls(
            "%s.eos: type 'hjc' requires crushPressure, crushStrain, lockPressure, "
            "lockStrain, K1, K2, K3 and tensileStrength, all numeric." % where)

    if not (pc > 0.0 and muc > 0.0):
        raise error_cls("%s.eos: crushPressure and crushStrain must be positive, got %g "
                        "and %g." % (where, pc, muc))
    if not (pl > pc and mupl > muc):
        raise error_cls(
            "%s.eos: the locking point must lie beyond the crush point, lockPressure > "
            "crushPressure and lockStrain > crushStrain; got (%g, %g) against (%g, %g)."
            % (where, mupl, pl, muc, pc))
    if not K1 > 0.0:
        raise error_cls("%s.eos: K1 must be positive, got %g." % (where, K1))
    if not T > 0.0:
        raise error_cls("%s.eos: tensileStrength must be positive, got %g." % (where, T))

    K = pc / muc
    k_lock = (pl - pc) / (mupl - muc)

    # x_B: the fully dense strain at which the BC curve reaches P_l.  mu_L follows
    # from x_B = (mu_pl - mu_L)/(1 + mu_L), and must come out in [0, mu_pl).  The
    # curve must also be monotone on [0, x_B], or the dense branch would soften
    # under further compression.
    lo, hi = 0.0, mupl
    if _bc_pressure(hi, K1, K2, K3) < pl:
        raise error_cls(
            "%s.eos: the fully dense curve K1 x + K2 x^2 + K3 x^3 does not reach "
            "lockPressure %g by x = lockStrain %g, so no grain-density locking strain "
            "mu_L >= 0 makes the curve continuous at B." % (where, pl, mupl))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _bc_pressure(mid, K1, K2, K3) < pl:
            lo = mid
        else:
            hi = mid
    x_b = 0.5 * (lo + hi)
    for i in range(65):
        if _bc_slope(x_b * i / 64.0, K1, K2, K3) <= 0.0:
            raise error_cls(
                "%s.eos: the fully dense curve is not monotone below B "
                "(dP/dx <= 0 at x = %g)." % (where, x_b * i / 64.0))
    mu_l = (mupl - x_b) / (1.0 + x_b)
    # K1' is NOT required to exceed K: the Hu et al. (2017) 20 and 44 MPa sets have
    # K1 = 17 GPa against K = 17-20 GPa, so the unloading slope barely changes through
    # AB.  That makes mu_p non-monotone in mu_max for those sets, which is why the
    # damage branch counts only positive increments of it.
    k1_mu = K1 / (1.0 + mu_l)
    mu_p_b = mupl - pl / k1_mu

    row[_EHJC_PC] = pc
    row[_EHJC_MUC] = muc
    row[_EHJC_K] = K
    row[_EHJC_PL] = pl
    row[_EHJC_MUPL] = mupl
    row[_EHJC_MUL] = mu_l
    row[_EHJC_K1] = K1
    row[_EHJC_K2] = K2
    row[_EHJC_K3] = K3
    row[_EHJC_T] = T
    row[_EHJC_KLOCK] = k_lock
    row[_EHJC_K1MU] = k1_mu
    row[_EHJC_MUPB] = mu_p_b

    k_fast = max(K, k1_mu)
    return K, k_fast, (K / rho0) ** 0.5


# --- MAT003: the HJC strength surface ---------------------------------------------


def derive_hjc_strength(entry, error_cls=ValueError):
    """Validate the HJC plasticity card; returns a dict of floats."""
    out = {}
    for key, names, default in (("fc", ("HJC_FC", "fc"), None),
                                ("A", ("JC_A", "A"), None),
                                ("B", ("JC_B", "B"), None),
                                ("N", ("HJC_N", "N"), None),
                                ("C", ("JC_C", "C"), 0.0),
                                ("Smax", ("HJC_SMAX", "Smax"), None),
                                ("eps0_dot", ("JC_EPS0_DOT", "eps0_dot"), 1.0e-3)):
        v = _get(entry, *names, default=default)
        if v is None:
            raise error_cls("HJC plasticity requires parameter %r." % key)
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            raise error_cls("HJC parameter %r must be numeric, got %r." % (key, v))
    if not out["fc"] > 0.0:
        raise error_cls("HJC fc must be positive, got %g." % out["fc"])
    for key in ("A", "B", "C"):
        if out[key] < 0.0:
            raise error_cls("HJC parameter %s must be non-negative, got %g."
                            % (key, out[key]))
    if not out["A"] > 0.0:
        raise error_cls("HJC parameter A must be positive: it is the cohesion, and at "
                        "A = 0 the return map reads the surface as 'does not yield'.")
    for key in ("N", "Smax", "eps0_dot"):
        if not out[key] > 0.0:
            raise error_cls("HJC parameter %s must be positive, got %g." % (key, out[key]))
    return out


# --- DAM002: the HJC cumulative damage law -----------------------------------------


def derive_hjc_damage(entry, error_cls=ValueError):
    """Validate the HJC damage card; returns {'D1', 'D2', 'EFMIN'}."""
    out = {}
    for key, names, default in (("D1", ("HJC_D1", "D1"), None),
                                ("D2", ("HJC_D2", "D2"), None),
                                ("EFMIN", ("HJC_EFMIN", "EFMIN"), 0.01)):
        v = None
        for n in names:
            if entry.get(n) is not None:
                v = entry.get(n)
                break
        if v is None:
            v = default
        if v is None:
            raise error_cls("HJC damage requires parameter %r." % key)
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            raise error_cls("HJC damage parameter %r must be numeric, got %r." % (key, v))
        if not out[key] > 0.0:
            raise error_cls("HJC damage parameter %s must be positive, got %g."
                            % (key, out[key]))
    return out


# --- DAM003: Grady-Kipp tensile damage with Weibull flaws --------------------------


def derive_grady_kipp(entry, K, G, rho0, T_default, error_cls=ValueError):
    """Validate the `damage.tension` card of an HJC material.

    K, G and rho0 are the intact elastic constants, from which E and c_l follow;
    T_default is the HJC tensile strength, the default reference strength.  Returns a
    dict with m, k, E, c_l, c_g, seed and the reference pair.
    """
    if not isinstance(entry, dict):
        raise error_cls("tension: expected an object.")
    model = str(entry.get("model") or "").lower()
    if model not in ("gradykipp", "grady_kipp"):
        raise error_cls("tension: model must be 'gradyKipp', got %r." % entry.get("model"))
    for key in entry:
        if key not in ("model", "m", "referenceStrength", "referenceVolume",
                       "crackSpeedFactor", "seed", "flawCap"):
            raise error_cls("tension: unknown key %r." % key)

    def num(key, default):
        v = entry.get(key, default)
        if v is None:
            raise error_cls("tension: %s is required." % key)
        try:
            return float(v)
        except (TypeError, ValueError):
            raise error_cls("tension: %s must be numeric, got %r." % (key, v))

    m = num("m", 8.0)
    sigma_ref = num("referenceStrength", T_default)
    # No default: a volume carries the deck's length unit, and a default in mm^3 would
    # be wrong by 1e9 in a deck written in metres without anything noticing.
    V_ref = num("referenceVolume", None)
    cg_fac = num("crackSpeedFactor", 0.4)
    seed = entry.get("seed", 0)
    if not m > 0.0:
        raise error_cls("tension: m must be positive, got %g." % m)
    if not sigma_ref > 0.0:
        raise error_cls("tension: referenceStrength must be positive, got %g." % sigma_ref)
    if not V_ref > 0.0:
        raise error_cls("tension: referenceVolume must be positive, got %g." % V_ref)
    if not 0.0 < cg_fac <= 1.0:
        raise error_cls("tension: crackSpeedFactor must be in (0, 1], got %g." % cg_fac)
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        raise error_cls("tension: seed must be an integer, got %r." % seed)
    if seed < 0:
        raise error_cls("tension: seed must be non-negative, got %d." % seed)
    cap = entry.get("flawCap", True)
    if not isinstance(cap, bool):
        raise error_cls("tension: flawCap must be true or false, got %r." % cap)

    E = 9.0 * K * G / (3.0 * K + G)
    c_l = math.sqrt((K + 4.0 * G / 3.0) / rho0)
    eps_ref = sigma_ref / E
    k = 1.0 / (V_ref * eps_ref ** m)
    return {"m": m, "k": k, "E": E, "c_l": c_l, "c_g": cg_fac * c_l, "seed": seed,
            "flawCap": cap,
            "referenceStrength": sigma_ref, "referenceVolume": V_ref, "eps_ref": eps_ref}


def assign_flaws(V, k, m, seed, return_list=False):
    """Benz-Asphaug flaw assignment for one material.

    V: the particles' volumes.  Flaw j (1-based) has activation strain
    (j / (k V_tot))^(1/m) and goes to a particle drawn with probability V_i / V_tot;
    drawing stops at the flaw that gives the last empty particle its first one.
    Returns (eps_min, eps_max, n) per particle, and with return_list the explicit
    (particle, eps) pairs as well, for the test that checks the compact form.
    """
    V = np.asarray(V, dtype=np.float64)
    N = V.size
    if N == 0:
        z = np.zeros(0)
        return (z, z, z) if not return_list else (z, z, z, np.zeros(0, int), z)
    rng = np.random.default_rng(seed)
    p = V / V.sum()
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    draws = []
    covered = np.zeros(N, dtype=bool)
    n_cov = 0
    batch = max(1024, int(N * (math.log(N) + 5.0)))
    while n_cov < N:
        d = np.searchsorted(cdf, rng.random(batch), side="right").astype(np.int64)
        np.minimum(d, N - 1, out=d)
        draws.append(d)
        covered[d] = True
        n_cov = int(covered.sum())
        batch = max(1024, N)
    draws = np.concatenate(draws)
    # Truncate at the flaw that covers the last particle.
    _, first = np.unique(draws, return_index=True)
    stop = int(first.max()) + 1
    draws = draws[:stop]
    j = np.arange(1, stop + 1, dtype=np.float64)
    eps = (j / (k * V.sum())) ** (1.0 / m)
    n = np.bincount(draws, minlength=N).astype(np.float64)
    _, first = np.unique(draws, return_index=True)
    rev = draws[::-1]
    _, last_rev = np.unique(rev, return_index=True)
    last = stop - 1 - last_rev
    eps_min = eps[first]
    eps_max = eps[last]
    if return_list:
        return eps_min, eps_max, n, draws, eps
    return eps_min, eps_max, n
