# -*- coding: utf-8 -*-
"""
The host-side material cards of the Holmquist-Johnson-Cook concrete and of its
Grady-Kipp tension card, and of the Zerilli-Armstrong strength: validation of the deck entries, the derived constants, the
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


# --- the Zerilli-Armstrong strength ------------------------------------------------


def derive_zerilli_armstrong(entry, error_cls=ValueError):
    """Validate the Zerilli-Armstrong plasticity card; returns a dict of floats.  The flow stress is
    sigma_y = C0 + (C1 + C2 sqrt(eps_p)) exp(-C3 T + C4 T ln(eps_dot / eps0_dot)) + C5 eps_p^n,
    with T the absolute temperature (C3 and C4 in 1/K) and the rate ratio floored at one.  The bcc
    form has C2 = 0, the fcc form C1 = C5 = 0; at least one of C0, C1, C2 must be positive, so
    that the material has a yield stress at zero plastic strain or acquires one as it hardens."""
    out = {}
    for key, default in (("C0", 0.0), ("C1", 0.0), ("C2", 0.0), ("C3", 0.0), ("C4", 0.0),
                         ("C5", 0.0), ("n", 1.0), ("eps0_dot", 1.0e-3), ("T0", 293.0)):
        v = entry.get(key, default)
        if v is None:
            raise error_cls("Zerilli-Armstrong plasticity requires parameter %r." % key)
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            raise error_cls("Zerilli-Armstrong parameter %r must be numeric, got %r." % (key, v))
    for key in ("C0", "C1", "C2", "C3", "C4", "C5"):
        if out[key] < 0.0:
            raise error_cls("Zerilli-Armstrong parameter %s must be non-negative, got %g."
                            % (key, out[key]))
    if not (out["C0"] > 0.0 or out["C1"] > 0.0 or out["C2"] > 0.0):
        raise error_cls("Zerilli-Armstrong needs C0, C1 or C2 positive: with all three zero the "
                        "flow stress vanishes at zero plastic strain.")
    for key in ("n", "eps0_dot", "T0"):
        if not out[key] > 0.0:
            raise error_cls("Zerilli-Armstrong parameter %s must be positive, got %g."
                            % (key, out[key]))
    return out


# --- the LAMÉ 4.26 low density foam --------------------------------------------------


def derive_ldf_eos(entry, error_cls=ValueError):
    """Validate the low density foam eos card (LAMÉ manual 4.26); returns a dict of floats with
    keys A, B, C, epsA, nair, p0, phi, jMin.  The skeleton hardens as
    sig_bar = A H + B (1 + C eps_v), with eps_v = J - 1 negative in compression and the switch H
    rising over epsA of accumulated deviatoric strain; phi is the relative volume the cells
    collapse to, jMin the fraction of the closing range kept free so that the air pressure stays
    finite, and p0 the air pressure at the reference density (nair = 0 switches the air term
    off).  The values are read in the working unit system, pressure in GPa."""
    out = {}
    for key, names, default in (("A", ("LDF_A", "A"), None),
                                ("B", ("LDF_B", "B"), None),
                                ("C", ("LDF_C", "C"), 0.0),
                                ("epsA", ("LDF_EPSA", "epsA"), 0.0),
                                ("nair", ("LDF_NAIR", "nair"), 1.0),
                                ("p0", ("LDF_P0", "p0"), 0.0),
                                ("phi", ("LDF_PHI", "phi"), None),
                                ("jMin", ("LDF_JMIN", "jMin"), 1.0e-3)):
        v = _get(entry, *names, default=default)
        if v is None:
            raise error_cls("low density foam requires parameter %r." % key)
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            raise error_cls("low density foam parameter %r must be numeric, got %r." % (key, v))
    for key in ("A", "nair", "p0"):
        if out[key] < 0.0:
            raise error_cls("low density foam parameter %s must be non-negative, got %g."
                            % (key, out[key]))
    if not out["B"] > 0.0:
        raise error_cls("low density foam parameter B must be positive: it is the crush stress "
                        "of the skeleton, and at B = 0 the foam offers no resistance.")
    if not 0.0 <= out["phi"] < 1.0:
        raise error_cls("low density foam parameter phi, the relative volume the cells collapse "
                        "to, must lie in [0, 1), got %g." % out["phi"])
    if not 0.0 < out["jMin"] <= 1.0:
        raise error_cls("low density foam parameter jMin must lie in (0, 1], got %g."
                        % out["jMin"])
    if out["epsA"] < 0.0:
        raise error_cls("low density foam parameter epsA, the deviatoric strain the switch rises "
                        "over, must be non-negative, got %g." % out["epsA"])
    return out


def derive_foam_plasticity(entry, error_cls=ValueError):
    """Validate the foam plasticity card (LAMÉ manual 4.27, Neilsen et al. 2006); returns a dict
    of floats with keys phi, A0, A1, A2, B0, B1, B2, beta, p0."""
    out = {}
    for key, names, default in (("phi", ("FP_PHI0", "phi", "phi0"), None),
                                ("A0", ("FP_A0", "A0"), None),
                                ("A1", ("FP_A1", "A1"), 0.0),
                                ("A2", ("FP_A2", "A2"), 1.0),
                                ("B0", ("FP_B0", "B0"), None),
                                ("B1", ("FP_B1", "B1"), 0.0),
                                ("B2", ("FP_B2", "B2"), 1.0),
                                ("beta", ("FP_BETA", "beta"), 0.0),
                                ("p0", ("FP_P0", "p0"), 0.0)):
        v = _get(entry, *names, default=default)
        if v is None:
            raise error_cls("foam_plasticity requires parameter %r." % key)
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            raise error_cls("foam_plasticity parameter %r must be numeric, got %r." % (key, v))
    if not 0.0 < out["phi"] <= 1.0:
        raise error_cls("foam_plasticity parameter phi must lie in (0, 1], got %g." % out["phi"])
    for key in ("A0", "B0"):
        if not out[key] > 0.0:
            raise error_cls("foam_plasticity parameter %s must be positive, got %g." % (key, out[key]))
    for key in ("A1", "A2", "B1", "B2"):
        if out[key] < 0.0:
            raise error_cls("foam_plasticity parameter %s must be non-negative, got %g." % (key, out[key]))
    if not 0.0 <= out["beta"] <= 1.0:
        raise error_cls("foam_plasticity parameter beta must lie in [0, 1], got %g." % out["beta"])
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
    dict with m, k, E, c_l, c_g, seed and the reference pair, and the lengths of the two
    options that give the card a length of its own (CODE_DESCRIPTION 6.7): crackGrowthLength,
    a fixed R_s (0 when absent: R_s = dx0/2), and flawCellSize with flawsPerCell, flaws on a
    fixed grid of cells (0 and None when absent: the Benz-Asphaug draw over the particles).
    """
    if not isinstance(entry, dict):
        raise error_cls("tension: expected an object.")
    model = str(entry.get("model") or "").lower()
    if model not in ("gradykipp", "grady_kipp"):
        raise error_cls("tension: model must be 'gradyKipp', got %r." % entry.get("model"))
    for key in entry:
        if key not in ("model", "m", "referenceStrength", "referenceVolume",
                       "crackSpeedFactor", "seed", "flawCap", "crackGrowthLength",
                       "flawCellSize", "flawsPerCell"):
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
    lengths = {}
    for key in ("crackGrowthLength", "flawCellSize", "flawsPerCell"):
        if key in entry:
            lengths[key] = num(key, None)
            if not lengths[key] > 0.0:
                raise error_cls("tension: %s must be positive, got %g." % (key, lengths[key]))
    if "flawsPerCell" in lengths and "flawCellSize" not in lengths:
        raise error_cls("tension: flawsPerCell needs flawCellSize.")

    E = 9.0 * K * G / (3.0 * K + G)
    c_l = math.sqrt((K + 4.0 * G / 3.0) / rho0)
    eps_ref = sigma_ref / E
    k = 1.0 / (V_ref * eps_ref ** m)
    return {"m": m, "k": k, "E": E, "c_l": c_l, "c_g": cg_fac * c_l, "seed": seed,
            "flawCap": cap,
            "crackGrowthLength": lengths.get("crackGrowthLength", 0.0),
            "flawCellSize": lengths.get("flawCellSize", 0.0),
            "flawsPerCell": lengths.get("flawsPerCell"),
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


_EULER_GAMMA = 0.5772156649015329
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _splitmix64(z):
    """The SplitMix64 finaliser on a uint64 array (Steele, Lea and Flood 2014): a bijection
    whose outputs pass the usual tests of uniformity, used here as a counter-based generator."""
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _cell_uniforms(seed, cells, n):
    """n uniforms in (0, 1) for each cell (rows of the int64 array cells, shape (C, 3)), a
    function of (seed, cell indices, flaw index) alone, so that a cell's stream does not depend
    on which other cells are occupied or in which order they are listed."""
    with np.errstate(over="ignore"):
        h = _splitmix64(np.full(len(cells), np.uint64(seed) * np.uint64(0x632BE59BD9B4E019)))
        for a in range(3):
            h = _splitmix64(h ^ cells[:, a].astype(np.int64).view(np.uint64))
        j = np.arange(1, n + 1, dtype=np.uint64)
        u = _splitmix64(h[:, None] ^ (j[None, :] * np.uint64(0xD1B54A32D192ED03)))
    # the top 53 bits, shifted off zero
    return ((u >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)


def assign_flaws_grid(x, V, k, m, seed, cell, per_cell=None, return_cells=False):
    """Flaws on a fixed grid of cubic cells of edge `cell` (flawCellSize), for one material in 3D.

    The grid is anchored at the origin of the deck, so that it does not depend on the particle
    spacing.  In each cell the flaws are a Poisson process in the activation strain with the
    Weibull intensity k cell^3 m eps^(m-1): the cumulative count Lambda = k cell^3 eps^m of the
    j-th flaw is the sum of j unit exponentials, eps_j = (Lambda_j / (k cell^3))^(1/m).  The
    process is truncated at Lambda = mu, the mean number of flaws per cell: per_cell
    (flawsPerCell) if given, otherwise the mean that the Benz-Asphaug draw gives a particle of
    volume cell^3, ln N_c + gamma with N_c = V_tot / cell^3 (the coupon collector).  Every cell
    keeps at least its first flaw, as every particle does in assign_flaws.  Because a flaw's
    strain is set by the exponentials before it, the flaws below a given strain do not depend
    on mu, so that a small change of V_tot between two spacings moves only the truncated tail.
    The exponentials of a cell come from (seed, cell indices) alone (_cell_uniforms), so that the
    same seed gives the same flaw field at every spacing.

    x: the particles' initial positions (N, 3); V: their volumes (for N_c).  A particle inherits
    (eps_min, eps_max, n) of the cell that holds its initial position.  Returns these three per
    particle, and with return_cells also (cells, eps_min, eps_max, n) per occupied cell and mu.
    """
    x = np.asarray(x, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    N = len(x)
    if N == 0:
        z = np.zeros(0)
        return (z, z, z) if not return_cells else (z, z, z, np.zeros((0, 3), np.int64), z, z, z, 0.0)
    ijk = np.floor(x / cell).astype(np.int64)
    cells, inv = np.unique(ijk, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    kv = k * cell ** 3
    if per_cell is None:
        mu = math.log(max(V.sum() / cell ** 3, 1.0)) + _EULER_GAMMA
    else:
        mu = float(per_cell)
    # enough exponentials that the sum of n of them exceeds mu in every cell (Poisson tail far
    # below 1e-12 per cell); a cell that does not is drawn again with twice as many
    n_draw = int(math.ceil(mu + 12.0 * math.sqrt(mu) + 20.0))
    while True:
        lam = np.cumsum(-np.log(_cell_uniforms(seed, cells, n_draw)), axis=1)
        if (lam[:, -1] > mu).all():
            break
        n_draw *= 2
    cnt = np.maximum((lam <= mu).sum(axis=1), 1)
    eps = (lam / kv) ** (1.0 / m)
    c_min = eps[:, 0]
    c_max = eps[np.arange(len(cells)), cnt - 1]
    c_n = cnt.astype(np.float64)
    out = (c_min[inv], c_max[inv], c_n[inv])
    if return_cells:
        return out + (cells, c_min, c_max, c_n, mu)
    return out


# --- Orthotropic Elasticity (Anderson split & AUTODYN) ---------------------------

def derive_orthotropic_elasticity(entry, rho0, where, error_cls=ValueError):
    """
    Validate the orthotropic elasticity card, form the compliance matrix S and stiffness C,
    verify thermodynamic stability (positive definiteness), and compute K_eff, c_p_max, and
    c0_eff.
    """
    def _val(*names, required=True, default=None):
        for n in names:
            if n in entry and entry[n] is not None:
                try:
                    return float(entry[n])
                except (ValueError, TypeError):
                    raise error_cls(f"{where}.strength: '{n}' must be a numeric value")
        if required and default is None:
            raise error_cls(f"{where}.strength: orthotropic material requires '{names[0]}'")
        return default

    E1 = _val("E1", "Ex", "E11")
    E2 = _val("E2", "Ey", "E22")
    E3 = _val("E3", "Ez", "E33")
    nu12 = _val("nu12", "pr12", "poissonRatio12")
    nu23 = _val("nu23", "pr23", "poissonRatio23")
    nu31 = _val("nu31", "pr31", "poissonRatio31")
    G12 = _val("G12", "Gxy")
    G23 = _val("G23", "Gyz")
    G31 = _val("G31", "Gzx")

    if not (E1 > 0.0 and E2 > 0.0 and E3 > 0.0):
        raise error_cls(f"{where}.strength: Young's moduli E1, E2, E3 must be positive, got ({E1}, {E2}, {E3})")
    if not (G12 > 0.0 and G23 > 0.0 and G31 > 0.0):
        raise error_cls(f"{where}.strength: shear moduli G12, G23, G31 must be positive, got ({G12}, {G23}, {G31})")

    # Construct 6x6 compliance matrix in Voigt notation:
    # [eps_11, eps_22, eps_33, 2 eps_23, 2 eps_31, 2 eps_12]^T
    S = np.zeros((6, 6), dtype=np.float64)
    S[0, 0] = 1.0 / E1
    S[1, 1] = 1.0 / E2
    S[2, 2] = 1.0 / E3
    S[0, 1] = S[1, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[2, 0] = S[0, 2] = -nu31 / E3
    S[3, 3] = 1.0 / G23
    S[4, 4] = 1.0 / G31
    S[5, 5] = 1.0 / G12

    # Check positive-definiteness of compliance matrix
    eigs = np.linalg.eigvalsh(S)
    if np.any(eigs <= 0.0):
        raise error_cls(f"{where}.strength: compliance matrix S is not positive-definite (minimum eigenvalue {eigs.min():g}); "
                        "check that Poisson's ratios and moduli satisfy thermodynamic stability bounds")

    C = np.linalg.inv(S)

    # Effective bulk modulus (volumetric compliance of orthotropic solid)
    K_eff = float(np.sum(C[:3, :3]) / 9.0)
    if K_eff <= 0.0:
        raise error_cls(f"{where}.strength: effective bulk modulus K_eff must be positive, got {K_eff:g}")

    # Maximum acoustic wave speed bound from Christoffel acoustic tensor:
    # Check principal directions and 45-degree diagonal directions
    c_diag_max = max(float(C[0, 0]), float(C[1, 1]), float(C[2, 2]))
    c_12 = 0.25 * (float(C[0, 0]) + float(C[1, 1]) + 2.0 * (float(C[0, 1]) + 2.0 * float(C[5, 5])))
    c_23 = 0.25 * (float(C[1, 1]) + float(C[2, 2]) + 2.0 * (float(C[1, 2]) + 2.0 * float(C[3, 3])))
    c_31 = 0.25 * (float(C[2, 2]) + float(C[0, 0]) + 2.0 * (float(C[2, 0]) + 2.0 * float(C[4, 4])))
    c_max_sq = max(c_diag_max, c_12, c_23, c_31)
    c_p_max = float(math.sqrt(c_max_sq / rho0))
    c0_eff = float(math.sqrt(K_eff / rho0))

    # Parse initial material frame (3x3 rotation matrix)
    frame_raw = entry.get("materialFrame", entry.get("material_frame", None))
    R = np.eye(3, dtype=np.float32)
    if frame_raw is not None:
        try:
            arr = np.array(frame_raw, dtype=np.float64)
            if arr.shape != (3, 3):
                raise ValueError
            # Check orthogonality
            diff = np.max(np.abs(arr.T @ arr - np.eye(3)))
            det = np.linalg.det(arr)
            if diff > 1.0e-3 or abs(det - 1.0) > 1.0e-3:
                raise error_cls(f"{where}.strength: materialFrame must be a right-handed orthogonal rotation matrix (det = +1), "
                                f"got det = {det:g}, orthogonality error = {diff:g}")
            R = arr.astype(np.float32)
        except Exception as e:
            if isinstance(e, error_cls):
                raise
            raise error_cls(f"{where}.strength: materialFrame must be a 3x3 array/list of floats, got {frame_raw!r}")

    return {
        "C": C.astype(np.float32),
        "S": S.astype(np.float32),
        "K_eff": K_eff,
        "c_p_max": c_p_max,
        "c0_eff": c0_eff,
        "material_frame": R,
        "E1": E1, "E2": E2, "E3": E3,
        "nu12": nu12, "nu23": nu23, "nu31": nu31,
        "G12": G12, "G23": G23, "G31": G31,
    }

