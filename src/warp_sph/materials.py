# -*- coding: utf-8 -*-
"""
Material properties database and scene parsing for the unified Warp SPH solver.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .material_library import MATERIAL_LIBRARY, MATERIAL_ALIASES

# Numerical type codes for GPU kernels
EOS_LINEAR = 0
EOS_TAIT = 1
EOS_MIE_GRUNEISEN = 2
EOS_HJC = 3
EOS_JWL = 4

PLASTICITY_NONE = 0
PLASTICITY_LINEAR = 1
PLASTICITY_JOHNSON_COOK = 2
PLASTICITY_HJC = 3

DAMAGE_NONE = 0
DAMAGE_JOHNSON_COOK = 1
DAMAGE_HJC = 2
DAMAGE_GRADY_KIPP = 3
DAMAGE_COCKS_ASHBY = 4


@dataclass
class MaterialRecord:
    name: str
    mat_id: int
    density0: float
    specific_heat: float = 500.0
    c0: float = 1000.0
    G: float = 0.0
    K: float = 1.0e9
    is_solid: bool = False
    # Specific heat as the Taichi solver reads it (materials.Material.specific_heat):
    # 'specificHeat', else the deprecated plasticity 'Cp', else 0 (no temperature).
    cv: float = 0.0
    # Per-material delta-SPH coefficient ('delta' on the material), None = scene value
    delta: Optional[float] = None
    # Johnson-Cook fracture EFMIN floor
    jc_efmin: float = 0.0

    # EOS
    eos_type: int = EOS_LINEAR
    # Tait / Linear / Mie-Gruneisen / HJC / JWL parameters packed:
    # [c0, rho0, gamma/s, gamma0/K1, K2, K3, P_crush, mu_crush, P_lock, mu_lock, T_tensile, A_jwl, B_jwl, R1_jwl, R2_jwl, omega_jwl, e0_jwl, D_jwl, v_min_jwl, v_cj_jwl]
    eos_params: np.ndarray = field(default_factory=lambda: np.zeros(20, dtype=np.float32))

    # Plasticity
    plasticity_type: int = PLASTICITY_NONE
    # [A/yieldStress, B/hardeningModulus, n, C, eps0_dot, T0, Tm, m, Cp, chi, fc_hjc, Smax_hjc]
    plasticity_params: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float32))

    # Damage
    damage_type: int = DAMAGE_NONE
    # [D1, D2, D3, D4, D5, uf, EFMIN, m_gk, V_ref_gk, cg_gk, tensile_gk, c1_ca, c2_ca, c4_ca, c5_ca, a1_ca, fn0_ca, shM_ca, shS_ca, m_ca, fmax_ca, ratemode_ca]
    damage_params: np.ndarray = field(default_factory=lambda: np.zeros(24, dtype=np.float32))
    # The merged material card, for the constants the Taichi-equivalent path derives
    # with the Taichi derive_* functions themselves (HJC, Grady-Kipp)
    raw_cfg: Dict[str, Any] = field(default_factory=dict)


def resolve_material_dict(mat_spec: Dict[str, Any]) -> Dict[str, Any]:
    """The material entry expanded against the material library exactly as the Taichi
    solver expands it (material_library.expand_material_preset): a recursive merge of the
    entry over the library card, and an entry named like a library material expanded only
    when it lacks density0, eos or strength.  A one-level merge here used to drop the
    library's other plasticity constants when a deck overrode one of them, and expanded
    fully specified entries named 'copper' or 'aluminium', which added the library's SI
    specific heat to mm-GPa-ms decks."""
    from .material_library import expand_material_preset
    lib_name = mat_spec.get("library")
    if lib_name is not None:
        key = MATERIAL_ALIASES.get(str(lib_name).lower(), str(lib_name).lower())
        if key not in MATERIAL_LIBRARY:
            raise ValueError(f"Unknown material library entry: {lib_name}")
    return expand_material_preset(mat_spec)


def parse_material(mat_spec: Dict[str, Any], mat_id: int) -> MaterialRecord:
    """Parse a material configuration into a MaterialRecord with packed parameters."""
    cfg = resolve_material_dict(mat_spec)
    name = str(cfg.get("name", f"mat_{mat_id}"))
    rho0 = float(cfg["density0"])
    cp = float(cfg.get("specificHeat", 500.0))
    _cv = cfg.get("specificHeat", cfg.get("SPECIFIC_HEAT"))
    if _cv is None:
        _pl = (cfg.get("strength") or {}).get("plasticity")
        if isinstance(_pl, dict):
            _cv = _pl.get("Cp", _pl.get("JC_CP"))
    cv = 0.0 if _cv is None else float(_cv)
    mat_delta = cfg.get("mat_delta", cfg.get("delta"))

    eos_params = np.zeros(20, dtype=np.float32)
    plasticity_params = np.zeros(12, dtype=np.float32)
    damage_params = np.zeros(24, dtype=np.float32)

    eos_cfg = cfg.get("eos", {})
    eos_name = str(eos_cfg.get("type", "linear")).lower()

    K = 0.0
    G = 0.0
    c0 = 1000.0
    is_solid = False

    # 1. Parse Strength & Plasticity
    strength_cfg = cfg.get("strength")
    plasticity_type = PLASTICITY_NONE
    if strength_cfg:
        is_solid = True
        E = strength_cfg.get("youngsModulus")
        nu = strength_cfg.get("poissonRatio")
        G_val = strength_cfg.get("shearModulus")
        if G_val is not None:
            G = float(G_val)
            if nu is not None:
                E = 2.0 * G * (1.0 + float(nu))
        elif E is not None and nu is not None:
            E = float(E)
            nu = float(nu)
            G = E / (2.0 * (1.0 + nu))
            K = E / (3.0 * (1.0 - 2.0 * nu))

        plast_cfg = strength_cfg.get("plasticity")
        if plast_cfg:
            p_model = str(plast_cfg.get("model", "linear")).lower()
            if p_model == "johnson_cook":
                plasticity_type = PLASTICITY_JOHNSON_COOK
                plasticity_params[0] = float(plast_cfg.get("A", plast_cfg.get("yieldStress", 0.0)))
                plasticity_params[1] = float(plast_cfg.get("B", plast_cfg.get("hardeningModulus", 0.0)))
                plasticity_params[2] = float(plast_cfg.get("n", 0.0))
                plasticity_params[3] = float(plast_cfg.get("C", 0.0))
                plasticity_params[4] = float(plast_cfg.get("eps0_dot", 0.001))
                plasticity_params[5] = float(plast_cfg.get("T0", 293.0))
                plasticity_params[6] = float(plast_cfg.get("Tm", 1000.0))
                plasticity_params[7] = float(plast_cfg.get("m", 1.0))
                plasticity_params[8] = float(plast_cfg.get("Cp", cp))
                plasticity_params[9] = float(plast_cfg.get("chi", 0.9))
            elif p_model == "hjc":
                plasticity_type = PLASTICITY_HJC
                plasticity_params[10] = float(plast_cfg["fc"])
                plasticity_params[0] = float(plast_cfg["A"])
                plasticity_params[1] = float(plast_cfg["B"])
                plasticity_params[2] = float(plast_cfg["N"])
                plasticity_params[3] = float(plast_cfg["C"])
                plasticity_params[11] = float(plast_cfg.get("Smax", 7.0))
                plasticity_params[4] = float(plast_cfg.get("eps0_dot", 0.001))
            else:
                plasticity_type = PLASTICITY_LINEAR
                plasticity_params[0] = float(plast_cfg.get("yieldStress", 0.0))
                plasticity_params[1] = float(plast_cfg.get("hardeningModulus", 0.0))

    # 2. Parse Equation of State (EOS)
    if eos_name == "tait":
        eos_type = EOS_TAIT
        c0 = float(eos_cfg["c0"])
        gamma = float(eos_cfg.get("exponent", 7.0))
        K = rho0 * c0 * c0 / gamma
        eos_params[0] = c0
        eos_params[1] = rho0
        eos_params[2] = gamma
    elif eos_name == "mie_gruneisen":
        eos_type = EOS_MIE_GRUNEISEN
        c0 = float(eos_cfg["c0"])
        s = float(eos_cfg["s"])
        gamma0 = float(eos_cfg["gamma0"])
        K = rho0 * c0 * c0
        eos_params[0] = c0
        eos_params[1] = rho0
        eos_params[2] = s
        eos_params[3] = gamma0
        # P0, e0 and linearExpansion, as EOS003_mie_gruneisen.derive_mie_gruneisen_eos
        # reads them; slots 7-9 are unused by every other EOS's reader here
        eos_params[7] = float(eos_cfg.get("P0", eos_cfg.get("p0", 0.0)))
        eos_params[8] = float(eos_cfg.get("e0", 0.0))
        _lin = eos_cfg.get("linearExpansion", True)
        if isinstance(_lin, str):
            _lin = _lin.lower() in ("true", "1", "yes")
        eos_params[9] = 1.0 if _lin else 0.0
    elif eos_name == "hjc":
        eos_type = EOS_HJC
        P_crush = float(eos_cfg["crushPressure"])
        mu_crush = float(eos_cfg["crushStrain"])
        P_lock = float(eos_cfg["lockPressure"])
        mu_lock = float(eos_cfg["lockStrain"])
        K1 = float(eos_cfg["K1"])
        K2 = float(eos_cfg["K2"])
        K3 = float(eos_cfg["K3"])
        T_tensile = float(eos_cfg.get("tensileStrength", 0.0))
        K_elastic = P_crush / max(mu_crush, 1e-8)
        K = K_elastic
        c0 = float(np.sqrt((K + (4.0 / 3.0) * G) / rho0)) if is_solid else float(np.sqrt(K / rho0))
        eos_params[0] = c0
        eos_params[1] = rho0
        eos_params[3] = K1
        eos_params[4] = K2
        eos_params[5] = K3
        eos_params[6] = P_crush
        eos_params[7] = mu_crush
        eos_params[8] = P_lock
        eos_params[9] = mu_lock
        eos_params[10] = T_tensile
    elif eos_name == "jwl":
        eos_type = EOS_JWL
        A = float(eos_cfg["A"])
        B = float(eos_cfg["B"])
        R1 = float(eos_cfg["R1"])
        R2 = float(eos_cfg["R2"])
        omega = float(eos_cfg["omega"])
        e0 = float(eos_cfg.get("e0", 0.0))
        D = float(eos_cfg.get("D", eos_cfg.get("detonationVelocity", 0.0)))
        rho_cj = float(eos_cfg.get("cjDensity", rho0 * 1.35))
        v_cj = rho0 / rho_cj
        v_min = float(eos_cfg.get("v_min", 0.1))

        c0 = D
        K = 0.0
        eos_params[0] = c0
        eos_params[1] = rho0
        eos_params[11] = A
        eos_params[12] = B
        eos_params[13] = R1
        eos_params[14] = R2
        eos_params[15] = omega
        eos_params[16] = e0
        eos_params[17] = D
        eos_params[18] = v_min
        eos_params[19] = v_cj
    else:
        # Linear EOS
        eos_type = EOS_LINEAR
        if K <= 0.0:
            if "c0" in eos_cfg:
                c0 = float(eos_cfg["c0"])
                K = rho0 * c0 * c0
            elif "bulkModulus" in eos_cfg:
                K = float(eos_cfg["bulkModulus"])
                c0 = float(np.sqrt(K / rho0))
            else:
                c0 = 5000.0
                K = rho0 * c0 * c0
        else:
            c0 = float(np.sqrt((K + (4.0 / 3.0) * G) / rho0)) if is_solid else float(np.sqrt(K / rho0))
        eos_params[0] = c0
        eos_params[1] = rho0
        eos_params[3] = K

    # 3. Parse Damage
    damage_cfg = cfg.get("damage")
    damage_type = DAMAGE_NONE
    if damage_cfg:
        d_model = str(damage_cfg.get("model", "")).lower()
        tension_card = damage_cfg.get("tension", {})
        tension_model = str(tension_card.get("model", "")).lower()

        if tension_model == "gradykipp" or d_model == "gradykipp" or d_model == "grady_kipp":
            damage_type = DAMAGE_GRADY_KIPP
            tcard = tension_card if tension_model == "gradykipp" else damage_cfg
            damage_params[7] = float(tcard.get("m", 8.0))
            damage_params[8] = float(tcard.get("referenceVolume", 1.0))
            damage_params[9] = float(tcard.get("crackSpeedFactor", 0.4))
            damage_params[10] = float(eos_cfg.get("tensileStrength", 0.00759))
        elif d_model == "johnson_cook":
            damage_type = DAMAGE_JOHNSON_COOK
            damage_params[0] = float(damage_cfg.get("D1", 0.0))
            damage_params[1] = float(damage_cfg.get("D2", 0.0))
            damage_params[2] = float(damage_cfg.get("D3", 0.0))
            damage_params[3] = float(damage_cfg.get("D4", 0.0))
            damage_params[4] = float(damage_cfg.get("D5", 0.0))
            damage_params[5] = float(damage_cfg.get("failureDisplacement", 0.1))
            damage_params[6] = float(damage_cfg.get("EFMIN", damage_cfg.get("JCF_EFMIN", 0.0)))
        elif d_model == "hjc":
            damage_type = DAMAGE_HJC
            damage_params[0] = float(damage_cfg.get("D1", 0.04))
            damage_params[1] = float(damage_cfg.get("D2", 1.0))
            damage_params[6] = float(damage_cfg.get("EFMIN", 0.01))
            if tension_model == "gradykipp":
                # Combined HJC compression + Grady-Kipp tension
                damage_type = DAMAGE_GRADY_KIPP
                damage_params[7] = float(tension_card.get("m", 8.0))
                damage_params[8] = float(tension_card.get("referenceVolume", 1.0))
                damage_params[9] = float(tension_card.get("crackSpeedFactor", 0.4))
                damage_params[10] = float(eos_cfg.get("tensileStrength", 0.00759))
        elif d_model == "cocks_ashby" or "rateMode" in damage_cfg:
            damage_type = DAMAGE_COCKS_ASHBY
            # defaults as DAM001_cocks_ashby.derive_cocks_ashby
            damage_params[11] = float(damage_cfg.get("c1", 1.5))
            damage_params[12] = float(damage_cfg.get("c2", 0.72))
            damage_params[13] = float(damage_cfg.get("c4", 1.0))
            damage_params[14] = float(damage_cfg.get("c5", 0.1))
            damage_params[15] = float(damage_cfg.get("a1", 25.0))
            damage_params[16] = float(damage_cfg.get("fn0", 0.0001))
            damage_params[17] = float(damage_cfg.get("sigma_hM", damage_cfg.get("sigma_hm", 0.778)))
            damage_params[18] = float(damage_cfg.get("sigma_hS", damage_cfg.get("sigma_hs", 0.0389)))
            # "strength": m per particle from the Johnson-Cook rate term (Qamar et al. Eq. 9),
            # coded as -1
            m_ca = damage_cfg.get("m", 4.0)
            damage_params[19] = -1.0 if str(m_ca).lower() == "strength" else float(m_ca)
            damage_params[20] = float(damage_cfg.get("f_max", 0.5))
            rmode = str(damage_cfg.get("rateMode", "effective")).lower()
            damage_params[21] = 0.0 if rmode == "effective" else 1.0
            damage_params[22] = float(damage_cfg.get("spallPressure", 0.0))
            damage_params[23] = float({"effective": 0, "qamar": 0, "volumetric_fs": 1, "volumetric": 2,
                                       "unconstrained": 3, "unconstrained_stress": 4}[rmode])

    return MaterialRecord(
        name=name,
        mat_id=mat_id,
        density0=rho0,
        specific_heat=cp,
        cv=cv,
        delta=None if mat_delta is None else float(mat_delta),
        jc_efmin=float(damage_params[6]) if damage_type == DAMAGE_JOHNSON_COOK else 0.0,
        c0=c0,
        G=G,
        K=K,
        is_solid=is_solid,
        eos_type=eos_type,
        eos_params=eos_params,
        plasticity_type=plasticity_type,
        plasticity_params=plasticity_params,
        damage_type=damage_type,
        damage_params=damage_params,
        raw_cfg=cfg,
    )
