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
EOS_LDF = 5            # LAMÉ 4.26 low density foam: crushed skeleton plus cell air
EOS_FOAM_PLASTICITY = 6  # LAMÉ 4.27 foam plasticity: coupled ellipsoidal yield + volumetric plasticity

PLASTICITY_NONE = 0
PLASTICITY_LINEAR = 1
PLASTICITY_JOHNSON_COOK = 2
PLASTICITY_HJC = 3
PLASTICITY_ZERILLI_ARMSTRONG = 4
PLASTICITY_LDF = 5     # the strength half of the LAMÉ 4.26 foam model, always with eos type 5
PLASTICITY_FOAM_PLASTICITY = 6  # the strength half of the LAMÉ 4.27 foam plasticity model, always with eos type 6

DAMAGE_NONE = 0
DAMAGE_JOHNSON_COOK = 1
DAMAGE_HJC = 2
DAMAGE_GRADY_KIPP = 3
DAMAGE_COCKS_ASHBY = 4
DAMAGE_THRESHOLD = 5
DAMAGE_ORTHOTROPIC = 6
DAMAGE_COCKCROFT_LATHAM = 7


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
    # Per-material amplitude of the hourglass damper ('hourglassAlpha' on the material),
    # None = Hourglass.alpha
    hourglass_alpha: Optional[float] = None
    # Johnson-Cook fracture EFMIN floor
    jc_efmin: float = 0.0

    # EOS
    eos_type: int = EOS_LINEAR
    p_min: float = -1.0e30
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

    # Orthotropic elasticity and damage
    is_orthotropic: bool = False
    ortho_C: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=np.float32))
    ortho_S: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=np.float32))
    material_frame: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    c_p_max: float = 0.0
    ortho_damage: Optional[Dict[str, Any]] = None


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
    mat_hg = cfg.get("hourglassAlpha")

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
    is_orthotropic = False
    ortho_C = np.zeros((6, 6), dtype=np.float32)
    ortho_S = np.zeros((6, 6), dtype=np.float32)
    material_frame = np.eye(3, dtype=np.float32)
    ortho = None
    if strength_cfg:
        is_solid = True
        stype = str(strength_cfg.get("type", "hypoelastic")).lower()
        if stype == "orthotropic":
            is_orthotropic = True
            from .material_cards import derive_orthotropic_elasticity
            ortho = derive_orthotropic_elasticity(strength_cfg, rho0, where=f"material '{name}'")
            ortho_C = ortho["C"]
            ortho_S = ortho["S"]
            material_frame = ortho["material_frame"]
            K = ortho["K_eff"]
            c0 = ortho["c_p_max"]
            G = float(ortho_C[5, 5])
        else:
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
            elif p_model == "zerilli_armstrong":
                # the constants are validated and packed by material_cards.derive_zerilli_armstrong;
                # C0 is the yield stress the other models read as sigma_y0, eps0_dot and T0 sit
                # where Johnson-Cook keeps them
                from .material_cards import derive_zerilli_armstrong
                za = derive_zerilli_armstrong(plast_cfg)
                plasticity_type = PLASTICITY_ZERILLI_ARMSTRONG
                plasticity_params[0] = za["C0"]
                plasticity_params[4] = za["eps0_dot"]
                plasticity_params[5] = za["T0"]
            elif p_model == "hjc":
                plasticity_type = PLASTICITY_HJC
                plasticity_params[10] = float(plast_cfg["fc"])
                plasticity_params[0] = float(plast_cfg["A"])
                plasticity_params[1] = float(plast_cfg["B"])
                plasticity_params[2] = float(plast_cfg["N"])
                plasticity_params[3] = float(plast_cfg["C"])
                plasticity_params[11] = float(plast_cfg.get("Smax", 7.0))
                plasticity_params[4] = float(plast_cfg.get("eps0_dot", 0.001))
            elif p_model == "low_density_foam":
                # the strength half of the LAMÉ 4.26 foam model; its constants are read with the
                # eos card, and the hypoelastic skeleton is the nu = 0 one (G = E / 2)
                plasticity_type = PLASTICITY_LDF
                nu_ldf = strength_cfg.get("poissonRatio")
                if nu_ldf is not None and float(nu_ldf) != 0.0:
                    raise ValueError(f"material '{name}': the low density foam skeleton is the "
                                     "nu = 0 one, poissonRatio must be 0 or omitted")
            elif p_model == "foam_plasticity":
                plasticity_type = PLASTICITY_FOAM_PLASTICITY
            else:
                plasticity_type = PLASTICITY_LINEAR
                sig_y = plast_cfg.get("yieldStress", None)
                if sig_y is None and "yieldStrain" in plast_cfg and E is not None:
                    sig_y = float(E) * float(plast_cfg["yieldStrain"])
                plasticity_params[0] = float(sig_y or 0.0)

                H_mod = plast_cfg.get("hardeningModulus", None)
                if H_mod is None and "tangentModulusRatio" in plast_cfg and E is not None:
                    r = float(plast_cfg["tangentModulusRatio"])
                    H_mod = float(E) * r / (1.0 - r)
                plasticity_params[1] = float(H_mod or 0.0)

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
        if is_orthotropic and ortho is not None:
            K_eff = float(ortho["K_eff"])
            c0_eff = float(ortho["c0_eff"])
            if "c0" in eos_cfg:
                c0 = float(eos_cfg["c0"])
                diff = abs(rho0 * c0 * c0 - K_eff) / K_eff
                if diff > 0.05:
                    raise ValueError(
                        f"material '{name}': Mie-Grüneisen bulk modulus rho0*c0^2 "
                        f"({rho0 * c0 * c0 / 1e9:.2f} GPa) departs from orthotropic effective "
                        f"bulk modulus K_eff ({K_eff / 1e9:.2f} GPa) by {diff * 100:.1f}%. "
                        f"Set c0 = {c0_eff:.4g} or omit c0 to derive it from C."
                    )
            else:
                c0 = c0_eff
        else:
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
    elif eos_name in ("low_density_foam", "ldf"):
        # LAMÉ 4.26: the whole card is validated by material_cards.derive_ldf_eos; the eight
        # constants sit in slots 3 to 10 (A, B, C, epsA, nair, p0, phi, jMin), and the skeleton's
        # K = 2 G / 3, G = E / 2, sets the sound speed the initial step is sized on
        from .material_cards import derive_ldf_eos
        ldf = derive_ldf_eos(eos_cfg)
        eos_type = EOS_LDF
        if not G > 0.0:
            raise ValueError(f"material '{name}': the low density foam needs the strength card's "
                             "youngsModulus or shearModulus (its skeleton carries the pressure)")
        K = (2.0 / 3.0) * G
        c0 = float(np.sqrt(K / rho0))
        eos_params[0] = c0
        eos_params[1] = rho0
        for i_, key in enumerate(("A", "B", "C", "epsA", "nair", "p0", "phi", "jMin")):
            eos_params[3 + i_] = ldf[key]
    elif eos_name == "foam_plasticity":
        from .material_cards import derive_foam_plasticity
        # Allow parameters on eos card or merged from strength.plasticity
        merged_fp = dict(eos_cfg)
        if strength_cfg and isinstance(strength_cfg.get("plasticity"), dict):
            for k_, v_ in strength_cfg["plasticity"].items():
                merged_fp.setdefault(k_, v_)
        fp = derive_foam_plasticity(merged_fp)
        eos_type = EOS_FOAM_PLASTICITY
        if not (K > 0.0 and G > 0.0):
            raise ValueError(f"material '{name}': foam_plasticity requires positive elastic moduli "
                             "youngsModulus and poissonRatio")
        c0 = float(np.sqrt(K / rho0))
        eos_params[0] = c0
        eos_params[1] = rho0
        for i_, key in enumerate(("phi", "A0", "A1", "A2", "B0", "B1", "B2", "beta", "p0")):
            eos_params[3 + i_] = fp[key]
        eos_params[12] = float(K)
    else:
        # Linear EOS
        eos_type = EOS_LINEAR
        if is_orthotropic and ortho is not None:
            c0 = float(ortho["c_p_max"])
            K = float(ortho["K_eff"])
        elif K <= 0.0:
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
            damage_params[22] = float(damage_cfg.get("spallPressure", 0.0))
        elif d_model == "cockcroft_latham":
            # Cockcroft-Latham: W = int <sigma_1> d eps_p reaches criticalWork (CODE_DESCRIPTION 6.7).
            # A material has one damage model, so the card reuses entries of the array: W_cr in
            # [0], u_f in [5] (the Johnson-Cook failureDisplacement entry) and the spall pressure
            # in [22]. u_f = 0, the default, fails the particle outright at initiation.
            damage_type = DAMAGE_COCKCROFT_LATHAM
            if "criticalWork" not in damage_cfg:
                raise ValueError(f"material '{name}': the Cockcroft-Latham damage needs "
                                 "damage.criticalWork, the critical plastic work W_cr")
            w_cr = float(damage_cfg["criticalWork"])
            u_f = float(damage_cfg.get("failureDisplacement", 0.0))
            p_sp = float(damage_cfg.get("spallPressure", 0.0))
            if not w_cr > 0.0:
                raise ValueError(f"material '{name}': damage.criticalWork must be positive, got {w_cr:g}")
            if u_f < 0.0:
                raise ValueError(f"material '{name}': damage.failureDisplacement must not be "
                                 f"negative, got {u_f:g}")
            if p_sp < 0.0:
                raise ValueError(f"material '{name}': damage.spallPressure must not be "
                                 f"negative, got {p_sp:g}")
            if plasticity_type == PLASTICITY_NONE:
                raise ValueError(f"material '{name}': the Cockcroft-Latham damage accumulates "
                                 "plastic work and needs a strength.plasticity model; without one "
                                 "the plastic strain stays zero and the model can never act")
            damage_params[0] = w_cr
            damage_params[5] = u_f
            damage_params[22] = p_sp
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
        elif d_model in ("threshold", "spall"):
            damage_type = DAMAGE_THRESHOLD
            damage_params[22] = float(damage_cfg.get("spallPressure", damage_cfg.get("threshold", 0.0)))
        elif d_model == "orthotropic":
            damage_type = DAMAGE_ORTHOTROPIC
    elif "spallPressure" in eos_cfg and float(eos_cfg["spallPressure"]) > 0.0:
        damage_type = DAMAGE_THRESHOLD
        damage_params[22] = float(eos_cfg["spallPressure"])

    ortho_damage = None
    if damage_type == DAMAGE_ORTHOTROPIC and damage_cfg:
        xt = float(damage_cfg.get("XT", 1.0e30))
        xc = float(damage_cfg.get("XC", 1.0e30))
        yt = float(damage_cfg.get("YT", 1.0e30))
        yc = float(damage_cfg.get("YC", 1.0e30))
        zt = float(damage_cfg.get("ZT", 1.0e30))
        s12 = float(damage_cfg.get("S12", 1.0e30))
        s23 = float(damage_cfg.get("S23", 1.0e30))
        s31 = float(damage_cfg.get("S31", 1.0e30))

        gf_def = float(damage_cfg.get("Gf", 1.0e30))
        gf_t = float(damage_cfg.get("Gf_T", gf_def))
        gf_c = float(damage_cfg.get("Gf_C", gf_def))
        gf_delam = float(damage_cfg.get("Gf_delam", gf_def))
        gf_shear = float(damage_cfg.get("Gf_shear", gf_def))

        gf_xt = float(damage_cfg.get("Gf_XT", gf_t))
        gf_xc = float(damage_cfg.get("Gf_XC", gf_c))
        gf_yt = float(damage_cfg.get("Gf_YT", gf_t))
        gf_yc = float(damage_cfg.get("Gf_YC", gf_c))
        gf_zt = float(damage_cfg.get("Gf_ZT", gf_delam))
        gf_s12 = float(damage_cfg.get("Gf_S12", gf_shear))
        gf_s23 = float(damage_cfg.get("Gf_S23", gf_shear))
        gf_s31 = float(damage_cfg.get("Gf_S31", gf_shear))

        if "failureDisplacement" in damage_cfg:
            uf = float(damage_cfg["failureDisplacement"])
            gf_xt = 0.5 * xt * uf
            gf_xc = 0.5 * xc * uf
            gf_yt = 0.5 * yt * uf
            gf_yc = 0.5 * yc * uf
            gf_zt = 0.5 * zt * uf
            gf_s12 = 0.5 * s12 * uf
            gf_s23 = 0.5 * s23 * uf
            gf_s31 = 0.5 * s31 * uf

        crit_str = str(damage_cfg.get("criterion", "hashin")).lower()
        crit_val = 1.0 if crit_str == "hashin" else 0.0

        ortho_damage = {
            "XT": xt, "XC": xc, "YT": yt, "YC": yc, "ZT": zt,
            "S12": s12, "S23": s23, "S31": s31,
            "Gf_XT": gf_xt, "Gf_XC": gf_xc, "Gf_YT": gf_yt, "Gf_YC": gf_yc, "Gf_ZT": gf_zt,
            "Gf_S12": gf_s12, "Gf_S23": gf_s23, "Gf_S31": gf_s31,
            "criterion": crit_val,
        }

    p_min = float(eos_cfg.get("pMin", eos_cfg.get("minPressure", -1.0e30)))

    return MaterialRecord(
        name=name,
        mat_id=mat_id,
        density0=rho0,
        specific_heat=cp,
        cv=cv,
        delta=None if mat_delta is None else float(mat_delta),
        hourglass_alpha=None if mat_hg is None else float(mat_hg),
        jc_efmin=float(damage_params[6]) if damage_type == DAMAGE_JOHNSON_COOK else 0.0,
        c0=c0,
        G=G,
        K=K,
        is_solid=is_solid,
        eos_type=eos_type,
        p_min=p_min,
        eos_params=eos_params,
        plasticity_type=plasticity_type,
        plasticity_params=plasticity_params,
        damage_type=damage_type,
        damage_params=damage_params,
        raw_cfg=cfg,
        is_orthotropic=is_orthotropic,
        ortho_C=ortho_C,
        ortho_S=ortho_S,
        material_frame=material_frame,
        c_p_max=float(ortho["c_p_max"]) if (is_orthotropic and ortho is not None) else 0.0,
        ortho_damage=ortho_damage,
    )
