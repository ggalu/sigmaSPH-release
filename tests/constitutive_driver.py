# -*- coding: utf-8 -*-
"""
Standalone Warp Material Point Driver (Tier 2).

Provides a lightweight, direct GPU driver for constitutive models in sigmaSPH,
bypassing neighbour search and spatial discretization to apply arbitrary
deformation gradients, strain rates, cyclic loops, and triaxial paths
directly to material points.
"""
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import warp as wp

# Ensure src is on sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph.materials import (
    MaterialRecord,
    EOS_LINEAR,
    EOS_TAIT,
    EOS_MIE_GRUNEISEN,
    EOS_HJC,
    EOS_LDF,
    EOS_FOAM_PLASTICITY,
    PLASTICITY_NONE,
    PLASTICITY_LINEAR,
    PLASTICITY_JOHNSON_COOK,
    PLASTICITY_HJC,
    PLASTICITY_ZERILLI_ARMSTRONG,
    PLASTICITY_LDF,
    PLASTICITY_FOAM_PLASTICITY,
    DAMAGE_NONE,
    DAMAGE_JOHNSON_COOK,
    DAMAGE_HJC,
    DAMAGE_GRADY_KIPP,
    DAMAGE_COCKS_ASHBY,
    DAMAGE_COCKCROFT_LATHAM,
)
from warp_sph.material_cards import (
    derive_hjc_eos,
    derive_hjc_strength,
    derive_hjc_damage,
    derive_grady_kipp,
    derive_zerilli_armstrong,
    derive_ldf_eos,
    derive_foam_plasticity,
    _EHJC_PC, _EHJC_MUC, _EHJC_K, _EHJC_PL, _EHJC_MUPL, _EHJC_MUL,
    _EHJC_K1, _EHJC_K2, _EHJC_K3, _EHJC_T, _EHJC_KLOCK, _EHJC_K1MU, _EHJC_MUPB,
)
from warp_sph.solid_step import (
    eye33,
    zero33,
    frob2,
    j2_radial_return,
    jc_radial_return,
    hjc_yield_stress,
    temperature_kernel,
    _make_pressure_damage_kernel,
    vec8,
)

from warp_sph.constitutive import registry
from warp_sph.constitutive.plasticity import (
    ustrength_zerilli_armstrong,
    ustrength_low_density_foam,
    ustrength_foam_plasticity,
)
from warp_sph.constitutive.common import (
    CM_G, CM_K_STRENGTH, CM_T0, CM_TM, LIN_A, LIN_B, JC_A, JC_B, JC_N, JC_C, JC_EPS0, JC_M,
    HJS_GK_ON,
)

# the per-deck factory with an empty configuration compiles every model, as the driver
# packs its own materials (solid_step.build_kernels; constitutive interface, Stage 2), and
# reads the material table at the offsets of a deck with every model (registry.table_offsets),
# at which the driver packs it (Stage 5)
pressure_damage_kernel = _make_pressure_damage_kernel({})
_OFFSETS, _WIDTH = registry.table_offsets()
OFF_ST = wp.constant(_OFFSETS["strength"])
OFF_EOS = _OFFSETS["eos"]


# Warp device constants
PLAST_NONE = wp.constant(0)
PLAST_LINEAR = wp.constant(1)
PLAST_JC = wp.constant(2)
PLAST_HJC = wp.constant(3)
PLAST_ZA = wp.constant(4)
PLAST_LDF = wp.constant(5)
PLAST_FP = wp.constant(6)

@wp.kernel
def material_point_stress_kernel(
    grad_v: wp.array(dtype=wp.mat33),
    s: wp.array(dtype=wp.mat33),
    eps_p: wp.array(dtype=float),
    d_eps_prod: wp.array(dtype=float),
    von_mises: wp.array(dtype=float),
    temperature: wp.array(dtype=float),
    damage: wp.array(dtype=float),
    pressure: wp.array(dtype=float),
    damage_t: wp.array(dtype=float),
    e_int: wp.array(dtype=float),
    rho: wp.array(dtype=float),
    V: wp.array(dtype=float),
    m: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    cm: wp.array2d(dtype=float),
    dt: float,
    has_damage: int,
    taylor_quinney: float,
    hsv: wp.array2d(dtype=float),
    za_slot0: int,
    ldf_slot0: int,
    fp_slot0: int,
):
    i = wp.tid()
    mi = mat_id[i]
    G = cm[mi, CM_G]
    Lv = grad_v[i]
    eps_dot = 0.5 * (Lv + wp.transpose(Lv))
    spin = 0.5 * (Lv - wp.transpose(Lv))
    tr = wp.trace(eps_dot)
    dev = eps_dot - (tr / 3.0) * eye33()

    # Hypoelastic Jaumann rate update: s_dot = 2G dev(D) + W s - s W
    si = s[i]
    s_dot = 2.0 * G * dev + (spin * si - si * spin)
    s_new = si + dt * s_dot
    s_new = 0.5 * (s_new + wp.transpose(s_new))
    s_new = s_new - (wp.trace(s_new) / 3.0) * eye33()
    if G <= 0.0:
        s_new = zero33()

    pkind = int(cm[mi, CM_K_STRENGTH])
    ep = eps_p[i]
    D = damage[i]
    d_prod = float(0.0)

    if pkind != PLAST_NONE:
        s_d = float(1.0)
        fully = int(0)
        if has_damage != 0:
            s_d = wp.max(0.0, 1.0 - D)
            if s_d <= 0.0 and pkind != PLAST_HJC:
                if G > 0.0:
                    vm_t = wp.sqrt(1.5 * frob2(s_new))
                    d_e = vm_t / (3.0 * G)
                    s_new = zero33()
                    ep = ep + d_e
                    d_prod = d_e
                fully = 1
        if fully == 0:
            if pkind == PLAST_LINEAR:
                s_r, d_e = j2_radial_return(s_new, G, s_d * cm[mi, OFF_ST + LIN_A],
                                            s_d * cm[mi, OFF_ST + LIN_B], ep)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_JC:
                s_r, d_e = jc_radial_return(
                    s_new, G, s_d * cm[mi, OFF_ST + JC_A], s_d * cm[mi, OFF_ST + JC_B],
                    cm[mi, OFF_ST + JC_N], cm[mi, OFF_ST + JC_C], cm[mi, OFF_ST + JC_EPS0],
                    cm[mi, CM_T0], cm[mi, CM_TM], cm[mi, OFF_ST + JC_M],
                    ep, temperature[i], dt)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_ZA:
                s_r, d_e = ustrength_zerilli_armstrong(dt, s_new, ep, 1.0 - s_d, 0.0, temperature[i],
                                                       0.0, 0.0, 1.0, cm, mi, OFF_ST, hsv,
                                                       za_slot0, i)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_HJC:
                rate = wp.sqrt((2.0 / 3.0) * frob2(dev))
                p_y = pressure[i]
                D_y = D
                if cm[mi, OFF_ST + HJS_GK_ON] > 0.5:
                    p_y = wp.max(p_y, 0.0)
                    D_y = 1.0 - (1.0 - D_y) * (1.0 - damage_t[i])
                sy = hjc_yield_stress(p_y, D_y, rate, cm, mi, OFF_ST)
                d_e = float(0.0)
                if sy > 0.0:
                    s_r, d_e2 = j2_radial_return(s_new, G, sy, 0.0, ep)
                    s_new = s_r
                    d_e = d_e2
                elif G > 0.0:
                    vm_t = wp.sqrt(1.5 * frob2(s_new))
                    d_e = vm_t / (3.0 * G)
                    s_new = zero33()
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_LDF:
                # the foam return map reads last step's pressure (the pressure update runs
                # after this kernel) and the deviatoric strain rate, as in the solid step
                rate = wp.sqrt((2.0 / 3.0) * frob2(dev))
                s_r, d_e = ustrength_low_density_foam(dt, s_new, ep, 1.0 - s_d, 0.0, temperature[i],
                                                      pressure[i], rate, 1.0, cm, mi, OFF_ST,
                                                      hsv, ldf_slot0, i)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_FP:
                s_r, d_e = ustrength_foam_plasticity(dt, s_new, ep, 1.0 - s_d, 0.0, temperature[i],
                                                     pressure[i], tr, 1.0, cm, mi, OFF_ST,
                                                     hsv, fp_slot0, i)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e

    eps_p[i] = ep
    d_eps_prod[i] = d_prod
    s[i] = s_new
    vm_final = wp.sqrt(1.5 * frob2(s_new))
    von_mises[i] = vm_final

    # Plastic dissipation to internal energy (Taylor-Quinney)
    if taylor_quinney > 0.0 and d_prod > 0.0:
        rho_curr = rho[i]
        de_p = (taylor_quinney / rho_curr) * vm_final * d_prod
        e_int[i] = e_int[i] + de_p

    # Update density and volume according to tr(D)
    # drho/dt = - rho * tr(D) => rho_{n+1} = rho_n / (1.0 + dt * tr)
    rho_new = rho[i] / (1.0 + dt * tr)
    rho[i] = rho_new
    V[i] = m[i] / rho_new


def pack_material_constants(
    density0: float = 1000.0,
    E: float = 1.0e7,
    nu: float = 0.3,
    eos_type: int = EOS_LINEAR,
    c0: float = 100.0,
    gamma_eos: float = 1.0,
    plasticity_type: int = PLASTICITY_NONE,
    yield_stress: float = 0.0,
    hardening_modulus: float = 0.0,
    jc_params: Optional[Dict[str, float]] = None,
    damage_type: int = DAMAGE_NONE,
    damage_params: Optional[Dict[str, float]] = None,
    cv: float = 0.0,
    mg_params: Optional[Dict[str, Any]] = None,
    hjc_params: Optional[Dict[str, Any]] = None,
    za_params: Optional[Dict[str, float]] = None,
    ldf_params: Optional[Dict[str, Any]] = None,
    fp_params: Optional[Dict[str, Any]] = None,
) -> dict:
    """
    The named constants of one material (the names of constitutive/registry.py: HEADER and the
    models' `constants`), which ConstitutiveDriver packs into the material table cm.
    """
    row = {}
    row["p_min"] = -1.0e30
    G = E / (2.0 * (1.0 + nu))
    K = E / (3.0 * (1.0 - 2.0 * nu))

    mg = None
    hjc = None
    ldf = None
    fp = None
    if eos_type == EOS_TAIT:
        gam = gamma_eos if gamma_eos > 0.0 else 7.0
        S = c0 * c0 * density0 / gam
        K_eff = density0 * c0 * c0
    elif eos_type == EOS_HJC and hjc_params is not None:
        hrow = [0.0] * 40
        K_h, k_fast, c0_h = derive_hjc_eos(hjc_params["eos"], density0, "hjc_mat", hrow)
        hjc = (hrow, K_h, k_fast)
        S = 0.0
        gam = 1.0
        K_eff = k_fast
        c0 = c0_h
    elif eos_type == EOS_MIE_GRUNEISEN and mg_params is not None:
        c0_mg = float(mg_params.get("c0", c0))
        s_h = float(mg_params.get("s", 1.5))
        g0 = float(mg_params.get("gamma0", 2.0))
        P0 = float(mg_params.get("P0", 0.0))
        C1 = density0 * c0_mg * c0_mg - 0.5 * g0 * P0
        mg = [P0, C1, (2.0 * s_h - 1.0) * C1, (s_h - 1.0) * (3.0 * s_h - 1.0) * C1, g0, g0]
        S = 0.0
        gam = 1.0
        K_eff = C1
        c0 = c0_mg
    elif eos_type == EOS_LDF and ldf_params is not None:
        # LAMÉ 4.26: the nu = 0 hypoelastic skeleton, K = 2 G / 3; the card is validated by
        # material_cards.derive_ldf_eos, as on the host
        ldf = derive_ldf_eos(ldf_params)
        S = 0.0
        gam = 1.0
        K_eff = (2.0 / 3.0) * G
        c0 = math.sqrt(K_eff / density0)
    elif eos_type == EOS_FOAM_PLASTICITY and fp_params is not None:
        fp = derive_foam_plasticity(fp_params)
        S = 0.0
        gam = 1.0
        K_eff = K
        c0 = math.sqrt(K_eff / density0)
    else:
        S = K
        gam = 1.0
        K_eff = S
        c0 = math.sqrt(max(1.0e-6, S / density0))

    cp = math.sqrt((K_eff + 4.0 / 3.0 * G) / density0)
    row["rho0"] = density0
    row["S"] = S
    row["GAMMA"] = gam
    row["G"] = G
    row["c0"] = c0
    row["c_p"] = cp
    row["cv"] = cv
    row["T0"] = 293.15
    row["E0"] = 0.0
    row["k_eos"] = eos_type
    row["k_elastic"] = 0

    if mg is not None:
        for k_, c_ in enumerate(mg):
            row[f"MG_C{k_}"] = c_
        row["MG_LIN"] = 1.0 if mg_params.get("linearExpansion", False) else 0.0
        row["MG_CREF"] = c0

    row["k_strength"] = plasticity_type
    row["EPS0"] = 1.0  # Safe non-zero default reference strain rate
    if plasticity_type == PLASTICITY_LINEAR:
        row["A"] = yield_stress
        row["B"] = hardening_modulus
        row["SY0"] = yield_stress
    elif plasticity_type == PLASTICITY_JOHNSON_COOK and jc_params is not None:
        row["A"] = jc_params.get("A", yield_stress)
        row["B"] = jc_params.get("B", 0.0)
        row["N"] = jc_params.get("n", 1.0)
        row["C"] = jc_params.get("C", 0.0)
        row["EPS0"] = jc_params.get("eps0_dot", 1.0)
        row["T0"] = jc_params.get("T0", 293.15)
        row["Tm"] = jc_params.get("Tm", 1793.15)
        row["M"] = jc_params.get("m", 1.0)
        row["SY0"] = row["A"]
    elif plasticity_type == PLASTICITY_ZERILLI_ARMSTRONG and za_params is not None:
        za = derive_zerilli_armstrong(za_params)
        for k_ in ("C0", "C1", "C2", "C3", "C4", "C5"):
            row["ZA_" + k_] = za[k_]
        row["ZA_N"] = za["n"]
        row["EPS0"] = za["eps0_dot"]
        row["T0"] = za["T0"]
        row["SY0"] = za["C0"]

    row["k_damage"] = damage_type
    if damage_type == DAMAGE_JOHNSON_COOK and damage_params is not None:
        row["D1"] = damage_params.get("D1", 0.0)
        row["D2"] = damage_params.get("D2", 0.0)
        row["D3"] = damage_params.get("D3", 0.0)
        row["D4"] = damage_params.get("D4", 0.0)
        row["D5"] = damage_params.get("D5", 0.0)
        row["EFMIN"] = damage_params.get("EFMIN", 1.0e-4)
        row["UF"] = damage_params.get("u_f", 1.0e-3)
    elif damage_type == DAMAGE_COCKS_ASHBY and damage_params is not None:
        row["CA_C1"] = damage_params.get("c1", 1.0)
        row["CA_C2"] = damage_params.get("c2", 1.0)
        row["CA_C4"] = damage_params.get("c4", 0.0)
        row["CA_C5"] = damage_params.get("c5", 0.0)
        row["CA_A1"] = damage_params.get("a1", 1.0)
        row["CA_FN0"] = damage_params.get("fn0", 0.0)
        row["CA_SHM"] = damage_params.get("shm", 0.0)
        row["CA_SHS"] = damage_params.get("shs", 1.0)
        row["CA_M"] = damage_params.get("m", 3.0)
        row["CA_FMAX"] = damage_params.get("fmax", 0.99)
        row["CA_RATE"] = damage_params.get("rate_mode", 0)
        row["SPALL"] = damage_params.get("spall", 0.0)
    elif damage_type == DAMAGE_COCKCROFT_LATHAM and damage_params is not None:
        row["WCR"] = damage_params["w_cr"]
        row["UF"] = damage_params.get("u_f", 0.0)
        row["SPALL"] = damage_params.get("spall", 0.0)

    if hjc is not None:
        hrow, K_h, _ = hjc
        for col, key in (("HJC_PC", _EHJC_PC), ("HJC_MUC", _EHJC_MUC),
                         ("HJC_K", _EHJC_K), ("HJC_KLOCK", _EHJC_KLOCK),
                         ("HJC_MUPL", _EHJC_MUPL), ("HJC_MUL", _EHJC_MUL),
                         ("HJC_K1", _EHJC_K1), ("HJC_K2", _EHJC_K2),
                         ("HJC_K3", _EHJC_K3), ("HJC_K1MU", _EHJC_K1MU),
                         ("HJC_MUPB", _EHJC_MUPB), ("HJC_T", _EHJC_T)):
            row[col] = hrow[key]
        st = derive_hjc_strength(hjc_params["strength"])
        row["A"] = st["A"]
        row["B"] = st["B"]
        row["N"] = st["N"]
        row["C"] = st["C"]
        row["EPS0"] = st["eps0_dot"]
        row["HJC_FC"] = st["fc"]
        row["HJC_SMAX"] = st["Smax"]
        row["SY0"] = st["A"] * st["fc"]
        if "damage" in hjc_params:
            dm_ = derive_hjc_damage(hjc_params["damage"])
            row["D1"] = dm_["D1"]
            row["D2"] = dm_["D2"]
            row["EFMIN"] = dm_["EFMIN"]
            tcard = hjc_params["damage"].get("tension")
            if tcard:
                gk = derive_grady_kipp(tcard, K_h, G, density0, hrow[_EHJC_T])
                row["GK_ON"] = 1.0
                row["GK_M"] = gk["m"]
                row["GK_E"] = gk["E"]
                row["GK_CG"] = gk["c_g"]
                row["GK_CAP"] = 1.0 if gk["flawCap"] else 0.0
                row["GK_RS"] = gk["crackGrowthLength"]

    if ldf is not None:
        for key, name in zip(("A", "B", "C", "epsA", "nair", "p0", "phi", "jMin"), registry._LDF):
            row[name] = ldf[key]
        row["SY0"] = 0.0

    if fp is not None:
        for key, name in zip(("phi", "A0", "A1", "A2", "B0", "B1", "B2", "beta", "p0"),
                             registry._FP[:-1]):
            row[name] = fp[key]
        row["FP_K"] = K
        row["SY0"] = 0.0

    return row


class ConstitutiveDriver:
    """
    Standalone GPU material point driver for constitutive models.
    """

    def __init__(
        self,
        row: dict,
        num_points: int = 1,
        dx0: float = 0.01,
        device: str = "cuda:0",
    ):
        self.device = device
        self.num_points = num_points
        self.dx0 = dx0

        # Upload material constants table
        # the material table at the offsets of a deck with every model, which the driver's
        # kernels are compiled for
        _, rows = registry.pack_material_table([row], every_model=True)
        self.cm = wp.array(np.array(rows, dtype=np.float32), dtype=float, device=self.device)
        # the solver's per-material parameters (registry.SOLVER_PARAMS): none is set by the driver,
        # so the melt cutoff (MSP_MELT) is off
        self.msp = wp.zeros((len(rows), len(registry.SOLVER_PARAMS)), dtype=float, device=self.device)

        density0 = float(row["rho0"])
        T0 = float(row["T0"]) if row["T0"] > 0.0 else 293.15
        V0 = dx0 * dx0 * dx0
        m0 = density0 * V0

        # Allocate per-particle device arrays
        self.s = wp.zeros(num_points, dtype=wp.mat33, device=self.device)
        self.eps_p = wp.zeros(num_points, dtype=float, device=self.device)
        self.d_eps_prod = wp.zeros(num_points, dtype=float, device=self.device)
        self.von_mises = wp.zeros(num_points, dtype=float, device=self.device)
        self.temperature = wp.full(num_points, T0, dtype=float, device=self.device)
        self.pressure = wp.zeros(num_points, dtype=float, device=self.device)
        self.e_int = wp.zeros(num_points, dtype=float, device=self.device)
        self.rho = wp.full(num_points, density0, dtype=float, device=self.device)
        self.V = wp.full(num_points, V0, dtype=float, device=self.device)
        self.m = wp.full(num_points, m0, dtype=float, device=self.device)
        self.mat_id = wp.zeros(num_points, dtype=int, device=self.device)
        self.grad_v = wp.zeros(num_points, dtype=wp.mat33, device=self.device)

        # The model state lives in the slots of hsv, laid out for every model, as the all-model
        # pressure_damage_kernel expects (solid_step._hsv_slots({})); one material per driver,
        # so the models of one kind never share a particle's block
        from warp_sph.constitutive import registry as cregistry
        L = cregistry.build_layout({k: [m.ident for m in cregistry.MODELS if m.kind == k]
                                    for k in cregistry.KINDS})
        self.hsv = wp.zeros((L.n_hsv, num_points), dtype=float, device=self.device)
        self.damage = self.hsv[L.find("damage")]
        self.damage_t = self.hsv[L.find("damage_t")]
        self.omega = self.hsv[L.find("omega")]
        self.cl_work = self.hsv[L.find("cl_work")]
        self.porosity = self.hsv[L.find("porosity")]
        self.sigma_h_peak = self.hsv[L.find("sigma_h_peak")]
        self.mu_max = self.hsv[L.find("mu_max")]
        self.p_c = self.hsv[L.find("p_c")]
        self.za_slot0 = L.find("flow_stress")
        self.flow_stress = self.hsv[self.za_slot0]
        self.eps_p_rate = self.hsv[L.find("eps_p_rate")]
        self.ldf_slot0 = L.find("sig_bar")
        self.foam_sig_bar = self.hsv[L.find("sig_bar")]
        self.foam_p_skel = self.hsv[L.find("p_skel")]
        self.pair = self.hsv[L.find("pair")]
        self.ldf_dev = self.hsv[L.find("ldf_dev")]
        self.ldf_ev = self.hsv[L.find("ldf_ev")]
        self.fp_slot0 = L.find("fp_ekk")
        self.fp_p = self.hsv[L.find("fp_p")]
        self.fp_ekk = self.hsv[L.find("fp_ekk")]
        self.foam_phi = self.hsv[L.find("fp_phi")]
        self.fp_a = self.hsv[L.find("fp_a")]
        self.fp_b = self.hsv[L.find("fp_b")]
        k_fr = L.find("mat_frame")
        frames_np = np.tile(np.eye(3, dtype=np.float32), (num_points, 1, 1))
        self.hsv[k_fr:k_fr + 9].assign(np.ascontiguousarray(frames_np.reshape(num_points, 9).T))
        self.flaw_eps_min = wp.zeros(num_points, dtype=float, device=self.device)
        self.flaw_eps_max = wp.zeros(num_points, dtype=float, device=self.device)
        self.flaw_n = wp.zeros(num_points, dtype=float, device=self.device)
        self.q_visc = wp.zeros(num_points, dtype=float, device=self.device)
        self.de_int = wp.zeros(num_points, dtype=float, device=self.device)
        self.de_visc = wp.zeros(num_points, dtype=float, device=self.device)
        self.has_damage = int(row["k_damage"] != DAMAGE_NONE)

    def set_deformation_gradient_rate(
        self,
        grad_v: Union[np.ndarray, List[float]],
        point_idx: Optional[int] = None,
    ):
        """
        Set velocity gradient tensor grad_v (shape (3, 3) or (N, 3, 3)).
        """
        arr = np.asarray(grad_v, dtype=np.float32)
        if arr.ndim == 2 and arr.shape == (3, 3):
            if point_idx is not None:
                h_gv = self.grad_v.numpy()
                h_gv[point_idx] = arr
                self.grad_v = wp.array(h_gv, dtype=wp.mat33, device=self.device)
            else:
                h_gv = np.tile(arr, (self.num_points, 1, 1))
                self.grad_v = wp.array(h_gv, dtype=wp.mat33, device=self.device)
        elif arr.ndim == 3 and arr.shape == (self.num_points, 3, 3):
            self.grad_v = wp.array(arr, dtype=wp.mat33, device=self.device)
        else:
            raise ValueError(f"Invalid grad_v shape: {arr.shape}")

    def advance(
        self,
        dt: float,
        allow_negative_pressure: int = 1,
        taylor_quinney: float = 0.9,
    ):
        """
        Step constitutive state forward by dt.
        """
        # 1. Stress update & radial return
        wp.launch(
            material_point_stress_kernel,
            dim=self.num_points,
            inputs=[
                self.grad_v,
                self.s,
                self.eps_p,
                self.d_eps_prod,
                self.von_mises,
                self.temperature,
                self.damage,
                self.pressure,
                self.damage_t,
                self.e_int,
                self.rho,
                self.V,
                self.m,
                self.mat_id,
                self.cm,
                float(dt),
                self.has_damage,
                float(taylor_quinney),
                self.hsv,
                self.za_slot0,
                self.ldf_slot0,
                self.fp_slot0,
            ],
            device=self.device,
        )

        # 2. Temperature update
        wp.launch(
            temperature_kernel,
            dim=self.num_points,
            inputs=[
                self.V,
                self.m,
                self.e_int,
                self.mat_id,
                self.cm,
                OFF_EOS,
                int(allow_negative_pressure),
                wp.zeros(1, dtype=float, device=self.device),  # burn_f (no JWL here)
                self.damage,
                self.msp,
                self.temperature,
            ],
            device=self.device,
        )

        # 3. Pressure & damage update
        wp.launch(
            pressure_damage_kernel,
            dim=self.num_points,
            inputs=[
                self.V,
                self.m,
                self.s,
                self.d_eps_prod,
                self.temperature,
                self.mat_id,
                self.cm,
                float(dt),
                float(self.dx0),
                int(allow_negative_pressure),
                self.has_damage,
                self.e_int,
                self.grad_v,
                0.0,  # q_l2
                self.porosity,
                self.sigma_h_peak,
                self.mu_max,
                self.damage_t,
                self.flaw_eps_min,
                self.flaw_eps_max,
                self.flaw_n,
                float(self.dx0),  # gk_rs
                self.omega,
                self.damage,
                self.pressure,
                self.q_visc,
                self.de_int,
                self.de_visc,
                wp.zeros(1, dtype=float, device=self.device),  # burn_f (no JWL here)
                wp.zeros(1, dtype=float, device=self.device),  # h_p (one h)
                1.0,
                0,
                wp.ones(1, dtype=float, device=self.device),  # ef_scale (no scatter)
                0,
                self.p_c,
                self.hsv,
                self.msp,
            ],
            device=self.device,
        )

    # State Accessors
    def get_stress(self) -> np.ndarray:
        return self.s.numpy()

    def get_von_mises(self) -> np.ndarray:
        return self.von_mises.numpy()

    def get_plastic_strain(self) -> np.ndarray:
        return self.eps_p.numpy()

    def get_pressure(self) -> np.ndarray:
        return self.pressure.numpy()

    def get_damage(self) -> np.ndarray:
        return self.damage.numpy()

    def get_damage_t(self) -> np.ndarray:
        return self.damage_t.numpy()

    def get_porosity(self) -> np.ndarray:
        return self.porosity.numpy()

    def get_cl_work(self) -> np.ndarray:
        return self.cl_work.numpy()

    def get_omega(self) -> np.ndarray:
        return self.omega.numpy()

    def get_temperature(self) -> np.ndarray:
        return self.temperature.numpy()

    def get_density(self) -> np.ndarray:
        return self.rho.numpy()

    def get_internal_energy(self) -> np.ndarray:
        return self.e_int.numpy()
