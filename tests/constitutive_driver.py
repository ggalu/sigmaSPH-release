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
    PLASTICITY_NONE,
    PLASTICITY_LINEAR,
    PLASTICITY_JOHNSON_COOK,
    PLASTICITY_HJC,
    DAMAGE_NONE,
    DAMAGE_JOHNSON_COOK,
    DAMAGE_HJC,
    DAMAGE_GRADY_KIPP,
    DAMAGE_COCKS_ASHBY,
)
from warp_sph.material_cards import (
    derive_hjc_eos,
    derive_hjc_strength,
    derive_hjc_damage,
    derive_grady_kipp,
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
    pressure_damage_kernel,
    MATC_RHO0, MATC_S, MATC_GAMMA, MATC_G, MATC_C0, MATC_CP, MATC_CV, MATC_T0, MATC_E0,
    MATC_DELTA, MATC_PKIND, MATC_A, MATC_B, MATC_N, MATC_C, MATC_EPS0, MATC_TM, MATC_M,
    MATC_DKIND, MATC_D1, MATC_D2, MATC_D3, MATC_D4, MATC_D5, MATC_EFMIN, MATC_UF,
    MATC_EKIND, MATC_MG_C0, MATC_MG_LIN, MATC_MG_CREF, MATC_SY0,
    MATC_CA_C1, MATC_CA_C2, MATC_CA_C4, MATC_CA_C5, MATC_CA_A1, MATC_CA_FN0,
    MATC_CA_SHM, MATC_CA_SHS, MATC_CA_M, MATC_CA_FMAX, MATC_CA_RATE, MATC_SPALL,
    MATC_HJC_PC, MATC_HJC_MUC, MATC_HJC_K, MATC_HJC_KLOCK, MATC_HJC_MUPL, MATC_HJC_MUL,
    MATC_HJC_K1, MATC_HJC_K2, MATC_HJC_K3, MATC_HJC_K1MU, MATC_HJC_MUPB, MATC_HJC_T,
    MATC_HJC_FC, MATC_HJC_SMAX, MATC_GK_ON, MATC_GK_M, MATC_GK_E, MATC_GK_CG, MATC_GK_CAP,
    MATC_NCOL,
)


# Warp device constants
PLAST_NONE = wp.constant(0)
PLAST_LINEAR = wp.constant(1)
PLAST_JC = wp.constant(2)
PLAST_HJC = wp.constant(3)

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
    matc: wp.array2d(dtype=float),
    dt: float,
    has_damage: int,
    taylor_quinney: float,
):
    i = wp.tid()
    mi = mat_id[i]
    G = matc[mi, MATC_G]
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

    pkind = int(matc[mi, MATC_PKIND])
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
                s_r, d_e = j2_radial_return(s_new, G, s_d * matc[mi, MATC_A],
                                            s_d * matc[mi, MATC_B], ep)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_JC:
                s_r, d_e = jc_radial_return(
                    s_new, G, s_d * matc[mi, MATC_A], s_d * matc[mi, MATC_B],
                    matc[mi, MATC_N], matc[mi, MATC_C], matc[mi, MATC_EPS0],
                    matc[mi, MATC_T0], matc[mi, MATC_TM], matc[mi, MATC_M],
                    ep, temperature[i], dt)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_HJC:
                rate = wp.sqrt((2.0 / 3.0) * frob2(dev))
                p_y = pressure[i]
                D_y = D
                if matc[mi, MATC_GK_ON] > 0.5:
                    p_y = wp.max(p_y, 0.0)
                    D_y = 1.0 - (1.0 - D_y) * (1.0 - damage_t[i])
                sy = hjc_yield_stress(p_y, D_y, rate, matc, mi)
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
) -> np.ndarray:
    """
    Construct a MATC_NCOL-length float32 array for one material.
    """
    row = np.zeros(MATC_NCOL, dtype=np.float32)
    G = E / (2.0 * (1.0 + nu))
    K = E / (3.0 * (1.0 - 2.0 * nu))

    mg = None
    hjc = None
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
    else:
        S = K
        gam = 1.0
        K_eff = S
        c0 = math.sqrt(max(1.0e-6, S / density0))

    cp = math.sqrt((K_eff + 4.0 / 3.0 * G) / density0)
    row[MATC_RHO0] = density0
    row[MATC_S] = S
    row[MATC_GAMMA] = gam
    row[MATC_G] = G
    row[MATC_C0] = c0
    row[MATC_CP] = cp
    row[MATC_CV] = cv
    row[MATC_T0] = 293.15
    row[MATC_E0] = 0.0
    row[MATC_EKIND] = eos_type

    if mg is not None:
        row[MATC_MG_C0:MATC_MG_C0 + 6] = mg
        row[MATC_MG_LIN] = 1.0 if mg_params.get("linearExpansion", False) else 0.0
        row[MATC_MG_CREF] = c0

    row[MATC_PKIND] = plasticity_type
    row[MATC_EPS0] = 1.0  # Safe non-zero default reference strain rate
    if plasticity_type == PLASTICITY_LINEAR:
        row[MATC_A] = yield_stress
        row[MATC_B] = hardening_modulus
        row[MATC_SY0] = yield_stress
    elif plasticity_type == PLASTICITY_JOHNSON_COOK and jc_params is not None:
        row[MATC_A] = jc_params.get("A", yield_stress)
        row[MATC_B] = jc_params.get("B", 0.0)
        row[MATC_N] = jc_params.get("n", 1.0)
        row[MATC_C] = jc_params.get("C", 0.0)
        row[MATC_EPS0] = jc_params.get("eps0_dot", 1.0)
        row[MATC_T0] = jc_params.get("T0", 293.15)
        row[MATC_TM] = jc_params.get("Tm", 1793.15)
        row[MATC_M] = jc_params.get("m", 1.0)
        row[MATC_SY0] = row[MATC_A]

    row[MATC_DKIND] = damage_type
    if damage_type == DAMAGE_JOHNSON_COOK and damage_params is not None:
        row[MATC_D1] = damage_params.get("D1", 0.0)
        row[MATC_D2] = damage_params.get("D2", 0.0)
        row[MATC_D3] = damage_params.get("D3", 0.0)
        row[MATC_D4] = damage_params.get("D4", 0.0)
        row[MATC_D5] = damage_params.get("D5", 0.0)
        row[MATC_EFMIN] = damage_params.get("EFMIN", 1.0e-4)
        row[MATC_UF] = damage_params.get("u_f", 1.0e-3)
    elif damage_type == DAMAGE_COCKS_ASHBY and damage_params is not None:
        row[MATC_CA_C1] = damage_params.get("c1", 1.0)
        row[MATC_CA_C2] = damage_params.get("c2", 1.0)
        row[MATC_CA_C4] = damage_params.get("c4", 0.0)
        row[MATC_CA_C5] = damage_params.get("c5", 0.0)
        row[MATC_CA_A1] = damage_params.get("a1", 1.0)
        row[MATC_CA_FN0] = damage_params.get("fn0", 0.0)
        row[MATC_CA_SHM] = damage_params.get("shm", 0.0)
        row[MATC_CA_SHS] = damage_params.get("shs", 1.0)
        row[MATC_CA_M] = damage_params.get("m", 3.0)
        row[MATC_CA_FMAX] = damage_params.get("fmax", 0.99)
        row[MATC_CA_RATE] = damage_params.get("rate_mode", 0)
        row[MATC_SPALL] = damage_params.get("spall", 0.0)

    if hjc is not None:
        hrow, K_h, _ = hjc
        for col, key in ((MATC_HJC_PC, _EHJC_PC), (MATC_HJC_MUC, _EHJC_MUC),
                         (MATC_HJC_K, _EHJC_K), (MATC_HJC_KLOCK, _EHJC_KLOCK),
                         (MATC_HJC_MUPL, _EHJC_MUPL), (MATC_HJC_MUL, _EHJC_MUL),
                         (MATC_HJC_K1, _EHJC_K1), (MATC_HJC_K2, _EHJC_K2),
                         (MATC_HJC_K3, _EHJC_K3), (MATC_HJC_K1MU, _EHJC_K1MU),
                         (MATC_HJC_MUPB, _EHJC_MUPB), (MATC_HJC_T, _EHJC_T)):
            row[col] = hrow[key]
        st = derive_hjc_strength(hjc_params["strength"])
        row[MATC_A] = st["A"]
        row[MATC_B] = st["B"]
        row[MATC_N] = st["N"]
        row[MATC_C] = st["C"]
        row[MATC_EPS0] = st["eps0_dot"]
        row[MATC_HJC_FC] = st["fc"]
        row[MATC_HJC_SMAX] = st["Smax"]
        row[MATC_SY0] = st["A"] * st["fc"]
        if "damage" in hjc_params:
            dm_ = derive_hjc_damage(hjc_params["damage"])
            row[MATC_D1] = dm_["D1"]
            row[MATC_D2] = dm_["D2"]
            row[MATC_EFMIN] = dm_["EFMIN"]
            tcard = hjc_params["damage"].get("tension")
            if tcard:
                gk = derive_grady_kipp(tcard, K_h, G, density0, hrow[_EHJC_T])
                row[MATC_GK_ON] = 1.0
                row[MATC_GK_M] = gk["m"]
                row[MATC_GK_E] = gk["E"]
                row[MATC_GK_CG] = gk["c_g"]
                row[MATC_GK_CAP] = 1.0 if gk["flawCap"] else 0.0

    return row


class ConstitutiveDriver:
    """
    Standalone GPU material point driver for constitutive models.
    """

    def __init__(
        self,
        matc_row: np.ndarray,
        num_points: int = 1,
        dx0: float = 0.01,
        device: str = "cuda:0",
    ):
        self.device = device
        self.num_points = num_points
        self.dx0 = dx0

        # Upload material constants table
        matc_2d = np.ascontiguousarray(matc_row[np.newaxis, :], dtype=np.float32)
        self.matc = wp.array(matc_2d, dtype=float, device=self.device)

        density0 = float(matc_row[MATC_RHO0])
        T0 = float(matc_row[MATC_T0]) if matc_row[MATC_T0] > 0.0 else 293.15
        V0 = dx0 * dx0 * dx0
        m0 = density0 * V0

        # Allocate per-particle device arrays
        self.s = wp.zeros(num_points, dtype=wp.mat33, device=self.device)
        self.eps_p = wp.zeros(num_points, dtype=float, device=self.device)
        self.d_eps_prod = wp.zeros(num_points, dtype=float, device=self.device)
        self.von_mises = wp.zeros(num_points, dtype=float, device=self.device)
        self.temperature = wp.full(num_points, T0, dtype=float, device=self.device)
        self.damage = wp.zeros(num_points, dtype=float, device=self.device)
        self.pressure = wp.zeros(num_points, dtype=float, device=self.device)
        self.damage_t = wp.zeros(num_points, dtype=float, device=self.device)
        self.e_int = wp.zeros(num_points, dtype=float, device=self.device)
        self.rho = wp.full(num_points, density0, dtype=float, device=self.device)
        self.V = wp.full(num_points, V0, dtype=float, device=self.device)
        self.m = wp.full(num_points, m0, dtype=float, device=self.device)
        self.mat_id = wp.zeros(num_points, dtype=int, device=self.device)
        self.grad_v = wp.zeros(num_points, dtype=wp.mat33, device=self.device)

        # Additional damage and EOS histories
        self.omega = wp.zeros(num_points, dtype=float, device=self.device)
        self.porosity = wp.zeros(num_points, dtype=float, device=self.device)
        self.sigma_h_peak = wp.zeros(num_points, dtype=float, device=self.device)
        self.mu_max = wp.zeros(num_points, dtype=float, device=self.device)
        self.flaw_eps_min = wp.zeros(num_points, dtype=float, device=self.device)
        self.flaw_eps_max = wp.zeros(num_points, dtype=float, device=self.device)
        self.flaw_n = wp.zeros(num_points, dtype=float, device=self.device)
        self.q_visc = wp.zeros(num_points, dtype=float, device=self.device)
        self.de_int = wp.zeros(num_points, dtype=float, device=self.device)
        self.de_visc = wp.zeros(num_points, dtype=float, device=self.device)

        self.has_damage = int(matc_row[MATC_DKIND] != DAMAGE_NONE)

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
                self.matc,
                float(dt),
                self.has_damage,
                float(taylor_quinney),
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
                self.matc,
                int(allow_negative_pressure),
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
                self.matc,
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

    def get_omega(self) -> np.ndarray:
        return self.omega.numpy()

    def get_temperature(self) -> np.ndarray:
        return self.temperature.numpy()

    def get_density(self) -> np.ndarray:
        return self.rho.numpy()

    def get_internal_energy(self) -> np.ndarray:
        return self.e_int.numpy()
