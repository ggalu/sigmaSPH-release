# -*- coding: utf-8 -*-
"""
Common Constants and Device Math Utilities for Constitutive Subroutines.
"""
import warp as wp
from warp_sph.kernel_math import vec8
from . import registry

# Plasticity kinds
PLAST_NONE = wp.constant(0)
PLAST_LINEAR = wp.constant(1)
PLAST_JC = wp.constant(2)
PLAST_HJC = wp.constant(3)
PLAST_ZA = wp.constant(4)
PLAST_LDF = wp.constant(5)
PLAST_FP = wp.constant(6)

# Damage kinds
DMG_JC = wp.constant(1)
DMG_HJC = wp.constant(2)
DMG_GK = wp.constant(3)
DMG_CA = wp.constant(4)
DMG_THRESHOLD = wp.constant(5)
DMG_ORTHOTROPIC = wp.constant(6)
DMG_CL = wp.constant(7)

# EOS kinds
EOS_LINEAR = wp.constant(0)
EOS_TAIT = wp.constant(1)
EOS_MG = wp.constant(2)
EOS_HJC = wp.constant(3)
EOS_JWL = wp.constant(4)
EOS_LDF = wp.constant(5)
EOS_FP = wp.constant(6)

# The material table cm (constitutive/registry.py: HEADER, material_table; plan 2.4).  Each row
# begins with the header, at fixed columns; the slices of the models follow, at offsets the
# kernels receive as constants.  A model function reads its constant X at cm[mi, off + P_X], with
# off the offset of its kind's slice and P_X the index that the registry gives X in the model's
# `constants` (P the model's prefix below).
def _ix(kind, ident, name):
    return wp.constant(registry.constant_index(kind, ident, name))


CM_RHO0 = wp.constant(0)
CM_G = wp.constant(1)
CM_C0 = wp.constant(2)
CM_CV = wp.constant(3)
CM_T0 = wp.constant(4)
CM_P_MIN = wp.constant(5)
CM_TM = wp.constant(6)
CM_K_ELASTIC = wp.constant(7)
CM_K_STRENGTH = wp.constant(8)
CM_K_EOS = wp.constant(9)
CM_K_DAMAGE = wp.constant(10)

# mat_solver_params (registry.SOLVER_PARAMS)
MSP_HG_ALPHA = wp.constant(0)
MSP_DELTA = wp.constant(1)
MSP_RIEMANN_ETA = wp.constant(2)
MSP_C_P = wp.constant(3)
# 1.0: Materials[].meltCutoff, a particle at T >= Tm carries no tension and no deviatoric stress
MSP_MELT = wp.constant(4)

# orthotropic elasticity
ORT_C11 = _ix("elastic", 1, "C11")
ORT_C22 = _ix("elastic", 1, "C22")
ORT_C33 = _ix("elastic", 1, "C33")
ORT_C12 = _ix("elastic", 1, "C12")
ORT_C23 = _ix("elastic", 1, "C23")
ORT_C31 = _ix("elastic", 1, "C31")
ORT_G23 = _ix("elastic", 1, "G23")
ORT_G31 = _ix("elastic", 1, "G31")
ORT_G12 = _ix("elastic", 1, "G12")
ORT_S11 = _ix("elastic", 1, "S11")
ORT_S22 = _ix("elastic", 1, "S22")
ORT_S33 = _ix("elastic", 1, "S33")
ORT_SC12 = _ix("elastic", 1, "SC12")
ORT_SC23 = _ix("elastic", 1, "SC23")
ORT_SC31 = _ix("elastic", 1, "SC31")
ORT_SG23 = _ix("elastic", 1, "SG23")
ORT_SG31 = _ix("elastic", 1, "SG31")
ORT_SG12 = _ix("elastic", 1, "SG12")
ORT_ORTHO_DMG_ON = _ix("elastic", 1, "ORTHO_DMG_ON")

# linear hardening
LIN_A = _ix("strength", 1, "A")
LIN_B = _ix("strength", 1, "B")

# Johnson-Cook strength
JC_A = _ix("strength", 2, "A")
JC_B = _ix("strength", 2, "B")
JC_N = _ix("strength", 2, "N")
JC_C = _ix("strength", 2, "C")
JC_EPS0 = _ix("strength", 2, "EPS0")
JC_M = _ix("strength", 2, "M")

# HJC strength
HJS_A = _ix("strength", 3, "A")
HJS_B = _ix("strength", 3, "B")
HJS_N = _ix("strength", 3, "N")
HJS_C = _ix("strength", 3, "C")
HJS_EPS0 = _ix("strength", 3, "EPS0")
HJS_FC = _ix("strength", 3, "HJC_FC")
HJS_SMAX = _ix("strength", 3, "HJC_SMAX")
HJS_T = _ix("strength", 3, "HJC_T")
HJS_GK_ON = _ix("strength", 3, "GK_ON")

# Zerilli-Armstrong strength
ZA_C0 = _ix("strength", 4, "ZA_C0")
ZA_C1 = _ix("strength", 4, "ZA_C1")
ZA_C2 = _ix("strength", 4, "ZA_C2")
ZA_C3 = _ix("strength", 4, "ZA_C3")
ZA_C4 = _ix("strength", 4, "ZA_C4")
ZA_C5 = _ix("strength", 4, "ZA_C5")
ZA_N = _ix("strength", 4, "ZA_N")
ZA_EPS0 = _ix("strength", 4, "EPS0")

# Low density foam (LAMÉ 4.26): one slice for both halves, so either prefix works in either
# function; they name the same column because the two models declare the same names in the same
# order (constitutive/registry.py: _LDF)
LDF_A = _ix("eos", 5, "LDF_A")
LDF_B = _ix("eos", 5, "LDF_B")
LDF_C = _ix("eos", 5, "LDF_C")
LDF_EPSA = _ix("eos", 5, "LDF_EPSA")
LDF_NAIR = _ix("eos", 5, "LDF_NAIR")
LDF_P0 = _ix("eos", 5, "LDF_P0")
LDF_PHI = _ix("eos", 5, "LDF_PHI")
LDF_JMIN = _ix("eos", 5, "LDF_JMIN")

# Foam plasticity (LAMÉ 4.27): shared slice for both halves
FP_PHI0 = _ix("eos", 6, "FP_PHI0")
FP_A0 = _ix("eos", 6, "FP_A0")
FP_A1 = _ix("eos", 6, "FP_A1")
FP_A2 = _ix("eos", 6, "FP_A2")
FP_B0 = _ix("eos", 6, "FP_B0")
FP_B1 = _ix("eos", 6, "FP_B1")
FP_B2 = _ix("eos", 6, "FP_B2")
FP_BETA = _ix("eos", 6, "FP_BETA")
FP_P0 = _ix("eos", 6, "FP_P0")
FP_K = _ix("eos", 6, "FP_K")

# linear and Tait EOS (one slice)
LT_S = _ix("eos", 0, "S")
LT_GAMMA = _ix("eos", 0, "GAMMA")

# Mie-Grueneisen EOS
MG_C0 = _ix("eos", 2, "MG_C0")
MG_C1 = _ix("eos", 2, "MG_C1")
MG_C2 = _ix("eos", 2, "MG_C2")
MG_C3 = _ix("eos", 2, "MG_C3")
MG_C4 = _ix("eos", 2, "MG_C4")
MG_C5 = _ix("eos", 2, "MG_C5")
MG_LIN = _ix("eos", 2, "MG_LIN")
MG_CREF = _ix("eos", 2, "MG_CREF")
MG_E0 = _ix("eos", 2, "E0")

# HJC EOS
HJE_PC = _ix("eos", 3, "HJC_PC")
HJE_MUC = _ix("eos", 3, "HJC_MUC")
HJE_K = _ix("eos", 3, "HJC_K")
HJE_KLOCK = _ix("eos", 3, "HJC_KLOCK")
HJE_MUPL = _ix("eos", 3, "HJC_MUPL")
HJE_MUL = _ix("eos", 3, "HJC_MUL")
HJE_K1 = _ix("eos", 3, "HJC_K1")
HJE_K2 = _ix("eos", 3, "HJC_K2")
HJE_K3 = _ix("eos", 3, "HJC_K3")
HJE_K1MU = _ix("eos", 3, "HJC_K1MU")
HJE_MUPB = _ix("eos", 3, "HJC_MUPB")

# JWL EOS
JWL_A = _ix("eos", 4, "JWL_A")
JWL_B = _ix("eos", 4, "JWL_B")
JWL_R1 = _ix("eos", 4, "JWL_R1")
JWL_R2 = _ix("eos", 4, "JWL_R2")
JWL_OMEGA = _ix("eos", 4, "JWL_OMEGA")
JWL_D = _ix("eos", 4, "JWL_D")
JWL_VCJ = _ix("eos", 4, "JWL_VCJ")
JWL_VMIN = _ix("eos", 4, "JWL_VMIN")
JWL_TREF = _ix("eos", 4, "JWL_TREF")
JWL_E0 = _ix("eos", 4, "E0")

# Johnson-Cook damage
JCD_D1 = _ix("damage", 1, "D1")
JCD_D2 = _ix("damage", 1, "D2")
JCD_D3 = _ix("damage", 1, "D3")
JCD_D4 = _ix("damage", 1, "D4")
JCD_D5 = _ix("damage", 1, "D5")
JCD_EFMIN = _ix("damage", 1, "EFMIN")
JCD_UF = _ix("damage", 1, "UF")
JCD_EPS0 = _ix("damage", 1, "EPS0")
# optional spall strength: D = 1 once -p exceeds it, as in the threshold damage (0 = off)
JCD_SPALL = _ix("damage", 1, "SPALL")

# Cockcroft-Latham damage
CLD_WCR = _ix("damage", 7, "WCR")
CLD_UF = _ix("damage", 7, "UF")
CLD_SPALL = _ix("damage", 7, "SPALL")

# HJC and Grady-Kipp damage (one slice)
HJD_D1 = _ix("damage", 2, "D1")
HJD_D2 = _ix("damage", 2, "D2")
HJD_EFMIN = _ix("damage", 2, "EFMIN")
HJD_FC = _ix("damage", 2, "HJC_FC")
HJD_T = _ix("damage", 2, "HJC_T")
HJD_GK_ON = _ix("damage", 2, "GK_ON")
HJD_GK_M = _ix("damage", 2, "GK_M")
HJD_GK_E = _ix("damage", 2, "GK_E")
HJD_GK_CG = _ix("damage", 2, "GK_CG")
HJD_GK_CAP = _ix("damage", 2, "GK_CAP")
# the fixed crack-growth length of crackGrowthLength; 0 keeps R_s = dx0/2 (CODE_DESCRIPTION 6.7)
HJD_GK_RS = _ix("damage", 2, "GK_RS")

# threshold damage
THR_SPALL = _ix("damage", 5, "SPALL")

# Cocks-Ashby damage
CA_C1 = _ix("damage", 4, "CA_C1")
CA_C2 = _ix("damage", 4, "CA_C2")
CA_C4 = _ix("damage", 4, "CA_C4")
CA_C5 = _ix("damage", 4, "CA_C5")
CA_A1 = _ix("damage", 4, "CA_A1")
CA_FN0 = _ix("damage", 4, "CA_FN0")
CA_SHM = _ix("damage", 4, "CA_SHM")
CA_SHS = _ix("damage", 4, "CA_SHS")
CA_M = _ix("damage", 4, "CA_M")
CA_FMAX = _ix("damage", 4, "CA_FMAX")
CA_RATE = _ix("damage", 4, "CA_RATE")
CA_SPALL = _ix("damage", 4, "SPALL")
CA_SY0 = _ix("damage", 4, "SY0")
CA_C = _ix("damage", 4, "C")
CA_EPS0 = _ix("damage", 4, "EPS0")

# orthotropic damage
ODM_ORTHO_DMG_ON = _ix("damage", 6, "ORTHO_DMG_ON")
ODM_XT = _ix("damage", 6, "XT")
ODM_XC = _ix("damage", 6, "XC")
ODM_YT = _ix("damage", 6, "YT")
ODM_YC = _ix("damage", 6, "YC")
ODM_ZT = _ix("damage", 6, "ZT")
ODM_S12 = _ix("damage", 6, "S12")
ODM_S23 = _ix("damage", 6, "S23")
ODM_S31 = _ix("damage", 6, "S31")
ODM_GF_XT = _ix("damage", 6, "GF_XT")
ODM_GF_XC = _ix("damage", 6, "GF_XC")
ODM_GF_YT = _ix("damage", 6, "GF_YT")
ODM_GF_YC = _ix("damage", 6, "GF_YC")
ODM_GF_ZT = _ix("damage", 6, "GF_ZT")
ODM_GF_S12 = _ix("damage", 6, "GF_S12")
ODM_GF_S23 = _ix("damage", 6, "GF_S23")
ODM_GF_S31 = _ix("damage", 6, "GF_S31")
ODM_ORTHO_CRIT = _ix("damage", 6, "ORTHO_CRIT")

# Slots of hsv with the same index in every deck (constitutive/registry.py: PUBLIC, SHARED);
# the blocks of the models follow them, at offsets the kernels receive as constants
HSV_DAMAGE = wp.constant(0)
HSV_DAMAGE_T = wp.constant(1)
HSV_EPS_P = wp.constant(2)
HSV_MU_MAX = wp.constant(3)
HSV_P_C = wp.constant(4)
HSV_PAIR = wp.constant(5)
HSV_LDF_DEV = wp.constant(6)
HSV_LDF_EV = wp.constant(7)
HSV_FP_P = wp.constant(8)


# A 3x3 matrix in nine consecutive slots (row-major) and a vector of eight in eight
@wp.func
def load_mat33(h: wp.array2d(dtype=float), k: int, i: int) -> wp.mat33:
    return wp.mat33(h[k, i], h[k + 1, i], h[k + 2, i],
                    h[k + 3, i], h[k + 4, i], h[k + 5, i],
                    h[k + 6, i], h[k + 7, i], h[k + 8, i])


@wp.func
def store_mat33(h: wp.array2d(dtype=float), k: int, i: int, A: wp.mat33):
    h[k, i] = A[0, 0]
    h[k + 1, i] = A[0, 1]
    h[k + 2, i] = A[0, 2]
    h[k + 3, i] = A[1, 0]
    h[k + 4, i] = A[1, 1]
    h[k + 5, i] = A[1, 2]
    h[k + 6, i] = A[2, 0]
    h[k + 7, i] = A[2, 1]
    h[k + 8, i] = A[2, 2]


@wp.func
def load_vec8(h: wp.array2d(dtype=float), k: int, i: int) -> vec8:
    return vec8(h[k, i], h[k + 1, i], h[k + 2, i], h[k + 3, i],
                h[k + 4, i], h[k + 5, i], h[k + 6, i], h[k + 7, i])


@wp.func
def store_vec8(h: wp.array2d(dtype=float), k: int, i: int, v: vec8):
    for c in range(8):
        h[k + c, i] = v[c]


# Tensor math utilities
@wp.func
def zero33() -> wp.mat33:
    return wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def eye33() -> wp.mat33:
    return wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.func
def frob2(A: wp.mat33) -> float:
    return wp.ddot(A, A)


@wp.func
def erf_approx(x: float) -> float:
    """Numerical approximation of the error function erf(x) (Abramowitz & Stegun 7.1.26)."""
    sign = 1.0
    if x < 0.0:
        sign = -1.0
    ax = wp.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
                + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * wp.exp(-ax * ax))


# Low density foam (LAMÉ 4.26).  The two functions here belong to both halves of the model and
# are called with the offset of the caller: the strength and the equation-of-state slice hold the
# LDF constants at the same column (constitutive/registry.py: _LDF).
@wp.func
def ldf_switch(ldf_dev: float, eps_a: float) -> float:
    """The switch H of the deviatoric hardening.  It rises smoothly from 0 to 1 as the
    accumulated deviatoric strain ldf_dev crosses eps_a, so that a hydrostatic history keeps H at
    0 and any shear history saturates it at 1; eps_a = 0 gives the sharp step of the manual."""
    h = float(0.0)
    if eps_a <= 0.0:
        if ldf_dev > 0.0:
            h = 1.0
    else:
        x = ldf_dev / eps_a
        if x >= 1.0:
            h = 1.0
        elif x > 0.0:
            h = x * x * (3.0 - 2.0 * x)
    return h


@wp.func
def ldf_sig_bar(h: float, eps_v: float, cm: wp.array2d(dtype=float), mi: int, off: int) -> float:
    """The skeleton yield stress sig_bar = A H + B (1 + C eps_v) of LAMÉ 4.26, floored at zero.
    With H from ldf_switch the two verification paths of the manual hold: A + B (1 + C eps_v)
    once the deformation is deviatoric, B (1 + C eps_v) while it is hydrostatic."""
    A = cm[mi, off + LDF_A]
    B = cm[mi, off + LDF_B]
    C = cm[mi, off + LDF_C]
    return wp.max(0.0, A * h + B * (1.0 + C * eps_v))
