# -*- coding: utf-8 -*-
"""
Warp port of the Taichi hypoelastic solid substep (SOLID.HypoElasticSolver.substep).

Every kernel here is a transcription of the Taichi function named in its docstring, with
the same discrete formula and the same order of operations, so that a solid deck run
through `WarpSPHSolver` reproduces the Taichi solver to float32 round-off and the
neighbour-summation order, not merely to the same physics.  The reference for each
formula, and the reasoning behind it, is the Taichi source; the docstrings here only say
which function is being transcribed and where the two codes differ in mechanics (array
layout, neighbour search), never in the arithmetic.

Scope.  The kernels cover what a hypoelastic solid deck of the tensile-specimen kind
uses: linear and Tait equations of state, no plasticity, linear (MAT001) or
Johnson-Cook (MAT002) plasticity, Johnson-Cook fracture (DAM004), the Morris shear
viscosity, the rate hourglass damper (one-stage or sub-cycled), the Colle or Sun
shift with ALE transport of momentum, stress, plastic strain, the fracture history and
the internal energy, the temperature derived from the internal energy, displacement
constraints, boundary particles behind mesh walls and behind the walls of Domain.boundary
"reflect" (the loops compiled under BND, mesh_boundary.py), and the three dimensional modes (3D, plane strain,
axisymmetry about the x axis with conservative axial momentum).  Since 2026-10-12 it is the only step
implementation: it also runs the fluid decks, the JWL explosive with its programmed burn,
and the mesh and shell bodies, and `WarpSPHSolver` refuses a deck with a feature that is
not in the list.

Layout of the module.  The kernels come first, then the per-deck factory `build_kernels`,
and at the end the class `SolidStep` (since 2026-10-13): the state the step reads
(`_init_state`), the step's setup (`_init_step`: material table, constants, work arrays,
kernels) and the step itself (`_advance`).  `WarpSPHSolver` inherits `SolidStep`, so the
state stays on the solver object (solver.x, solver.v, ...).

Conventions shared with the Taichi code:
  - dim_mode 0 = 3D, 1 = plane strain, 2 = axisymmetric (x axial, y radial).
  - The SPH quadrature weight is w = V (V / max(y, r_min) in axisymmetry) and the
    conjugate mass mw = m (m / max(y, r_min)); both are evaluated on the fly from the
    current position, as `ParticleSystem.w` and `ParticleSystem.mw` do.
  - In axisymmetry a particle within h of the axis also sums over the mirror images of
    its neighbours across y = 0, its own image included.

How the step is organised for speed (CODE_DESCRIPTION §4.3).
The arithmetic is Taichi's; what differs is how the neighbours are visited.
  - One neighbour list per step.  nbr_count_kernel and nbr_fill_kernel walk the hash
    grid once, at the start of the step, and store every pair (j, image) with
    |x_i - M x_j| < h in CSR form, in the order the grid returns them (direct
    neighbours first, then images 1, 2, 3).  Every pass before the drift reads that
    list, so it sees exactly the pairs and the order the per-pass grid walks saw.  Only
    the shift, which runs after the drift on moved positions, still queries the grid.
  - Specialisation per deck.  The neighbour kernels are built by build_kernels() with
    the deck's switches (dimension, image planes, kernel correction, ALE, the viscosity
    and shift options) as compile-time constants, so a deck compiles only the branches
    it takes, as Taichi does with ti.static.  They are compiled with fast math, which is
    Taichi's default.
  - Fused passes.  The first velocity gradient of a step also forms lambda (the same
    sum E), and the stress-rate pass also forms the ALE rates of the internal energy;
    in both cases the fused pass forms the sums the separate passes formed.
  - Memory order.  WarpSPHSolver re-sorts all particle arrays by grid cell every 20
    steps (cell_key_kernel, gather_kernel), so that a particle's neighbours sit near it
    in memory.  Particle identity is kept by x0 and by the solver's orig_id.
"""
import math
from typing import List

import numpy as np
import warp as wp

from . import materials as mat
from .random_field import flow_stress_multiplier, parse_scatter
from .material_cards import (derive_hjc_eos, _EHJC_PC, _EHJC_MUC, _EHJC_K,
                             _EHJC_KLOCK, _EHJC_MUPL, _EHJC_MUL, _EHJC_K1, _EHJC_K2,
                             _EHJC_K3, _EHJC_K1MU, _EHJC_MUPB, _EHJC_T,
                             derive_hjc_strength, derive_hjc_damage,
                             derive_grady_kipp, assign_flaws)
from .kernel_math import (
    wendland_c2_2d,
    wendland_c2_grad_2d,
    wendland_c2_3d,
    wendland_c2_grad_3d,
    spd_inverse_2x2,
)

# Plasticity kinds, as packed by materials.py
PLAST_NONE = wp.constant(0)
PLAST_LINEAR = wp.constant(1)
PLAST_JC = wp.constant(2)
# Damage kinds
DMG_JC = wp.constant(1)
DMG_CA = wp.constant(4)
DMG_HJC = wp.constant(2)       # Holmquist-Johnson-Cook (DAM002)
DMG_GK = wp.constant(3)        # HJC with a Grady-Kipp tension card (DAM003)
PLAST_HJC = wp.constant(3)
EOS_HJC = wp.constant(3)       # Holmquist-Johnson-Cook, warp_sph.materials.EOS_HJC
EOS_MG = wp.constant(2)        # polynomial Mie-Grueneisen, warp_sph.materials.EOS_MIE_GRUNEISEN
EOS_JWL = wp.constant(4)       # Jones-Wilkins-Lee, warp_sph.materials.EOS_JWL

# Per-material constant table, one row of MATC_N floats per material
MATC_RHO0 = wp.constant(0)
MATC_S = wp.constant(1)        # Tait/linear stiffness S in p = S((rho/rho0)^gamma - 1)
MATC_GAMMA = wp.constant(2)
MATC_G = wp.constant(3)
MATC_C0 = wp.constant(4)       # EOS sound speed (delta-SPH and shift)
MATC_CP = wp.constant(5)       # P-wave speed (hourglass)
MATC_CV = wp.constant(6)
MATC_T0 = wp.constant(7)
MATC_E0 = wp.constant(8)
MATC_DELTA = wp.constant(9)
MATC_PKIND = wp.constant(10)
MATC_A = wp.constant(11)       # JC A, or linear sigma_y0
MATC_B = wp.constant(12)       # JC B, or linear hardening modulus
MATC_N = wp.constant(13)
MATC_C = wp.constant(14)
MATC_EPS0 = wp.constant(15)
MATC_TM = wp.constant(16)
MATC_M = wp.constant(17)
MATC_DKIND = wp.constant(18)
MATC_D1 = wp.constant(19)
MATC_D2 = wp.constant(20)
MATC_D3 = wp.constant(21)
MATC_D4 = wp.constant(22)
MATC_D5 = wp.constant(23)
MATC_EFMIN = wp.constant(24)
MATC_UF = wp.constant(25)
MATC_EKIND = wp.constant(26)
MATC_MG_C0 = wp.constant(27)   # polynomial coefficients C0..C5 in 27..32
MATC_MG_LIN = wp.constant(33)  # linearExpansion
MATC_MG_CREF = wp.constant(34) # c0, for the sound-speed floor
MATC_SY0 = wp.constant(35)     # sigma_y0 (JC A), Cocks-Ashby's tau_f floor
MATC_CA_C1 = wp.constant(36)
MATC_CA_C2 = wp.constant(37)
MATC_CA_C4 = wp.constant(38)
MATC_CA_C5 = wp.constant(39)
MATC_CA_A1 = wp.constant(40)
MATC_CA_FN0 = wp.constant(41)
MATC_CA_SHM = wp.constant(42)
MATC_CA_SHS = wp.constant(43)
MATC_CA_M = wp.constant(44)
MATC_CA_FMAX = wp.constant(45)
MATC_CA_RATE = wp.constant(46)
MATC_SPALL = wp.constant(47)
MATC_HJC_PC = wp.constant(48)  # EOS004 constants, as derive_hjc_eos fills them
MATC_HJC_MUC = wp.constant(49)
MATC_HJC_K = wp.constant(50)
MATC_HJC_KLOCK = wp.constant(51)
MATC_HJC_MUPL = wp.constant(52)
MATC_HJC_MUL = wp.constant(53)
MATC_HJC_K1 = wp.constant(54)
MATC_HJC_K2 = wp.constant(55)
MATC_HJC_K3 = wp.constant(56)
MATC_HJC_K1MU = wp.constant(57)
MATC_HJC_MUPB = wp.constant(58)
MATC_HJC_T = wp.constant(59)   # tensile strength T
MATC_HJC_FC = wp.constant(60)  # MAT003 f_c
MATC_HJC_SMAX = wp.constant(61)
MATC_GK_ON = wp.constant(62)   # DAM003 tension card
MATC_GK_M = wp.constant(63)
MATC_GK_E = wp.constant(64)
MATC_GK_CG = wp.constant(65)
MATC_GK_CAP = wp.constant(66)
# EOS002 Jones-Wilkins-Lee products (MATC_E0 holds its e0, MATC_C0 and MATC_CP its D)
MATC_JWL_A = wp.constant(67)
MATC_JWL_B = wp.constant(68)
MATC_JWL_R1 = wp.constant(69)
MATC_JWL_R2 = wp.constant(70)
MATC_JWL_OMEGA = wp.constant(71)
MATC_JWL_D = wp.constant(72)
MATC_JWL_VCJ = wp.constant(73)
MATC_JWL_VMIN = wp.constant(74)
MATC_NCOL = 75


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
# The float64 energy counters are slotted: component c of a counter is spread over
# ACC_SLOTS addresses, and particle i adds to slot i mod ACC_SLOTS.  A single address that
# every particle adds to serialises the atomics, which on 10 M particles took 85% of the
# step (2026-10-12, reports/one_step_stage2_fluid_2026-10-12.md).  The host sums the slots
# when it reads a counter, and acc_reduce_kernel forms the totals that the device reads.
ACC_SLOTS = wp.constant(4096)


@wp.func
def acc_slot(c: int, i: int) -> int:
    return c * ACC_SLOTS + (i & (ACC_SLOTS - 1))


@wp.kernel
def acc_reduce_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64)):
    """dst[c] = Sum over the slots of component c of src, in a fixed order."""
    c = wp.tid()
    s = wp.float64(0.0)
    for k in range(ACC_SLOTS):
        s = s + src[c * ACC_SLOTS + k]
    dst[c] = s


@wp.func
def kern_W(r: float, h: float, dim_mode: int) -> float:
    res = float(0.0)
    if dim_mode == 0:
        res = wendland_c2_3d(r, h)
    else:
        res = wendland_c2_2d(r, h)
    return res


@wp.func
def kern_gW(r_vec: wp.vec3, h: float, dim_mode: int) -> wp.vec3:
    """grad_i W(x_i - x_j) for r_vec = x_i - x_j."""
    r = wp.length(r_vec)
    res = wp.vec3(0.0, 0.0, 0.0)
    if dim_mode == 0:
        res = wendland_c2_grad_3d(r_vec, r, h)
    else:
        res = wendland_c2_grad_2d(r_vec, r, h)
    return res


@wp.func
def mir_v(a: wp.vec3) -> wp.vec3:
    return wp.vec3(a[0], -a[1], a[2])


@wp.func
def mir_m(T: wp.mat33) -> wp.mat33:
    """M T M with M = diag(1, -1, 1)."""
    return wp.mat33(
        T[0, 0], -T[0, 1], T[0, 2],
        -T[1, 0], T[1, 1], -T[1, 2],
        T[2, 0], -T[2, 1], T[2, 2],
    )


@wp.func
def mir_c(a: wp.vec3, code: int) -> wp.vec3:
    """ParticleSystem.mirror_vec: code bit 0 reflects y (the axis, or a symmetry plane
    there), bit 1 reflects z."""
    sy = float(1.0)
    sz = float(1.0)
    if (code & 1) != 0:
        sy = -1.0
    if (code & 2) != 0:
        sz = -1.0
    return wp.vec3(a[0], sy * a[1], sz * a[2])


@wp.func
def mir_cm(T: wp.mat33, code: int) -> wp.mat33:
    """ParticleSystem.mirror_mat: M T M with M = diag(1, sy, sz)."""
    sy = float(1.0)
    sz = float(1.0)
    if (code & 1) != 0:
        sy = -1.0
    if (code & 2) != 0:
        sz = -1.0
    return wp.mat33(
        T[0, 0], sy * T[0, 1], sz * T[0, 2],
        sy * T[1, 0], T[1, 1], sy * sz * T[1, 2],
        sz * T[2, 0], sy * sz * T[2, 1], T[2, 2],
    )


@wp.func
def mir_on(xi: wp.vec3, code: int, mmask: int, h: float) -> int:
    """Whether ParticleSystem.for_all_neighbors sweeps image `code` for a particle at xi:
    `mmask` bit 0 is the y mirror (the axis, or Domain.symmetryPlanes 'y'), bit 1 the z
    plane; an image is swept only within h of its plane(s)."""
    res = int(0)
    if (code & mmask) == code:
        res = 1
        if (code & 1) != 0 and xi[1] >= h:
            res = 0
        if (code & 2) != 0 and xi[2] >= h:
            res = 0
    return res


@wp.func
def r_axi(y: float, r_min: float) -> float:
    return wp.max(y, r_min)


@wp.func
def qw(V: float, y: float, dim_mode: int, r_min: float) -> float:
    """ParticleSystem.w: the meridional area V/r in axisymmetry, V elsewhere."""
    res = V
    if dim_mode == 2:
        res = V / wp.max(y, r_min)
    return res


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
def _inv_weight(e: float, tol: float) -> float:
    u = wp.clamp((e - tol) / tol, 0.0, 1.0)
    beta = u * u * (3.0 - 2.0 * u)
    return beta / wp.max(e, tol) + (1.0 - beta)


@wp.func
def spd_inverse_3x3(E: wp.mat33, tol: float) -> wp.mat33:
    """spd_inverse.spd_inverse_3x3: regularised inverse of the symmetrised E."""
    Es = 0.5 * (E + wp.transpose(E))
    Q, d = wp.eig3(Es)
    L = zero33()
    for k in range(3):
        n = wp.vec3(Q[0, k], Q[1, k], Q[2, k])
        L = L + _inv_weight(d[k], tol) * wp.outer(n, n)
    return L


# --------------------------------------------------------------------------- #
#  neighbour list
# --------------------------------------------------------------------------- #
# One entry per pair (j, image) with |x_i - M x_j| < h, in the order in which the hash
# grid returns them: the direct neighbours first, then the images 1, 2, 3.  An entry is
# j | (image << NB_SHIFT), so that a particle count up to 2^29 fits in an int32.
NB_SHIFT = wp.constant(29)
NB_MASK = wp.constant((1 << 29) - 1)


@wp.struct
class BndArgs:
    """The boundary particles as the neighbour passes read them (mesh_boundary.py, stage 3 of
    reports/PLAN_mesh_wall_boundary_2026-10-18.md): the material's list of boundary neighbours
    (bstart, bnbr, encoded as the material's list), their positions, weights, extrapolated
    velocity, stress and density, their wall velocity, and their hash grid; and fb, the force
    the material exerts on each boundary particle, which the force pass sums and
    BoundaryParticles.reaction passes on to its body (stage 4).  A deck without boundary
    particles passes arrays of length 1 that the kernels, compiled with BND = 0, never read."""
    bstart: wp.array(dtype=int)
    bnbr: wp.array(dtype=int)
    xb: wp.array(dtype=wp.vec3)
    Vb: wp.array(dtype=float)
    vb: wp.array(dtype=wp.vec3)
    sigb: wp.array(dtype=wp.mat33)
    rhob: wp.array(dtype=float)
    vwb: wp.array(dtype=wp.vec3)
    grid: wp.uint64
    fb: wp.array(dtype=wp.vec3)


def _make_nbr_count_kernel(C):
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def nbr_count_kernel(
        grid: wp.uint64,
        x: wp.array(dtype=wp.vec3),
        h: float,
        mmask: int,
        cnt: wp.array(dtype=int),
    ):
        """Number of neighbour-list entries of each particle."""
        i = wp.tid()
        xi = x[i]
        c = int(0)
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if mir >= 1:
                do_loop = mir_on(xi, mir, MMASK, h)
                qp = mir_c(xi, mir)
            if do_loop != 0:
                q = wp.hash_grid_query(grid, qp, h)
                j = int(0)
                while wp.hash_grid_query_next(q, j):
                    if j != i or mir >= 1:
                        if wp.length(xi - mir_c(x[j], mir)) < h:
                            c += 1
        cnt[i] = c

    return nbr_count_kernel


def _make_nbr_fill_kernel(C):
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def nbr_fill_kernel(
        grid: wp.uint64,
        x: wp.array(dtype=wp.vec3),
        h: float,
        mmask: int,
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
    ):
        """The entries themselves, at nstart[i] (the exclusive scan of the counts)."""
        i = wp.tid()
        xi = x[i]
        c = nstart[i]
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if mir >= 1:
                do_loop = mir_on(xi, mir, MMASK, h)
                qp = mir_c(xi, mir)
            if do_loop != 0:
                q = wp.hash_grid_query(grid, qp, h)
                j = int(0)
                while wp.hash_grid_query_next(q, j):
                    if j != i or mir >= 1:
                        if wp.length(xi - mir_c(x[j], mir)) < h:
                            nbr[c] = j | (mir << NB_SHIFT)
                            c += 1

    return nbr_fill_kernel


# --------------------------------------------------------------------------- #
#  memory order: particles sorted by grid cell
# --------------------------------------------------------------------------- #
@wp.kernel
def cell_key_kernel(
    x: wp.array(dtype=wp.vec3),
    lo: wp.vec3,
    inv_cell: float,
    nx: int,
    ny: int,
    nz: int,
    keys: wp.array(dtype=int),
    vals: wp.array(dtype=int),
):
    """Cell index of each particle, x fastest, for the radix sort; vals = identity."""
    i = wp.tid()
    d = (x[i] - lo) * inv_cell
    cx = wp.clamp(int(d[0]), 0, nx - 1)
    cy = wp.clamp(int(d[1]), 0, ny - 1)
    cz = wp.clamp(int(d[2]), 0, nz - 1)
    keys[i] = (cz * ny + cy) * nx + cx
    vals[i] = i


_GATHER = {}


def gather_kernel(dtype):
    """dst[i] = src[perm[i]] for one element type (cached per type)."""
    k = _GATHER.get(dtype)
    if k is None:
        @wp.kernel(enable_backward=False, module="unique")
        def gather(src: wp.array(dtype=dtype), perm: wp.array(dtype=int),
                   dst: wp.array(dtype=dtype)):
            i = wp.tid()
            dst[i] = src[perm[i]]
        k = _GATHER[dtype] = gather
    return k


# --------------------------------------------------------------------------- #
#  lambda and grad lambda  (DSPH.compute_lam)
# --------------------------------------------------------------------------- #
@wp.func
def _E_pair(xi: wp.vec3, xj: wp.vec3, wj: float, h: float, dim_mode: int) -> wp.mat33:
    r_vec = xi - xj
    gW = kern_gW(r_vec, h, dim_mode)
    return wj * wp.outer(xj - xi, gW)


def _make_lam_grad_kernel(C):
    DIM = C["DIM"]
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def lam_grad_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        lam: wp.array(dtype=float),
        Lmat: wp.array(dtype=wp.mat33),
        h: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        lam_grad: wp.array(dtype=wp.vec3),
    ):
        """Pass 2 of DSPH.compute_lam: <grad lambda>_i = Sum_j w_j (lam_j - lam_i) L_i grad W."""
        i = wp.tid()
        xi = x[i]
        Li = Lmat[i]
        li = lam[i]
        acc = wp.vec3(0.0, 0.0, 0.0)
        for k in range(nstart[i], nstart[i + 1]):
            e = nbr[k]
            j = e & NB_MASK
            xj = x[j]
            xjm = mir_c(xj, (e >> NB_SHIFT) & MMASK)
            gW = kern_gW(xi - xjm, h, DIM)
            acc = acc + qw(V[j], xj[1], DIM, r_min) * (lam[j] - li) * (Li * gW)
        if DIM != 0:
            acc = wp.vec3(acc[0], acc[1], 0.0)
        lam_grad[i] = acc

    return lam_grad_kernel


# --------------------------------------------------------------------------- #
#  velocity gradient  (SOLID.compute_velocity_gradient)
# --------------------------------------------------------------------------- #
def _make_grad_v_kernel(C, LAM=0):
    BND = C.get("BND", 0)
    DIM = C["DIM"]
    KC = C["KC"]
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def grad_v_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        h: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        kernel_correction: int,
        tol: float,
        grad_v: wp.array(dtype=wp.mat33),
        lam_tol: float,
        lam: wp.array(dtype=float),
        Lmat: wp.array(dtype=wp.mat33),
        bnd: BndArgs,
    ):
        """G_i = Sum_j w_j (v_j - v_i) (x) grad W_ij, optionally G @ spd_inverse(E, tol);
        out-of-plane row and column zeroed in 2D, and G_zz = v_r/r in axisymmetry.

        With LAM, the same pass is also pass 1 of DSPH.compute_lam: E_i, lambda_i = min eig
        E_i, L_i = spd_inverse(E_i, lam_tol).  E is the sum the separate lambda pass formed,
        term for term, so folding it in here changes no result."""
        i = wp.tid()
        xi = x[i]
        vi = v[i]
        G = zero33()
        E = zero33()
        for k in range(nstart[i], nstart[i + 1]):
            e = nbr[k]
            j = e & NB_MASK
            code = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            xjm = mir_c(xj, code)
            gW = kern_gW(xi - xjm, h, DIM)
            wj = qw(V[j], xj[1], DIM, r_min)
            G = G + wj * wp.outer(mir_c(v[j], code) - vi, gW)
            if wp.static(KC != 0 or LAM != 0):
                E = E + wj * wp.outer(xjm - xi, gW)
        if wp.static(BND != 0):
            # the boundary particles, with their extrapolated (free-slip) velocity
            for k in range(bnd.bstart[i], bnd.bstart[i + 1]):
                e = bnd.bnbr[k]
                bi = e & NB_MASK
                code = (e >> NB_SHIFT) & MMASK
                xbb = bnd.xb[bi]
                xbm = mir_c(xbb, code)
                gW = kern_gW(xi - xbm, h, DIM)
                wb = qw(bnd.Vb[bi], xbb[1], DIM, r_min)
                G = G + wb * wp.outer(mir_c(bnd.vb[bi], code) - vi, gW)
                if wp.static(KC != 0 or LAM != 0):
                    E = E + wb * wp.outer(xbm - xi, gW)
        if wp.static(LAM != 0):
            if DIM == 0:
                Es = 0.5 * (E + wp.transpose(E))
                Q, d = wp.eig3(Es)
                mn = wp.min(d[0], wp.min(d[1], d[2]))
                lam[i] = wp.min(1.0, wp.max(0.0, mn))
                Lmat[i] = spd_inverse_3x3(E, lam_tol)
            else:
                a = E[0, 0]
                b = E[0, 1]
                dd = E[1, 1]
                det = wp.sqrt((a - dd) * (a - dd) + 4.0 * b * b)
                ev2 = 0.5 * (a + dd - det)
                lam[i] = wp.min(1.0, wp.max(0.0, ev2))
                L2l = spd_inverse_2x2(wp.mat22(E[0, 0], E[0, 1], E[1, 0], E[1, 1]), lam_tol)
                Lmat[i] = wp.mat33(L2l[0, 0], L2l[0, 1], 0.0,
                                   L2l[1, 0], L2l[1, 1], 0.0,
                                   0.0, 0.0, 1.0)
        if KC != 0:
            if DIM == 0:
                G = G * spd_inverse_3x3(E, tol)
            else:
                L2 = spd_inverse_2x2(wp.mat22(E[0, 0], E[0, 1], E[1, 0], E[1, 1]), tol)
                L = wp.mat33(L2[0, 0], L2[0, 1], 0.0, L2[1, 0], L2[1, 1], 0.0, 0.0, 0.0, 1.0)
                G = G * L
        if DIM != 0:
            G = wp.mat33(G[0, 0], G[0, 1], 0.0,
                         G[1, 0], G[1, 1], 0.0,
                         0.0, 0.0, 0.0)
        if DIM == 2:
            G = wp.mat33(G[0, 0], G[0, 1], 0.0,
                         G[1, 0], G[1, 1], 0.0,
                         0.0, 0.0, vi[1] / r_axi(xi[1], r_min))
        grad_v[i] = G

    return grad_v_kernel


# --------------------------------------------------------------------------- #
#  constitutive update  (SOLID.update_stress)
# --------------------------------------------------------------------------- #
@wp.func
def _ale_scalar(rho_i: float, rho_j: float, du_i: wp.vec3, du_j: wp.vec3, gW: wp.vec3,
                f_i: float, f_j: float, wj: float) -> float:
    """[div(rho f du) - f div(rho du)]/rho_i, the conservative (du . grad) f."""
    flux = (rho_j * wp.dot(du_j, gW)) * f_j - (rho_i * wp.dot(du_i, gW)) * f_i
    div_rho_du = wp.dot(rho_j * du_j - rho_i * du_i, gW)
    return wj * (flux - f_i * div_rho_du) / rho_i


@wp.func
def _ale_tensor(rho_i: float, rho_j: float, du_i: wp.vec3, du_j: wp.vec3, gW: wp.vec3,
                s_i: wp.mat33, s_j: wp.mat33, wj: float) -> wp.mat33:
    flux = (rho_j * wp.dot(du_j, gW)) * s_j - (rho_i * wp.dot(du_i, gW)) * s_i
    div_rho_du = wp.dot(rho_j * du_j - rho_i * du_i, gW)
    return wj * (flux - div_rho_du * s_i) / rho_i


def _make_stress_rate_kernel(C):
    ALE = C["ALE"]
    # Shifting.aleAdvection: 0 the neighbour's shift (rho_j du_j) over all pairs, 1 the same
    # over same-material pairs only (the default), 2 the particle's own shift (rho_i du_i)
    ALEADV = C.get("ALEADV", 1)
    DIM = C["DIM"]
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def stress_rate_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        grad_v: wp.array(dtype=wp.mat33),
        s: wp.array(dtype=wp.mat33),
        eps_p: wp.array(dtype=float),
        omega: wp.array(dtype=float),
        damage: wp.array(dtype=float),
        shift: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
        matc: wp.array2d(dtype=float),
        dt: float,
        h: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        ale: int,
        porosity: wp.array(dtype=float),
        mu_max: wp.array(dtype=float),
        damage_t: wp.array(dtype=float),
        dsig: wp.array(dtype=wp.mat33),
        d_eps: wp.array(dtype=float),
        d_jcf: wp.array(dtype=wp.vec2),
        d_por: wp.array(dtype=float),
        d_hjc: wp.array(dtype=wp.vec3),
        e_int: wp.array(dtype=float),
        dx0: float,
        xi_diff: float,
        ale_e_rate: wp.array(dtype=wp.vec2),
        ale_sums: wp.array(dtype=wp.float64),
        ale_split: wp.array(dtype=wp.float64),
    ):
        """First pass of SOLID.update_stress: s_dot = 2G dev(D) + W s - s W + ALE(s), and the
        ALE rates of eps_p, of the porosity, of the Johnson-Cook history (omega, D) and of
        the HJC history (D, mu_max, D_t); the two histories over same-material pairs only.

        With ALE it is also SOLID.compute_ale_e_rates, the (advection, upwind diffusion)
        rates of the internal energy and the two sums of aleEnergyConservative (ale_sums
        must be zeroed).  Those read only e, x, V, m, the shift and the material, which the
        stress update between the two Taichi passes does not change, so the sums are the
        ones the separate pass formed.  ale_split accumulates, over the run, the budget
        counters SOLID.ie_ale_mir (the share of advection and diffusion from mirror images)
        and SOLID.ie_ale_xmat (the advection across materials), each as dt m rate."""
        i = wp.tid()
        mi = mat_id[i]
        Lv = grad_v[i]
        eps_dot = 0.5 * (Lv + wp.transpose(Lv))
        spin = 0.5 * (Lv - wp.transpose(Lv))
        tr = wp.trace(eps_dot)
        dev = eps_dot - (tr / 3.0) * eye33()
        si = s[i]
        s_dot = 2.0 * matc[mi, MATC_G] * dev + (spin * si - si * spin)

        d_e = float(0.0)
        d_j = wp.vec2(0.0, 0.0)
        d_f = float(0.0)
        d_h = wp.vec3(0.0, 0.0, 0.0)
        if ALE != 0:
            xi = x[i]
            du_i = shift[i] / dt
            rho_i = m[i] / V[i]
            ep_i = eps_p[i]
            jc_i = wp.vec2(omega[i], damage[i])
            acc_s = zero33()
            e_i = e_int[i]
            acc_ae = wp.vec2(0.0, 0.0)
            acc_mir = float(0.0)
            acc_xm = float(0.0)
            acc_e = float(0.0)
            acc_j = wp.vec2(0.0, 0.0)
            acc_f = float(0.0)
            f_i = porosity[i]
            acc_h = wp.vec3(0.0, 0.0, 0.0)
            hj_i = wp.vec3(damage[i], mu_max[i], damage_t[i])
            for k in range(nstart[i], nstart[i + 1]):
                e = nbr[k]
                j = e & NB_MASK
                code = (e >> NB_SHIFT) & MMASK
                xj = x[j]
                xjm = mir_c(xj, code)
                gW = kern_gW(xi - xjm, h, DIM)
                wj = qw(V[j], xj[1], DIM, r_min)
                du_j = mir_c(shift[j] / dt, code)
                rho_j = m[j] / V[j]
                same = int(0)
                if mat_id[j] == mi:
                    same = 1
                wa = wj
                rho_a = rho_j
                du_a = du_j
                if ALEADV == 1 and same == 0:
                    wa = 0.0
                if ALEADV == 2:
                    rho_a = rho_i
                    du_a = du_i
                pe = _ale_e_pair(xi, xjm, gW, wj, rho_i, rho_j, e_i, e_int[j], du_i,
                                 du_j, same, h, dx0, xi_diff, wa, rho_a, du_a)
                acc_ae = acc_ae + pe
                if code != 0:
                    acc_mir = acc_mir + pe[0] + pe[1]
                if same == 0:
                    acc_xm = acc_xm + pe[0]
                acc_s = acc_s + _ale_tensor(rho_i, rho_a, du_i, du_a, gW, si, mir_cm(s[j], code), wa)
                acc_e = acc_e + _ale_scalar(rho_i, rho_a, du_i, du_a, gW, ep_i, eps_p[j], wa)
                acc_f = acc_f + _ale_scalar(rho_i, rho_a, du_i, du_a, gW, f_i, porosity[j], wa)
                if mat_id[j] == mi:
                    acc_j = acc_j + wp.vec2(
                        _ale_scalar(rho_i, rho_a, du_i, du_a, gW, jc_i[0], omega[j], wa),
                        _ale_scalar(rho_i, rho_a, du_i, du_a, gW, jc_i[1], damage[j], wa))
                    acc_h = acc_h + wp.vec3(
                        _ale_scalar(rho_i, rho_a, du_i, du_a, gW, hj_i[0], damage[j], wa),
                        _ale_scalar(rho_i, rho_a, du_i, du_a, gW, hj_i[1], mu_max[j], wa),
                        _ale_scalar(rho_i, rho_a, du_i, du_a, gW, hj_i[2], damage_t[j], wa))
            s_dot = s_dot + acc_s
            ale_e_rate[i] = acc_ae
            wp.atomic_add(ale_sums, acc_slot(0, i), wp.float64(m[i] * acc_ae[0]))
            wp.atomic_add(ale_sums, acc_slot(1, i), wp.float64(m[i] * wp.abs(acc_ae[0])))
            mdt = dt * m[i]
            wp.atomic_add(ale_split, acc_slot(0, i), wp.float64(mdt * acc_mir))
            wp.atomic_add(ale_split, acc_slot(1, i), wp.float64(mdt * acc_xm))
            d_e = acc_e
            d_j = acc_j
            d_f = acc_f
            d_h = acc_h
        dsig[i] = s_dot
        d_eps[i] = d_e
        d_jcf[i] = d_j
        d_por[i] = d_f
        d_hjc[i] = d_h

    return stress_rate_kernel


@wp.func
def _jc_residual(d: float, vm: float, G: float, A: float, B: float, n: float, C: float,
                 eps0_dot: float, m_temp: float, eps_p: float, dt: float):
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
def jc_radial_return(s_trial: wp.mat33, G: float, A: float, B: float, n: float, C: float,
                     eps0_dot: float, T0: float, Tm: float, m: float, eps_p: float,
                     temp: float, dt: float):
    """MAT002_johnson_cook.jc_radial_return: bracketed Newton-bisection on the
    consistency condition, T* frozen at the step start.  Returns (s_new, d_eps_p)."""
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


@wp.kernel
def stress_update_kernel(
    dsig: wp.array(dtype=wp.mat33),
    d_eps: wp.array(dtype=float),
    d_jcf: wp.array(dtype=wp.vec2),
    temperature: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    matc: wp.array2d(dtype=float),
    sy_scale: wp.array(dtype=float),
    dt: float,
    ale: int,
    has_damage: int,
    transport_por: int,
    d_por: wp.array(dtype=float),
    porosity: wp.array(dtype=float),
    transport_hjc: int,
    d_hjc: wp.array(dtype=wp.vec3),
    mu_max: wp.array(dtype=float),
    damage_t: wp.array(dtype=float),
    pressure: wp.array(dtype=float),
    grad_v: wp.array(dtype=wp.mat33),
    s: wp.array(dtype=wp.mat33),
    eps_p: wp.array(dtype=float),
    omega: wp.array(dtype=float),
    damage: wp.array(dtype=float),
    d_eps_prod: wp.array(dtype=float),
    von_mises: wp.array(dtype=float),
):
    """Second pass of SOLID.update_stress: integrate, re-project onto the deviators,
    transport eps_p, the porosity, (omega, D) and the HJC history, then the return map:
    on the damaged yield surface, or on the HJC surface at last step's pressure.  The linear and
    Johnson-Cook flow stresses are scaled by the particle's sy_scale, the plasticity card's
    scatter multiplier (one without the card)."""
    i = wp.tid()
    mi = mat_id[i]
    G = matc[mi, MATC_G]
    s_new = s[i] + dt * dsig[i]
    s_new = 0.5 * (s_new + wp.transpose(s_new))
    s_new = s_new - (wp.trace(s_new) / 3.0) * eye33()
    if G <= 0.0:
        s_new = zero33()

    pkind = int(matc[mi, MATC_PKIND])
    dkind = int(matc[mi, MATC_DKIND])
    ep = eps_p[i]
    D = damage[i]
    if ale != 0:
        if pkind != PLAST_NONE:
            ep = wp.max(0.0, ep + dt * d_eps[i])
        if transport_por != 0:
            porosity[i] = wp.max(0.0, porosity[i] + dt * d_por[i])
        if transport_hjc != 0 and (dkind == DMG_HJC or dkind == DMG_GK):
            dh = d_hjc[i]
            D = wp.min(1.0, wp.max(0.0, D + dt * dh[0]))
            damage[i] = D
            mu_max[i] = wp.max(0.0, mu_max[i] + dt * dh[1])
            if matc[mi, MATC_GK_ON] > 0.5:
                damage_t[i] = wp.min(1.0, wp.max(0.0, damage_t[i] + dt * dh[2]))
        if dkind == DMG_JC:
            dj = d_jcf[i]
            omega[i] = wp.max(0.0, omega[i] + dt * dj[0])
            D = wp.min(1.0, wp.max(0.0, D + dt * dj[1]))
            damage[i] = D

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
            s_g = s_d * sy_scale[i]
            if pkind == PLAST_LINEAR:
                s_r, d_e = j2_radial_return(s_new, G, s_g * matc[mi, MATC_A],
                                            s_g * matc[mi, MATC_B], ep)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_JC:
                s_r, d_e = jc_radial_return(
                    s_new, G, s_g * matc[mi, MATC_A], s_g * matc[mi, MATC_B],
                    matc[mi, MATC_N], matc[mi, MATC_C], matc[mi, MATC_EPS0],
                    matc[mi, MATC_T0], matc[mi, MATC_TM], matc[mi, MATC_M],
                    ep, temperature[i], dt)
                s_new = s_r
                ep = ep + d_e
                d_prod = d_e
            elif pkind == PLAST_HJC:
                # perfect plasticity on the HJC surface at the pressure stored last step,
                # the damage of this step and the deviatoric strain rate of this step
                Lh = grad_v[i]
                ed = 0.5 * (Lh + wp.transpose(Lh))
                ed = ed - (wp.trace(ed) / 3.0) * eye33()
                rate = wp.sqrt((2.0 / 3.0) * frob2(ed))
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
    von_mises[i] = wp.sqrt(1.5 * frob2(s_new))   # for output only


# --------------------------------------------------------------------------- #
#  internal energy and temperature  (SOLID.compute_ale_e_rates,
#  update_internal_energy, update_temperature)
# --------------------------------------------------------------------------- #
@wp.func
def _ale_e_pair(xi: wp.vec3, xj: wp.vec3, gW: wp.vec3, wj: float, rho_i: float, rho_j: float,
                e_i: float, e_j: float, du_i: wp.vec3, du_j: wp.vec3, same: int,
                h: float, dx0: float, xi_diff: float, wa: float, rho_a: float,
                du_a: wp.vec3) -> wp.vec2:
    # advection with the operand (wa, rho_a, du_a) that Shifting.aleAdvection selects
    # (the neighbour's wj, rho_j, du_j, zero across materials by default; CODE_DESCRIPTION.md 6.10)
    adv = wa * rho_a * (e_j - e_i) * wp.dot(du_a, gW) / rho_i
    diff = float(0.0)
    if xi_diff > 0.0 and same != 0:
        r_ij = xi - xj
        eta2 = 0.01 * h * h
        psi_e = 2.0 * (e_j - e_i) * (-r_ij) / (wp.dot(r_ij, r_ij) + eta2)
        rho_bar = 0.5 * (rho_i + rho_j)
        diff = (xi_diff * 0.5 * dx0 * (0.5 * wp.length(du_i + du_j))
                * wj * wp.dot(psi_e, gW) * rho_bar / rho_i)
    return wp.vec2(adv, diff)


@wp.kernel
def internal_energy_kernel(
    de_int: wp.array(dtype=float),
    ale_e_rate: wp.array(dtype=wp.vec2),
    dt: float,
    transport_e: int,
    conservative: int,
    ale_sums: wp.array(dtype=wp.float64),
    e_int: wp.array(dtype=float),
):
    """SOLID.update_internal_energy, the state update only (no budget counters)."""
    i = wp.tid()
    de = de_int[i]
    if transport_e != 0:
        r = ale_e_rate[i]
        ale = r[0] + r[1]
        if conservative != 0:
            fix = float(0.0)
            G = ale_sums[1]
            if G > wp.float64(0.0):
                fix = -wp.abs(r[0]) * float(ale_sums[0] / G)
            ale = ale + fix
        de = de + ale
    e_int[i] = e_int[i] + dt * de


@wp.kernel
def temperature_kernel(
    V: wp.array(dtype=float),
    m: wp.array(dtype=float),
    e_int: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    matc: wp.array2d(dtype=float),
    allow_negative_pressure: int,
    temperature: wp.array(dtype=float),
):
    """SOLID.update_temperature with SOLID.cold_specific_energy for linear/Tait,
    T = T0 + (e - e_cold(rho) - e0)/cv, e_cold in float64."""
    i = wp.tid()
    mi = mat_id[i]
    cv = matc[mi, MATC_CV]
    # SOLID.cold_specific_energy: a JWL particle is not counted (no cold curve, no T)
    if cv > 0.0 and int(matc[mi, MATC_EKIND]) != EOS_JWL:
        rho = wp.float64(m[i]) / wp.float64(V[i])
        rho0 = wp.float64(matc[mi, MATC_RHO0])
        S = wp.float64(matc[mi, MATC_S])
        gam = wp.float64(matc[mi, MATC_GAMMA])
        xr = rho / rho0
        e_c = wp.float64(0.0)
        if int(matc[mi, MATC_EKIND]) == EOS_MG:
            # EOS003 mg_cold_specific_energy, quadratic and cubic dropped in expansion
            C0 = wp.float64(matc[mi, MATC_MG_C0])
            C1 = wp.float64(matc[mi, MATC_MG_C0 + 1])
            C2 = wp.float64(matc[mi, MATC_MG_C0 + 2])
            C3 = wp.float64(matc[mi, MATC_MG_C0 + 3])
            if rho < rho0 and matc[mi, MATC_MG_LIN] > 0.5:
                C2 = wp.float64(0.0)
                C3 = wp.float64(0.0)
            A_ = C3
            B_ = C2 - wp.float64(3.0) * C3
            D_ = C1 - wp.float64(2.0) * C2 + wp.float64(3.0) * C3
            E_ = C0 - C1 + C2 - C3
            e_c = (wp.float64(0.5) * A_ * (xr * xr - wp.float64(1.0)) + B_ * (xr - wp.float64(1.0))
                   + D_ * wp.log(xr) + E_ * (wp.float64(1.0) - wp.float64(1.0) / xr)) / rho0
        elif wp.abs(gam - wp.float64(1.0)) < wp.float64(1.0e-6):
            e_c = (S / rho0) * (wp.log(xr) + wp.float64(1.0) / xr - wp.float64(1.0))
        else:
            e_c = (S / rho0) * ((wp.pow(xr, gam - wp.float64(1.0)) - wp.float64(1.0))
                                / (gam - wp.float64(1.0)) + wp.float64(1.0) / xr - wp.float64(1.0))
        if allow_negative_pressure == 0:
            if rho < rho0:
                e_c = wp.float64(0.0)
        e_th = wp.float64(e_int[i]) - e_c - wp.float64(matc[mi, MATC_E0])
        temperature[i] = wp.max(0.0, matc[mi, MATC_T0] + float(e_th / wp.float64(cv)))


# --------------------------------------------------------------------------- #
#  volume evolution  (DSPH.compute_volume_evolution / compute_depsvol_dt_task)
# --------------------------------------------------------------------------- #
@wp.func
def _depsvol_pair(xi: wp.vec3, xj: wp.vec3, v_i: wp.vec3, v_j: wp.vec3, du_i: wp.vec3,
                  du_j: wp.vec3, rho_i: float, rho_j: float, wj: float, gW: wp.vec3,
                  pst: int, delta: float, c_pair: float, h: float) -> float:
    res = float(0.0)
    vi = v_i
    vj = v_j
    if pst != 0:
        vi = vi + du_i
        vj = vj + du_j
        res = res + wj * wp.dot(rho_j * du_j - rho_i * du_i, gW) / rho_i
    res = res + wj * wp.dot(vi - vj, gW)
    if delta > 0.0:
        r = xi - xj
        eta2 = 0.01 * h * h
        psi = 2.0 * (rho_j - rho_i) * (-r) / (wp.dot(r, r) + eta2)
        res = res + delta * h * c_pair * wj * wp.dot(psi, gW) / rho_i
    return res


@wp.func
def _depsvol_diff(xi: wp.vec3, xj: wp.vec3, rho_i: float, rho_j: float, wj: float, gW: wp.vec3,
                  delta: float, c_pair: float, h: float) -> float:
    """The delta-SPH term of _depsvol_pair alone, for the budget (DSPH rates[1]).  Kept
    apart so that the rate the state is updated with compiles exactly as before."""
    res = float(0.0)
    if delta > 0.0:
        r = xi - xj
        eta2 = 0.01 * h * h
        psi = 2.0 * (rho_j - rho_i) * (-r) / (wp.dot(r, r) + eta2)
        res = delta * h * c_pair * wj * wp.dot(psi, gW) / rho_i
    return res


@wp.func
def _crack_weight(mi: int, mj: int, Dt_i: float, Dt_j: float,
                  matc: wp.array2d(dtype=float)) -> float:
    """SOLID.crack_diffusion_weight: 0 across a cracked Grady-Kipp bond, else 1."""
    w = float(1.0)
    if matc[mi, MATC_GK_ON] > 0.5 and matc[mj, MATC_GK_ON] > 0.5:
        if wp.max(Dt_i, Dt_j) >= 0.99:
            w = 0.0
    return w


@wp.func
def _pair_delta(mi: int, mj: int, matc: wp.array2d(dtype=float)) -> float:
    di = matc[mi, MATC_DELTA]
    dj = matc[mj, MATC_DELTA]
    den = di + dj
    res = float(0.0)
    if den > 1.0e-12:
        res = 2.0 * di * dj / den
    return res


def _make_depsvol_kernel(C):
    BND = C.get("BND", 0)
    DIM = C["DIM"]
    DSAME = C["DSAME"]
    MMASK = C["MMASK"]
    PST = C["PST"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def depsvol_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        shift: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
        matc: wp.array2d(dtype=float),
        dt: float,
        h: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        pst: int,
        delta_same_only: int,
        damage_t: wp.array(dtype=float),
        p: wp.array(dtype=float),
        divergence: wp.array(dtype=float),
        wd_acc: wp.array(dtype=wp.float64),
        wd_out: int,
        e_int: wp.array(dtype=float),
        bnd: BndArgs,
    ):
        """First pass of DSPH.compute_volume_evolution (the rate stored in `divergence`),
        and its budget counter: wd_acc += dt V_i p_i D_i, with D_i the delta-SPH share of
        the rate, DSPH.diff_work, the pressure work of the volume change that the density
        diffusion makes with no force doing it.

        By default (Diffusion.workIntoIE true, wd_out 0) e_int is not touched: no force
        does work for the diffusion's volume change, so the energy of the particles must
        not change, and the compression energy the smoothing relaxes becomes heat through
        e_cold(rho).  With wd_out (workIntoIE false, the default from 2026-10-07 to
        2026-10-16) the work is taken out of e_int, e_i -= dt p_i V_i D_i / m_i, and banked
        as WD; that moves energy into or out of the particles with the sign of p D
        (reports/diffusion_work_convention_2026-10-16.md)."""
        i = wp.tid()
        xi = x[i]
        vi = v[i]
        mi = mat_id[i]
        rho_i = m[i] / V[i]
        du_i = wp.vec3(0.0, 0.0, 0.0)
        if PST != 0:
            du_i = shift[i] / dt
        acc = float(0.0)
        acc_d = float(0.0)
        for k in range(nstart[i], nstart[i + 1]):
            e = nbr[k]
            j = e & NB_MASK
            code = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            xjm = mir_c(xj, code)
            gW = kern_gW(xi - xjm, h, DIM)
            mj = mat_id[j]
            delta = float(0.0)
            if DSAME == 0 or mj == mi:
                delta = _pair_delta(mi, mj, matc) * _crack_weight(mi, mj, damage_t[i], damage_t[j], matc)
            c_pair = 0.5 * (matc[mi, MATC_C0] + matc[mj, MATC_C0])
            du_j = wp.vec3(0.0, 0.0, 0.0)
            if PST != 0:
                du_j = mir_c(shift[j] / dt, code)
            acc = acc + _depsvol_pair(xi, xjm, vi, mir_c(v[j], code), du_i, du_j, rho_i, m[j] / V[j],
                                      qw(V[j], xj[1], DIM, r_min), gW, PST, delta, c_pair, h)
            acc_d = acc_d + _depsvol_diff(xi, xjm, rho_i, m[j] / V[j], qw(V[j], xj[1], DIM, r_min),
                                          gW, delta, c_pair, h)
        if wp.static(BND != 0):
            # the boundary particles: their extrapolated velocity, no shift and no delta-SPH
            for k in range(bnd.bstart[i], bnd.bstart[i + 1]):
                e = bnd.bnbr[k]
                bi = e & NB_MASK
                code = (e >> NB_SHIFT) & MMASK
                xbb = bnd.xb[bi]
                xbm = mir_c(xbb, code)
                gW = kern_gW(xi - xbm, h, DIM)
                acc = acc + _depsvol_pair(xi, xbm, vi, mir_c(bnd.vb[bi], code), du_i,
                                          wp.vec3(0.0, 0.0, 0.0), rho_i, rho_i,
                                          qw(bnd.Vb[bi], xbb[1], DIM, r_min), gW, PST, 0.0, 0.0, h)
        if DIM == 2:
            acc = acc - vi[1] / r_axi(xi[1], r_min)
        divergence[i] = acc
        wp.atomic_add(wd_acc, acc_slot(0, i), wp.float64(dt) * (wp.float64(V[i]) * wp.float64(p[i])
                                                   * wp.float64(acc_d)))
        if wd_out != 0:
            # The sign matters for stability: with e_int += ... a hot particle whose density
            # lies below its neighbours' is compressed by the diffusion (acc_d > 0) at a large
            # p, gains energy, and its p = Gamma rho e rises further (reports/axis_energy_runaway_2026-10-07.md).
            e_int[i] = e_int[i] - dt * p[i] * V[i] * acc_d / m[i]

    return depsvol_kernel


@wp.kernel
def volume_update_kernel(
    divergence: wp.array(dtype=float),
    dt: float,
    V: wp.array(dtype=float),
    V_lo: wp.array(dtype=float),
):
    """Second pass of DSPH.compute_volume_evolution, compensated (ps.compensated_volume)."""
    i = wp.tid()
    Vi = V[i]
    dV_dt = -Vi * divergence[i]
    sm = wp.float64(Vi) + wp.float64(V_lo[i]) + wp.float64(dt * dV_dt)
    v_hi = float(sm)
    V[i] = v_hi
    V_lo[i] = float(sm - wp.float64(v_hi))


# --------------------------------------------------------------------------- #
#  pressure and damage  (first loop of SOLID.compute_stress_accelerations)
# --------------------------------------------------------------------------- #
@wp.func
def jc_damage_step(omega: float, D: float, d_eps: float, eta: float, rate_ratio: float,
                   t_star: float, D1: float, D2: float, D3: float, D4: float, D5: float,
                   efmin: float, u_f: float, l_c: float):
    """DAM004_johnson_cook.jc_damage_step."""
    om = omega
    Dn = D
    if d_eps > 0.0:
        ef = ((D1 + D2 * wp.exp(D3 * eta))
              * (1.0 + D4 * wp.log(wp.max(1.0, rate_ratio)))
              * (1.0 + D5 * wp.min(1.0, wp.max(0.0, t_star))))
        ef = wp.max(ef, wp.max(efmin, 1.0e-6))
        d_omega = d_eps / ef
        soft = d_eps
        if om < 1.0:
            soft = wp.max(0.0, om + d_omega - 1.0) * ef
        om = om + d_omega
        if soft > 0.0:
            Dn = wp.min(1.0, Dn + l_c * soft / u_f)
    return om, Dn


@wp.func
def hjc_envelope(mu: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS004 hjc_envelope."""
    p = float(0.0)
    if mu <= matc[mi, MATC_HJC_MUC]:
        p = matc[mi, MATC_HJC_K] * mu
    elif mu <= matc[mi, MATC_HJC_MUPL]:
        p = matc[mi, MATC_HJC_PC] + matc[mi, MATC_HJC_KLOCK] * (mu - matc[mi, MATC_HJC_MUC])
    else:
        mul = matc[mi, MATC_HJC_MUL]
        x = (mu - mul) / (1.0 + mul)
        p = x * (matc[mi, MATC_HJC_K1] + x * (matc[mi, MATC_HJC_K2] + x * matc[mi, MATC_HJC_K3]))
    return p


@wp.func
def hjc_unload_modulus(mu_max: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS004 hjc_unload_modulus."""
    muc = matc[mi, MATC_HJC_MUC]
    mupl = matc[mi, MATC_HJC_MUPL]
    K = matc[mi, MATC_HJC_K]
    k1mu = matc[mi, MATC_HJC_K1MU]
    k = k1mu
    if mu_max <= muc:
        k = K
    elif mu_max <= mupl:
        F = (mu_max - muc) / (mupl - muc)
        k = (1.0 - F) * K + F * k1mu
    return k


@wp.func
def hjc_pressure(mu: float, mu_max: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS004 hjc_pressure, uncut."""
    mm = wp.max(mu_max, 0.0)
    p = float(0.0)
    if mu >= mm or mm <= matc[mi, MATC_HJC_MUC]:
        p = hjc_envelope(mu, matc, mi)
    else:
        p = hjc_envelope(mm, matc, mi) - hjc_unload_modulus(mm, matc, mi) * (mm - mu)
    return p


@wp.func
def hjc_plastic_vol_strain(mu_max: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS004 hjc_plastic_vol_strain."""
    mu_p = matc[mi, MATC_HJC_MUPB]
    if mu_max <= matc[mi, MATC_HJC_MUC]:
        mu_p = 0.0
    elif mu_max <= matc[mi, MATC_HJC_MUPL]:
        p_env = matc[mi, MATC_HJC_PC] + matc[mi, MATC_HJC_KLOCK] * (mu_max - matc[mi, MATC_HJC_MUC])
        mu_p = mu_max - p_env / hjc_unload_modulus(mu_max, matc, mi)
    return mu_p


@wp.func
def hjc_tangent_bulk(mu: float, mu_max: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS004 hjc_tangent_bulk."""
    k = wp.max(matc[mi, MATC_HJC_K], hjc_unload_modulus(wp.max(mu_max, 0.0), matc, mi))
    if mu > matc[mi, MATC_HJC_MUPL] and mu >= mu_max:
        mul = matc[mi, MATC_HJC_MUL]
        x = (mu - mul) / (1.0 + mul)
        k = wp.max(k, (matc[mi, MATC_HJC_K1] + x * (2.0 * matc[mi, MATC_HJC_K2]
                                                     + 3.0 * x * matc[mi, MATC_HJC_K3])) / (1.0 + mul))
    return k


@wp.func
def hjc_yield_stress(p: float, D: float, eps_rate: float, matc: wp.array2d(dtype=float),
                     mi: int) -> float:
    """MAT003 hjc_yield_stress."""
    fc = matc[mi, MATC_HJC_FC]
    A = matc[mi, MATC_A]
    ps = p / fc
    rate = 1.0 + matc[mi, MATC_C] * wp.log(wp.max(1.0, eps_rate / matc[mi, MATC_EPS0]))
    sig = float(0.0)
    if ps >= 0.0:
        sig = (A * (1.0 - D) + matc[mi, MATC_B] * wp.pow(ps, matc[mi, MATC_N])) * rate
    else:
        sig = wp.max(0.0, A * (1.0 - D) + A * ps * fc / matc[mi, MATC_HJC_T]) * rate
    return fc * wp.min(sig, matc[mi, MATC_HJC_SMAX])


@wp.func
def hjc_damage_increment(d_eps_p: float, d_mu_p: float, p: float,
                         matc: wp.array2d(dtype=float), mi: int) -> float:
    """DAM002 hjc_damage_increment."""
    s = (p + matc[mi, MATC_HJC_T]) / matc[mi, MATC_HJC_FC]
    ef = matc[mi, MATC_EFMIN]
    if s > 0.0:
        ef = wp.max(matc[mi, MATC_D1] * wp.pow(s, matc[mi, MATC_D2]), matc[mi, MATC_EFMIN])
    return (d_eps_p + wp.max(d_mu_p, 0.0)) / ef


@wp.func
def gk_active_flaws(eps: float, eps_min: float, eps_max: float, n: float, m: float) -> float:
    """DAM003 gk_active_flaws."""
    na = float(0.0)
    if eps >= eps_min and n > 0.0:
        if n <= 1.0 or eps >= eps_max:
            na = n
        else:
            r0 = wp.pow(eps_min / eps_max, m)
            r = wp.pow(eps / eps_max, m)
            na = wp.min(n, 1.0 + (n - 1.0) * (r - r0) / wp.max(1.0 - r0, 1.0e-7))
    return na


@wp.func
def gk_damage_step(D: float, eps: float, eps_min: float, eps_max: float, n: float, m: float,
                   c_g: float, dt: float, R_s: float, cap: float) -> float:
    """DAM003 gk_damage_step."""
    D_new = D
    na = gk_active_flaws(eps, eps_min, eps_max, n, m)
    if na > 0.0:
        sx = wp.pow(D, 1.0 / 3.0) + wp.pow(na, 1.0 / 3.0) * c_g * dt / R_s
        lim = float(1.0)
        if cap > 0.5:
            lim = na / n
        D_new = wp.min(1.0, wp.max(D, wp.min(sx * sx * sx, lim)))
    return D_new


@wp.func
def dev_transmitted(si: wp.mat33, p: float, Dt: float, matc: wp.array2d(dtype=float),
                    mi: int) -> wp.mat33:
    """SOLID.dev_transmitted: (1 - D_t) s on a Grady-Kipp material in tension."""
    out = si
    if matc[mi, MATC_GK_ON] > 0.5 and p <= 0.0:
        out = (1.0 - Dt) * si
    return out


@wp.func
def mg_pressure(rho: float, e: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS003 mie_gruneisen_pressure."""
    rho0 = matc[mi, MATC_RHO0]
    C0 = matc[mi, MATC_MG_C0]
    C1 = matc[mi, MATC_MG_C0 + 1]
    C2 = matc[mi, MATC_MG_C0 + 2]
    C3 = matc[mi, MATC_MG_C0 + 3]
    C4 = matc[mi, MATC_MG_C0 + 4]
    C5 = matc[mi, MATC_MG_C0 + 5]
    mu = rho / rho0 - 1.0
    ev01 = rho0 * e
    p_thermal = (C4 + C5 * mu) * ev01
    p_cold = float(0.0)
    if mu < 0.0 and matc[mi, MATC_MG_LIN] > 0.5:
        p_cold = C0 + C1 * mu
    else:
        p_cold = C0 + mu * (C1 + mu * (C2 + mu * C3))
    return p_cold + p_thermal


@wp.func
def mg_sound_speed_sq(rho: float, e: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS003 mie_gruneisen_sound_speed_sq."""
    rho0 = matc[mi, MATC_RHO0]
    C0 = matc[mi, MATC_MG_C0]
    C1 = matc[mi, MATC_MG_C0 + 1]
    C2 = matc[mi, MATC_MG_C0 + 2]
    C3 = matc[mi, MATC_MG_C0 + 3]
    C4 = matc[mi, MATC_MG_C0 + 4]
    C5 = matc[mi, MATC_MG_C0 + 5]
    mu = rho / rho0 - 1.0
    ev01 = rho0 * e
    p_thermal = (C4 + C5 * mu) * ev01
    p_cold = float(0.0)
    dp_cold_dmu = float(0.0)
    if mu < 0.0 and matc[mi, MATC_MG_LIN] > 0.5:
        p_cold = C0 + C1 * mu
        dp_cold_dmu = C1
    else:
        p_cold = C0 + mu * (C1 + mu * (C2 + mu * C3))
        dp_cold_dmu = C1 + mu * (2.0 * C2 + 3.0 * C3 * mu)
    p = p_cold + p_thermal
    dp_drho_e = (1.0 / rho0) * dp_cold_dmu + C5 * e
    dp_de_rho = (C4 + C5 * mu) * rho0
    c_sq = dp_drho_e + (p / (rho * rho)) * dp_de_rho
    c_floor = 1.0e-3 * matc[mi, MATC_MG_CREF]
    return wp.max(c_sq, c_floor * c_floor)


@wp.func
def jwl_pressure(rho: float, e: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS002 jwl_pressure: A (1 - w/(R1 V)) exp(-R1 V) + B (1 - w/(R2 V)) exp(-R2 V) + w rho e,
    V = rho0/rho floored at vMin; `e` is e_for_eos = max(e_int, 0)."""
    A = matc[mi, MATC_JWL_A]
    B = matc[mi, MATC_JWL_B]
    R1 = matc[mi, MATC_JWL_R1]
    R2 = matc[mi, MATC_JWL_R2]
    om = matc[mi, MATC_JWL_OMEGA]
    V = wp.max(matc[mi, MATC_RHO0] / rho, matc[mi, MATC_JWL_VMIN])
    return (A * (1.0 - om / (R1 * V)) * wp.exp(-R1 * V)
            + B * (1.0 - om / (R2 * V)) * wp.exp(-R2 * V)
            + om * rho * e)


@wp.func
def jwl_sound_speed_sq(rho: float, e: float, matc: wp.array2d(dtype=float), mi: int) -> float:
    """EOS002 jwl_sound_speed_sq: (dp/drho)_e + (p/rho^2)(dp/de)_rho, floored at the ideal-gas
    bound w (1 + w) e and at (1e-3 D)^2."""
    A = matc[mi, MATC_JWL_A]
    B = matc[mi, MATC_JWL_B]
    R1 = matc[mi, MATC_JWL_R1]
    R2 = matc[mi, MATC_JWL_R2]
    om = matc[mi, MATC_JWL_OMEGA]
    V = wp.max(matc[mi, MATC_RHO0] / rho, matc[mi, MATC_JWL_VMIN])
    e1 = wp.exp(-R1 * V)
    e2 = wp.exp(-R2 * V)
    f = A * (1.0 - om / (R1 * V)) * e1 + B * (1.0 - om / (R2 * V)) * e2
    fp = (A * e1 * (om / (R1 * V * V) - R1 + om / V)
          + B * e2 * (om / (R2 * V * V) - R2 + om / V))
    p = f + om * rho * e
    c_sq = -(V / rho) * fp + om * e + om * p / rho
    c_floor = 1.0e-3 * matc[mi, MATC_JWL_D]
    return wp.max(c_sq, wp.max(om * (1.0 + om) * wp.max(e, 0.0), c_floor * c_floor))


@wp.kernel
def burn_kernel(t: float, m: wp.array(dtype=float), V: wp.array(dtype=float),
                mat_id: wp.array(dtype=int), matc: wp.array2d(dtype=float),
                t_light: wp.array(dtype=float), burn_len: float, burn_volume: int,
                burn_f: wp.array(dtype=float)):
    """SOLID.update_burn: F1 = (t - t_l) D / (b L), F2 = (1 - V)/(1 - V_CJ) with V = rho0/rho,
    F = clamp(max(F1, F2), 0, 1), never allowed to fall.  After the volume update (F2 reads
    rho), before the pressure (the EOS reads F)."""
    i = wp.tid()
    mi = mat_id[i]
    if int(matc[mi, MATC_EKIND]) == EOS_JWL:
        f1 = float(0.0)
        t_l = t_light[i]
        if t > t_l:
            f1 = (t - t_l) * matc[mi, MATC_JWL_D] / burn_len
        f2 = float(0.0)
        if burn_volume != 0:
            rho = m[i] / V[i]
            Vr = matc[mi, MATC_RHO0] / rho
            v_cj = matc[mi, MATC_JWL_VCJ]
            if Vr < 1.0:
                f2 = (1.0 - Vr) / (1.0 - v_cj)
        f = wp.min(1.0, wp.max(f1, f2))
        burn_f[i] = wp.max(burn_f[i], f)


@wp.kernel
def jwl_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                  e_int: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                  matc: wp.array2d(dtype=float), out: wp.array(dtype=float)):
    """SOLID.clamp_dt_jwl: max over JWL particles of the products' c^2 (no shear term)."""
    i = wp.tid()
    mi = mat_id[i]
    if int(matc[mi, MATC_EKIND]) == EOS_JWL:
        rho = m[i] / V[i]
        wp.atomic_max(out, 0, jwl_sound_speed_sq(rho, wp.max(e_int[i], 0.0), matc, mi))


@wp.func
def eos_pressure(rho: float, e: float, mu_max: float, matc: wp.array2d(dtype=float), mi: int,
                 allow_negative_pressure: int) -> float:
    """SOLID.eos_pressure_i for the linear, Tait, Mie-Grueneisen and HJC branches;
    `e` is e_int, read through e_for_eos = max(e, 0); `mu_max` is the HJC history."""
    p = float(0.0)
    kind = int(matc[mi, MATC_EKIND])
    if kind == EOS_MG:
        p = mg_pressure(rho, wp.max(e, 0.0), matc, mi)
    elif kind == EOS_HJC:
        p = hjc_pressure(rho / matc[mi, MATC_RHO0] - 1.0, mu_max, matc, mi)
    else:
        rho0 = matc[mi, MATC_RHO0]
        S = matc[mi, MATC_S]
        gam = matc[mi, MATC_GAMMA]
        if wp.abs(gam - 1.0) < 1.0e-6:
            p = S * (rho / rho0 - 1.0)
        else:
            p = S * (wp.pow(rho / rho0, gam) - 1.0)
    if allow_negative_pressure == 0:
        p = wp.max(p, 0.0)
    return p


@wp.kernel
def elastic_energy_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                          s: wp.array(dtype=wp.mat33), p: wp.array(dtype=float),
                          e_int: wp.array(dtype=float), mu_max: wp.array(dtype=float),
                          mat_id: wp.array(dtype=int), matc: wp.array2d(dtype=float),
                          out: wp.array(dtype=wp.float64)):
    """The recoverable elastic energy of the solid particles (G > 0), for the energy balance:
    out[0] += p^2 V / (2 K_u), out[1] += s:s V / (4 G).

    K_u is the bulk modulus the particle would unload with from its present state: the
    tangent dp/dmu of a linear or Tait EOS, rho c^2 of Mie-Grueneisen, and the HJC unloading
    modulus at mu_max.  Unloading the present pressure to zero along it gives back
    p^2 V / (2 K_u).  For a linear EOS that is (1/2) K theta^2 V, the form SOLID's
    compute_elastic_energy uses for every material; that form also credits a cracked
    particle expanding at zero pressure, crushed concrete's permanent compaction and
    thermal expansion with stored strain, which none of them is."""
    i = wp.tid()
    mi = mat_id[i]
    G = matc[mi, MATC_G]
    if G <= 0.0:
        return
    rho = m[i] / V[i]
    rho0 = matc[mi, MATC_RHO0]
    kind = int(matc[mi, MATC_EKIND])
    K = float(0.0)
    if kind == EOS_MG:
        K = rho * mg_sound_speed_sq(rho, wp.max(e_int[i], 0.0), matc, mi)
    elif kind == EOS_HJC:
        K = hjc_unload_modulus(mu_max[i], matc, mi)
    else:
        gam = matc[mi, MATC_GAMMA]
        K = matc[mi, MATC_S]
        if wp.abs(gam - 1.0) >= 1.0e-6:
            K = K * gam * wp.pow(rho / rho0, gam - 1.0)
    pi = p[i]
    Vi = wp.float64(V[i])
    if K > 0.0:
        wp.atomic_add(out, 0, wp.float64(pi) * wp.float64(pi) * Vi / (wp.float64(2.0) * wp.float64(K)))
    wp.atomic_add(out, 1, wp.float64(frob2(s[i])) * Vi / (wp.float64(4.0) * wp.float64(G)))


@wp.func
def erf_approx(x: float) -> float:
    """DAM001 erf_approx (Abramowitz & Stegun 7.1.26)."""
    sign = float(1.0)
    if x < 0.0:
        sign = -1.0
    ax = wp.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
                + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * wp.exp(-ax * ax))


@wp.func
def chu_needleman(sigma_h_peak: float, fn0: float, shm: float, shs: float) -> float:
    fn = float(0.0)
    if fn0 > 0.0 and shs > 0.0:
        arg = (sigma_h_peak - shm) / (shs * 1.41421356237)
        fn = 0.5 * fn0 * (1.0 + erf_approx(arg))
    return wp.max(0.0, fn)


@wp.func
def cocks_ashby_rate_m(C: float, eps0_dot: float, dot_eps_p: float) -> float:
    """m of Qamar et al. (2025) Eq. (9), (dot_eps / tau_f d tau_f / d dot_eps)^-1, for the
    Johnson-Cook flow stress: R / C with R = 1 + C ln(dot_eps_p / eps0_dot), floored at 1 as
    in the return map. The strain, temperature and damage factors cancel."""
    rate_f = float(1.0)
    if dot_eps_p > eps0_dot:
        rate_f = 1.0 + C * wp.log(dot_eps_p / eps0_dot)
    return rate_f / C


@wp.func
def cocks_ashby_growth(sigma_h: float, tau_f: float, dot_eps_p: float, div_v: float,
                       f: float, fn: float, c1: float, c2: float, c4: float, c5: float,
                       m: float, rate_mode: int) -> wp.vec2:
    """DAM001 cocks_ashby_growth_ext: (dot_f_e, dot_f_s)."""
    dot_f_s = float(0.0)
    tau_safe = wp.max(1.0e-6, tau_f)
    f_safe = wp.min(0.99, wp.max(0.0, f))
    f_star = f_safe
    if sigma_h <= 0.0:
        f_star = wp.max(0.0, f_safe - fn)
    dot_eps_drive = dot_eps_p
    if sigma_h > 0.0:
        if rate_mode == 2:
            dot_eps_drive = wp.max(dot_eps_p, wp.max(0.0, div_v))
        elif rate_mode == 3:
            dot_eps_drive = wp.max(dot_eps_p, 1.0)
        elif rate_mode == 4:
            ratio_s = wp.max(0.0, sigma_h / tau_safe)
            dot_eps_drive = wp.max(dot_eps_p, 0.001 * wp.pow(ratio_s, m))
    m_term = (m - 0.5) / (m + 0.5)
    sinh_arg = wp.min(50.0, wp.max(-50.0, c2 * m_term * (sigma_h / tau_safe)))
    sinh_val = 0.5 * (wp.exp(sinh_arg) - wp.exp(-sinh_arg))
    one_minus_f = wp.max(0.01, 1.0 - f_star)
    term_void = (1.0 / wp.pow(one_minus_f, m)) - one_minus_f
    dot_f_e = c1 * sinh_val * term_void * dot_eps_drive
    if sigma_h > 0.0 and f_star > 0.0:
        stress_ratio = wp.max(0.0, c5 * (sigma_h / tau_safe))
        ratio_pow = wp.pow(stress_ratio, m)
        denom_f = wp.max(0.01, 1.0 - f_safe)
        kappa = (c4 * f_star / (denom_f * (m + 1.0))) * ratio_pow
        kappa_clamped = wp.min(0.95, wp.max(0.0, kappa))
        if rate_mode == 1:
            dot_eps_vol = wp.max(0.0, div_v)
            dot_f_s = (c4 * f_star / (m + 1.0)) * ratio_pow * dot_eps_vol
        else:
            numerator = dot_eps_drive + wp.max(0.0, dot_f_e) / denom_f
            dot_eps_eff = numerator / (1.0 - kappa_clamped)
            dot_f_s = (c4 * f_star / (m + 1.0)) * ratio_pow * dot_eps_eff
    return wp.vec2(dot_f_e, dot_f_s)


@wp.kernel
def pressure_damage_kernel(
    V: wp.array(dtype=float),
    m: wp.array(dtype=float),
    s: wp.array(dtype=wp.mat33),
    d_eps_prod: wp.array(dtype=float),
    temperature: wp.array(dtype=float),
    mat_id: wp.array(dtype=int),
    matc: wp.array2d(dtype=float),
    dt: float,
    l_c: float,
    allow_negative_pressure: int,
    has_damage: int,
    e_int: wp.array(dtype=float),
    grad_v: wp.array(dtype=wp.mat33),
    q_l2: float,
    porosity: wp.array(dtype=float),
    sigma_h_peak: wp.array(dtype=float),
    mu_max: wp.array(dtype=float),
    damage_t: wp.array(dtype=float),
    flaw_eps_min: wp.array(dtype=float),
    flaw_eps_max: wp.array(dtype=float),
    flaw_n: wp.array(dtype=float),
    gk_rs: float,
    omega: wp.array(dtype=float),
    damage: wp.array(dtype=float),
    pressure: wp.array(dtype=float),
    q_visc: wp.array(dtype=float),
    de_int: wp.array(dtype=float),
    de_visc: wp.array(dtype=float),
    burn_f: wp.array(dtype=float),
):
    """The per-particle loop of SOLID.compute_stress_accelerations: EOS pressure (a JWL
    material's is F max(0, p_JWL), SOLID.eos_pressure_i, with the burn fraction F of burn_f),
    Cocks-Ashby porosity (DAM001), Johnson-Cook fracture (DAM004) or HJC damage (DAM002)
    with its Grady-Kipp tension card (DAM003) on the undamaged pressure, the unilateral
    split or the HJC tensile cutoff, and the VNR bulk viscosity q when q_l2 > 0."""
    i = wp.tid()
    mi = mat_id[i]
    rho = m[i] / V[i]
    p_raw = float(0.0)
    if int(matc[mi, MATC_EKIND]) == EOS_JWL:
        p_raw = wp.max(0.0, burn_f[i] * jwl_pressure(rho, wp.max(e_int[i], 0.0), matc, mi))
    else:
        p_raw = eos_pressure(rho, e_int[i], mu_max[i], matc, mi, allow_negative_pressure)
    hjc_done = int(0)

    if has_damage != 0:
        if int(matc[mi, MATC_DKIND]) == DMG_CA:
            sigma_h = -p_raw
            sh_old = sigma_h_peak[i]
            sh_new = wp.max(sh_old, sigma_h)
            sigma_h_peak[i] = sh_new
            fn0 = matc[mi, MATC_CA_FN0]
            shm = matc[mi, MATC_CA_SHM]
            shs = matc[mi, MATC_CA_SHS]
            fn_old = chu_needleman(sh_old, fn0, shm, shs)
            fn_new = chu_needleman(sh_new, fn0, shm, shs)
            df_n = wp.max(0.0, fn_new - fn_old)
            vm = wp.sqrt(1.5 * frob2(s[i]))
            tau_f = wp.max(vm, matc[mi, MATC_SY0])
            dot_eps_p = d_eps_prod[i] / dt
            div_v = wp.trace(grad_v[i])
            m_ca = matc[mi, MATC_CA_M]
            if m_ca < 0.0:   # m "strength": from the Johnson-Cook rate term
                m_ca = cocks_ashby_rate_m(matc[mi, MATC_C], matc[mi, MATC_EPS0], dot_eps_p)
            g = cocks_ashby_growth(sigma_h, tau_f, dot_eps_p, div_v, porosity[i], fn_new,
                                   matc[mi, MATC_CA_C1], matc[mi, MATC_CA_C2],
                                   matc[mi, MATC_CA_C4], matc[mi, MATC_CA_C5],
                                   m_ca, int(matc[mi, MATC_CA_RATE]))
            df_growth = (g[0] + g[1]) * dt
            f_cur = porosity[i] + df_n + df_growth
            f_cur = wp.min(matc[mi, MATC_CA_FMAX], wp.max(0.0, f_cur))
            porosity[i] = f_cur
            tanh_val = wp.tanh(wp.min(20.0, matc[mi, MATC_CA_A1] * wp.max(0.0, f_cur)))
            damage[i] = wp.min(1.0, tanh_val)
            p_spall = matc[mi, MATC_SPALL]
            if p_spall > 0.0 and -p_raw > p_spall:
                damage[i] = 1.0
        if int(matc[mi, MATC_DKIND]) == DMG_JC:
            d_ep = d_eps_prod[i]
            if d_ep > 0.0:
                vm = wp.sqrt(1.5 * frob2(s[i]))
                eta = float(0.0)
                if vm > 0.0:
                    eta = -p_raw / vm
                rate_ratio = d_ep / dt / matc[mi, MATC_EPS0]
                T0 = matc[mi, MATC_T0]
                Tm = matc[mi, MATC_TM]
                t_star = float(0.0)
                if Tm > T0:
                    t_star = (temperature[i] - T0) / (Tm - T0)
                om, Dn = jc_damage_step(omega[i], damage[i], d_ep, eta, rate_ratio, t_star,
                                        matc[mi, MATC_D1], matc[mi, MATC_D2], matc[mi, MATC_D3],
                                        matc[mi, MATC_D4], matc[mi, MATC_D5],
                                        matc[mi, MATC_EFMIN], matc[mi, MATC_UF], l_c)
                omega[i] = om
                damage[i] = Dn
        dk = int(matc[mi, MATC_DKIND])
        if dk == DMG_HJC or dk == DMG_GK:
            rho0 = matc[mi, MATC_RHO0]
            mu_i = rho / rho0 - 1.0
            mm_old = mu_max[i]
            mm_new = wp.max(mm_old, mu_i)
            d_mu_p = hjc_plastic_vol_strain(mm_new, matc, mi) - hjc_plastic_vol_strain(mm_old, matc, mi)
            mu_max[i] = mm_new
            T_h = matc[mi, MATC_HJC_T]
            dD = hjc_damage_increment(d_eps_prod[i], d_mu_p, p_raw, matc, mi)
            if matc[mi, MATC_GK_ON] <= 0.5:
                D_h = wp.min(1.0, damage[i] + dD)
                damage[i] = D_h
                pressure[i] = wp.max(p_raw, -T_h * (1.0 - D_h))
            else:
                D_c = damage[i]
                if p_raw > 0.0:
                    D_c = wp.min(1.0, D_c + dD)
                    damage[i] = D_c
                sig = s[i] - p_raw * eye33()
                sig = 0.5 * (sig + wp.transpose(sig))
                Qe, ev = wp.eig3(sig)
                s1 = wp.max(ev[0], wp.max(ev[1], ev[2]))
                eps_t = wp.max(s1, 0.0) / matc[mi, MATC_GK_E]
                D_t = gk_damage_step(damage_t[i], eps_t, flaw_eps_min[i], flaw_eps_max[i],
                                     flaw_n[i], matc[mi, MATC_GK_M], matc[mi, MATC_GK_CG], dt,
                                     gk_rs, matc[mi, MATC_GK_CAP])
                damage_t[i] = D_t
                p_st = p_raw
                if p_raw < 0.0:
                    p_st = (1.0 - D_c) * (1.0 - D_t) * p_raw
                pressure[i] = p_st
            hjc_done = 1
        if hjc_done == 0:
            D = damage[i]
            pressure[i] = wp.max(p_raw, 0.0) + (1.0 - D) * wp.min(p_raw, 0.0)
    else:
        pressure[i] = p_raw
    q = float(0.0)
    if q_l2 > 0.0:
        div_q = wp.trace(grad_v[i])
        if div_q < 0.0:
            q = q_l2 * rho * div_q * div_q
    q_visc[i] = q
    de_int[i] = 0.0
    de_visc[i] = 0.0


# --------------------------------------------------------------------------- #
#  forces  (second loop of SOLID.compute_stress_accelerations)
# --------------------------------------------------------------------------- #
@wp.func
def _hg_pair_accel(xi: wp.vec3, xj: wp.vec3, vi: wp.vec3, vj: wp.vec3, gv_i: wp.mat33,
                   gv_j: wp.mat33, wj: float, rho_i: float, rho0_i: float, cp_i: float,
                   D_i: float, D_j: float, hg: float, h: float, V0: float, w0: float,
                   dim_mode: int, axi_cx: int, axi_cr: int, ratio: float,
                   z_ratio: float) -> wp.vec3:
    """SOLID._hg_rate_accel (and the identical block in compute_stress_accel_task).
    `ratio` is _axi_pair_radius_ratio, `z_ratio` is _hg_impedance_ratio (exactly 1.0 for
    a same-material pair)."""
    r = xi - xj
    r_norm = wp.length(r)
    res = wp.vec3(0.0, 0.0, 0.0)
    if r_norm > 1.0e-9:
        r_hat = -r / r_norm
        grad_avg = 0.5 * (gv_i + gv_j)
        dv = (vj - vi) - grad_avg * (-r)
        hgv = wp.dot(dv, r_hat)
        W_ij = kern_W(r_norm, h, dim_mode)
        damp = (hg * (rho0_i / rho_i) * (cp_i / h) * (wj / V0) * (W_ij / w0) * hgv)
        damp = damp * z_ratio
        damp = damp * (1.0 - wp.max(D_i, D_j))
        res = damp * r_hat
        if axi_cx != 0:
            res = wp.vec3(res[0] * ratio, res[1], res[2])
        if axi_cr != 0:
            res = wp.vec3(res[0], res[1] * ratio, res[2])
    return res


@wp.func
def _z_ratio(mi: int, mj: int, matc: wp.array2d(dtype=float)) -> float:
    """SOLID._hg_impedance_ratio: 2 Z_j / (Z_i + Z_j), Z = rho0 c_p."""
    z_i = matc[mi, MATC_RHO0] * matc[mi, MATC_CP]
    z_j = matc[mj, MATC_RHO0] * matc[mj, MATC_CP]
    denom = z_i + z_j
    res = float(1.0)
    if denom > 0.0:
        res = 2.0 * z_j / denom
    return res


def _make_forces_kernel(C):
    AVON = C["AVON"]
    BND = C.get("BND", 0)
    AXCR = C["AXCR"]
    AXCX = C["AXCX"]
    DIM = C["DIM"]
    BGATE = C.get("BGATE", 0)
    HGI = C["HGI"]
    MMASK = C["MMASK"]
    PALE = C["PALE"]
    VISC = C["VISC"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def forces_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        s: wp.array(dtype=wp.mat33),
        pressure: wp.array(dtype=float),
        q_visc: wp.array(dtype=float),
        shift: wp.array(dtype=wp.vec3),
        grad_v: wp.array(dtype=wp.mat33),
        damage: wp.array(dtype=float),
        damage_t: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        body_id: wp.array(dtype=int),
        matc: wp.array2d(dtype=float),
        gravity: wp.vec3,
        dt: float,
        h: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        axi_cx: int,
        axi_cr: int,
        viscosity: float,
        morris_d: float,
        av_alpha: float,
        av_beta: float,
        av_eps: float,
        pst_ale_momentum: int,
        hg_inline: float,
        hg_V0: float,
        hg_w0: float,
        damping: float,
        a: wp.array(dtype=wp.vec3),
        de_int: wp.array(dtype=float),
        de_visc: wp.array(dtype=float),
        av_mu_max: wp.array(dtype=float),
        bnd: BndArgs,
    ):
        """SOLID.compute_stress_accel_task summed over neighbours, plus the axisymmetric
        geometric source and the damping term.  `hg_inline` > 0 adds the one-stage rate
        hourglass damper (no super-time-stepping); av_alpha or av_beta > 0 adds Monaghan's
        Pi_ij and fills av_mu_max for clamp_dt_monaghan.  `AXCR` is the conservative
        radial form (Domain.conservativeRadialForce).  `BGATE` (Contact.bodies,
        CODE_DESCRIPTION 6.8) gates a pair across two bodies: a stress pair force that pulls
        the pair together is dropped, one that pushes it apart is passed whole, and no Morris
        or hourglass term."""
        i = wp.tid()
        xi = x[i]
        vi = v[i]
        mi = mat_id[i]
        Vi = V[i]
        mass_i = m[i]
        rho_i = mass_i / Vi
        w_i = qw(Vi, xi[1], DIM, r_min)
        mw_i = mass_i
        ri = float(1.0)
        if DIM == 2:
            ri = r_axi(xi[1], r_min)
            mw_i = mass_i / ri
        p_tot_i = pressure[i] + q_visc[i]
        si = dev_transmitted(s[i], pressure[i], damage_t[i], matc, mi)
        sig_i = si - p_tot_i * eye33()
        du_i = wp.vec3(0.0, 0.0, 0.0)
        if PALE != 0:
            du_i = shift[i] / dt
        eta2 = 0.01 * h * h
        gv_i = grad_v[i]
        D_i = damage[i]
        rho0_i = matc[mi, MATC_RHO0]
        cp_i = matc[mi, MATC_CP]

        acc = wp.vec3(0.0, 0.0, 0.0)
        de = float(0.0)
        dvis = float(0.0)
        mu_max = float(0.0)
        kmom = wp.vec3(0.0, 0.0, 0.0)
        for k in range(nstart[i], nstart[i + 1]):
            e = nbr[k]
            j = e & NB_MASK
            mir = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            vj = v[j]
            sj = s[j]
            du_j = wp.vec3(0.0, 0.0, 0.0)
            if PALE != 0:
                du_j = shift[j] / dt
            gv_j = grad_v[j]
            yj = xj[1]
            if mir >= 1:
                xj = mir_c(xj, mir)
                vj = mir_c(vj, mir)
                sj = mir_cm(sj, mir)
                du_j = mir_c(du_j, mir)
                gv_j = mir_cm(gv_j, mir)
            r = xi - xj
            if wp.length(r) < h:
                gW = kern_gW(r, h, DIM)
                wj = qw(V[j], yj, DIM, r_min)
                sj = dev_transmitted(sj, pressure[j], damage_t[j], matc, mat_id[j])
                sig_j = sj - (pressure[j] + q_visc[j]) * eye33()
                f = w_i * wj * ((sig_i + sig_j) * gW)
                gate = int(0)
                if BGATE != 0:
                    if body_id[j] != body_id[i]:
                        gate = 1
                if gate != 0:
                    # r points from j to i: f . r_hat > 0 pushes the pair apart.  A pair that
                    # pulls is dropped and one that pushes is kept whole: its projection onto
                    # r_hat would cut the axial force of a solid in uniaxial compression by
                    # cos^2 on the diagonal pairs (stage 5 record of item 49)
                    r_hat = r / wp.length(r)
                    if wp.dot(f, r_hat) < 0.0:
                        f = wp.vec3(0.0, 0.0, 0.0)
                ratio = float(1.0)
                if DIM == 2 and (AXCX != 0 or AXCR != 0):
                    ratio = 0.5 * (ri + r_axi(yj, r_min)) / ri
                if DIM == 2 and AXCX != 0:
                    f = wp.vec3(f[0] * ratio, f[1], f[2])
                if DIM == 2 and AXCR != 0:
                    # the image sits at -r_j: the signed radius here only
                    ratio_r = ratio
                    if mir == 1:
                        ratio_r = 0.5 * (ri - r_axi(yj, r_min)) / ri
                    f = wp.vec3(f[0], f[1] * ratio_r, f[2])
                    if gate == 0:
                        # first moment Sum w_j (r_j - r_i) grad W of the extra half
                        kmom = kmom + (wj * 2.0 * ri * (ratio_r - 1.0)) * gW
                acc = acc + f / mw_i
                de = de - 0.5 * wp.dot(f, vi - vj) / mw_i

                if gate == 0:
                    v_xy = wp.dot(vi - vj, r)
                    a_m = (morris_d * viscosity * wj * v_xy / (wp.dot(r, r) + eta2)) * gW
                    acc = acc + a_m
                    if VISC != 0:
                        w_m = -0.5 * wp.dot(a_m, vi - vj)
                        de = de + w_m
                        dvis = dvis - w_m

                if AVON != 0:
                    v_ij_r = wp.dot(vi - vj, r)
                    if v_ij_r < 0.0:
                        mu = h * v_ij_r / (wp.dot(r, r) + av_eps * h * h)
                        rho_bar = 0.5 * (rho_i + m[j] / V[j])
                        mj = mat_id[j]
                        c_bar = 0.5 * (cp_i + matc[mj, MATC_CP])
                        pi_ij = (-av_alpha * c_bar * mu + av_beta * mu * mu) / rho_bar
                        mw_j = m[j]
                        if DIM == 2:
                            mw_j = m[j] / r_axi(yj, r_min)
                        a_pi = -mw_j * pi_ij * gW
                        if DIM == 2 and AXCX != 0:
                            a_pi = wp.vec3(a_pi[0] * ratio, a_pi[1], a_pi[2])
                        if DIM == 2 and AXCR != 0:
                            a_pi = wp.vec3(a_pi[0], a_pi[1] * ratio, a_pi[2])
                        acc = acc + a_pi
                        mu_cfl = -mu
                        if DIM == 2 and (AXCX != 0 or AXCR != 0):
                            mu_cfl = mu_cfl * ratio
                        mu_max = wp.max(mu_max, mu_cfl)
                        w_pi = -0.5 * wp.dot(a_pi, vi - vj)
                        de = de + w_pi
                        dvis = dvis - w_pi

                if HGI != 0 and gate == 0:
                    acc = acc + _hg_pair_accel(xi, xj, vi, vj, gv_i, gv_j, wj, rho_i,
                                               rho0_i, cp_i, D_i, damage[j], hg_inline,
                                               h, hg_V0, hg_w0, DIM, AXCX,
                                               AXCR, ratio,
                                               _z_ratio(mi, mat_id[j], matc))

                if PALE != 0:
                    rho_j = m[j] / V[j]
                    div_rho_v_du = ((rho_j * wp.dot(du_j, gW)) * vj
                                    - (rho_i * wp.dot(du_i, gW)) * vi)
                    div_rho_du = wp.dot(rho_j * du_j - rho_i * du_i, gW)
                    acc = acc + wj * (div_rho_v_du - vi * div_rho_du) / rho_i

        if wp.static(BND != 0):
            # The boundary particles (mesh_boundary.py): the stress pair force with their
            # extrapolated stress, gated as across two bodies, and Monaghan's term with their velocity and density; no
            # Morris and no hourglass term across the wall, and no ALE term (no shift).  A
            # boundary particle has no e_int, so the whole work of the pair goes to particle i,
            # measured against the wall velocity: KE and e_int then change by the wall's power
            # f . v_w, zero for a static body (CODE_DESCRIPTION 4.6).  The reaction,
            # -m_i times the pair's acceleration, reflected back from an image, goes to fb[b].
            for k in range(bnd.bstart[i], bnd.bstart[i + 1]):
                e = bnd.bnbr[k]
                bi = e & NB_MASK
                mir = (e >> NB_SHIFT) & MMASK
                xbb = bnd.xb[bi]
                yj = xbb[1]
                xj = mir_c(xbb, mir)
                vj = mir_c(bnd.vb[bi], mir)
                vw = mir_c(bnd.vwb[bi], mir)
                sig_j = mir_cm(bnd.sigb[bi], mir)
                r = xi - xj
                if wp.length(r) < h:
                    gW = kern_gW(r, h, DIM)
                    wj = qw(bnd.Vb[bi], yj, DIM, r_min)
                    f = w_i * wj * ((sig_i + sig_j) * gW)
                    # the gate of Contact.bodies: a pair that pulls is dropped, so that a
                    # particle in tension leaving the wall is not pulled back by its own stress,
                    # and one that pushes is kept whole.  Not projected onto the pair: that cuts
                    # the force a compressed solid passes (stage 5 record of item 49).  Not onto
                    # the wall normal: the components along the face are the boundary's share
                    # of the pressure gradient there (stage 4 record, 4)
                    r_hat = r / wp.length(r)
                    if wp.dot(f, r_hat) < 0.0:
                        f = wp.vec3(0.0, 0.0, 0.0)
                    ratio = float(1.0)
                    if DIM == 2 and (AXCX != 0 or AXCR != 0):
                        ratio = 0.5 * (ri + r_axi(yj, r_min)) / ri
                    if DIM == 2 and AXCX != 0:
                        f = wp.vec3(f[0] * ratio, f[1], f[2])
                    if DIM == 2 and AXCR != 0:
                        ratio_r = ratio
                        if mir == 1:
                            ratio_r = 0.5 * (ri - r_axi(yj, r_min)) / ri
                        f = wp.vec3(f[0], f[1] * ratio_r, f[2])
                    acc = acc + f / mw_i
                    de = de - wp.dot(f, vi - vw) / mw_i
                    dacc = f / mw_i
                    if AVON != 0:
                        rho_b = bnd.rhob[bi]
                        v_ij_r = wp.dot(vi - vj, r)
                        if v_ij_r < 0.0 and rho_b > 0.0:
                            mu = h * v_ij_r / (wp.dot(r, r) + av_eps * h * h)
                            rho_bar = 0.5 * (rho_i + rho_b)
                            pi_ij = (-av_alpha * cp_i * mu + av_beta * mu * mu) / rho_bar
                            mw_j = rho_b * bnd.Vb[bi]
                            if DIM == 2:
                                mw_j = mw_j / r_axi(yj, r_min)
                            a_pi = -mw_j * pi_ij * gW
                            if DIM == 2 and AXCX != 0:
                                a_pi = wp.vec3(a_pi[0] * ratio, a_pi[1], a_pi[2])
                            if DIM == 2 and AXCR != 0:
                                a_pi = wp.vec3(a_pi[0], a_pi[1] * ratio, a_pi[2])
                            acc = acc + a_pi
                            mu_cfl = -mu
                            if DIM == 2 and (AXCX != 0 or AXCR != 0):
                                mu_cfl = mu_cfl * ratio
                            mu_max = wp.max(mu_max, mu_cfl)
                            w_pi = -wp.dot(a_pi, vi - vw)
                            de = de + w_pi
                            dvis = dvis - w_pi
                            dacc = dacc + a_pi
                    wp.atomic_add(bnd.fb, bi, mir_c(-mass_i * dacc, mir))

        if DIM == 2:
            inv_rho_r = 1.0 / (rho_i * ri)
            ag0 = float(0.0)
            if AXCX == 0:
                ag0 = si[0, 1] * inv_rho_r
            ag1 = (si[1, 1] - si[2, 2]) * inv_rho_r
            if AXCR != 0:
                # the pair sum has generated (sigma K)_r/(rho r), K its first moment, in
                # place of sigma_rr/(rho r): add the difference, then -sigma_tt/(rho r)
                ag1 = (p_tot_i - si[2, 2]
                       + sig_i[1, 1] * (1.0 - kmom[1]) - sig_i[1, 0] * kmom[0]) * inv_rho_r
            a_geom = wp.vec3(ag0, ag1, 0.0)
            acc = acc + a_geom
            if AXCR != 0:
                # the hoop stress power sigma_tt v_r / (rho r), with the moment
                # correction's power, so that the pair work still telescopes
                de = de - wp.dot(vi, a_geom)
            else:
                # the hoop stress power sigma_tt v_r / (rho r) (CODE_DESCRIPTION 6.12)
                de = de + sig_i[2, 2] * vi[1] * inv_rho_r

        acc = gravity + acc
        if damping > 0.0:
            acc = acc - damping * vi
        a[i] = acc
        de_int[i] = de
        de_visc[i] = dvis
        av_mu_max[i] = mu_max

    return forces_kernel


# --------------------------------------------------------------------------- #
#  timestep  (DSPH.compute_adaptive_dt with SOLID.compute_dt_task)
# --------------------------------------------------------------------------- #
@wp.kernel
def mg_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                 e_int: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                 matc: wp.array2d(dtype=float), out: wp.array(dtype=float)):
    """SOLID.clamp_dt_mie_gruneisen: max over MG particles of c^2 + (4/3) G / rho."""
    i = wp.tid()
    mi = mat_id[i]
    if int(matc[mi, MATC_EKIND]) == EOS_MG:
        rho = m[i] / V[i]
        c_sq = mg_sound_speed_sq(rho, wp.max(e_int[i], 0.0), matc, mi)
        G = matc[mi, MATC_G]
        if G > 0.0:
            c_sq = c_sq + (4.0 / 3.0) * G / rho
        wp.atomic_max(out, 0, c_sq)


@wp.kernel
def hjc_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                  mu_max: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                  matc: wp.array2d(dtype=float), out: wp.array(dtype=float)):
    """SOLID.clamp_dt_hjc: max over HJC particles of K_t/rho0 + (4/3) G / rho."""
    i = wp.tid()
    mi = mat_id[i]
    if int(matc[mi, MATC_EKIND]) == EOS_HJC:
        rho0 = matc[mi, MATC_RHO0]
        rho = m[i] / V[i]
        k = hjc_tangent_bulk(rho / rho0 - 1.0, mu_max[i], matc, mi)
        wp.atomic_max(out, 0, k / rho0 + (4.0 / 3.0) * matc[mi, MATC_G] / rho)


@wp.kernel
def erosion_cap_kernel(m: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                       matc: wp.array2d(dtype=float), j_min: float, j_max: float,
                       V: wp.array(dtype=float)):
    """SOLID.apply_erosion under mode 'cap': J = V rho0/m clamped into [j_min, j_max], and a
    NaN J reset to 1."""
    i = wp.tid()
    V0 = m[i] / matc[mat_id[i], MATC_RHO0]
    J = V[i] / V0
    nan_J = wp.isnan(J)
    if nan_J or J < j_min or J > j_max:
        V_new = wp.min(wp.max(J, j_min), j_max) * V0
        if nan_J:
            V_new = V0
        V[i] = V_new


@wp.kernel
def bulk_dt_kernel(grad_v: wp.array(dtype=wp.mat33), mat_id: wp.array(dtype=int),
                   matc: wp.array2d(dtype=float), q_bulk: float, q_length: float,
                   out: wp.array(dtype=float)):
    """SOLID.clamp_dt_bulk_viscosity: max over compressing particles of Q + sqrt(Q^2 + c_p^2),
    Q = C_Q l |div v|."""
    i = wp.tid()
    div_v = wp.trace(grad_v[i])
    if div_v < 0.0:
        q_c = q_bulk * q_length * (-div_v)
        c_i = matc[mat_id[i], MATC_CP]
        wp.atomic_max(out, 0, q_c + wp.sqrt(q_c * q_c + c_i * c_i))


@wp.func
def _finite3(a: wp.vec3) -> bool:
    return not (wp.isnan(a[0]) or wp.isnan(a[1]) or wp.isnan(a[2])
                or wp.isinf(a[0]) or wp.isinf(a[1]) or wp.isinf(a[2]))


def _make_dt_reduce_kernel(C):
    MMASK = C["MMASK"]
    PAIR = C["PAIR"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def dt_reduce_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        pressure: wp.array(dtype=float),
        a: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
        h: float,
        dim_mode: int,
        mmask: int,
        c_signal: float,
        rho_eps: float,
        pair_mode: int,
        max_c_sq: wp.array(dtype=float),
        max_accel: wp.array(dtype=float),
    ):
        """max |a| and max over pairs of |dp|/|drho| (same-material pairs only when
        PAIR == 1, every pair when 2, none when 0), floored at c_signal^2.  max_accel[1]
        receives 1 + i for a particle whose position or velocity is not finite, max_accel[2]
        1 + i for one whose acceleration is not finite (which a neighbour of the first kind
        causes through the pair forces); the solver reads them with max |a| and stops."""
        i = wp.tid()
        xi = x[i]
        ai = a[i]
        if not (_finite3(xi) and _finite3(v[i])):
            wp.atomic_max(max_accel, 1, float(i + 1))
        if not _finite3(ai):
            wp.atomic_max(max_accel, 2, float(i + 1))
        wp.atomic_max(max_accel, 0, wp.length(ai))
        if PAIR != 0:
            c_sq = c_signal * c_signal
            p_i = pressure[i]
            rho_i = m[i] / V[i]
            for k in range(nstart[i], nstart[i + 1]):
                e = nbr[k]
                j = e & NB_MASK
                mir = (e >> NB_SHIFT) & MMASK
                xj = x[j]
                if mir >= 1:
                    xj = mir_c(xj, mir)
                if wp.length(xi - xj) < h:
                    if PAIR == 2 or mat_id[j] == mat_id[i]:
                        drho = wp.abs(rho_i - m[j] / V[j])
                        if drho > rho_eps:
                            c2 = wp.abs(p_i - pressure[j]) / drho
                            if c2 > c_sq:
                                c_sq = c2
            wp.atomic_max(max_c_sq, 0, c_sq)

    return dt_reduce_kernel


# --------------------------------------------------------------------------- #
#  hourglass operator  (SOLID.compute_hg_accel, sts_stage, advect_*)
# --------------------------------------------------------------------------- #
def _make_hg_accel_kernel(C):
    AXCR = C["AXCR"]
    AXCX = C["AXCX"]
    BGATE = C.get("BGATE", 0)
    DIM = C["DIM"]
    MMASK = C["MMASK"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def hg_accel_kernel(
        nstart: wp.array(dtype=int),
        nbr: wp.array(dtype=int),
        x: wp.array(dtype=wp.vec3),
        yb: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        grad_v: wp.array(dtype=wp.mat33),
        damage: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        body_id: wp.array(dtype=int),
        matc: wp.array2d(dtype=float),
        hg: float,
        h: float,
        V0: float,
        w0: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        axi_cx: int,
        axi_cr: int,
        hg_a: wp.array(dtype=wp.vec3),
    ):
        """hg_a <- M hg_yb (SOLID.compute_hg_accel with _hg_rate_accel); no term across a
        pair across two bodies under Contact.bodies (BGATE, as in forces_kernel)."""
        i = wp.tid()
        xi = x[i]
        vi = yb[i]
        gv_i = grad_v[i]
        rho_i = m[i] / V[i]
        mi = mat_id[i]
        rho0_i = matc[mi, MATC_RHO0]
        cp_i = matc[mi, MATC_CP]
        D_i = damage[i]
        ri = r_axi(xi[1], r_min)
        acc = wp.vec3(0.0, 0.0, 0.0)
        for k in range(nstart[i], nstart[i + 1]):
            e = nbr[k]
            j = e & NB_MASK
            mir = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            vj = yb[j]
            gv_j = grad_v[j]
            yj = xj[1]
            if mir >= 1:
                xj = mir_c(xj, mir)
                vj = mir_c(vj, mir)
                gv_j = mir_cm(gv_j, mir)
            gate = int(0)
            if BGATE != 0:
                if body_id[j] != body_id[i]:
                    gate = 1
            if wp.length(xi - xj) < h and gate == 0:
                ratio = float(1.0)
                if DIM == 2:
                    ratio = 0.5 * (ri + r_axi(yj, r_min)) / ri
                acc = acc + _hg_pair_accel(xi, xj, vi, vj, gv_i, gv_j,
                                           qw(V[j], yj, DIM, r_min), rho_i,
                                           rho0_i, cp_i, D_i, damage[j], hg, h, V0,
                                           w0, DIM, AXCX, AXCR, ratio,
                                           _z_ratio(mi, mat_id[j], matc))
        hg_a[i] = acc

    return hg_accel_kernel


@wp.kernel
def sts_stage_kernel(yb: wp.array(dtype=wp.vec3), hg_a: wp.array(dtype=wp.vec3), sub: float):
    """SOLID.sts_stage at (mu, nu) = (1, 0): every particle, constrained ones included."""
    i = wp.tid()
    yb[i] = yb[i] + sub * hg_a[i]


@wp.kernel
def kick_kernel(dt_half: float, a: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    v[i] = v[i] + dt_half * a[i]


@wp.kernel
def drift_kernel(
    dt: float,
    v: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3),
    x0: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
):
    """ParticleSystem.displace(dt v) with displacement_positions: u += d, x = x0 + u."""
    i = wp.tid()
    ui = u[i] + dt * v[i]
    u[i] = ui
    x[i] = x0[i] + ui


@wp.kernel
def advect_kernel(
    dt: float,
    a: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3),
    x0: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
):
    """DSPH.advect: v += dt a, then the drift with the new v."""
    i = wp.tid()
    vi = v[i] + dt * a[i]
    v[i] = vi
    ui = u[i] + dt * vi
    u[i] = ui
    x[i] = x0[i] + ui


@wp.kernel
def ke_kernel(m: wp.array(dtype=float), v: wp.array(dtype=wp.vec3),
              out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    vi = v[i]
    wp.atomic_add(out, acc_slot(0, i), wp.float64(0.5 * m[i] * wp.dot(vi, vi)))


# --------------------------------------------------------------------------- #
#  particle shifting  (DSPH.apply_pst / pst_pair / pst_constrain)
# --------------------------------------------------------------------------- #
def _make_pst_kernel(C):
    BND = C.get("BND", 0)
    CLD = C["CLD"]
    CLV = C["CLV"]
    COLLE = C["COLLE"]
    DIM = C["DIM"]
    MAMODE = C["MAMODE"]
    MMASK = C["MMASK"]
    SURFNONE = C["SURFNONE"]

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def pst_kernel(
        grid: wp.uint64,
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        lam: wp.array(dtype=float),
        lam_grad: wp.array(dtype=wp.vec3),
        bc_flag: wp.array(dtype=int),
        mat_id: wp.array(dtype=int),
        matc: wp.array2d(dtype=float),
        dt: float,
        h: float,
        dx0: float,
        cfl: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        colle: int,
        ma_mode: int,          # 0 local, 1 fixed, 2 global
        ma_fixed: float,
        v_global: float,
        pst_R: float,
        pst_n: float,
        clamp_disp: int,
        clamp_vel: int,
        m_delta: float,
        max_shift: float,
        lam_lo: float,
        lam_hi: float,
        surface_none: int,
        shift: wp.array(dtype=wp.vec3),
        bnd: BndArgs,
    ):
        """First pass of DSPH.apply_pst: the shift of every particle, stored in `shift`.
        With BND the boundary particles count as neighbours, so that the shift does not take
        a mesh wall for a free surface."""
        i = wp.tid()
        xi = x[i]
        W_dx0 = kern_W(dx0, h, DIM)
        raw = wp.vec3(0.0, 0.0, 0.0)
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if mir >= 1:
                do_loop = mir_on(xi, mir, MMASK, h)
                qp = mir_c(xi, mir)
            if do_loop != 0:
                q = wp.hash_grid_query(grid, qp, h)
                j = int(0)
                while wp.hash_grid_query_next(q, j):
                    if j != i or mir >= 1:
                        xj = x[j]
                        yj = xj[1]
                        if mir >= 1:
                            xj = mir_c(xj, mir)
                        r = xi - xj
                        r_norm = wp.length(r)
                        if r_norm < h:
                            gW = kern_gW(r, h, DIM)
                            W_ij = kern_W(r_norm, h, DIM)
                            f_ij = float(0.0)
                            if W_dx0 > 1.0e-10:
                                f_ij = pst_R * wp.pow(W_ij / W_dx0, pst_n)
                            if COLLE != 0:
                                Vj = qw(V[j], yj, DIM, r_min)
                                if Vj > 1.0e-30:
                                    raw = raw + (1.0 + f_ij) * gW * Vj
                            else:
                                mwj = m[j]
                                if DIM == 2:
                                    mwj = m[j] / r_axi(yj, r_min)
                                if mwj > 1.0e-10:
                                    rho_avg = 0.5 * (m[i] / V[i] + m[j] / V[j])
                                    if rho_avg > 1.0e-10:
                                        raw = raw + (1.0 + f_ij) * gW * (mwj / rho_avg)
        if wp.static(BND != 0):
            for mir in range(4):
                do_loop = int(1)
                qp = xi
                if mir >= 1:
                    do_loop = mir_on(xi, mir, MMASK, h)
                    qp = mir_c(xi, mir)
                if do_loop != 0:
                    q = wp.hash_grid_query(bnd.grid, qp, h)
                    bi = int(0)
                    while wp.hash_grid_query_next(q, bi):
                        xbb = bnd.xb[bi]
                        ybb = xbb[1]
                        xj = mir_c(xbb, mir)
                        r = xi - xj
                        r_norm = wp.length(r)
                        if r_norm < h:
                            gW = kern_gW(r, h, DIM)
                            W_ij = kern_W(r_norm, h, DIM)
                            f_ij = float(0.0)
                            if W_dx0 > 1.0e-10:
                                f_ij = pst_R * wp.pow(W_ij / W_dx0, pst_n)
                            if COLLE != 0:
                                raw = raw + (1.0 + f_ij) * gW * qw(bnd.Vb[bi], ybb, DIM, r_min)
                            else:
                                rho_b = bnd.rhob[bi]
                                if rho_b > 0.0:
                                    mwb = rho_b * bnd.Vb[bi]
                                    if DIM == 2:
                                        mwb = mwb / r_axi(ybb, r_min)
                                    raw = raw + (1.0 + f_ij) * gW * (mwb / (0.5 * (m[i] / V[i] + rho_b)))

        c0_i = matc[mat_id[i], MATC_C0]
        ma = float(0.0)
        if MAMODE == 1:
            ma = ma_fixed
        elif MAMODE == 2:
            ma = v_global / c0_i
        else:
            ma = wp.length(v[i]) / c0_i

        dr = wp.vec3(0.0, 0.0, 0.0)
        if COLLE != 0:
            dv = -2.0 * h * c0_i * ma * raw
            if CLV != 0:
                v_cap = m_delta * wp.length(v[i])
                dvn = wp.length(dv)
                if dvn > v_cap:
                    dv = dv * (v_cap / wp.max(dvn, 1.0e-30))
            dr = dv * dt
        else:
            dr = -cfl * ma * h * h * raw
        if CLD != 0:
            ms = max_shift * dx0
            drn = wp.length(dr)
            if drn > ms:
                dr = dr * (ms / drn)

        # pst_constrain
        lam_i = lam[i]
        if lam_i < lam_hi:
            if SURFNONE != 0:
                dr = wp.vec3(0.0, 0.0, 0.0)
            elif lam_i < lam_lo:
                dr = wp.vec3(0.0, 0.0, 0.0)
            else:
                n_s = lam_grad[i]
                if DIM != 0:
                    n_s = wp.vec3(n_s[0], n_s[1], 0.0)
                nn = wp.length(n_s)
                if nn > 1.0e-10:
                    n_hat = n_s / nn
                    dr = dr - wp.dot(dr, n_hat) * n_hat
        if DIM != 0:
            dr = wp.vec3(dr[0], dr[1], 0.0)
        if bc_flag[i] != 0:
            dr = wp.vec3(0.0, 0.0, 0.0)
        shift[i] = dr

    return pst_kernel


@wp.kernel
def or_flag_kernel(a: wp.array(dtype=int), b: wp.array(dtype=int), out: wp.array(dtype=int)):
    i = wp.tid()
    out[i] = a[i] | b[i]


@wp.kernel
def displace_kernel(
    d: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3),
    x0: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    ui = u[i] + d[i]
    u[i] = ui
    x[i] = x0[i] + ui


# --------------------------------------------------------------------------- #
#  kinematic constraints of the geometry  (SPHBase.enforce_axisymmetry_constraint
#  and the plane-strain pin)
# --------------------------------------------------------------------------- #
@wp.kernel
def axis_constraint_kernel(
    dim_mode: int,
    mmask: int,
    x0: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    s: wp.array(dtype=wp.mat33),
):
    """Pin z to the layer; in axisymmetry reflect a particle that crossed the axis,
    with its position, velocity, acceleration and deviator (M s M); in 3D do the same
    across each Cartesian symmetry plane in `mmask`."""
    i = wp.tid()
    if dim_mode != 0:
        xi = x[i]
        ui = u[i]
        vi = v[i]
        ai = a[i]
        x0i = x0[i]
        vi = wp.vec3(vi[0], vi[1], 0.0)
        ai = wp.vec3(ai[0], ai[1], 0.0)
        xi = wp.vec3(xi[0], xi[1], x0i[2])
        ui = wp.vec3(ui[0], ui[1], 0.0)
        if dim_mode == 2:
            if xi[1] < 0.0:
                xi = wp.vec3(xi[0], -xi[1], xi[2])
                ui = wp.vec3(ui[0], -ui[1] - 2.0 * x0i[1], ui[2])
                vi = wp.vec3(vi[0], -vi[1], vi[2])
                ai = wp.vec3(ai[0], -ai[1], ai[2])
                s[i] = mir_m(s[i])
        x[i] = xi
        u[i] = ui
        v[i] = vi
        a[i] = ai
    elif mmask != 0:
        # SPHBase.enforce_symmetry_constraint: the y plane, then the z plane, each a
        # reflection of position, velocity, acceleration and deviator
        xi = x[i]
        ui = u[i]
        vi = v[i]
        ai = a[i]
        x0i = x0[i]
        for k in range(1, 3):
            if (mmask & k) != 0 and xi[k] < 0.0:
                xi[k] = -xi[k]
                ui[k] = -ui[k] - 2.0 * x0i[k]
                vi[k] = -vi[k]
                ai[k] = -ai[k]
                s[i] = mir_cm(s[i], k)
        x[i] = xi
        u[i] = ui
        v[i] = vi
        a[i] = ai


# displacement constraints and the kinetic energy (moved unchanged from solid_kernels.py and
# kernels.py, which were removed with the general path on 2026-10-12)
@wp.kernel
def apply_displacement_constraints_kernel(
    t: float,
    ramp_time: float,
    bc_flag: wp.array(dtype=int),
    bc_id: wp.array(dtype=int),
    bc_disp: wp.array(dtype=wp.vec3),
    m: wp.array(dtype=float),
    dim_mode: int,
    constraint_forces: wp.array(dtype=wp.vec3),
    constraint_disps: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3),
    x0: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    bc_work: wp.array(dtype=wp.float64),
    dt: float,
):
    """Prescribe grip displacement with smoothstep ramp S(t/t_ramp) and accumulate reaction forces.

    bc_work accumulates the energy the constraints put in, over the constrained components:
    Sum (1/2) m (v_set^2 - v_drifted^2) + (1/2) m a^2 dt^2.  The first term is the kinetic
    energy the overwrite changes beyond what the drift did.  The second is the drift's
    integrator leftover on these components, which the overwrite discards and which the LW
    counter never sees, since `a` is zeroed here before the next step banks LW.  Together
    they are (1/2) m (v_set^2 - v_start^2) - m v_start.a dt: the grips' work against the
    material plus the change of the grips' own kinetic energy."""
    tid = wp.tid()
    flag = bc_flag[tid]
    if flag == 0:
        return

    cid = bc_id[tid]
    r_time = wp.max(ramp_time, 1.0e-6)
    s = wp.min(wp.max(t / r_time, 0.0), 1.0)
    ramp = s * s * (3.0 - 2.0 * s)
    sdot = (6.0 * s * (1.0 - s) / r_time) if s < 1.0 else 0.0

    target_disp = bc_disp[tid]
    ui = u[tid]
    vi = v[tid]
    ai = a[tid]
    x0_i = x0[tid]
    xi = x[tid]
    mi = m[tid]
    scale = 6.283185307179586 if dim_mode == 2 else 1.0

    f_add = wp.vec3(0.0, 0.0, 0.0)
    u_disp = wp.vec3(0.0, 0.0, 0.0)
    w_bc = float(0.0)

    for d in range(3):
        if (flag & (1 << d)) != 0:
            disp_d = target_disp[d]
            fd = scale * mi * ai[d]
            if d == 0:
                f_add[0] = fd
                u_disp[0] = disp_d * ramp
            elif d == 1:
                f_add[1] = fd
                u_disp[1] = disp_d * ramp
            elif d == 2:
                f_add[2] = fd
                u_disp[2] = disp_d * ramp

            ui[d] = disp_d * ramp
            v_old = vi[d]
            vi[d] = disp_d * sdot
            w_bc = w_bc + 0.5 * mi * (vi[d] * vi[d] - v_old * v_old + ai[d] * ai[d] * dt * dt)
            xi[d] = x0_i[d] + ui[d]
            ai[d] = 0.0

    if cid >= 0:
        wp.atomic_add(constraint_forces, cid, f_add)
        constraint_disps[cid] = u_disp

    u[tid] = ui
    v[tid] = vi
    x[tid] = xi
    a[tid] = ai
    wp.atomic_add(bc_work, 0, wp.float64(w_bc))


@wp.kernel
def compute_kinetic_energy_kernel(
    m: wp.array(dtype=float),
    v: wp.array(dtype=wp.vec3),
    ke_total: wp.array(dtype=float),
):
    """Accumulate total kinetic energy into ke_total[0]."""
    tid = wp.tid()
    vi = v[tid]
    v2 = wp.dot(vi, vi)
    wp.atomic_add(ke_total, 0, 0.5 * m[tid] * v2)


# --------------------------------------------------------------------------- #
#  per-deck specialisation
# --------------------------------------------------------------------------- #
SPECIALISED = ('nbr_count_kernel', 'nbr_fill_kernel', 'lam_grad_kernel', 'grad_v_kernel', 'stress_rate_kernel', 'depsvol_kernel', 'forces_kernel', 'dt_reduce_kernel', 'hg_accel_kernel', 'pst_kernel')


def build_kernels(C):
    """The neighbour kernels compiled for one deck.  C maps each switch below to an int,
    which the kernels read as a compile-time constant, so that the branches a deck does
    not take are not compiled at all (Taichi does the same with ti.static):
      DIM 0/1/2 (3D, plane strain, axisymmetry); MMASK the image planes (bit 0 y, bit 1 z);
      KC kernel correction; ALE the ALE transport of the stress and the histories;
      PST shifting; DSAME delta-SPH over same-material pairs only; AXCX, AXCR the
      conservative axisymmetric forms; PALE the ALE momentum; AVON Monaghan's viscosity;
      VISC the Morris viscosity; HGI the one-stage hourglass damper inside the force loop;
      BGATE (default 0) the Contact card's gate across bodies;
      PAIR the pair sound-speed mode; COLLE, MAMODE, CLD, CLV, SURFNONE the shift options;
      FAST (default 1) compiles them with fast math, as Taichi compiles its kernels by default.
    Returns an object with one attribute per kernel in SPECIALISED."""
    class K:
        pass
    for name in SPECIALISED:
        setattr(K, name, globals()["_make_" + name](C))
    # the first velocity gradient of a step also forms lambda (DSPH.compute_lam, pass 1)
    K.grad_v_lam_kernel = _make_grad_v_kernel(C, LAM=1)
    return K


class ScalarHolder:
    """Lightweight scalar container compatible with float(holder) and holder[None]."""
    def __init__(self, val: float = 0.0):
        self.val = float(val)

    def __getitem__(self, _):
        return self.val

    def __float__(self):
        return float(self.val)

    def __repr__(self):
        return str(self.val)


# --------------------------------------------------------------------------- #
#  the step: state, setup and driver (WarpSPHSolver inherits SolidStep)
# --------------------------------------------------------------------------- #
@wp.kernel
def _bank_kernel(m: wp.array(dtype=float), q: wp.array(dtype=float), dt: float,
                 out: wp.array(dtype=wp.float64)):
    """out[0] += dt Sum m q, in float64 (slotted, acc_slot)."""
    i = wp.tid()
    wp.atomic_add(out, acc_slot(0, i), wp.float64(dt) * wp.float64(m[i] * q[i]))


@wp.kernel
def _monaghan_c_eff_kernel(mu_max: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                           matc: wp.array2d(dtype=float), alpha: float, beta: float,
                           out: wp.array(dtype=float)):
    """SOLID.clamp_dt_monaghan: max over particles with an approaching neighbour of
    c_p + 1.2 (alpha c_p + beta max_j |mu_ij|)."""
    i = wp.tid()
    mu = mu_max[i]
    if mu > 0.0:
        c_i = matc[mat_id[i], MATC_CP]
        wp.atomic_max(out, 0, c_i + 1.2 * (alpha * c_i + beta * mu))


@wp.kernel
def _he_bank_kernel(ke: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    """SOLID.hg_ke_bank: HE += KE before the damper - KE after it."""
    out[0] = out[0] + ke[0] - ke[1]


@wp.kernel
def _ie_split_kernel(de_int: wp.array(dtype=float), ale_e_rate: wp.array(dtype=wp.vec2),
                     m: wp.array(dtype=float), dt: float, transport_e: int, conservative: int,
                     ale_sums: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    """The budget counters of SOLID.update_internal_energy, beside the state update that
    internal_energy_kernel makes with the same inputs: out = (ie_pair, ie_ale, ie_ale_adv,
    ie_ale_diff, ie_ale_fix), each a running sum of dt m (rate), slotted (acc_slot);
    ale_sums are the two totals of the conservative fix-up."""
    i = wp.tid()
    wp.atomic_add(out, acc_slot(0, i), wp.float64(dt * m[i] * de_int[i]))
    if transport_e != 0:
        r = ale_e_rate[i]
        adv = r[0]
        ale = adv + r[1]
        mdt = dt * m[i]
        if conservative != 0:
            fix = float(0.0)
            G = ale_sums[1]
            if G > wp.float64(0.0):
                fix = -wp.abs(adv) * float(ale_sums[0] / G)
            ale = ale + fix
            wp.atomic_add(out, acc_slot(4, i), wp.float64(mdt * fix))
        wp.atomic_add(out, acc_slot(2, i), wp.float64(mdt * adv))
        wp.atomic_add(out, acc_slot(3, i), wp.float64(mdt * r[1]))
        wp.atomic_add(out, acc_slot(1, i), wp.float64(dt * m[i] * ale))


@wp.kernel
def _leftover_kernel(m: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), g: wp.vec3, dt: float,
                     out: wp.array(dtype=wp.float64)):
    """SOLID.update_internal_energy, its last loop: out[0] += Sum (1/2) m dt^2 (|f|^2 - |g|^2),
    f = a - g, the energy the symplectic step adds to KE beyond the work of the forces."""
    i = wp.tid()
    f = a[i] - g
    w = 0.5 * m[i] * dt * dt * (wp.dot(f, f) - wp.dot(g, g))
    wp.atomic_add(out, acc_slot(0, i), wp.float64(w))


@wp.kernel
def _hg_cross_kernel(m: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), v_before: wp.array(dtype=wp.vec3),
                     v_after: wp.array(dtype=wp.vec3), dt_half: float, out: wp.array(dtype=wp.float64)):
    """out[0] += Sum m (dt/2) a . dv_D, the damper-kick cross term of the sub-stepped damper
    (CODE_DESCRIPTION 6.9, 7): the second half kick acts on the velocity the damper has
    changed by dv_D, which adds this to KE beyond the work of the forces and the leftover.
    Part of LW (energy_terms)."""
    i = wp.tid()
    w = m[i] * dt_half * wp.dot(a[i], v_after[i] - v_before[i])
    wp.atomic_add(out, acc_slot(0, i), wp.float64(w))


@wp.kernel
def _ke_post_kernel(m: wp.array(dtype=float), v: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float64)):
    """out[1] += Sum (1/2) m |v|^2, the kinetic energy after the hourglass damper."""
    i = wp.tid()
    vi = v[i]
    wp.atomic_add(out, acc_slot(1, i), wp.float64(0.5 * m[i] * wp.dot(vi, vi)))


class NonFiniteStateError(RuntimeError):
    """A particle's position, velocity or acceleration became NaN or infinite."""


class SolidStep:
    """The one step implementation, as the methods WarpSPHSolver inherits (since 2026-10-13).

    WarpSPHSolver reads the deck's parameters and builds the mesh and shell managers; then
    `_unsupported_reasons` says whether the step implements the deck, `_init_state` allocates
    the particle state the step reads and applies the displacement constraints at t = 0,
    `_init_step` builds the material table, the constants, the step's work arrays and the
    kernels specialised for the deck, and `_advance` takes one step.  The state lives on the
    solver object (solver.x, solver.v, ...), which is what the runners, the viewer, the tools
    and the tests read; the class separates the step from loading and output, not the data.
    """

    def _init_state(self, hash_grid_dim=None):
        """The hash grid, the particle state the step reads, and the displacement constraints,
        which are applied once at t = 0."""
        sd = self.scene_data
        N = self.num_particles
        # Neighbour Search Grid
        # The hash grid wraps cell indices modulo its dimension, so any size is correct; a
        # size near twice the initial extent in cells (cell width h) keeps collisions rare
        # while particles spread out.  Sizing it by the particle count instead gave 512^3
        # cells (1 GB, 6 ms per rebuild) on a 3D deck that spans 50 cells.
        if hash_grid_dim is None:
            ext = np.ptp(np.asarray(sd.positions, dtype=np.float64), axis=0)
            cap = 256 if self.dim_mode == 0 else 4096
            dims = [min(cap, 1 << max(4, int(math.ceil(math.log2(2.0 * e / self.h + 4.0)))))
                    for e in ext]
        else:
            dims = [hash_grid_dim] * 3
        if self.dim_mode != 0:
            dims[2] = 1
        self.grid = wp.HashGrid(
            dim_x=dims[0],
            dim_y=dims[1],
            dim_z=dims[2],
            device=self.device,
        )

        # Particle state: the arrays the step reads (the step's own work arrays
        # follow in _init_step)
        self.x = wp.array(sd.positions, dtype=wp.vec3, device=self.device)
        self.x0 = wp.array(sd.positions, dtype=wp.vec3, device=self.device)
        self.u = wp.zeros(N, dtype=wp.vec3, device=self.device)
        self.v = wp.array(sd.velocities, dtype=wp.vec3, device=self.device)
        self.a = wp.zeros(N, dtype=wp.vec3, device=self.device)
        self.m = wp.array(sd.masses, dtype=float, device=self.device)
        self.V = wp.array(sd.volumes, dtype=float, device=self.device)
        self.p = wp.zeros(N, dtype=float, device=self.device)
        self.divergence = wp.zeros(N, dtype=float, device=self.device)
        self.lam = wp.zeros(N, dtype=float, device=self.device)
        self.lam_grad = wp.zeros(N, dtype=wp.vec3, device=self.device)
        self.L = wp.zeros(N, dtype=wp.mat33, device=self.device)
        self.pst_shift = wp.zeros(N, dtype=wp.vec3, device=self.device)

        self.s = wp.zeros(N, dtype=wp.mat33, device=self.device)
        self.eps_p = wp.zeros(N, dtype=float, device=self.device)
        self.d_eps_prod = wp.zeros(N, dtype=float, device=self.device)
        self.von_mises = wp.zeros(N, dtype=float, device=self.device)
        self.e_int = wp.zeros(N, dtype=float, device=self.device)
        self.temp = wp.full(N, 293.0, dtype=float, device=self.device)
        self.damage = wp.zeros(N, dtype=float, device=self.device)
        self.omega = wp.zeros(N, dtype=float, device=self.device)
        self.porosity = wp.zeros(N, dtype=float, device=self.device)
        self.sigma_h_peak = wp.zeros(N, dtype=float, device=self.device)
        self.damage_t = wp.zeros(N, dtype=float, device=self.device)
        self.grad_v = wp.zeros(N, dtype=wp.mat33, device=self.device)
        self.de_visc = wp.zeros(N, dtype=float, device=self.device)
        self.hg_a = wp.zeros(N, dtype=wp.vec3, device=self.device)

        self.mat_ids = wp.array(sd.mat_ids, dtype=int, device=self.device)

        # Constraints
        self.constraint_count = len(sd.constraints)
        self.num_constraints = self.constraint_count
        self.constraints_list = sd.constraints
        self.load_s = ScalarHolder(0.0)
        self.constraint_forces = wp.zeros(max(1, self.constraint_count), dtype=wp.vec3, device=self.device)
        # energy put in by the displacement constraints (apply_displacement_constraints_kernel)
        self.bc_work = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.constraint_disps = wp.zeros(max(1, self.constraint_count), dtype=wp.vec3, device=self.device)
        bc_flag_np = np.zeros(N, dtype=np.int32)
        bc_id_np = np.full(N, -1, dtype=np.int32)
        bc_disp_np = np.zeros((N, 3), dtype=np.float32)
        if self.constraint_count > 0:
            comp_map = {"x": 1, "y": 2, "z": 4, "xy": 3, "xz": 5, "yz": 6, "xyz": 7}
            for c_idx, c in enumerate(sd.constraints):
                reg = c["region"]
                bmin = np.array(reg[0], dtype=np.float32)
                bmax = np.array(reg[1], dtype=np.float32)
                comp_str = str(c.get("components", "xyz")).lower()
                mask = comp_map.get(comp_str, 7)
                disp = np.array(c.get("displacement", [0.0, 0.0, 0.0]), dtype=np.float32)

                eps = 1e-3 * self.dx0
                in_box = (
                    (sd.positions[:, 0] >= bmin[0] - eps) & (sd.positions[:, 0] <= bmax[0] + eps) &
                    (sd.positions[:, 1] >= bmin[1] - eps) & (sd.positions[:, 1] <= bmax[1] + eps) &
                    (sd.positions[:, 2] >= bmin[2] - eps) & (sd.positions[:, 2] <= bmax[2] + eps)
                )
                bc_flag_np[in_box] |= mask
                bc_id_np[in_box] = c_idx
                bc_disp_np[in_box] = disp
                n_sel = int(in_box.sum())
                c_name = c.get("name", f"constraint_{c_idx}")
                print(f"Constraint '{c_name}' active on {n_sel} particles: components {comp_str}, disp {disp}")

        self.bc_flag = wp.array(bc_flag_np, dtype=int, device=self.device)
        self.bc_id = wp.array(bc_id_np, dtype=int, device=self.device)
        self.bc_disp = wp.array(bc_disp_np, dtype=wp.vec3, device=self.device)

        if self.constraint_count > 0:
            wp.launch(
                kernel=apply_displacement_constraints_kernel,
                dim=N,
                inputs=[
                    float(0.0),
                    self.ramp_time,
                    self.bc_flag,
                    self.bc_id,
                    self.bc_disp,
                    self.m,
                    self.dim_mode,
                    self.constraint_forces,
                    self.constraint_disps,
                    self.u,
                    self.x0,
                    self.x,
                    self.v,
                    self.a,
                    self.bc_work,
                    0.0,
                ],
                device=self.device,
            )

        # Reduction Buffers
        self.max_c_sq = wp.zeros(1, dtype=float, device=self.device)
        self.max_accel = wp.zeros(1, dtype=float, device=self.device)
        self.ke_total = wp.zeros(1, dtype=float, device=self.device)

    def _unsupported_reasons(self) -> List[str]:
        """What, in this deck, the step does not implement (an empty list: nothing)."""
        sd = self.scene_data
        r = []
        for m in sd.materials:
            if m.eos_type not in (mat.EOS_LINEAR, mat.EOS_TAIT, mat.EOS_MIE_GRUNEISEN, mat.EOS_HJC, mat.EOS_JWL):
                r.append(f"material '{m.name}': EOS type {m.eos_type}")
            if m.plasticity_type not in (mat.PLASTICITY_NONE, mat.PLASTICITY_LINEAR, mat.PLASTICITY_JOHNSON_COOK,
                                         mat.PLASTICITY_HJC):
                r.append(f"material '{m.name}': plasticity type {m.plasticity_type}")
            if m.damage_type not in (mat.DAMAGE_NONE, mat.DAMAGE_JOHNSON_COOK, mat.DAMAGE_COCKS_ASHBY,
                                     mat.DAMAGE_HJC, mat.DAMAGE_GRADY_KIPP):
                r.append(f"material '{m.name}': damage type {m.damage_type}")
            hjc_parts = (m.eos_type == mat.EOS_HJC, m.plasticity_type == mat.PLASTICITY_HJC,
                         m.damage_type in (mat.DAMAGE_HJC, mat.DAMAGE_GRADY_KIPP))
            if any(hjc_parts) and not all(hjc_parts):
                r.append(f"material '{m.name}': HJC equation of state, strength and damage "
                         "not declared together")
            if m.damage_type == mat.DAMAGE_COCKS_ASHBY and m.damage_params[19] < 0.0 and not (
                    m.plasticity_type == mat.PLASTICITY_JOHNSON_COOK and m.plasticity_params[3] > 0.0):
                r.append(f"material '{m.name}': Cocks-Ashby m \"strength\" needs Johnson-Cook "
                         "plasticity with C > 0 (C = 0 makes m infinite)")
        if self.erosion_mode not in ("off", "cap"):
            r.append(f"erosion mode '{self.erosion_mode}'")
        if self.dim_mode == 2 and self.axi_image_radius == "signed":
            r.append("Domain.axialImageRadius 'signed'")
        if self.bulk_q > 0.0 and self.scene_data.bulk_len not in ("dx0", "h"):
            r.append(f"bulkViscosity.lengthScale '{self.scene_data.bulk_len}'")
        if self.hourglass_alpha > 0.0 and self.hg_sts_mode not in ("off", "subcycle"):
            r.append(f"hourglass superTimeStepping mode '{self.hg_sts_mode}'")
        return r

    def _wendland_host(self, r: float) -> float:
        h = self.h
        alpha = 7.0 / (math.pi * h * h) if self.dim_mode != 0 else 21.0 / (2.0 * math.pi * h ** 3)
        q = r / h
        return alpha * (1.0 - q) ** 4 * (4.0 * q + 1.0) if q < 1.0 else 0.0

    def _init_step(self):
        """The step's material table, constants, work arrays and kernels (after
        _init_state, which allocates the particle state)."""
        sd = self.scene_data
        dev = self.device
        N = self.num_particles
        if self.is_dsph:
            # DSPH: the settings that the Taichi solver applies only to a solid deck
            # (deck_keys.SOLID_ONLY, which the load-time check lets pass on such a deck) take
            # their off values whatever the deck says; the rest are set further down.
            self.hourglass_alpha = 0.0
            self.bulk_q = 0.0
            self.av_alpha = self.av_beta = 0.0
            self.erosion_mode = "off"
        n_mat = len(sd.materials)
        matc = np.zeros((n_mat, MATC_NCOL), dtype=np.float32)
        gk_cards = {}
        c_signal = 0.0
        rho0_max = 0.0
        # the signal speed and the density scale are taken over the materials that particles
        # use: a material that only a shell body refers to does not set the particles' step
        used_mats = set(int(k_) for k_ in np.unique(np.asarray(sd.mat_ids)))
        for k, m in enumerate(sd.materials):
            rho0 = float(m.density0)
            mg = None
            hjc = None
            if m.eos_type == mat.EOS_TAIT:
                c0e = float(m.eos_params[0])
                gam = float(m.eos_params[2]) if m.eos_params[2] > 0.0 else 7.0
                S = c0e * c0e * rho0 / gam
                K_eff = rho0 * c0e * c0e
            elif m.eos_type == mat.EOS_HJC:
                # EOS004 derive_hjc_eos, run on the material card itself
                hrow = [0.0] * 40
                K_h, k_fast, c0e = derive_hjc_eos(m.raw_cfg["eos"], rho0, m.name, hrow)
                hjc = (hrow, K_h, k_fast)
                S = 0.0
                gam = 1.0
                K_eff = k_fast
            elif m.eos_type == mat.EOS_JWL:
                # EOS002 derive_jwl_eos: K = 0, c_eos = c_p = D; the columns are filled below
                c0e = float(m.eos_params[17])
                S = 0.0
                gam = 1.0
                K_eff = 0.0
            elif m.eos_type == mat.EOS_MIE_GRUNEISEN:
                # EOS003 derive_mie_gruneisen_eos, from (c0, s, gamma0, P0)
                c0e = float(m.eos_params[0])
                s_h = float(m.eos_params[2])
                g0 = float(m.eos_params[3])
                P0 = float(m.eos_params[7])
                C1 = rho0 * c0e * c0e - 0.5 * g0 * P0
                mg = [P0, C1, (2.0 * s_h - 1.0) * C1, (s_h - 1.0) * (3.0 * s_h - 1.0) * C1, g0, g0]
                S = 0.0
                gam = 1.0
                K_eff = C1
            else:
                S = float(m.eos_params[3])
                gam = 1.0
                K_eff = S
                c0e = math.sqrt(S / rho0)
            G = float(m.G)
            cp = math.sqrt((K_eff + 4.0 / 3.0 * G) / rho0)
            if m.eos_type == mat.EOS_JWL:
                cp = c0e
            if k in used_mats:
                c_signal = max(c_signal, cp)
                rho0_max = max(rho0_max, rho0)
            pp = m.plasticity_params
            dp = m.damage_params
            row = matc[k]
            row[MATC_RHO0] = rho0
            row[MATC_S] = S
            row[MATC_GAMMA] = gam
            row[MATC_G] = G
            row[MATC_C0] = c0e
            row[MATC_CP] = cp
            row[MATC_CV] = m.cv
            row[MATC_T0] = float(pp[5]) if m.plasticity_type == mat.PLASTICITY_JOHNSON_COOK else 293.0
            row[MATC_E0] = float(m.eos_params[8]) if mg is not None else 0.0
            if m.eos_type == mat.EOS_JWL:
                # e_int starts at the products' e0 on the device (TODO item 1 of the general
                # path does not arise here)
                ecfg = (m.raw_cfg or {}).get("eos") or {}
                v_cj = float(m.eos_params[19])
                omega = float(m.eos_params[15])
                if not v_cj < 1.0:
                    raise ValueError(f"material {m.name!r}: cjDensity must exceed density0 (the "
                                     "Chapman-Jouguet state is a compressed state)")
                if not omega > 0.0:
                    raise ValueError(f"material {m.name!r}: the JWL omega must be positive")
                row[MATC_E0] = float(m.eos_params[16])
                row[MATC_JWL_A] = float(m.eos_params[11])
                row[MATC_JWL_B] = float(m.eos_params[12])
                row[MATC_JWL_R1] = float(m.eos_params[13])
                row[MATC_JWL_R2] = float(m.eos_params[14])
                row[MATC_JWL_OMEGA] = omega
                row[MATC_JWL_D] = float(m.eos_params[17])
                row[MATC_JWL_VCJ] = v_cj
                row[MATC_JWL_VMIN] = float(ecfg.get("vMin", 0.1))
            row[MATC_EKIND] = m.eos_type
            if mg is not None:
                row[MATC_MG_C0:MATC_MG_C0 + 6] = mg
                row[MATC_MG_LIN] = m.eos_params[9]
                row[MATC_MG_CREF] = c0e
            # materials.py sigma_y0: JC A, or the linear yield stress
            row[MATC_SY0] = pp[0] if m.plasticity_type != mat.PLASTICITY_NONE else 0.0
            if hjc is not None:
                hrow, K_h, _ = hjc
                for col, key in ((MATC_HJC_PC, _EHJC_PC), (MATC_HJC_MUC, _EHJC_MUC),
                                 (MATC_HJC_K, _EHJC_K), (MATC_HJC_KLOCK, _EHJC_KLOCK),
                                 (MATC_HJC_MUPL, _EHJC_MUPL), (MATC_HJC_MUL, _EHJC_MUL),
                                 (MATC_HJC_K1, _EHJC_K1), (MATC_HJC_K2, _EHJC_K2),
                                 (MATC_HJC_K3, _EHJC_K3), (MATC_HJC_K1MU, _EHJC_K1MU),
                                 (MATC_HJC_MUPB, _EHJC_MUPB), (MATC_HJC_T, _EHJC_T)):
                    row[col] = hrow[key]
                st = derive_hjc_strength(m.raw_cfg["strength"]["plasticity"])
                row[MATC_A] = st["A"]
                row[MATC_B] = st["B"]
                row[MATC_N] = st["N"]
                row[MATC_C] = st["C"]
                row[MATC_EPS0] = st["eps0_dot"]
                row[MATC_HJC_FC] = st["fc"]
                row[MATC_HJC_SMAX] = st["Smax"]
                row[MATC_SY0] = st["A"] * st["fc"]
                dcard = m.raw_cfg.get("damage") or {}
                dm_ = derive_hjc_damage(dcard)
                row[MATC_D1] = dm_["D1"]
                row[MATC_D2] = dm_["D2"]
                row[MATC_EFMIN] = dm_["EFMIN"]
                tcard = dcard.get("tension")
                if tcard:
                    gk = derive_grady_kipp(tcard, K_h, G, rho0, hrow[_EHJC_T])
                    row[MATC_GK_ON] = 1.0
                    row[MATC_GK_M] = gk["m"]
                    row[MATC_GK_E] = gk["E"]
                    row[MATC_GK_CG] = gk["c_g"]
                    row[MATC_GK_CAP] = 1.0 if gk["flawCap"] else 0.0
                    gk_cards[k] = gk
            if m.damage_type == mat.DAMAGE_COCKS_ASHBY:
                row[MATC_CA_C1:MATC_CA_FMAX + 1] = dp[11:21]
                row[MATC_CA_RATE] = dp[23]
                row[MATC_SPALL] = dp[22]
            row[MATC_DELTA] = self.delta_sph if m.delta is None else m.delta
            row[MATC_PKIND] = m.plasticity_type
            row[MATC_A] = pp[0]
            row[MATC_B] = pp[1]
            row[MATC_N] = pp[2]
            row[MATC_C] = pp[3]
            row[MATC_EPS0] = pp[4]
            row[MATC_TM] = pp[6]
            row[MATC_M] = pp[7]
            row[MATC_DKIND] = m.damage_type
            if m.damage_type == mat.DAMAGE_JOHNSON_COOK:
                row[MATC_D1:MATC_D5 + 1] = dp[0:5]
                row[MATC_EFMIN] = dp[6]
                row[MATC_UF] = dp[5]
        self.matc = wp.array(matc, dtype=float, device=dev)
        self.c_signal = c_signal
        self.rho_eps = 1.0e-3 * rho0_max
        self.has_damage = any(m.damage_type != mat.DAMAGE_NONE for m in sd.materials)
        self.thermal_on = any(m.cv > 0.0 for m in sd.materials)
        self.ale_history = self.pst_enabled and bool(sd.pst_ale_history)
        self.transport_e = self.ale_history
        self.pst_ale_diffusion = float(sd.pst_ale_diffusion)
        self.pst_ale_advection = {"neighbour": 0, "samematerial": 1, "ownshift": 2}[
            str(getattr(sd, "pst_ale_advection", "sameMaterial")).lower()]
        self.kernel_correction = bool(sd.kernel_correction)
        self.damping = float(sd.damping)
        self.hg_sts_refresh = bool(sd.hg_sts_refresh)
        self.pst_colle = sd.pst_mode == "colle"
        self.pst_ma_mode_i = {"local": 0, "fixed": 1, "global": 2}.get(sd.pst_ma_mode, 0)
        self.pst_ma_fixed = float(sd.pst_ma_fixed)
        self.pst_clamp_disp = sd.pst_clamp in ("displacement", "both")
        self.pst_clamp_vel = sd.pst_clamp in ("velocity", "both")
        self.pst_m_delta = float(sd.pst_m_delta)
        self.pst_surface_none = sd.pst_surface_shift == "none"
        self.delta_same_only = sd.delta_pairs == "samematerial"
        self.dt_pair_mode_i = {"off": 0, "samematerial": 1, "all": 2}.get(sd.dt_pair_mode, 1)
        if self.is_dsph:
            # DSPH: the pair estimate over every pair, and none of the solid-only settings
            self.dt_pair_mode_i = 2
            self.kernel_correction = False
            self.damping = 0.0
            self.delta_same_only = False
            self.has_damage = False
        # Morris factor 2 (d + 2) with d the dimension of the kernel: 8 in plane strain and in
        # axisymmetry, whose sums run over the meridional plane with the 2D kernel, 10 in 3D.
        # SOLID.compute_stress_accel_task on master uses 10 on every deck (ps.dim is 3 there);
        # the solid step did the same until 2026-10-18 (CODE_DESCRIPTION 6.5).
        self.morris_d = 10.0 if self.dim_mode == 0 else 8.0
        self.l_c = self.dx0
        # DSPHSolver.l_eig_tol_lam
        self.lam_tol = float((sd.raw_config.get("Shifting", {}) or {}).get("lEigTolLam", 0.02))
        self.corr_tol = 0.1          # SOLID.l_eig_tol (kernelCorrection)

        # hourglass constants: S = Sum_j W(r_j)/W(dx0) over the reference lattice
        self.hg_V0 = self.dx0 ** 2 if self.dim_mode != 0 else self.dx0 ** 3
        self.hg_w0 = self._wendland_host(self.dx0)
        reach = int(math.ceil(self.h / self.dx0))
        span = range(-reach, reach + 1)
        tot = 0.0
        for a_ in span:
            for b_ in span:
                for c_ in (span if self.dim_mode == 0 else (0,)):
                    rr = self.dx0 * math.sqrt(a_ * a_ + b_ * b_ + c_ * c_)
                    if rr > 0.0:
                        tot += self._wendland_host(rr)
        # W(dx0) is zero when h <= dx0 (sphere_water_impact_3d has h = dx0); the constant
        # is then undefined, and it is read only by the damper
        self.hg_S = tot / self.hg_w0 if self.hg_w0 > 0.0 else 0.0
        ratio = 1.0
        if self.dim_mode == 2 and (self.axi_conservative_x or self.axi_conservative_r):
            ratio = 1.0 + self.h / (2.0 * self.axi_r_min)
        self.hg_rate = self.hourglass_alpha * (c_signal / self.h) * self.hg_S * ratio
        self.hg_sts = self.hg_subcycle and self.hourglass_alpha > 0.0
        self.hg_sts_last = 1

        self.dt = self.cfl * self.h / c_signal
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            self.dt = min(self.dt, self.shell_mgr.compute_dt_shell(self.cfl))
        self.V_lo = wp.zeros(N, dtype=float, device=dev)
        self.dsig = wp.zeros(N, dtype=wp.mat33, device=dev)
        self.d_eps_rate = wp.zeros(N, dtype=float, device=dev)
        self.d_jcf = wp.zeros(N, dtype=wp.vec2, device=dev)
        self.de_int = wp.zeros(N, dtype=float, device=dev)
        self.ale_e_rate = wp.zeros(N, dtype=wp.vec2, device=dev)
        self.hg_yb = wp.zeros(N, dtype=wp.vec3, device=dev)
        # neighbour list: counts (entry N stays 0), their exclusive scan, the entries
        # memory order: re-sort every resort_every steps (0: never)
        # (not on tiny decks, where a per-material or per-constraint table could have
        # the particle count's length and nothing is gained)
        self.resort_every = 20 if N >= 4096 else 0
        # per-phase timing of _advance, off by default (_mark)
        self.phase_timing = None
        self._phase_marks = []
        self._sort_keys = None
        self.orig_id = wp.array(np.arange(N, dtype=np.int32), dtype=int, device=dev)
        # the Contact card (CODE_DESCRIPTION 6.8): a block's `body`, by default its objectId
        bodies = sd.body_ids if getattr(sd, "body_ids", None) is not None else sd.object_ids
        self.body_id = wp.array(np.asarray(bodies, dtype=np.int32), dtype=int, device=dev)
        self.contact_bodies = sd.contact_bodies == "frictionless"
        self.ncnt = wp.zeros(N + 1, dtype=int, device=dev)
        self.nstart = wp.zeros(N + 1, dtype=int, device=dev)
        self.nbr = wp.empty(1, dtype=int, device=dev)
        # image sweeps: bit 0 the y mirror (the axis, or a y symmetry plane), bit 1 z
        self.mmask = 1 if self.dim_mode == 2 else (int(bool(self.sym_y)) | (2 * int(bool(self.sym_z))))
        self.mg_on = any(m.eos_type == mat.EOS_MIE_GRUNEISEN for m in sd.materials)
        self.hjc_on = any(m.eos_type == mat.EOS_HJC for m in sd.materials)
        self.transport_hjc = self.hjc_on and self.ale_history
        self.mu_max = wp.zeros(N, dtype=float, device=dev)
        self.d_hjc = wp.zeros(N, dtype=wp.vec3, device=dev)
        self.gk_rs = 0.5 * self.dx0          # SOLID.gk_r_s = particle radius
        # SOLID._assign_flaws: one draw per Grady-Kipp material over its particles,
        # V = m / rho0, with DAM003.assign_flaws itself
        mat_np = np.asarray(sd.mat_ids)
        m_np = self.m.numpy().astype(np.float64)
        fe0 = np.zeros(N, np.float32)
        fe1 = np.zeros(N, np.float32)
        fn = np.zeros(N, np.float32)
        for k_, gk in gk_cards.items():
            sel = np.nonzero(mat_np == k_)[0]
            # rho0 unrounded, as materials.Material.rho0: the float32 table value moves
            # the draw's cumulative distribution in its last bits, and a few flaws land
            # on other particles
            e0_, e1_, n_ = assign_flaws(m_np[sel] / float(sd.materials[k_].density0), gk["k"],
                                        gk["m"], gk["seed"])
            fe0[sel] = e0_
            fe1[sel] = e1_
            fn[sel] = n_
        self.flaw_eps_min = wp.array(fe0, dtype=float, device=dev)
        self.gk_on = bool(gk_cards)
        self.flaw_eps_max = wp.array(fe1, dtype=float, device=dev)
        self.flaw_n = wp.array(fn, dtype=float, device=dev)
        self.damage_t.zero_()
        # the plasticity card's scatter (CODE_DESCRIPTION 6.6): a multiplier of the flow
        # stress per particle, drawn over each material's particles at their initial positions
        sys_ = np.ones(N, np.float32)
        x_np = np.asarray(sd.positions, dtype=np.float64)
        for k_, m_ in enumerate(sd.materials):
            card = ((m_.raw_cfg.get("strength") or {}).get("plasticity") or {}).get("scatter")
            if not card:
                continue
            if m_.plasticity_type not in (mat.PLASTICITY_LINEAR, mat.PLASTICITY_JOHNSON_COOK):
                raise ValueError(f"material {m_.name!r}: plasticity.scatter needs linear or "
                                 "Johnson-Cook plasticity")
            cv, ell, seed = parse_scatter(card)
            sel = np.nonzero(mat_np == k_)[0]
            sys_[sel] = flow_stress_multiplier(x_np[sel], cv, ell, seed,
                                               3 if self.dim_mode == 0 else 2)
        self.sy_scale = wp.array(sys_, dtype=float, device=dev)
        self.transport_por = (any(m.damage_type == mat.DAMAGE_COCKS_ASHBY for m in sd.materials)
                              and self.ale_history)
        self.d_por = wp.zeros(N, dtype=float, device=dev)
        self.q_visc = wp.zeros(N, dtype=float, device=dev)
        self.q_length = self.dx0 if sd.bulk_len == "dx0" else self.h
        self.q_l2 = self.bulk_q * self.q_length ** 2
        self.ale_e_cons = bool(sd.pst_ale_e_conservative)
        # the float64 counters are slotted (ACC_SLOTS per component); *_tot are totals
        self.ale_sums = wp.zeros(2 * ACC_SLOTS, dtype=wp.float64, device=dev)
        self.ale_sums_tot = wp.zeros(2, dtype=wp.float64, device=dev)
        self.dt_red = wp.zeros(1, dtype=float, device=dev)
        self.av_mu_max = wp.zeros(N, dtype=float, device=dev)
        self.av_on = self.av_alpha > 0.0 or self.av_beta > 0.0
        self.max_c_eff = wp.zeros(1, dtype=float, device=dev)
        # max |a|, and in entries 1 and 2 the flags of a non-finite particle (dt_reduce_kernel)
        self.max_accel = wp.zeros(3, dtype=float, device=dev)
        self.ke64 = wp.zeros(2 * ACC_SLOTS, dtype=wp.float64, device=dev)
        self.ke64_tot = wp.zeros(2, dtype=wp.float64, device=dev)
        self.he_acc = wp.zeros(1, dtype=wp.float64, device=dev)
        self.visc_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
        # the integrator's leftover, a budget term only (energy_terms)
        self.lw_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
        # the damper-kick cross term of the sub-stepped damper, part of LW (energy_terms)
        self.hgx_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
        # the internal energy split by the term that made it (ie_pair, ie_ale, ie_ale_adv,
        # ie_ale_diff, ie_ale_fix), the mirror and cross-material shares of the ALE
        # transport (ie_ale_mir, ie_ale_xmat), and the density diffusion's work (WD)
        self.ie_acc = wp.zeros(5 * ACC_SLOTS, dtype=wp.float64, device=dev)
        self.ale_split = wp.zeros(2 * ACC_SLOTS, dtype=wp.float64, device=dev)
        self.wd_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
        # Diffusion.workIntoIE true (the default since 2026-10-16): the delta-SPH diffusion
        # does not change e_int, as no force does work for the volume change it makes, and WD
        # is only reported.  false takes p dV out of e_int and banks it as WD, which moves
        # energy into or out of the particles (reports/diffusion_work_convention_2026-10-16.md);
        # it is kept to reproduce the runs of 2026-10-07 to 2026-10-16.
        diff_cfg = sd.raw_config.get("Diffusion", {}) or {}
        self.wd_out = not bool(diff_cfg.get("workIntoIE", True))
        # The JWL explosive and its programmed burn (SOLID: update_burn, _lighting_times,
        # clamp_dt_jwl; CODE_DESCRIPTION 6.4).  burn_f and t_light are per particle only when
        # a material is JWL; otherwise one-element placeholders that no kernel indexes.
        self.jwl_on = any(m.eos_type == mat.EOS_JWL for m in sd.materials)
        if self.jwl_on:
            bcard = sd.raw_config.get("Burn", {}) or {}
            self.burn_width = float(bcard.get("width", 1.5))
            b_len = str(bcard.get("lengthScale", "dx0")).lower()
            self.burn_len = self.burn_width * (self.dx0 if b_len == "dx0" else self.h)
            self.burn_volume = bool(bcard.get("volumeBurn", True))
            mat_np_ = np.asarray(sd.mat_ids)
            jwl = np.zeros(N, dtype=bool)
            d_np = np.ones(N, dtype=np.float64)
            for k_, m_ in enumerate(sd.materials):
                if m_.eos_type == mat.EOS_JWL:
                    here = mat_np_ == k_
                    d_np[here] = float(m_.eos_params[17])
                    jwl |= here
            # t_l = min over detonators of t_d + |x_0 - x_d| / D; a sentinel elsewhere
            t_np = np.full(N, 1.0e30, dtype=np.float32)
            if sd.detonators:
                x0_np = np.asarray(sd.positions, dtype=np.float64)[:, :3]
                best = np.full(N, np.inf)
                for det in sd.detonators:
                    pt = np.asarray(det["point"], dtype=np.float64)
                    td = float(det.get("time", 0.0) or 0.0)
                    best = np.minimum(best, td + np.linalg.norm(x0_np - pt, axis=1) / d_np)
                t_np[jwl] = best[jwl].astype(np.float32)
            self.t_light = wp.array(t_np, dtype=float, device=dev)
            self.burn_f = wp.zeros(N, dtype=float, device=dev)
            print(f"warp_sph: programmed burn, F1 = (t - t_l) D / ({self.burn_width:g} x {b_len} = "
                  f"{self.burn_len:.4g}), volume burn {'on' if self.burn_volume else 'off'}, "
                  f"{len(sd.detonators)} detonator(s), {int(jwl.sum())} explosive particles")
        else:
            self.t_light = wp.zeros(1, dtype=float, device=dev)
            self.burn_f = wp.zeros(1, dtype=float, device=dev)
        t0 = matc[np.asarray(sd.mat_ids), MATC_T0]
        self.temp = wp.array(t0.astype(np.float32), dtype=float, device=dev)
        # SOLID: e_int starts at the EOS reference energy e0
        e0 = matc[np.asarray(sd.mat_ids), MATC_E0]
        self.e_int.assign(e0.astype(np.float32))
        # boundary particles behind the mesh bodies with wallModel "particles" (mesh_boundary.py);
        # a deck without such a body never builds them, its kernels are compiled with BND = 0
        # and get arrays of length 1 that they never read
        self.bnd = None
        mgr = self.mesh_contact_mgr
        if mgr is not None and any(b.wall_model == "particles" for b in mgr.bodies):
            from .mesh_boundary import BoundaryParticles
            self.bnd = BoundaryParticles(mgr.bodies, self._lattice_origin(), self.dx0, self.h,
                                         self.dim_mode, self.mmask, dev)
            self.bnd_args = self.bnd.args()
        else:
            a = BndArgs()
            a.bstart = wp.zeros(1, dtype=int, device=dev)
            a.bnbr = wp.zeros(1, dtype=int, device=dev)
            a.xb = wp.zeros(1, dtype=wp.vec3, device=dev)
            a.Vb = wp.zeros(1, dtype=float, device=dev)
            a.vb = wp.zeros(1, dtype=wp.vec3, device=dev)
            a.sigb = wp.zeros(1, dtype=wp.mat33, device=dev)
            a.rhob = wp.zeros(1, dtype=float, device=dev)
            a.vwb = wp.zeros(1, dtype=wp.vec3, device=dev)
            a.grid = wp.uint64(0)
            a.fb = wp.zeros(1, dtype=wp.vec3, device=dev)
            self.bnd_args = a
        # the neighbour kernels, compiled with this deck's switches as constants
        self.sk = build_kernels(dict(
            DIM=self.dim_mode, MMASK=self.mmask, KC=int(self.kernel_correction),
            ALE=int(self.ale_history), ALEADV=int(self.pst_ale_advection),
            PST=int(self.pst_enabled),
            DSAME=int(self.delta_same_only), AXCX=int(self.axi_conservative_x),
            AXCR=int(self.axi_conservative_r),
            PALE=int(self.pst_enabled and self.pst_ale_momentum), AVON=int(self.av_on),
            VISC=int(self.viscosity > 0.0),
            HGI=int(self.hourglass_alpha > 0.0 and not self.hg_sts),
            PAIR=self.dt_pair_mode_i, COLLE=int(self.pst_colle), MAMODE=self.pst_ma_mode_i,
            CLD=int(self.pst_clamp_disp), CLV=int(self.pst_clamp_vel),
            SURFNONE=int(self.pst_surface_none),
            BGATE=int(self.contact_bodies), BND=int(self.bnd is not None)))
        print(f"warp_sph: Taichi-equivalent solid path; c_p = {c_signal:.6g}, "
              f"hourglass S = {self.hg_S:.4f}, rate = {self.hg_rate:.6g}, dt0 = {self.dt:.6g}")

    def _lattice_origin(self):
        """A site of the material's lattice: the corner of the deck's first block (its start
        plus translation, as the loader lays it), or the first particle."""
        cfg = getattr(self.scene_data, "raw_config", None) or {}
        blocks = cfg.get("FluidBlocks", []) + cfg.get("SolidBlocks", [])
        if blocks:
            b = blocks[0]
            return (np.asarray(b.get("start", [0.0, 0.0, 0.0]), dtype=np.float64)
                    + np.asarray(b.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64))
        return np.asarray(self.scene_data.positions[0], dtype=np.float64)

    def _particle_arrays(self):
        """Every per-particle device array of the solver, once each (by address)."""
        N = self.num_particles
        seen = {}
        for name, a in vars(self).items():
            if isinstance(a, wp.array) and a.ndim == 1 and a.shape[0] == N and a.ptr not in seen:
                seen[a.ptr] = (name, a)
        return list(seen.values())

    def _resort(self):
        """Reorder all particles by grid cell (cell width h, x fastest), so that the
        neighbours of a particle sit close to it in memory and their gathers hit the
        cache.  Every per-particle array moves; identity is kept by x0 and `orig_id`."""
        N = self.num_particles
        dev = self.device
        x = self.x.numpy()
        lo = x.min(axis=0)
        ext = x.max(axis=0) - lo
        # at most 1024 cells per axis, so that the key fits an int32
        cell = max(self.h, float(ext.max()) / 1023.0)
        n = [max(1, int(e / cell) + 1) for e in ext]
        if self._sort_keys is None:
            self._sort_keys = wp.empty(2 * N, dtype=int, device=dev)
            self._sort_vals = wp.empty(2 * N, dtype=int, device=dev)
        wp.launch(cell_key_kernel, dim=N, device=dev,
                  inputs=[self.x, wp.vec3(*lo), 1.0 / cell, n[0], n[1], n[2],
                          self._sort_keys, self._sort_vals])
        wp.utils.radix_sort_pairs(self._sort_keys, self._sort_vals, N)
        perm = self._sort_vals[:N]
        tmp = {}
        for _, a in self._particle_arrays():
            t = tmp.get(a.dtype)
            if t is None:
                t = tmp[a.dtype] = wp.empty(N, dtype=a.dtype, device=dev)
            wp.launch(gather_kernel(a.dtype), dim=N, device=dev, inputs=[a, perm, t])
            wp.copy(a, t)

    def _mark(self, name):
        """Phase timing of _advance (off unless self.phase_timing is a dict): record a CUDA
        event at the start of phase `name`; name None closes the step, and the time between
        consecutive events is added to phase_timing[phase] in ms.  Events only, so the step
        is not synchronised more often than it already is (it reads the timestep reductions
        back to the host)."""
        if self.phase_timing is None:
            return
        ev = wp.Event(device=self.device, enable_timing=True)
        wp.record_event(ev)
        self._phase_marks.append((name, ev))
        if name is None:
            wp.synchronize_event(ev)
            marks = self._phase_marks
            for (n0, e0), (_, e1) in zip(marks[:-1], marks[1:]):
                self.phase_timing[n0] = self.phase_timing.get(n0, 0.0) + wp.get_event_elapsed_time(e0, e1)
            self.phase_steps = getattr(self, "phase_steps", 0) + 1
            self._phase_marks = []

    def _advance(self):
        """One time step: SOLID.HypoElasticSolver.substep + SPHBase.step, kernel for kernel."""
        N = self.num_particles
        dev = self.device
        g = self.grid.id
        h = self.h
        dm = self.dim_mode
        mm = self.mmask
        rmin = self.axi_r_min
        dt_old = self.dt
        launch = wp.launch
        sk = self.sk

        self._mark("re-sort by cell")
        if self.resort_every > 0 and self.step_count % self.resort_every == 0:
            self._resort()
        self._mark("hash grid build")
        self.grid.build(points=self.x, radius=h)
        self._mark("neighbour list")
        # every neighbour pass before the drift reads this list, built once per step
        launch(sk.nbr_count_kernel, dim=N, device=dev, inputs=[g, self.x, h, mm, self.ncnt])
        wp.utils.array_scan(self.ncnt, self.nstart, inclusive=False)
        n_nbr = int(self.nstart[N:].numpy()[0])
        if n_nbr > self.nbr.shape[0]:
            self.nbr = wp.empty(int(1.25 * n_nbr) + 1024, dtype=int, device=dev)
        launch(sk.nbr_fill_kernel, dim=N, device=dev,
               inputs=[g, self.x, h, mm, self.nstart, self.nbr])
        if self.bnd is not None:
            # the boundary neighbours of each particle, and the boundary particles' fields
            # from the material's: their velocity is read by the velocity gradient and the
            # continuity equation below, their stress again after the pressure
            self.bnd.build_lists(self.x)
            self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc,
                                 self.damage_t, self.mat_ids, self.matc, self.gravity, rmin)
            self.bnd_args = self.bnd.args()
        ba = self.bnd_args

        self._mark("velocity gradient and lambda")
        launch(sk.grad_v_lam_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, h, dm, mm, rmin,
                       int(self.kernel_correction), self.corr_tol, self.grad_v, self.lam_tol,
                       self.lam, self.L, ba])
        launch(sk.lam_grad_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.V, self.lam, self.L, h, dm, mm, rmin, self.lam_grad])
        self.ale_sums.zero_()
        self._mark("stress rate and update")
        launch(sk.stress_rate_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.V, self.m, self.grad_v, self.s, self.eps_p, self.omega,
                       self.damage, self.pst_shift, self.mat_ids, self.matc, dt_old, h, dm, mm, rmin,
                       int(self.ale_history), self.porosity, self.mu_max, self.damage_t, self.dsig,
                       self.d_eps_rate, self.d_jcf, self.d_por, self.d_hjc, self.e_int,
                       self.dx0, self.pst_ale_diffusion, self.ale_e_rate, self.ale_sums,
                       self.ale_split])
        if self.ale_e_cons:
            launch(acc_reduce_kernel, dim=2, device=dev, inputs=[self.ale_sums, self.ale_sums_tot])
        launch(stress_update_kernel, dim=N, device=dev,
               inputs=[self.dsig, self.d_eps_rate, self.d_jcf, self.temp, self.mat_ids, self.matc,
                       self.sy_scale, dt_old, int(self.ale_history), int(self.has_damage), int(self.transport_por),
                       self.d_por, self.porosity, int(self.transport_hjc), self.d_hjc, self.mu_max,
                       self.damage_t, self.p, self.grad_v, self.s, self.eps_p,
                       self.omega, self.damage, self.d_eps_prod, self.von_mises])
        self._mark("internal energy and energy counters")
        launch(_ie_split_kernel, dim=N, device=dev,
               inputs=[self.de_int, self.ale_e_rate, self.m, dt_old, int(self.transport_e),
                       int(self.ale_e_cons), self.ale_sums_tot, self.ie_acc])
        launch(internal_energy_kernel, dim=N, device=dev,
               inputs=[self.de_int, self.ale_e_rate, dt_old, int(self.transport_e),
                       int(self.ale_e_cons), self.ale_sums_tot, self.e_int])
        # Banked where Taichi banks it, beside the energy update: `a` still holds the
        # acceleration the last drift used and dt_old the step it was used over.
        launch(_leftover_kernel, dim=N, device=dev,
               inputs=[self.m, self.a, self.gravity, dt_old, self.lw_acc])
        if self.thermal_on:
            launch(temperature_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.matc,
                           int(self.allow_negative_pressure), self.temp])
        self._mark("volume, pressure and damage")
        launch(sk.depsvol_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.pst_shift, self.mat_ids, self.matc,
                       dt_old, h, dm, mm, rmin, int(self.pst_enabled), int(self.delta_same_only),
                       self.damage_t, self.p, self.divergence, self.wd_acc,
                       int(self.wd_out), self.e_int, ba])
        launch(volume_update_kernel, dim=N, device=dev,
               inputs=[self.divergence, dt_old, self.V, self.V_lo])
        if self.erosion_mode == "cap":
            # SOLID.apply_erosion, before the EOS reads V
            launch(erosion_cap_kernel, dim=N, device=dev,
                   inputs=[self.m, self.mat_ids, self.matc, self.erosion_min_v,
                           self.erosion_max_v, self.V])
        if self.jwl_on:
            # SOLID.update_burn at the step's start time, in float32 as Taichi's sim_time
            launch(burn_kernel, dim=N, device=dev,
                   inputs=[float(np.float32(self.time)), self.m, self.V, self.mat_ids, self.matc,
                           self.t_light, self.burn_len, int(self.burn_volume), self.burn_f])
        launch(pressure_damage_kernel, dim=N, device=dev,
               inputs=[self.V, self.m, self.s, self.d_eps_prod, self.temp, self.mat_ids, self.matc,
                       dt_old, self.l_c, int(self.allow_negative_pressure), int(self.has_damage),
                       self.e_int, self.grad_v, self.q_l2, self.porosity, self.sigma_h_peak,
                       self.mu_max, self.damage_t, self.flaw_eps_min, self.flaw_eps_max, self.flaw_n,
                       self.gk_rs, self.omega, self.damage, self.p, self.q_visc, self.de_int, self.de_visc,
                       self.burn_f])
        if self.bnd is not None:
            # the boundary particles' stress and density from the material's new pressure
            self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc,
                                 self.damage_t, self.mat_ids, self.matc, self.gravity, rmin)
            self.bnd.fb.zero_()
        hg_inline = self.hourglass_alpha if (self.hourglass_alpha > 0.0 and not self.hg_sts) else 0.0
        self._mark("forces")
        launch(sk.forces_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc, self.pst_shift,
                       self.grad_v, self.damage, self.damage_t, self.mat_ids, self.body_id,
                       self.matc, self.gravity,
                       dt_old, h,
                       dm, mm, rmin, int(self.axi_conservative_x), int(self.axi_conservative_r),
                       self.viscosity, self.morris_d, self.av_alpha, self.av_beta, self.av_eps,
                       int(self.pst_enabled and self.pst_ale_momentum), hg_inline, self.hg_V0,
                       self.hg_w0, self.damping, self.a, self.de_int, self.de_visc,
                       self.av_mu_max, ba])
        if self.viscosity > 0.0 or self.av_on:
            # The viscous work, banked with the step's dt; a budget term only, nothing
            # reads it back.  (Taichi banks the same sum one step later, with the same dt.)
            launch(_bank_kernel, dim=N, device=dev, inputs=[self.m, self.de_visc, dt_old, self.visc_acc])

        self._mark("timestep")
        # compute_adaptive_dt
        self.max_c_sq.fill_(self.c_signal * self.c_signal)
        self.max_accel.fill_(1.0e-10)
        launch(sk.dt_reduce_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.p, self.a,
                       self.mat_ids, h, dm, mm, self.c_signal, self.rho_eps, self.dt_pair_mode_i,
                       self.max_c_sq, self.max_accel])
        acc_red = self.max_accel.numpy()
        if acc_red[1] > 0.5 or acc_red[2] > 0.5:
            # a particle with a non-finite position, velocity or acceleration: stop rather
            # than carry it (the fluid step quarantined such particles; decided 2026-10-12).
            # Name one whose position or velocity is bad if there is one, since a bad
            # acceleration is what its neighbours then get.
            k_ = int(acc_red[1] if acc_red[1] > 0.5 else acc_red[2]) - 1
            raise NonFiniteStateError(
                f"step {self.step_count}, t = {self.time:.6g}: particle {int(self.orig_id.numpy()[k_])} "
                f"(scene order) has a non-finite position, velocity or acceleration; x = "
                f"{self.x.numpy()[k_]}, v = {self.v.numpy()[k_]}, a = {self.a.numpy()[k_]}")
        c_max = math.sqrt(float(self.max_c_sq.numpy()[0]))
        a_max = float(acc_red[0])
        dt = min(self.cfl * h / c_max, self.cfl * math.sqrt(h / a_max))
        # Taichi holds dt in a float32 field
        dt = float(np.float32(dt))
        # the acoustic (Courant) limit alone, for the status line: CFL h / c over the
        # largest signal speed, the EOS and viscosity clamps below included
        dt_cfl = self.cfl * h / c_max
        if self.jwl_on:
            # SOLID.clamp_dt_jwl, the first of the clamps
            self.dt_red.zero_()
            launch(jwl_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.matc, self.dt_red])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * h / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * h / math.sqrt(c_sq))
        if self.mg_on:
            # SOLID.clamp_dt_mie_gruneisen
            self.dt_red.zero_()
            launch(mg_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.matc, self.dt_red])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * h / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * h / math.sqrt(c_sq))
        if self.hjc_on:
            # SOLID.clamp_dt_hjc
            self.dt_red.zero_()
            launch(hjc_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.mu_max, self.mat_ids, self.matc, self.dt_red])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * h / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * h / math.sqrt(c_sq))
        if self.bulk_q > 0.0:
            # SOLID.clamp_dt_bulk_viscosity
            self.dt_red.zero_()
            launch(bulk_dt_kernel, dim=N, device=dev,
                   inputs=[self.grad_v, self.mat_ids, self.matc, self.bulk_q, self.q_length,
                           self.dt_red])
            c_eff = float(self.dt_red.numpy()[0])
            if c_eff > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * h / c_eff)))))
                dt_cfl = min(dt_cfl, self.cfl * h / c_eff)
        if self.av_on:
            # SOLID.clamp_dt_monaghan
            self.max_c_eff.zero_()
            launch(_monaghan_c_eff_kernel, dim=N, device=dev,
                   inputs=[self.av_mu_max, self.mat_ids, self.matc, self.av_alpha, self.av_beta,
                           self.max_c_eff])
            c_eff = float(self.max_c_eff.numpy()[0])
            if c_eff > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * h / c_eff)))))
                dt_cfl = min(dt_cfl, self.cfl * h / c_eff)
        if self.hourglass_alpha > 0.0 and self.hg_rate > 0.0:
            if self.hg_sts:
                want = self.hg_rate * dt
                s_st = self.hg_sts_stages if self.hg_sts_stages > 0 else max(1, int(math.ceil(want / 1.6)))
                s_st = min(s_st, 32)
                cap = s_st * 1.6 / self.hg_rate
                dt = min(dt, cap)
                self.hg_sts_last = s_st
                self.hg_current_stages = s_st
            else:
                dt = min(dt, 1.6 / self.hg_rate)
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            # the shells' explicit limit
            dt = min(dt, self.shell_mgr.compute_dt_shell(self.cfl))
        # Taichi holds dt in a float32 field
        dt = float(np.float32(dt))
        self.dt = dt
        self.dt_cfl = dt_cfl
        self._mark("rigid and shell bodies")
        # Mesh and shell bodies (CODE_DESCRIPTION 4.6): after the timestep and before the
        # kick, each adding its forces to `a`.  The contact stiffness is rho0 c0^2 A / r0
        # with the scene's rho0 and c0.
        if self.mesh_contact_mgr is not None and self.mesh_contact_mgr.has_bodies:
            if self.bnd is not None:
                # the force pass's reaction on the bodies with boundary particles, which
                # evaluate_contact then integrates as it integrates the penalty reaction
                self.bnd.reaction()
            self.mesh_contact_mgr.evaluate_contact(
                self.x, self.v, self.m, self.a, dt, self.dx0, h,
                self.rho0, self.c0, dm, np.asarray(self.scene_data.gravity, dtype=np.float32)
            )
            if self.bnd is not None:
                # the boundary particles follow their moved bodies, for the next step's lists
                self.bnd.move(dt)
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            self.shell_mgr.evaluate_internal_forces(dt)
            self.shell_mgr.evaluate_fsi(
                particle_x=self.x, particle_v=self.v, particle_m=self.m, particle_a=self.a,
                dt=dt, dx0=self.dx0, rho0=self.rho0, c0=self.c0, dim_mode=dm,
                particle_u=self.u)
            self.shell_mgr.evaluate_wall_contact(dt)
        self._mark("integration and hourglass damper")
        if self.hg_sts:
            launch(kick_kernel, dim=N, device=dev, inputs=[0.5 * dt, self.a, self.v])
            if self.hg_sts_refresh:
                if self.bnd is not None:
                    # the boundary velocity from the kicked velocity
                    self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p,
                                         self.q_visc, self.damage_t, self.mat_ids, self.matc,
                                         self.gravity, rmin)
                launch(sk.grad_v_kernel, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.x, self.v, self.V, h, dm, mm, rmin, int(self.kernel_correction),
                               self.corr_tol, self.grad_v, self.lam_tol, self.lam, self.L, ba])
            self.ke64.zero_()
            launch(ke_kernel, dim=N, device=dev, inputs=[self.m, self.v, self.ke64])
            wp.copy(self.hg_yb, self.v)
            sub = dt / self.hg_sts_last
            for _ in range(self.hg_sts_last):
                launch(sk.hg_accel_kernel, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.x, self.hg_yb, self.V, self.m, self.grad_v, self.damage,
                               self.mat_ids, self.body_id, self.matc,
                               self.hourglass_alpha, h, self.hg_V0,
                               self.hg_w0, dm, mm, rmin, int(self.axi_conservative_x),
                               int(self.axi_conservative_r), self.hg_a])
                launch(sts_stage_kernel, dim=N, device=dev, inputs=[self.hg_yb, self.hg_a, sub])
            # self.v still holds the velocity before the damper, hg_yb the one after it
            launch(_hg_cross_kernel, dim=N, device=dev,
                   inputs=[self.m, self.a, self.v, self.hg_yb, 0.5 * dt, self.hgx_acc])
            wp.copy(self.v, self.hg_yb)
            launch(_ke_post_kernel, dim=N, device=dev, inputs=[self.m, self.v, self.ke64])
            launch(acc_reduce_kernel, dim=2, device=dev, inputs=[self.ke64, self.ke64_tot])
            launch(_he_bank_kernel, dim=1, device=dev, inputs=[self.ke64_tot, self.he_acc])
            launch(kick_kernel, dim=N, device=dev, inputs=[0.5 * dt, self.a, self.v])
            launch(drift_kernel, dim=N, device=dev, inputs=[dt, self.v, self.u, self.x0, self.x])
        else:
            launch(advect_kernel, dim=N, device=dev,
                   inputs=[dt, self.a, self.v, self.u, self.x0, self.x])
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            # the shell nodes advance after the particles' drift
            self.shell_mgr.integrate(dt, np.asarray(self.scene_data.gravity, dtype=np.float32))

        self._mark("constraints, shift and axis")
        if self.constraint_count > 0:
            self.constraint_forces.zero_()
            r_time = max(self.ramp_time, 1.0e-6)
            s_raw = min(max(self.time / r_time, 0.0), 1.0)
            self.load_s.val = s_raw * s_raw * (3.0 - 2.0 * s_raw)
            launch(apply_displacement_constraints_kernel, dim=N, device=dev,
                   inputs=[self.time, self.ramp_time, self.bc_flag, self.bc_id, self.bc_disp,
                           self.m, self.dim_mode, self.constraint_forces, self.constraint_disps,
                           self.u, self.x0, self.x, self.v, self.a, self.bc_work, self.dt])

        if self.pst_enabled:
            v_glob = 0.0
            if self.pst_ma_mode_i == 2:
                v_glob = float(np.max(np.linalg.norm(self.v.numpy(), axis=1)))
            hold = self.bc_flag
            mgr = self.mesh_contact_mgr
            if mgr is not None and mgr.blocks_shift and mgr.contact_flag is not None:
                # particles in contact with a body of shiftInContact false (CODE_DESCRIPTION 4.6)
                if getattr(self, "shift_hold", None) is None or self.shift_hold.shape[0] != N:
                    self.shift_hold = wp.zeros(N, dtype=int, device=dev)
                launch(or_flag_kernel, dim=N, device=dev,
                       inputs=[self.bc_flag, mgr.contact_flag, self.shift_hold])
                hold = self.shift_hold
            launch(sk.pst_kernel, dim=N, device=dev,
                   inputs=[g, self.x, self.v, self.V, self.m, self.lam, self.lam_grad, hold,
                           self.mat_ids, self.matc, dt, h, self.dx0, self.cfl, dm, mm, rmin,
                           int(self.pst_colle), self.pst_ma_mode_i, self.pst_ma_fixed, v_glob,
                           self.pst_r, float(self.pst_n), int(self.pst_clamp_disp),
                           int(self.pst_clamp_vel), self.pst_m_delta, self.pst_max_shift,
                           self.pst_lambda_lo, self.pst_lambda_hi, int(self.pst_surface_none),
                           self.pst_shift, ba])
            launch(displace_kernel, dim=N, device=dev,
                   inputs=[self.pst_shift, self.u, self.x0, self.x])

        launch(axis_constraint_kernel, dim=N, device=dev,
               inputs=[dm, mm, self.x0, self.u, self.x, self.v, self.a, self.s])
        if self.bnd is not None:
            # particles that have crossed a surface with boundary particles (plan 3.6)
            self.bnd.count_crossings(self.x, self.m)

        self._mark(None)
        self.time += dt
        self.step_count += 1
