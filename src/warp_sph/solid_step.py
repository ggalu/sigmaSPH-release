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
    With a per-particle h (only the list implements it so far, and only under
    neighbour_list_only) the pair is |x_i - M x_j| < (h_i + h_j)/2, found with one hash
    grid per level of h (_init_state, _build_neighbour_list, CODE_DESCRIPTION §4.3).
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
from .constitutive import registry as cregistry
from .random_field import (failure_strain_multiplier, flow_stress_multiplier,
                           parse_failure_scatter, parse_scatter)
from .material_cards import (derive_hjc_eos, _EHJC_PC, _EHJC_MUC, _EHJC_K,
                             _EHJC_KLOCK, _EHJC_MUPL, _EHJC_MUL, _EHJC_K1, _EHJC_K2,
                             _EHJC_K3, _EHJC_K1MU, _EHJC_MUPB, _EHJC_T,
                             derive_hjc_strength, derive_hjc_damage, derive_zerilli_armstrong,
                             derive_grady_kipp, assign_flaws, assign_flaws_grid)
from .kernel_math import (
    wendland_c2_2d,
    wendland_c2_grad_2d,
    wendland_c2_3d,
    wendland_c2_grad_3d,
    spd_inverse_2x2,
    rpic_correct_2d,
    rpic_correct_3d,
    rpic_correct_guarded_2d,
    rpic_correct_guarded_3d,
    rpic_beta_2d,
    rpic_beta_3d,
    rpic_spin_3d,
    _rpic_blend,
    rpic_skew_stress,
    congruence_correct_2d,
    congruence_correct_3d,
    congruence_stress_inc,
    contractive_corotational_correct_2d,
    contractive_corotational_correct_3d,
    correction_diag,
    vec8,
)
from .constitutive.common import *  # noqa: F401,F403  (CM_*, MSP_*, the model column constants)
from .constitutive.common import (
    erf_approx,
    eye33,
    frob2,
    zero33,
)
from .constitutive.damage import (
    chu_needleman,
    cocks_ashby_growth,
    cocks_ashby_rate_m,
    dev_transmitted,
    gk_active_flaws,
    gk_damage_step,
    hjc_damage_increment,
    jc_damage_step,
    ortho_damage_step,
)
from .constitutive.elastic import (
    ortho_deviatoric_rate,
    ortho_elastic_energy,
    ortho_sound_speed,
    rodrigues_rotate,
)
from .constitutive.eos import (
    hjc_envelope,
    hjc_plastic_vol_strain,
    hjc_pressure,
    hjc_tangent_bulk,
    hjc_unload_modulus,
    jwl_pressure,
    jwl_sound_speed_sq,
    ldf_cold_energy,
    ldf_sound_speed_sq,
    mg_pressure,
    mg_sound_speed_sq,
)
from .constitutive.plasticity import (
    _jc_residual,
    hjc_yield_stress,
    j2_radial_return,
    jc_radial_return,
)
from .constitutive import (
    HSV_P_C,
    load_mat33,
    store_mat33,
    load_vec8,
    store_vec8,
    uelas_rate_isotropic,
    uelas_rate_orthotropic,
    ueos_linear_tait,
    ueos_bulk_csq_linear_tait,
    ueos_mie_gruneisen,
    ueos_bulk_csq_mie_gruneisen,
    ueos_hjc,
    ueos_bulk_csq_hjc,
    ueos_jwl,
    ueos_bulk_csq_jwl,
    ueos_low_density_foam,
    ueos_bulk_csq_low_density_foam,
    ueos_foam_plasticity,
    ueos_bulk_csq_foam_plasticity,
    ustrength_elastic,
    ustrength_linear,
    ustrength_johnson_cook,
    ustrength_hjc,
    ustrength_zerilli_armstrong,
    ustrength_low_density_foam,
    ustrength_foam_plasticity,
    udamage_source,
    udamage_none,
    udamage_threshold,
    udamage_johnson_cook,
    udamage_cocks_ashby,
    udamage_hjc,
    udamage_orthotropic,
    udamage_cockcroft_latham,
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
DMG_THRESHOLD = wp.constant(5) # Threshold / Spall damage (DAM005)
DMG_ORTHOTROPIC = wp.constant(6) # Orthotropic directional damage (Stage 2)
DMG_CL = wp.constant(7)        # Cockcroft-Latham ductile fracture (DAM007)
PLAST_HJC = wp.constant(3)
PLAST_ZA = wp.constant(4)      # Zerilli-Armstrong, warp_sph.materials.PLASTICITY_ZERILLI_ARMSTRONG
PLAST_LDF = wp.constant(5)     # low density foam strength, warp_sph.materials.PLASTICITY_LDF
PLAST_FP = wp.constant(6)      # foam plasticity strength, warp_sph.materials.PLASTICITY_FOAM_PLASTICITY
EOS_HJC = wp.constant(3)       # Holmquist-Johnson-Cook, warp_sph.materials.EOS_HJC
EOS_MG = wp.constant(2)        # polynomial Mie-Grueneisen, warp_sph.materials.EOS_MIE_GRUNEISEN
EOS_JWL = wp.constant(4)       # Jones-Wilkins-Lee, warp_sph.materials.EOS_JWL
EOS_LDF = wp.constant(5)       # low density foam EOS, warp_sph.materials.EOS_LDF
EOS_FP = wp.constant(6)        # foam plasticity EOS, warp_sph.materials.EOS_FOAM_PLASTICITY

# The material table cm and mat_solver_params: constitutive/common.py (CM_*, MSP_*, the
# model prefixes) and constitutive/registry.py (HEADER, material_table)

vec8 = wp.types.vector(length=8, dtype=wp.float32)


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
# The float64 energy counters are slotted: component c of a counter is spread over
# ACC_SLOTS addresses, and particle i adds to slot i mod ACC_SLOTS.  A single address that
# every particle adds to serialises the atomics, which on 10 M particles took 85% of the
# step (2026-10-12, reports/one_step_architecture_2026-10.md (Part II)).  The host sums the slots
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
def vr_keep(i: int, j: int, V: wp.array(dtype=float), mat_id: wp.array(dtype=int), R: float) -> int:
    """0 for a pair of two materials whose volumes differ by more than the ratio R
    (Contact.maxVolumeRatio, CODE_DESCRIPTION 6.8), which the neighbour list leaves out;
    R = 0 keeps every pair."""
    if R > 0.0:
        if mat_id[i] != mat_id[j]:
            if wp.max(V[i], V[j]) > R * wp.min(V[i], V[j]):
                return 0
    return 1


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
# One entry per pair (j, image) with |x_i - M x_j| < h_ij = (h_i + h_j)/2, in the order in
# which the hash grids return them: the direct neighbours first, then the images 1, 2, 3, and
# within each the grid levels in increasing h.  An entry is j | (image << NB_SHIFT), so that a
# particle count up to 2^29 fits in an int32.
NB_SHIFT = wp.constant(29)
NB_MASK = wp.constant((1 << 29) - 1)

# The entry array is 2-D: rows of NB_ROW entries, indexed through nbr_at/nbr_put by the
# absolute (int64) position in the list.  Warp caps a 1-D array at 2^31-1 elements but only
# checks shape dimension by dimension, and its int32 stride field caps a row at 2^28 int32
# entries; rows of 2^20 (4 MiB) keep the decode a shift and a mask, cost no read bandwidth
# (measured equal to flat access on the L40, 2026-11-12), and hold 2^51 entries — beyond the
# 2^29 particles the packed entry encodes, so the memory a deck needs is the only limit left.
NB_ROW_SHIFT = 20
NB_ROW = 1 << NB_ROW_SHIFT


@wp.func
def nbr_at(nbr: wp.array2d(dtype=int), k: wp.int64) -> int:
    """The entry at the absolute index k."""
    return nbr[k >> wp.int64(NB_ROW_SHIFT), k & wp.int64(NB_ROW - 1)]


@wp.func
def nbr_put(nbr: wp.array2d(dtype=int), k: wp.int64, v: int):
    """Set the entry at the absolute index k."""
    nbr[k >> wp.int64(NB_ROW_SHIFT), k & wp.int64(NB_ROW - 1)] = v


@wp.struct
class BndArgs:
    """The boundary particles as the neighbour passes read them (mesh_boundary.py, stage 3 of
    reports/mesh_boundary_investigations_2026-10.md (Part I)): the material's list of boundary neighbours
    (bstart, bnbr, encoded as the material's list), their positions, weights, extrapolated
    velocity, stress and density, their wall velocity, and their hash grid; and fb, the force
    the material exerts on each boundary particle, which the force pass sums and
    BoundaryParticles.reaction passes on to its body (stage 4).  A deck without boundary
    particles passes arrays of length 1 (bnbr of shape 1×1) that the kernels, compiled with
    BND = 0, never read."""
    bstart: wp.array(dtype=wp.int64)
    bnbr: wp.array2d(dtype=int)
    xb: wp.array(dtype=wp.vec3)
    Vb: wp.array(dtype=float)
    vb: wp.array(dtype=wp.vec3)
    sigb: wp.array(dtype=wp.mat33)
    rhob: wp.array(dtype=float)
    vwb: wp.array(dtype=wp.vec3)
    grid: wp.uint64
    fb: wp.array(dtype=wp.vec3)


@wp.func
def level_reached(qp: wp.vec3, r: float, lo: wp.vec3, hi: wp.vec3) -> int:
    """Whether the box qp +- r meets the box [lo, hi] of a level's particles."""
    res = int(1)
    for d in range(3):
        if qp[d] + r < lo[d] or qp[d] - r > hi[d]:
            res = 0
    return res


@wp.kernel
def level_bounds_kernel(x: wp.array(dtype=wp.vec3), lev_p: wp.array(dtype=int), n: int,
                        chunk: int, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    """The bounding box of each level's particles: each thread walks `chunk` consecutive
    particles, which the level order keeps on few levels, and adds one atomic min and max per
    level it meets, so that the atomics do not contend."""
    t = wp.tid()
    i0 = t * chunk
    i1 = wp.min(n, i0 + chunk)
    if i0 < i1:
        cur = lev_p[i0]
        a = x[i0]
        b = x[i0]
        for i in range(i0 + 1, i1):
            L = lev_p[i]
            p = x[i]
            if L != cur:
                wp.atomic_min(lo, cur, a)
                wp.atomic_max(hi, cur, b)
                cur = L
                a = p
                b = p
            else:
                a = wp.min(a, p)
                b = wp.max(b, p)
        wp.atomic_min(lo, cur, a)
        wp.atomic_max(hi, cur, b)


@wp.kernel
def bounds_kernel(x: wp.array(dtype=wp.vec3), n: int, chunk: int,
                  lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    """The bounding box of all particles into lo[0], hi[0]: each thread walks `chunk`
    consecutive particles and adds one atomic min and max."""
    t = wp.tid()
    i0 = t * chunk
    i1 = wp.min(n, i0 + chunk)
    if i0 < i1:
        a = x[i0]
        b = x[i0]
        for i in range(i0 + 1, i1):
            p = x[i]
            a = wp.min(a, p)
            b = wp.max(b, p)
        wp.atomic_min(lo, 0, a)
        wp.atomic_max(hi, 0, b)


def _make_nbr_count_kernel(C):
    MMASK = C["MMASK"]
    NLEV = C.get("NLEV", 1)
    VARH = C.get("VARH", 0)
    XVR = float(C.get("XVR", 0.0))

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def nbr_count_kernel(
        grids: wp.array(dtype=wp.uint64),
        lev_off: wp.array(dtype=int),
        lev_h: wp.array(dtype=float),
        lev_lo: wp.array(dtype=wp.vec3),
        lev_hi: wp.array(dtype=wp.vec3),
        x: wp.array(dtype=wp.vec3),
        h_p: wp.array(dtype=float),
        V: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        h_max: float,
        mmask: int,
        cnt: wp.array(dtype=wp.int64),
    ):
        """Number of neighbour-list entries of each particle.  With VARH, level L holds
        the particles lev_off[L] .. lev_off[L+1]-1, whose largest h is lev_h[L], and its grid
        is queried with the largest h_ij a pair with one of them can have, (h_i + lev_h[L])/2."""
        i = wp.tid()
        xi = x[i]
        hi = float(0.0)
        if wp.static(VARH != 0):
            hi = h_p[i]
        c = int(0)
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if wp.static(VARH == 0):
                # one h for every particle (h_max): one grid, one radius, no h_p to read
                if mir >= 1:
                    do_loop = mir_on(xi, mir, MMASK, h_max)
                    qp = mir_c(xi, mir)
                if do_loop != 0:
                    q = wp.hash_grid_query(grids[0], qp, h_max)
                    j = int(0)
                    while wp.hash_grid_query_next(q, j):
                        if j != i or mir >= 1:
                            if wp.length(xi - mir_c(x[j], mir)) < h_max:
                                if vr_keep(i, j, V, mat_id, XVR) != 0:
                                    c += 1
            else:
                if mir >= 1:
                    do_loop = mir_on(xi, mir, MMASK, 0.5 * (hi + h_max))
                    qp = mir_c(xi, mir)
                if do_loop != 0:
                    for lev in range(NLEV):
                        off = lev_off[lev]
                        rq = 0.5 * (hi + lev_h[lev])
                        if level_reached(qp, 1.001 * rq, lev_lo[lev], lev_hi[lev]) != 0:
                            q = wp.hash_grid_query(grids[lev], qp, rq)
                            k = int(0)
                            while wp.hash_grid_query_next(q, k):
                                j = k + off
                                if j != i or mir >= 1:
                                    if wp.length(xi - mir_c(x[j], mir)) < 0.5 * (hi + h_p[j]):
                                        if vr_keep(i, j, V, mat_id, XVR) != 0:
                                            c += 1
        cnt[i] = wp.int64(c)

    return nbr_count_kernel


def _make_nbr_fill_kernel(C):
    MMASK = C["MMASK"]
    NLEV = C.get("NLEV", 1)
    VARH = C.get("VARH", 0)
    XVR = float(C.get("XVR", 0.0))

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def nbr_fill_kernel(
        grids: wp.array(dtype=wp.uint64),
        lev_off: wp.array(dtype=int),
        lev_h: wp.array(dtype=float),
        lev_lo: wp.array(dtype=wp.vec3),
        lev_hi: wp.array(dtype=wp.vec3),
        x: wp.array(dtype=wp.vec3),
        h_p: wp.array(dtype=float),
        V: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        h_max: float,
        mmask: int,
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
    ):
        """The entries themselves, at nstart[i] (the exclusive scan of the counts)."""
        i = wp.tid()
        xi = x[i]
        hi = float(0.0)
        if wp.static(VARH != 0):
            hi = h_p[i]
        c = nstart[i]
        for mir in range(4):
            do_loop = int(1)
            qp = xi
            if wp.static(VARH == 0):
                # one h for every particle (h_max): one grid, one radius, no h_p to read
                if mir >= 1:
                    do_loop = mir_on(xi, mir, MMASK, h_max)
                    qp = mir_c(xi, mir)
                if do_loop != 0:
                    q = wp.hash_grid_query(grids[0], qp, h_max)
                    j = int(0)
                    while wp.hash_grid_query_next(q, j):
                        if j != i or mir >= 1:
                            if wp.length(xi - mir_c(x[j], mir)) < h_max:
                                if vr_keep(i, j, V, mat_id, XVR) != 0:
                                    nbr_put(nbr, c, j | (mir << NB_SHIFT))
                                    c += wp.int64(1)
            else:
                if mir >= 1:
                    do_loop = mir_on(xi, mir, MMASK, 0.5 * (hi + h_max))
                    qp = mir_c(xi, mir)
                if do_loop != 0:
                    for lev in range(NLEV):
                        off = lev_off[lev]
                        rq = 0.5 * (hi + lev_h[lev])
                        if level_reached(qp, 1.001 * rq, lev_lo[lev], lev_hi[lev]) != 0:
                            q = wp.hash_grid_query(grids[lev], qp, rq)
                            k = int(0)
                            while wp.hash_grid_query_next(q, k):
                                j = k + off
                                if j != i or mir >= 1:
                                    if wp.length(xi - mir_c(x[j], mir)) < 0.5 * (hi + h_p[j]):
                                        if vr_keep(i, j, V, mat_id, XVR) != 0:
                                            nbr_put(nbr, c, j | (mir << NB_SHIFT))
                                            c += wp.int64(1)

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


@wp.kernel
def level_cell_key_kernel(
    x: wp.array(dtype=wp.vec3),
    lev_p: wp.array(dtype=int),
    lo: wp.vec3,
    inv_cell: wp.array(dtype=float),
    ncell: wp.array(dtype=wp.vec3i),
    base: wp.array(dtype=int),
    keys: wp.array(dtype=int),
    vals: wp.array(dtype=int),
):
    """As cell_key_kernel, with the grid level first: the cells of level L, of width
    1 / inv_cell[L], are numbered from base[L], so that each level stays contiguous."""
    i = wp.tid()
    lev = lev_p[i]
    n = ncell[lev]
    d = (x[i] - lo) * inv_cell[lev]
    cx = wp.clamp(int(d[0]), 0, n[0] - 1)
    cy = wp.clamp(int(d[1]), 0, n[1] - 1)
    cz = wp.clamp(int(d[2]), 0, n[2] - 1)
    keys[i] = base[lev] + (cz * n[1] + cy) * n[0] + cx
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
    VARH = C.get("VARH", 0)
    PSAME = C.get("PSAME", 0)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def lam_grad_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        lam: wp.array(dtype=float),
        Lmat: wp.array(dtype=wp.mat33),
        h: float,
        h_p: wp.array(dtype=float),
        dim_mode: int,
        mmask: int,
        r_min: float,
        lam_grad: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
    ):
        """Pass 2 of DSPH.compute_lam: <grad lambda>_i = Sum_j w_j (lam_j - lam_i) L_i grad W;
        with PSAME (Shifting.pairs 'sameMaterial') over the particle's own material only."""
        i = wp.tid()
        xi = x[i]
        Li = Lmat[i]
        li = lam[i]
        acc = wp.vec3(0.0, 0.0, 0.0)
        k = nstart[i]
        while k < nstart[i + 1]:
            e = nbr_at(nbr, k)
            j = e & NB_MASK
            xj = x[j]
            xjm = mir_c(xj, (e >> NB_SHIFT) & MMASK)
            hh = h
            if wp.static(VARH != 0):
                hh = 0.5 * (h_p[i] + h_p[j])
            gW = kern_gW(xi - xjm, hh, DIM)
            wl = qw(V[j], xj[1], DIM, r_min)
            if wp.static(PSAME != 0):
                if mat_id[j] != mat_id[i]:
                    wl = 0.0
            acc = acc + wl * (lam[j] - li) * (Li * gW)
            k += wp.int64(1)
        if DIM != 0:
            acc = wp.vec3(acc[0], acc[1], 0.0)
        lam_grad[i] = acc

    return lam_grad_kernel


# --------------------------------------------------------------------------- #
#  velocity gradient  (SOLID.compute_velocity_gradient)
# --------------------------------------------------------------------------- #
def _make_grad_v_kernel(C, LAM=0, SAME=0):
    BND = C.get("BND", 0)
    DIM = C["DIM"]
    KC = C["KC"]
    MMASK = C["MMASK"]
    VARH = C.get("VARH", 0)
    KGATE = C.get("KGATE", 0)
    # Solver.rpicGuard (0 eig, 1 none, 2 kmin, 3 ratio, 4 count) and Output.rpicDiagnostics,
    # which the pass that also forms lambda writes into rdiag (kernel_math.correction_diag)
    RGUARD = C.get("RGUARD", 0)
    RDIAG = C.get("RDIAG", 0) if (LAM != 0 and SAME == 0) else 0
    NN = int(RDIAG != 0 or (KC == 2 and RGUARD == 4))
    THREE = int(DIM == 0)
    # Shifting.pairs 'sameMaterial': lambda and L from the particle's own material only
    PSAME = C.get("PSAME", 0) if LAM != 0 else 0
    # Solver.rpicForce (KC 2): the pass that is not the same-material variant stores beta and the
    # moment matrix of the rpic correction for the skew stress of the force; Solver.fullForce
    # (KC 1): it stores the regularised inverse L that the full correction applies
    RFORCE = C.get("RFORCE", 0) if (KC in (1, 2, 3) and SAME == 0) else 0
    # Solver.rotationCompletion (KC 1, 3D): G L + Omega (I - E_s L), Omega the rpic spin
    ROTC = C.get("ROTC", 0) if (KC == 1 and DIM == 0) else 0
    # Contact.riemannNormal 'interface': own-body inward surface normal for cross-body Riemann pairs
    CRN = C.get("CRN", 0) if (LAM != 0 and SAME == 0) else 0
    # the neighbours of an interior particle of the reference lattice (the count guard)
    NREF = float(C.get("NREF", 1))

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def grad_v_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        h: float,
        h_p: wp.array(dtype=float),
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
        mat_id: wp.array(dtype=int),
        body_id: wp.array(dtype=int),
        rdiag: wp.array(dtype=vec8),
        rforce: wp.array(dtype=vec8),
        surf_n: wp.array(dtype=wp.vec3),
    ):
        """G_i = Sum_j w_j (v_j - v_i) (x) grad W_ij, optionally G @ spd_inverse(E, tol)
        (KC 1) or the rpic spin correction (KC 2, kernel_math.rpic_correct_*, with the moment
        matrix of the same, gated pairs as G); out-of-plane row and column zeroed in 2D, and
        G_zz = v_r/r in axisymmetry.

        With SAME, the sum runs over the neighbours of particle i's own material only (the
        boundary particles as without it): the gradient the hourglass damper subtracts on a
        deck with several materials, whose pairs are same-material pairs only
        (CODE_DESCRIPTION 6.9).

        With LAM, the same pass is also pass 1 of DSPH.compute_lam: E_i, lambda_i = min eig
        E_i, L_i = spd_inverse(E_i, lam_tol).  E is the sum the separate lambda pass formed,
        term for term, so folding it in here changes no result."""
        i = wp.tid()
        xi = x[i]
        vi = v[i]
        G = zero33()
        E = zero33()
        Eg = zero33()
        El = zero33()
        J_rot = wp.vec3(0.0, 0.0, 0.0)
        I_rot = zero33()
        n_in = wp.vec3(0.0, 0.0, 0.0)
        nn = float(0.0)
        has_nbr = int(0)
        k = nstart[i]
        while k < nstart[i + 1]:
            e = nbr_at(nbr, k)
            j = e & NB_MASK
            code = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            xjm = mir_c(xj, code)
            hh = h
            if wp.static(VARH != 0):
                hh = 0.5 * (h_p[i] + h_p[j])
            gW = kern_gW(xi - xjm, hh, DIM)
            wj = qw(V[j], xj[1], DIM, r_min)
            if wp.static(SAME != 0):
                if mat_id[j] != mat_id[i]:
                    wj = 0.0
            wg = wj
            if wp.static(KGATE != 0):
                if body_id[j] != body_id[i]:
                    wg = 0.0
            if wg > 0.0:
                has_nbr = 1
            G = G + wg * wp.outer(mir_c(v[j], code) - vi, gW)
            if wp.static(CRN != 0):
                if body_id[j] == body_id[i]:
                    n_in = n_in + wj * gW
            if wp.static(NN != 0):
                if wg > 0.0 and wp.length_sq(gW) > 0.0:
                    nn = nn + 1.0
            if wp.static(KC != 0 or LAM != 0):
                # E uses wj to preserve bit-identity for legacy LAM and full KC modes
                E = E + wj * wp.outer(xjm - xi, gW)
                if wp.static(PSAME != 0):
                    if mat_id[j] == mat_id[i]:
                        El = El + wj * wp.outer(xjm - xi, gW)
                if wp.static((KC == 2 or KC == 3 or KC == 4 or (KC == 1 and RFORCE != 0)) and KGATE != 0):
                    Eg = Eg + wg * wp.outer(xjm - xi, gW)
            if wp.static(KC == 4):
                rij = xjm - xi
                vij = mir_c(v[j], code) - vi
                J_rot = J_rot + wg * wp.cross(rij, vij)
                r2 = wp.length_sq(rij)
                I_rot = I_rot + wg * (r2 * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - wp.outer(rij, rij))
            k += wp.int64(1)
        if wp.static(BND != 0):
            # the boundary particles, with their extrapolated (free-slip) velocity
            k = bnd.bstart[i]
            while k < bnd.bstart[i + 1]:
                e = nbr_at(bnd.bnbr, k)
                bi = e & NB_MASK
                code = (e >> NB_SHIFT) & MMASK
                xbb = bnd.xb[bi]
                xbm = mir_c(xbb, code)
                hb = h
                if wp.static(VARH != 0):
                    hb = 0.5 * (h_p[i] + h)
                gW = kern_gW(xi - xbm, hb, DIM)
                wb = qw(bnd.Vb[bi], xbb[1], DIM, r_min)
                if wb > 0.0:
                    has_nbr = 1
                G = G + wb * wp.outer(mir_c(bnd.vb[bi], code) - vi, gW)
                if wp.static(NN != 0):
                    if wb > 0.0 and wp.length_sq(gW) > 0.0:
                        nn = nn + 1.0
                if wp.static(KC != 0 or LAM != 0):
                    E = E + wb * wp.outer(xbm - xi, gW)
                    if wp.static(PSAME != 0):
                        El = El + wb * wp.outer(xbm - xi, gW)
                    if wp.static((KC == 2 or KC == 3 or KC == 4) and KGATE != 0):
                        Eg = Eg + wb * wp.outer(xbm - xi, gW)
                if wp.static(KC == 4):
                    rij = xbm - xi
                    vij = mir_c(bnd.vb[bi], code) - vi
                    J_rot = J_rot + wb * wp.cross(rij, vij)
                    r2 = wp.length_sq(rij)
                    I_rot = I_rot + wb * (r2 * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - wp.outer(rij, rij))
                k += wp.int64(1)
        if wp.static(LAM != 0):
            if wp.static(PSAME == 0):
                El = E
            if DIM == 0:
                Es = 0.5 * (El + wp.transpose(El))
                Q, d = wp.eig3(Es)
                mn = wp.min(d[0], wp.min(d[1], d[2]))
                lam[i] = wp.min(1.0, wp.max(0.0, mn))
                Lmat[i] = spd_inverse_3x3(El, lam_tol)
            else:
                a = El[0, 0]
                b = El[0, 1]
                dd = El[1, 1]
                det = wp.sqrt((a - dd) * (a - dd) + 4.0 * b * b)
                ev2 = 0.5 * (a + dd - det)
                lam[i] = wp.min(1.0, wp.max(0.0, ev2))
                L2l = spd_inverse_2x2(wp.mat22(El[0, 0], El[0, 1], El[1, 0], El[1, 1]), lam_tol)
                Lmat[i] = wp.mat33(L2l[0, 0], L2l[0, 1], 0.0,
                                   L2l[1, 0], L2l[1, 1], 0.0,
                                   0.0, 0.0, 1.0)
        G0 = G
        Erpic = E
        if wp.static((KC == 2 or KC == 3 or KC == 4) and KGATE != 0):
            Erpic = Eg
        # Solver.fullForce under Contact.gateKinematics: the inverse of the gated moment matrix, of
        # the pairs of one body that G and the consistent force count
        Efull = E
        if wp.static(KC == 1 and RFORCE != 0 and KGATE != 0):
            Efull = Eg
        Lf = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        if KC == 1:
            if DIM == 0:
                Lf = spd_inverse_3x3(Efull, tol)
                G = G * Lf
                if wp.static(ROTC != 0):
                    # the spin of the uncorrected gradient, applied in the directions the guard
                    # regularised (E_s L != I), only where the guard acts (lambda_1 < 2 tol), so
                    # that elsewhere the scheme is the full correction to the bit; blended by
                    # beta = smoothstep of the smallest eigenvalue of K = tr E_s I - E_s,
                    # lambda_1 + lambda_2, between tol and 2 tol, so that a nearly collinear
                    # stencil, whose spin is ill-determined, gets none
                    Esf = 0.5 * (Efull + wp.transpose(Efull))
                    Qf, ef = wp.eig3(Esf)
                    l1 = wp.min(ef[0], wp.min(ef[1], ef[2]))
                    l3 = wp.max(ef[0], wp.max(ef[1], ef[2]))
                    kmin = ef[0] + ef[1] + ef[2] - l3
                    if l1 < 2.0 * tol:
                        brc = _rpic_blend(kmin, tol)
                        if brc > 0.0:
                            om = rpic_spin_3d(G0, Esf)
                            Wom = wp.mat33(0.0, -om[2], om[1], om[2], 0.0, -om[0], -om[1], om[0], 0.0)
                            G = G + brc * (Wom * (wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) - Esf * Lf))
            else:
                L2 = spd_inverse_2x2(wp.mat22(Efull[0, 0], Efull[0, 1], Efull[1, 0], Efull[1, 1]), tol)
                Lf = wp.mat33(L2[0, 0], L2[0, 1], 0.0, L2[1, 0], L2[1, 1], 0.0, 0.0, 0.0, 1.0)
                G = G * Lf
        elif KC == 2:
            if wp.static(RGUARD == 0):
                if DIM == 0:
                    G = rpic_correct_3d(G, Erpic, tol)
                else:
                    G = rpic_correct_2d(G, Erpic, tol)
            else:
                if DIM == 0:
                    G = rpic_correct_guarded_3d(G, Erpic, RGUARD, nn / NREF)
                else:
                    G = rpic_correct_guarded_2d(G, Erpic, RGUARD, nn / NREF)
        elif KC == 3:
            if DIM == 0:
                G = congruence_correct_3d(G, Erpic, tol)
            else:
                G = congruence_correct_2d(G, Erpic, tol)
        elif KC == 4:
            if DIM == 0:
                G = contractive_corotational_correct_3d(G, Erpic, J_rot, I_rot)
            else:
                G = contractive_corotational_correct_2d(G, Erpic, J_rot[2], I_rot[2, 2])
        if wp.static(RFORCE != 0 and KC == 1):
            # (1, L_xx, L_xy, L_xz, L_yy, L_yz, L_zz, 0) of the regularised inverse the full
            # correction applied; L is symmetric (kernel_math.spd_inverse_3x3)
            rforce[i] = vec8(1.0, Lf[0, 0], Lf[0, 1], Lf[0, 2], Lf[1, 1], Lf[1, 2], Lf[2, 2], 0.0)
        if wp.static(RFORCE != 0 and KC == 2):
            # (beta, E_xx, E_xy, E_xz, E_yy, E_yz, E_zz, 0) of the moment matrix rpic used
            Ef = 0.5 * (Erpic + wp.transpose(Erpic))
            bf = float(0.0)
            if DIM == 0:
                bf = rpic_beta_3d(Ef, tol)
            else:
                bf = rpic_beta_2d(Ef, tol)
            rforce[i] = vec8(bf, Ef[0, 0], Ef[0, 1], Ef[0, 2], Ef[1, 1], Ef[1, 2], Ef[2, 2], 0.0)
        if wp.static(RFORCE != 0 and KC == 3):
            # (tol, E_xx, E_xy, E_xz, E_yy, E_yz, E_zz, 0) of the moment matrix the congruence used
            Ef = 0.5 * (Erpic + wp.transpose(Erpic))
            rforce[i] = vec8(tol, Ef[0, 0], Ef[0, 1], Ef[0, 2], Ef[1, 1], Ef[1, 2], Ef[2, 2], 0.0)
        if wp.static(RDIAG != 0):
            Ed = E
            if wp.static((KC == 2 or KC == 3 or KC == 4) and KGATE != 0):
                Ed = Eg
            rdiag[i] = correction_diag(G0, G, Ed, THREE, tol, KC, RGUARD, nn, nn / NREF)
        if DIM != 0:
            G = wp.mat33(G[0, 0], G[0, 1], 0.0,
                         G[1, 0], G[1, 1], 0.0,
                         0.0, 0.0, 0.0)
        if DIM == 2:
            hoop = vi[1] / r_axi(xi[1], r_min) if has_nbr != 0 else float(0.0)
            G = wp.mat33(G[0, 0], G[0, 1], 0.0,
                         G[1, 0], G[1, 1], 0.0,
                         0.0, 0.0, hoop)
        grad_v[i] = G
        if wp.static(CRN != 0):
            n_len = wp.length(n_in)
            surf_n[i] = n_in / n_len if n_len > 1.0e-12 else wp.vec3(0.0, 0.0, 0.0)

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


def _transport(C):
    """The deck's transported entries (constitutive/registry.py transport_entries; plan 2.7) as
    compile-time constants of the stress kernels: a tuple of (slot, mode, column, has_lo, lo,
    has_hi, hi, own_rate) per entry, with mode 0 for same-material pairs only and 1 for the pairs
    that Shifting.aleAdvection selects, and column the cm column of the declaring model's kind
    (-1 for a public or shared entry).  Without the key, the entries of a deck with every model,
    as the all-model kernel of a test expects."""
    if "TRANSPORT" in C:
        return tuple(C["TRANSPORT"])
    every = [{**{k: 0 for k in cregistry.KINDS}, m.kind: m.ident} for m in cregistry.MODELS]
    L = cregistry.build_layout({k: [m.ident for m in cregistry.MODELS if m.kind == k]
                                for k in cregistry.KINDS})
    return _transport_consts(cregistry.transport_entries(every, L)[0])


def _transport_consts(entries):
    col = {None: -1, **cregistry.KIND_COLUMN}
    out = []
    for e in entries:
        lo, hi = e.clamp
        out.append((int(e.slot), 0 if e.mode == cregistry.SAME_MATERIAL else 1, col[e.kind],
                    int(lo is not None), float(lo or 0.0), int(hi is not None), float(hi or 0.0),
                    int(e.own_rate)))
    return tuple(out)


def _make_stress_rate_kernel(C):
    ALE = C["ALE"]
    # Shifting.aleAdvection: 0 the neighbour's shift (rho_j du_j) over all pairs, 1 the same
    # over same-material pairs only (the default), 2 the particle's own shift (rho_i du_i)
    ALEADV = C.get("ALEADV", 1)
    DIM = C["DIM"]
    FRAME0, DMG0 = _hsv_slots(C)
    MMASK = C["MMASK"]
    VARH = C.get("VARH", 0)
    ORTHO = C.get("ORTHO", 0)
    OFF_EL = _cm_offsets(C)[0]
    # the transported entries of the deck (plan 2.7), unrolled at build time; their rates go to
    # the rows of dh, one per entry, which has one entry when the deck transports nothing
    TR = _transport(C)
    NT = len(TR) if ALE != 0 else 0
    TSLOT = tuple(t[0] for t in TR)
    TMODE = tuple(t[1] for t in TR)
    TCOL = tuple(t[2] for t in TR)
    VT = wp.types.vector(length=max(NT, 1), dtype=float)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def stress_rate_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        grad_v: wp.array(dtype=wp.mat33),
        s: wp.array(dtype=wp.mat33),
        shift: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        dt: float,
        h: float,
        h_p: wp.array(dtype=float),
        dim_mode: int,
        mmask: int,
        r_min: float,
        ale: int,
        dsig: wp.array(dtype=wp.mat33),
        dh: wp.array2d(dtype=float),
        e_int: wp.array(dtype=float),
        dx0: float,
        xi_diff: float,
        ale_e_rate: wp.array(dtype=wp.vec2),
        ale_sums: wp.array(dtype=wp.float64),
        ale_split: wp.array(dtype=wp.float64),
        hsv: wp.array2d(dtype=float),
        d_pc: wp.array(dtype=float),
        pressure: wp.array(dtype=float),
    ):
        """First pass of SOLID.update_stress: s_dot = 2G dev(D) + W s - s W + ALE(s), and the
        ALE rates of the deck's transported history entries (plan 2.7) into the rows of dh: an
        entry of mode 0 over same-material pairs only, one of mode 1 over the pairs that
        Shifting.aleAdvection selects, where a neighbour of another material contributes its
        slot only if its material has the same model of the entry's kind (column TCOL of
        cm), and zero otherwise.  The rates are formed for every particle; the stress
        update applies them in the materials that transport the entry.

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
        si = s[i]
        s_dot, dot_pc = uelas_rate_isotropic(eps_dot, spin, si, wp.identity(n=3, dtype=float),
                                             cm, mi, OFF_EL, vec8())
        if wp.static(ORTHO != 0):
            if cm[mi, CM_K_ELASTIC] > 0.5:
                dmg8 = vec8()
                if int(cm[mi, CM_K_DAMAGE]) == DMG_ORTHOTROPIC:
                    dmg8 = load_vec8(hsv, DMG0, i)
                s_dot, dot_pc = uelas_rate_orthotropic(eps_dot, spin, si, load_mat33(hsv, FRAME0, i),
                                                       cm, mi, OFF_EL, dmg8,
                                                       pressure[i] + hsv[HSV_P_C, i])

        if ALE != 0:
            xi = x[i]
            du_i = shift[i] / dt
            rho_i = m[i] / V[i]
            acc_s = zero33()
            e_i = e_int[i]
            acc_ae = wp.vec2(0.0, 0.0)
            acc_mir = float(0.0)
            acc_xm = float(0.0)
            f_i = VT()
            acc = VT()
            for t in range(wp.static(NT)):
                f_i[t] = hsv[wp.static(TSLOT[t]), i]
            k = nstart[i]
            while k < nstart[i + 1]:
                e = nbr_at(nbr, k)
                j = e & NB_MASK
                code = (e >> NB_SHIFT) & MMASK
                xj = x[j]
                xjm = mir_c(xj, code)
                hh = h
                if wp.static(VARH != 0):
                    hh = 0.5 * (h_p[i] + h_p[j])
                dxx = dx0
                if wp.static(VARH != 0):
                    dxx = dx0 * (hh / h)
                gW = kern_gW(xi - xjm, hh, DIM)
                wj = qw(V[j], xj[1], DIM, r_min)
                du_j = mir_c(shift[j] / dt, code)
                rho_j = m[j] / V[j]
                mj = mat_id[j]
                same = int(0)
                if mj == mi:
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
                                 du_j, same, hh, dxx, xi_diff, wa, rho_a, du_a)
                acc_ae = acc_ae + pe
                if code != 0:
                    acc_mir = acc_mir + pe[0] + pe[1]
                if same == 0:
                    acc_xm = acc_xm + pe[0]
                acc_s = acc_s + _ale_tensor(rho_i, rho_a, du_i, du_a, gW, si, mir_cm(s[j], code), wa)
                for t in range(wp.static(NT)):
                    if wp.static(TMODE[t] == 0):
                        if same != 0:
                            acc[t] = acc[t] + _ale_scalar(rho_i, rho_a, du_i, du_a, gW, f_i[t],
                                                          hsv[wp.static(TSLOT[t]), j], wa)
                    else:
                        f_j = hsv[wp.static(TSLOT[t]), j]
                        if wp.static(TCOL[t] >= 0):
                            if same == 0:
                                if cm[mj, wp.static(TCOL[t])] != cm[mi, wp.static(TCOL[t])]:
                                    f_j = 0.0
                        acc[t] = acc[t] + _ale_scalar(rho_i, rho_a, du_i, du_a, gW, f_i[t], f_j, wa)
                k += wp.int64(1)
            s_dot = s_dot + acc_s
            ale_e_rate[i] = acc_ae
            wp.atomic_add(ale_sums, acc_slot(0, i), wp.float64(m[i] * acc_ae[0]))
            wp.atomic_add(ale_sums, acc_slot(1, i), wp.float64(m[i] * wp.abs(acc_ae[0])))
            mdt = dt * m[i]
            wp.atomic_add(ale_split, acc_slot(0, i), wp.float64(mdt * acc_mir))
            wp.atomic_add(ale_split, acc_slot(1, i), wp.float64(mdt * acc_xm))
            for t in range(wp.static(NT)):
                dh[t, i] = acc[t]
        dsig[i] = s_dot
        if wp.static(ORTHO != 0):
            d_pc[i] = dot_pc

    return stress_rate_kernel


def _model_sets(C):
    """The model identifiers of a deck's materials (CODE_DESCRIPTION 4.1): the strength
    (PLASTS), damage (DMGS) and EOS (EOSS) kinds, as tuples of ints.  A key that C lacks means
    every model of its kind that the registry holds, so that a caller that builds C without them
    still compiles, and compiles a model added to the registry as well."""
    def every(kind):
        return tuple(m.ident for m in cregistry.MODELS if m.kind == kind)
    return (tuple(C.get("PLASTS", every("strength"))), tuple(C.get("DMGS", every("damage"))),
            tuple(C.get("EOSS", every("eos"))))


def _hsv_slots(C):
    """The first slots in hsv of the orthotropic frame (the elastic block) and of the damage
    block (constitutive/registry.py), compile-time constants of the per-deck kernels.  Without
    the keys, those of a deck with every model, as the all-model kernel of a test expects."""
    if "HSV_FRAME0" in C:
        return int(C["HSV_FRAME0"]), int(C["HSV_DMG0"])
    L = cregistry.build_layout({k: [m.ident for m in cregistry.MODELS if m.kind == k]
                                for k in cregistry.KINDS})
    return L.hsv[("elastic", 1, "mat_frame")], L.block0["damage"]


def _hsv_block0(C):
    """The first slots in hsv of the strength and of the EOS block, passed to the model functions
    as slot0.  Only the low density foam declares history of its own (sig_bar and p_skel in the
    strength block); the HJC compaction history and the foam pair, ldf_dev and ldf_ev sit in the
    shared block, at fixed slots."""
    if "HSV_STR0" in C:
        return int(C["HSV_STR0"]), int(C["HSV_EOS0"])
    L = cregistry.build_layout({k: [m.ident for m in cregistry.MODELS if m.kind == k]
                                for k in cregistry.KINDS})
    return L.block0["strength"], L.block0["eos"]


def _cm_offsets(C):
    """The first columns of the elastic, strength, EOS and damage slices of the material table cm
    (constitutive/registry.py: material_table), compile-time constants of the per-deck kernels.
    Without the key, those of a deck with every model (registry.table_offsets)."""
    if "CM_OFF" in C:
        return tuple(int(o) for o in C["CM_OFF"])
    off, _ = cregistry.table_offsets()
    return tuple(off[k] for k in cregistry.KINDS)


def _make_stress_update_kernel(C):
    # the strength models of the deck; the return map of a model no material uses is not
    # compiled (plans/PLAN_constitutive_interface_2026-10-30.md, Stage 2).  The kernel is
    # compiled without fast math, as the module-level kernel it replaces was.
    PLASTS, _DMGS, _EOSS = _model_sets(C)
    P_LIN = int(PLAST_LINEAR in PLASTS)
    P_JC = int(PLAST_JC in PLASTS)
    P_HJC = int(PLAST_HJC in PLASTS)
    P_ZA = int(PLAST_ZA in PLASTS)
    P_LDF = int(PLAST_LDF in PLASTS)
    P_FP = int(PLAST_FP in PLASTS)
    _OFF_EL, OFF_ST, _OFF_EOS, _OFF_DMG = _cm_offsets(C)
    ORTHO = C.get("ORTHO", 1)
    FRAME0, _DMG0 = _hsv_slots(C)
    STR0, _EOS0 = _hsv_block0(C)
    # the transported entries (plan 2.7): the rate of entry t is row t of dh, applied to the
    # entry's slot, then clamped, in a material whose bit t is set in tmask; an entry with its
    # own rate (p_c) is integrated by its model below
    TR = _transport(C)
    NT = len(TR) if C.get("ALE", 1) != 0 else 0
    TSLOT = tuple(t[0] for t in TR)
    TLO = tuple(t[3] for t in TR)
    TLOV = tuple(t[4] for t in TR)
    THI = tuple(t[5] for t in TR)
    THIV = tuple(t[6] for t in TR)
    TOWN = tuple(t[7] for t in TR)
    TPC = -1
    for t_ in range(NT):
        if TOWN[t_] != 0:
            TPC = t_
    SD, SDT, SEP = (cregistry.PUBLIC_SLOT["damage"], cregistry.PUBLIC_SLOT["damage_t"],
                    cregistry.PUBLIC_SLOT["eps_p"])

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": False})
    def stress_update_kernel(
        dsig: wp.array(dtype=wp.mat33),
        dh: wp.array2d(dtype=float),
        tmask: wp.array(dtype=int),
        temperature: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        sy_scale: wp.array(dtype=float),
        sys_on: int,
        dt: float,
        ale: int,
        has_damage: int,
        pressure: wp.array(dtype=float),
        grad_v: wp.array(dtype=wp.mat33),
        s: wp.array(dtype=wp.mat33),
        d_eps_prod: wp.array(dtype=float),
        von_mises: wp.array(dtype=float),
        hsv: wp.array2d(dtype=float),
        p_c: wp.array(dtype=float),
        d_pc: wp.array(dtype=float),
    ):
        """Second pass of SOLID.update_stress: integrate, re-project onto the deviators,
        apply the ALE rates of the transported history entries (plan 2.7), then the return map
        `ustrength` of the particle's strength model (constitutive/plasticity.py): on the
        damaged yield surface, or on the HJC surface at last step's pressure.  The linear and
        Johnson-Cook flow stresses are scaled by the particle's sy_scale, the plasticity card's
        scatter multiplier, when sys_on is set (sy_scale then has N entries, else one, and is
        not read).  Without damage the return map sees D = 0, so that the fully damaged branch
        of the linear and Johnson-Cook maps is not taken."""
        i = wp.tid()
        mi = mat_id[i]
        G = cm[mi, CM_G]
        s_new = s[i] + dt * dsig[i]
        s_new = 0.5 * (s_new + wp.transpose(s_new))
        s_new = s_new - (wp.trace(s_new) / 3.0) * eye33()
        if G <= 0.0:
            s_new = zero33()
        if wp.static(ORTHO != 0):
            if cm[mi, CM_K_ELASTIC] > 0.5:
                r_pc = d_pc[i]
                if wp.static(TPC >= 0):
                    if ale != 0:
                        r_pc = r_pc + dh[wp.static(TPC), i]
                p_c[i] = p_c[i] + dt * r_pc
                Lv = grad_v[i]
                spin = 0.5 * (Lv - wp.transpose(Lv))
                store_mat33(hsv, FRAME0, i, rodrigues_rotate(load_mat33(hsv, FRAME0, i), spin, dt))

        pkind = int(cm[mi, CM_K_STRENGTH])
        if wp.static(NT > 0):
            if ale != 0:
                tm = tmask[mi]
                for t in range(wp.static(NT)):
                    if wp.static(TOWN[t] == 0):
                        if (tm >> t) & 1 != 0:
                            v = hsv[wp.static(TSLOT[t]), i] + dt * dh[t, i]
                            if wp.static(TLO[t] != 0):
                                v = wp.max(wp.static(TLOV[t]), v)
                            if wp.static(THI[t] != 0):
                                v = wp.min(wp.static(THIV[t]), v)
                            hsv[wp.static(TSLOT[t]), i] = v
        ep = hsv[SEP, i]
        D = hsv[SD, i]

        d_prod = float(0.0)
        if pkind != PLAST_NONE:
            D_ret = float(0.0)
            if has_damage != 0:
                D_ret = D
            sy_i = float(1.0)
            if sys_on != 0:
                sy_i = sy_scale[i]
            if wp.static(P_LIN != 0):
                if pkind == PLAST_LINEAR:
                    s_new, d_prod = ustrength_linear(dt, s_new, ep, D_ret, 0.0, 0.0, 0.0, 0.0, sy_i,
                                                     cm, mi, OFF_ST, hsv, STR0, i)
            if wp.static(P_JC != 0):
                if pkind == PLAST_JC:
                    s_new, d_prod = ustrength_johnson_cook(dt, s_new, ep, D_ret, 0.0, temperature[i],
                                                           0.0, 0.0, sy_i, cm, mi, OFF_ST,
                                                           hsv, STR0, i)
            if wp.static(P_HJC != 0):
                if pkind == PLAST_HJC:
                    Lh = grad_v[i]
                    ed = 0.5 * (Lh + wp.transpose(Lh))
                    ed = ed - (wp.trace(ed) / 3.0) * eye33()
                    rate = wp.sqrt((2.0 / 3.0) * frob2(ed))
                    s_new, d_prod = ustrength_hjc(dt, s_new, ep, D, hsv[SDT, i], 0.0, pressure[i],
                                                  rate, 1.0, cm, mi, OFF_ST, hsv, STR0, i)
            if wp.static(P_ZA != 0):
                if pkind == PLAST_ZA:
                    s_new, d_prod = ustrength_zerilli_armstrong(dt, s_new, ep, D_ret, 0.0,
                                                                temperature[i], 0.0, 0.0, sy_i, cm,
                                                                mi, OFF_ST, hsv, STR0, i)
            if wp.static(P_LDF != 0):
                if pkind == PLAST_LDF:
                    # the foam return map reads last step's pressure (the pressure kernel runs
                    # after this one) and accumulates the deviatoric strain rate, the argument
                    # the HJC map takes the same way
                    Lp = grad_v[i]
                    edp = 0.5 * (Lp + wp.transpose(Lp))
                    edp = edp - (wp.trace(edp) / 3.0) * eye33()
                    rate = wp.sqrt((2.0 / 3.0) * frob2(edp))
                    s_new, d_prod = ustrength_low_density_foam(dt, s_new, ep, D_ret, 0.0,
                                                               temperature[i], pressure[i], rate,
                                                               sy_i, cm, mi, OFF_ST, hsv, STR0, i)
            if wp.static(P_FP != 0):
                if pkind == PLAST_FP:
                    Lfp = grad_v[i]
                    tr_d = wp.trace(0.5 * (Lfp + wp.transpose(Lfp)))
                    s_new, d_prod = ustrength_foam_plasticity(dt, s_new, ep, D_ret, 0.0,
                                                              temperature[i], pressure[i], tr_d,
                                                              sy_i, cm, mi, OFF_ST, hsv, STR0, i)
            ep = ep + d_prod
        hsv[SEP, i] = ep
        d_eps_prod[i] = d_prod
        s[i] = s_new
        von_mises[i] = wp.sqrt(1.5 * frob2(s_new))   # for output only

    return stress_update_kernel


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
    cm: wp.array2d(dtype=float),
    off_eos: int,
    allow_negative_pressure: int,
    burn_f: wp.array(dtype=float),
    damage: wp.array(dtype=float),
    msp: wp.array2d(dtype=float),
    temperature: wp.array(dtype=float),
):
    """SOLID.update_temperature with SOLID.cold_specific_energy for linear/Tait,
    T = T0 + (e - e_cold(rho) - e0)/cv, e_cold in float64.  JWL products (not in SOLID):
    T_p = T_ref (V_CJ/V)^w + (e - e_ref(V))/cv, e_ref = (A/R1 exp(-R1 V) + B/R2 exp(-R2 V))/rho0,
    and T = T0 + F (max(T_p, 0) - T0) with F the burn fraction (CODE_DESCRIPTION §6.6).
    off_eos is the offset of the EOS slice of cm; e_cold and e0 are 0 for the HJC EOS, as the
    zero S and e0 of its row gave them before the material table had slices (Stage 5).

    e_cold(rho) is the energy that the EOS stores when the material is stretched against its
    tension, so it is subtracted in expansion only from a particle that carries that tension.
    It is 0 in expansion, as with allowNegativePressure false, for a particle that cannot:
    a failed one (damage D >= 1, whose damage model limits the pressure to p >= 0), and one of a
    material with Materials[].meltCutoff whose temperature of the last step was at or above Tm
    (pressure_damage_kernel).  Before 2026-11-18 a failed particle that expanded at p >= 0 had
    e_cold(rho) subtracted all the same, which drove its temperature to the floor of 0 K and
    left it at the full cold Johnson-Cook flow stress (reports/TODO.md, item 83).  The energy
    stored up to failure, about p_spall^2 / (2 rho0^2 c0^2) (a few kJ/kg, a few K), is not kept
    as a history variable; it moves into the thermal part when the particle fails."""
    i = wp.tid()
    mi = mat_id[i]
    cv = cm[mi, CM_CV]
    ekind = int(cm[mi, CM_K_EOS])
    if cv > 0.0 and ekind == EOS_JWL:
        rho0 = wp.float64(cm[mi, CM_RHO0])
        Vr = wp.max(rho0 / (wp.float64(m[i]) / wp.float64(V[i])), wp.float64(cm[mi, off_eos + JWL_VMIN]))
        R1 = wp.float64(cm[mi, off_eos + JWL_R1])
        R2 = wp.float64(cm[mi, off_eos + JWL_R2])
        e_ref = (wp.float64(cm[mi, off_eos + JWL_A]) / R1 * wp.exp(-R1 * Vr)
                 + wp.float64(cm[mi, off_eos + JWL_B]) / R2 * wp.exp(-R2 * Vr)) / rho0
        t_ref = wp.float64(cm[mi, off_eos + JWL_TREF]) * wp.pow(
            wp.float64(cm[mi, off_eos + JWL_VCJ]) / Vr, wp.float64(cm[mi, off_eos + JWL_OMEGA]))
        t_p = wp.max(0.0, float(t_ref + (wp.float64(e_int[i]) - e_ref) / wp.float64(cv)))
        T0 = cm[mi, CM_T0]
        temperature[i] = T0 + burn_f[i] * (t_p - T0)
    elif cv > 0.0:
        rho = wp.float64(m[i]) / wp.float64(V[i])
        rho0 = wp.float64(cm[mi, CM_RHO0])
        xr = rho / rho0
        e_c = wp.float64(0.0)
        e0 = wp.float64(0.0)
        if ekind == EOS_MG:
            # EOS003 mg_cold_specific_energy, quadratic and cubic dropped in expansion
            C0 = wp.float64(cm[mi, off_eos + MG_C0])
            C1 = wp.float64(cm[mi, off_eos + MG_C1])
            C2 = wp.float64(cm[mi, off_eos + MG_C2])
            C3 = wp.float64(cm[mi, off_eos + MG_C3])
            if rho < rho0 and cm[mi, off_eos + MG_LIN] > 0.5:
                C2 = wp.float64(0.0)
                C3 = wp.float64(0.0)
            A_ = C3
            B_ = C2 - wp.float64(3.0) * C3
            D_ = C1 - wp.float64(2.0) * C2 + wp.float64(3.0) * C3
            E_ = C0 - C1 + C2 - C3
            e_c = (wp.float64(0.5) * A_ * (xr * xr - wp.float64(1.0)) + B_ * (xr - wp.float64(1.0))
                   + D_ * wp.log(xr) + E_ * (wp.float64(1.0) - wp.float64(1.0) / xr)) / rho0
            e0 = wp.float64(cm[mi, off_eos + MG_E0])
        elif ekind == EOS_LINEAR or ekind == EOS_TAIT:
            S = wp.float64(cm[mi, off_eos + LT_S])
            gam = wp.float64(cm[mi, off_eos + LT_GAMMA])
            if wp.abs(gam - wp.float64(1.0)) < wp.float64(1.0e-6):
                e_c = (S / rho0) * (wp.log(xr) + wp.float64(1.0) / xr - wp.float64(1.0))
            else:
                e_c = (S / rho0) * ((wp.pow(xr, gam - wp.float64(1.0)) - wp.float64(1.0))
                                    / (gam - wp.float64(1.0)) + wp.float64(1.0) / xr - wp.float64(1.0))
        elif ekind == EOS_LDF:
            # LAMÉ 4.26: the cold energy ∫ p drho / rho² of the crushed skeleton and the cell
            # air (constitutive/eos.py: ldf_cold_energy); it is history independent, the crush
            # itself is dissipation and never returns as temperature through this term
            e_c = wp.float64(ldf_cold_energy(float(rho), float(rho0), cm, mi, off_eos))
        no_tension = int(0)
        if allow_negative_pressure == 0 or damage[i] >= 1.0:
            no_tension = 1
        if msp[mi, MSP_MELT] > 0.5:
            Tm = cm[mi, CM_TM]
            if Tm > 0.0 and temperature[i] >= Tm:
                no_tension = 1
        if no_tension != 0:
            if rho < rho0:
                e_c = wp.float64(0.0)
        e_th = wp.float64(e_int[i]) - e_c - e0
        temperature[i] = wp.max(0.0, cm[mi, CM_T0] + float(e_th / wp.float64(cv)))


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
def _gk_on(cm: wp.array2d(dtype=float), mi: int, off_dmg: int) -> int:
    """1 for a material whose HJC damage carries the Grady-Kipp tension card.  The kind is checked
    before the damage slice (at off_dmg) is read, because only the HJC and Grady-Kipp damage hold
    GK_ON there."""
    on = int(0)
    dk = int(cm[mi, CM_K_DAMAGE])
    if dk == DMG_HJC or dk == DMG_GK:
        if cm[mi, off_dmg + HJD_GK_ON] > 0.5:
            on = 1
    return on


@wp.func
def _crack_weight(mi: int, mj: int, Dt_i: float, Dt_j: float, D_i: float, D_j: float,
                  cm: wp.array2d(dtype=float), off_dmg: int) -> float:
    """SOLID.crack_diffusion_weight: 0 across a cracked Grady-Kipp or orthotropic bond, else 1.
    Also 0 across a failed particle (D >= 0.99) of the kinds whose tension D cuts (Johnson-Cook,
    Cocks-Ashby, threshold, Cockcroft-Latham), which master does not do: the failed particle expands freely, and
    the diffusion would drain the density of its intact neighbour (CODE_DESCRIPTION 6.2)."""
    w = float(1.0)
    is_gk = _gk_on(cm, mi, off_dmg) == 1 and _gk_on(cm, mj, off_dmg) == 1
    is_ortho = cm[mi, CM_K_ELASTIC] > 0.5 and cm[mj, CM_K_ELASTIC] > 0.5
    if is_gk or is_ortho:
        if wp.max(Dt_i, Dt_j) >= 0.99:
            w = 0.0
    dki = int(cm[mi, CM_K_DAMAGE])
    dkj = int(cm[mj, CM_K_DAMAGE])
    cut_i = dki == DMG_JC or dki == DMG_CA or dki == DMG_THRESHOLD or dki == DMG_CL
    cut_j = dkj == DMG_JC or dkj == DMG_CA or dkj == DMG_THRESHOLD or dkj == DMG_CL
    if (cut_i and D_i >= 0.99) or (cut_j and D_j >= 0.99):
        w = 0.0
    return w


@wp.func
def _pair_delta(mi: int, mj: int, msp: wp.array2d(dtype=float)) -> float:
    di = msp[mi, MSP_DELTA]
    dj = msp[mj, MSP_DELTA]
    den = di + dj
    res = float(0.0)
    if den > 1.0e-12:
        res = 2.0 * di * dj / den
    return res


def _make_depsvol_kernel(C):
    OFF_DMG = _cm_offsets(C)[3]
    BND = C.get("BND", 0)
    DIM = C["DIM"]
    DSAME = C["DSAME"]
    MMASK = C["MMASK"]
    PST = C["PST"]
    VARH = C.get("VARH", 0)
    KGATE = C.get("KGATE", 0)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def depsvol_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        shift: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        msp: wp.array2d(dtype=float),
        dt: float,
        h: float,
        h_p: wp.array(dtype=float),
        dim_mode: int,
        mmask: int,
        r_min: float,
        pst: int,
        delta_same_only: int,
        damage_t: wp.array(dtype=float),
        damage: wp.array(dtype=float),
        p: wp.array(dtype=float),
        divergence: wp.array(dtype=float),
        wd_acc: wp.array(dtype=wp.float64),
        wd_out: int,
        e_int: wp.array(dtype=float),
        bnd: BndArgs,
        body_id: wp.array(dtype=int),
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
        has_nbr = int(0)
        k = nstart[i]
        while k < nstart[i + 1]:
            e = nbr_at(nbr, k)
            j = e & NB_MASK
            if wp.static(KGATE != 0):
                if body_id[j] != body_id[i]:
                    k += wp.int64(1)
                    continue
            has_nbr = 1
            code = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            xjm = mir_c(xj, code)
            hh = h
            if wp.static(VARH != 0):
                hh = 0.5 * (h_p[i] + h_p[j])
            gW = kern_gW(xi - xjm, hh, DIM)
            mj = mat_id[j]
            delta = float(0.0)
            if DSAME == 0 or mj == mi:
                delta = _pair_delta(mi, mj, msp) * _crack_weight(mi, mj, damage_t[i], damage_t[j],
                                                                      damage[i], damage[j], cm, OFF_DMG)
            c_pair = 0.5 * (cm[mi, CM_C0] + cm[mj, CM_C0])
            du_j = wp.vec3(0.0, 0.0, 0.0)
            if PST != 0:
                du_j = mir_c(shift[j] / dt, code)
            acc = acc + _depsvol_pair(xi, xjm, vi, mir_c(v[j], code), du_i, du_j, rho_i, m[j] / V[j],
                                      qw(V[j], xj[1], DIM, r_min), gW, PST, delta, c_pair, hh)
            acc_d = acc_d + _depsvol_diff(xi, xjm, rho_i, m[j] / V[j], qw(V[j], xj[1], DIM, r_min),
                                          gW, delta, c_pair, hh)
            k += wp.int64(1)
        if wp.static(BND != 0):
            # the boundary particles: their extrapolated velocity, no shift and no delta-SPH
            k = bnd.bstart[i]
            while k < bnd.bstart[i + 1]:
                e = nbr_at(bnd.bnbr, k)
                bi = e & NB_MASK
                code = (e >> NB_SHIFT) & MMASK
                xbb = bnd.xb[bi]
                xbm = mir_c(xbb, code)
                hb = h
                if wp.static(VARH != 0):
                    hb = 0.5 * (h_p[i] + h)
                gW = kern_gW(xi - xbm, hb, DIM)
                has_nbr = 1
                acc = acc + _depsvol_pair(xi, xbm, vi, mir_c(bnd.vb[bi], code), du_i,
                                          wp.vec3(0.0, 0.0, 0.0), rho_i, rho_i,
                                          qw(bnd.Vb[bi], xbb[1], DIM, r_min), gW, PST, 0.0, 0.0, hb)
                k += wp.int64(1)
        if DIM == 2 and has_nbr != 0:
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
@wp.kernel
def burn_kernel(t: float, m: wp.array(dtype=float), V: wp.array(dtype=float),
                mat_id: wp.array(dtype=int), cm: wp.array2d(dtype=float), off_eos: int,
                t_light: wp.array(dtype=float), burn_len: float, burn_volume: int,
                burn_f: wp.array(dtype=float), h_p: wp.array(dtype=float), h_ref: float,
                varh: int):
    """SOLID.update_burn: F1 = (t - t_l) D / (b L), F2 = (1 - V)/(1 - V_CJ) with V = rho0/rho,
    F = clamp(max(F1, F2), 0, 1), never allowed to fall.  After the volume update (F2 reads
    rho), before the pressure (the EOS reads F)."""
    i = wp.tid()
    mi = mat_id[i]
    if int(cm[mi, CM_K_EOS]) == EOS_JWL:
        f1 = float(0.0)
        t_l = t_light[i]
        if t > t_l:
            bl = burn_len
            if varh != 0:
                bl = burn_len * (h_p[i] / h_ref)
            f1 = (t - t_l) * cm[mi, off_eos + JWL_D] / bl
        f2 = float(0.0)
        if burn_volume != 0:
            rho = m[i] / V[i]
            Vr = cm[mi, CM_RHO0] / rho
            v_cj = cm[mi, off_eos + JWL_VCJ]
            if Vr < 1.0:
                f2 = (1.0 - Vr) / (1.0 - v_cj)
        f = wp.min(1.0, wp.max(f1, f2))
        burn_f[i] = wp.max(burn_f[i], f)


@wp.kernel
def jwl_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                  e_int: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                  cm: wp.array2d(dtype=float), off_eos: int, hsv: wp.array2d(dtype=float),
                  out: wp.array(dtype=float),
                  h_p: wp.array(dtype=float), varh: int):
    """SOLID.clamp_dt_jwl: max over JWL particles of the products' c^2 (no shear term),
    with varh of c^2 / h_i^2."""
    i = wp.tid()
    mi = mat_id[i]
    if int(cm[mi, CM_K_EOS]) == EOS_JWL:
        rho = m[i] / V[i]
        c_sq = ueos_bulk_csq_jwl(rho, cm[mi, CM_RHO0], e_int[i], cm, mi, off_eos, hsv, 0, i)
        if varh != 0:
            c_sq = c_sq / (h_p[i] * h_p[i])
        wp.atomic_max(out, 0, c_sq)


@wp.kernel
def elastic_energy_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                          s: wp.array(dtype=wp.mat33), p: wp.array(dtype=float),
                          e_int: wp.array(dtype=float), mu_max: wp.array(dtype=float),
                          mat_id: wp.array(dtype=int), cm: wp.array2d(dtype=float),
                          off_el: int, off_eos: int,
                          hsv: wp.array2d(dtype=float), frame0: int, dmg0: int,
                          out: wp.array(dtype=wp.float64)):
    """The recoverable elastic energy of the solid particles (G > 0), for the energy balance:
    out[0] += p^2 V / (2 K_u), out[1] += s:s V / (4 G) or ortho_elastic_energy(s_local).

    K_u is the bulk modulus the particle would unload with from its present state: the
    tangent dp/dmu of a linear or Tait EOS, rho c^2 of Mie-Grueneisen, and the HJC unloading
    modulus at mu_max.  Unloading the present pressure to zero along it gives back
    p^2 V / (2 K_u).  For a linear EOS that is (1/2) K theta^2 V, the form SOLID's
    compute_elastic_energy uses for every material; that form also credits a cracked
    particle expanding at zero pressure, crushed concrete's permanent compaction and
    thermal expansion with stored strain, which none of them is.  The JWL products have no
    unloading modulus here (K = 0), as the zero S of their row gave before the material table had
    slices (Stage 5); off_el and off_eos are the offsets of the elastic and EOS slices of cm."""
    i = wp.tid()
    mi = mat_id[i]
    G = cm[mi, CM_G]
    if G <= 0.0:
        return
    rho = m[i] / V[i]
    rho0 = cm[mi, CM_RHO0]
    kind = int(cm[mi, CM_K_EOS])
    K = float(0.0)
    if kind == EOS_MG:
        K = rho * mg_sound_speed_sq(rho, wp.max(e_int[i], 0.0), cm, mi, off_eos)
    elif kind == EOS_HJC:
        K = hjc_unload_modulus(mu_max[i], cm, mi, off_eos)
    elif kind == EOS_LDF:
        # the foam unloads on the skeleton tangent K = 2 G / 3 plus the air tangent; that is
        # rho c^2 of ldf_sound_speed_sq without its (4/3) G / rho shear term
        K = rho * ldf_sound_speed_sq(rho, rho0, cm, mi, off_eos) - (4.0 / 3.0) * G
    elif kind == EOS_FP:
        K = rho * ueos_bulk_csq_foam_plasticity(rho, rho0, e_int[i], cm, mi, off_eos, hsv, 0, i) - (4.0 / 3.0) * G
    elif kind == EOS_LINEAR or kind == EOS_TAIT:
        gam = cm[mi, off_eos + LT_GAMMA]
        K = cm[mi, off_eos + LT_S]
        if wp.abs(gam - 1.0) >= 1.0e-6:
            K = K * gam * wp.pow(rho / rho0, gam - 1.0)
    pi = p[i]
    Vi = wp.float64(V[i])
    if K > 0.0:
        wp.atomic_add(out, 0, wp.float64(pi) * wp.float64(pi) * Vi / (wp.float64(2.0) * wp.float64(K)))
    if cm[mi, CM_K_ELASTIC] > 0.5:
        R = load_mat33(hsv, frame0, i)
        s_local = wp.transpose(R) * s[i] * R
        dmg_i = vec8()
        if int(cm[mi, CM_K_DAMAGE]) == DMG_ORTHOTROPIC:
            dmg_i = load_vec8(hsv, dmg0, i)
        w_dev = ortho_elastic_energy(s_local, cm, mi, off_el, dmg_i)
        wp.atomic_add(out, 1, wp.float64(w_dev) * Vi)
    else:
        wp.atomic_add(out, 1, wp.float64(frob2(s[i])) * Vi / (wp.float64(4.0) * wp.float64(G)))


def _make_pressure_damage_kernel(C):
    # the EOS and damage models of the deck; the branches of a model no material uses are not
    # compiled (plans/PLAN_constitutive_interface_2026-10-30.md, Stage 2).  The kernel is
    # compiled without fast math, as the module-level kernel it replaces was.
    _PLASTS, DMGS, EOSS = _model_sets(C)
    E_JWL = int(EOS_JWL in EOSS)
    E_MG = int(EOS_MG in EOSS)
    E_HJC = int(EOS_HJC in EOSS)
    E_LDF = int(EOS_LDF in EOSS)
    E_FP = int(EOS_FP in EOSS)
    E_LIN = int(any(k not in (2, 3, 4) for k in EOSS))   # linear, Tait, and any other kind
    D_CA = int(DMG_CA in DMGS)
    D_THR = int(DMG_THRESHOLD in DMGS)
    D_JC = int(DMG_JC in DMGS)
    D_CL = int(DMG_CL in DMGS)
    D_HJC = int(DMG_HJC in DMGS or DMG_GK in DMGS)
    D_ORTHO = int(DMG_ORTHOTROPIC in DMGS)
    ORTHO = C.get("ORTHO", 1)
    GK = C.get("GK", 1)
    MELT = C.get("MELT", 1)      # a material of the deck has Materials[].meltCutoff
    OFF_EL, _OFF_ST, OFF_EOS, OFF_DMG = _cm_offsets(C)
    FRAME0, DMG0 = _hsv_slots(C)
    _STR0, EOS0 = _hsv_block0(C)

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": False})
    def pressure_damage_kernel(
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        s: wp.array(dtype=wp.mat33),
        d_eps_prod: wp.array(dtype=float),
        temperature: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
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
        h_p: wp.array(dtype=float),
        h_ref: float,
        varh: int,
        ef_scale: wp.array(dtype=float),
        efs: int,
        p_c: wp.array(dtype=float),
        hsv: wp.array2d(dtype=float),
        msp: wp.array2d(dtype=float),
    ):
        """The per-particle loop of SOLID.compute_stress_accelerations: the raw pressure of the
        particle's EOS `ueos` (a JWL material's is F max(0, p_JWL), SOLID.eos_pressure_i, with the
        burn fraction F of burn_f), then its damage model `udamage` on the undamaged pressure
        (constitutive/eos.py, damage.py): Cocks-Ashby porosity (DAM001), Johnson-Cook fracture
        (DAM004), HJC damage (DAM002) with its Grady-Kipp tension card (DAM003), the threshold
        (DAM005) or the orthotropic damage, each returning the pressure after the unilateral split
        or the HJC tensile cutoff; and the VNR bulk viscosity q when q_l2 > 0.  The HJC EOS keeps
        mu_max here only when no HJC damage follows, which otherwise books it with d mu_p.  With
        varh the lengths l_c, r_s and the length of q_l2 are the particle's own, scaled by
        h_i/h_ref from the reference values passed (SOLID._jcf_lc, _gk_r_s, _particle_length).
        With efs the Johnson-Cook failure strain is scaled by ef_scale[i], the damage card's
        scatter (6.7); without it ef_scale has one entry and is not read, and the flaw arrays
        have one entry on a deck without a Grady-Kipp card and are not read either.
        With Materials[].meltCutoff (msp column MSP_MELT), a particle whose temperature is at or
        above the Tm of its material carries neither tension nor deviatoric stress: after the
        damage model, which still sees the raw pressure, p = max(p, 0) and s = 0.  The cutoff
        follows the temperature of the step and is lifted when the particle cools below Tm."""
        i = wp.tid()
        mi = mat_id[i]
        rho = m[i] / V[i]
        rho0 = cm[mi, CM_RHO0]
        lc_i = l_c
        ql2_i = q_l2
        rs_i = gk_rs
        if varh != 0:
            s_i = h_p[i] / h_ref
            lc_i = l_c * s_i
            ql2_i = q_l2 * s_i * s_i
            rs_i = gk_rs * s_i

        ekind = int(cm[mi, CM_K_EOS])
        dk = int(0)
        if has_damage != 0:
            dk = int(cm[mi, CM_K_DAMAGE])
        e_for_p = e_int[i]
        R_i = wp.identity(n=3, dtype=float)
        if wp.static(ORTHO != 0):
            if cm[mi, CM_K_ELASTIC] > 0.5:
                # Partition internal energy: subtract reversible deviatoric strain energy e_dev
                # so that pure deviatoric work does not create fictitious Mie-Grüneisen thermal pressure
                R_i = load_mat33(hsv, FRAME0, i)
                s_loc = wp.transpose(R_i) * s[i] * R_i
                dmg8 = vec8()
                if wp.static(D_ORTHO != 0):
                    if dk == DMG_ORTHOTROPIC:
                        dmg8 = load_vec8(hsv, DMG0, i)
                se_dev = ortho_elastic_energy(s_loc, cm, mi, OFF_EL, dmg8)
                e_dev = se_dev / wp.max(rho, 1.0e-6)
                e_for_p = wp.max(0.0, e_int[i] - e_dev)

        p_raw = float(0.0)
        e_done = int(0)
        if wp.static(E_JWL != 0):
            if ekind == EOS_JWL:
                p_raw = ueos_jwl(rho, rho0, e_for_p, burn_f[i], allow_negative_pressure,
                                 cm, mi, OFF_EOS, hsv, EOS0, i)
                e_done = 1
        if wp.static(E_MG != 0):
            if ekind == EOS_MG:
                p_raw = ueos_mie_gruneisen(rho, rho0, e_for_p, 0.0, allow_negative_pressure,
                                           cm, mi, OFF_EOS, hsv, EOS0, i)
                e_done = 1
        if wp.static(E_HJC != 0):
            if ekind == EOS_HJC:
                p_raw = ueos_hjc(rho, rho0, e_for_p, 0.0, allow_negative_pressure,
                                 cm, mi, OFF_EOS, hsv, EOS0, i)
                if dk != DMG_HJC and dk != DMG_GK:
                    mu_max[i] = wp.max(mu_max[i], rho / rho0 - 1.0)
                e_done = 1
        if wp.static(E_LDF != 0):
            if ekind == EOS_LDF:
                p_raw = ueos_low_density_foam(rho, rho0, e_for_p, 0.0, allow_negative_pressure,
                                              cm, mi, OFF_EOS, hsv, EOS0, i)
                e_done = 1
        if wp.static(E_FP != 0):
            if ekind == EOS_FP:
                p_raw = ueos_foam_plasticity(rho, rho0, e_for_p, 0.0, allow_negative_pressure,
                                             cm, mi, OFF_EOS, hsv, EOS0, i)
                e_done = 1
        if wp.static(E_LIN != 0):
            if e_done == 0:
                p_raw = ueos_linear_tait(rho, rho0, e_for_p, 0.0, allow_negative_pressure,
                                         cm, mi, OFF_EOS, hsv, EOS0, i)

        if has_damage != 0:
            g_ef = float(1.0)
            if efs != 0:
                g_ef = ef_scale[i]
            fe0 = float(0.0)
            fe1 = float(0.0)
            fn = float(0.0)
            if wp.static(GK != 0):
                fe0 = flaw_eps_min[i]
                fe1 = flaw_eps_max[i]
                fn = flaw_n[i]
            Ld = grad_v[i]
            si = s[i]
            dep = d_eps_prod[i]
            Ti = temperature[i]
            p_eff = p_raw
            s_new = si
            D_o = float(0.0)
            Dt_o = float(0.0)
            d_done = int(0)
            if wp.static(D_CA != 0):
                if dk == DMG_CA:
                    p_eff, s_new, D_o, Dt_o = udamage_cocks_ashby(
                        dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                        cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
                    d_done = 1
            if wp.static(D_THR != 0):
                if dk == DMG_THRESHOLD:
                    p_eff, s_new, D_o, Dt_o = udamage_threshold(
                        dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                        cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
                    d_done = 1
            if wp.static(D_JC != 0):
                if dk == DMG_JC:
                    p_eff, s_new, D_o, Dt_o = udamage_johnson_cook(
                        dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                        cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
                    d_done = 1
            if wp.static(D_CL != 0):
                if dk == DMG_CL:
                    p_eff, s_new, D_o, Dt_o = udamage_cockcroft_latham(
                        dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                        cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
                    d_done = 1
            if wp.static(D_HJC != 0):
                if dk == DMG_HJC or dk == DMG_GK:
                    p_eff, s_new, D_o, Dt_o = udamage_hjc(
                        dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                        cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
                    d_done = 1
            if wp.static(D_ORTHO != 0 and ORTHO != 0):
                if dk == DMG_ORTHOTROPIC and cm[mi, CM_K_ELASTIC] > 0.5:
                    p_eff, s_new, D_o, Dt_o = udamage_orthotropic(
                        dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                        cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
                    d_done = 1
            if d_done == 0:
                p_eff, s_new, D_o, Dt_o = udamage_none(
                    dt, p_raw, si, dep, Ti, Ld, lc_i, rs_i, R_i, g_ef, fe0, fe1, fn,
                    cm, mi, OFF_DMG, hsv, DMG0, i, rho, rho0)
            pressure[i] = p_eff
            s[i] = s_new
        else:
            pressure[i] = p_raw

        if wp.static(ORTHO != 0):
            # the orthotropic pressure p_c of a material whose damage model has not added it
            if cm[mi, CM_K_ELASTIC] > 0.5 and dk != DMG_ORTHOTROPIC:
                pressure[i] = pressure[i] + p_c[i]
        if wp.static(MELT != 0):
            if msp[mi, MSP_MELT] > 0.5:
                Tm_i = cm[mi, CM_TM]
                if Tm_i > 0.0 and temperature[i] >= Tm_i:
                    pressure[i] = wp.max(pressure[i], 0.0)
                    s[i] = zero33()
        q = float(0.0)
        if q_l2 > 0.0:
            div_q = wp.trace(grad_v[i])
            if div_q < 0.0:
                q = ql2_i * rho * div_q * div_q
        q_visc[i] = q
        de_int[i] = 0.0
        de_visc[i] = 0.0

    return pressure_damage_kernel


# --------------------------------------------------------------------------- #
#  forces  (second loop of SOLID.compute_stress_accelerations)
# --------------------------------------------------------------------------- #
@wp.func
def _sym3_lambda_max(xx: float, yy: float, zz: float, xy: float, xz: float, yz: float, dim_mode: int) -> float:
    """Largest eigenvalue of a symmetric 3x3 (or 2x2 when dim_mode != 0) matrix."""
    if dim_mode != 0:
        half_tr = 0.5 * (xx + yy)
        half_df = 0.5 * (xx - yy)
        return half_tr + wp.sqrt(half_df * half_df + xy * xy)
    # 3D: 3 Jacobi sweeps (9 Givens rotations) on the 3x3 symmetric matrix
    a00 = xx
    a11 = yy
    a22 = zz
    a01 = xy
    a02 = xz
    a12 = yz
    for _ in range(3):
        if wp.abs(a01) > 1.0e-30:
            tau = (a11 - a00) / (2.0 * a01)
            t = 1.0 / (wp.abs(tau) + wp.sqrt(1.0 + tau * tau))
            if tau < 0.0:
                t = -t
            c = 1.0 / wp.sqrt(1.0 + t * t)
            s = t * c
            a00_n = a00 - t * a01
            a11_n = a11 + t * a01
            a02_n = c * a02 - s * a12
            a12_n = s * a02 + c * a12
            a00 = a00_n
            a11 = a11_n
            a01 = 0.0
            a02 = a02_n
            a12 = a12_n
        if wp.abs(a02) > 1.0e-30:
            tau = (a22 - a00) / (2.0 * a02)
            t = 1.0 / (wp.abs(tau) + wp.sqrt(1.0 + tau * tau))
            if tau < 0.0:
                t = -t
            c = 1.0 / wp.sqrt(1.0 + t * t)
            s = t * c
            a00_n = a00 - t * a02
            a22_n = a22 + t * a02
            a01_n = c * a01 - s * a12
            a12_n = s * a01 + c * a12
            a00 = a00_n
            a22 = a22_n
            a02 = 0.0
            a01 = a01_n
            a12 = a12_n
        if wp.abs(a12) > 1.0e-30:
            tau = (a22 - a11) / (2.0 * a12)
            t = 1.0 / (wp.abs(tau) + wp.sqrt(1.0 + tau * tau))
            if tau < 0.0:
                t = -t
            c = 1.0 / wp.sqrt(1.0 + t * t)
            s = t * c
            a11_n = a11 - t * a12
            a22_n = a22 + t * a12
            a01_n = c * a01 - s * a02
            a02_n = s * a01 + c * a02
            a11 = a11_n
            a22 = a22_n
            a12 = 0.0
            a01 = a01_n
            a02 = a02_n
    return wp.max(a00, wp.max(a11, a22))


@wp.func
def _hg_pair_accel(xi: wp.vec3, xj: wp.vec3, vi: wp.vec3, vj: wp.vec3, gv_i: wp.mat33,
                   gv_j: wp.mat33, wj: float, rho_i: float, rho0_i: float, cp_i: float,
                   D_i: float, D_j: float, hg: float, h: float, V0: float, w0: float,
                   dim_mode: int, axi_cx: int, axi_cr: int, ratio: float) -> wp.vec3:
    """SOLID._hg_rate_accel (and the identical block in compute_stress_accel_task) for a
    same-material pair, `hg` the material's alpha.  `ratio` is _axi_pair_radius_ratio.  The
    damper acts within a material only (CODE_DESCRIPTION 6.9), so the impedance ratio of
    SOLID._hg_impedance_ratio is exactly 1 and is not applied."""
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
        damp = damp * (1.0 - wp.max(D_i, D_j))
        res = damp * r_hat
        if axi_cx != 0:
            res = wp.vec3(res[0] * ratio, res[1], res[2])
        if axi_cr != 0:
            res = wp.vec3(res[0], res[1] * ratio, res[2])
    return res


@wp.func
def _hg_pair_limit(xi: wp.vec3, xj: wp.vec3, wi: float, wj: float, rho_i: float, rho_j: float,
                   rho0: float, cp: float, D_i: float, D_j: float, hg: float, h: float, V0: float,
                   w0: float, dim_mode: int, sub: float) -> float:
    """Factor on the damper term of a same-material pair in a sub-step of length `sub`, so that
    sub (c_ij + c_ji) <= 1, c_ij the coefficient of _hg_pair_accel.  An isolated pair has the
    relative mode -(c_ij + c_ji), which the explicit sub-step amplifies once sub (c_ij + c_ji) > 2,
    and the global hg_rate does not bound it: with (rho0/rho_i)(V_j/V0) ~ 9 in expanded copper
    it reached 2.43 on the EFP Type III deck (reports/efp_investigations_2026-10/efp_investigations_2026-10.md Part X).  On a
    lattice at rho0 the sum is below 0.4 and the factor is exactly 1.  It is the same for i and
    j, so that m_i c_ij stays symmetric and momentum is conserved."""
    r = wp.length(xi - xj)
    W = kern_W(r, h, dim_mode)
    c = hg * (cp / h) * (W / w0) / V0 * rho0 * (wj / rho_i + wi / rho_j) * (1.0 - wp.max(D_i, D_j))
    f = float(1.0)
    if sub * c > 1.0:
        f = 1.0 / (sub * c)
    return f


def _make_rpic_skew_kernel(C):
    THREE = int(C["DIM"] == 0)
    KC = C["KC"]
    OFF_EL, _OFF_ST, OFF_EOS, OFF_DMG = _cm_offsets(C)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def rpic_skew_kernel(
        rforce: wp.array(dtype=vec8),
        s: wp.array(dtype=wp.mat33),
        pressure: wp.array(dtype=float),
        damage_t: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        tau_skew: wp.array(dtype=wp.mat33),
    ):
        """beta_i S_i of Solver.rpicForce from the transmitted deviator of the force and the
        moment matrix and blend that the velocity-gradient pass stored (kernel_math.rpic_skew_stress);
        with the full correction (Solver.fullForce), s_i (L_i - I) from the stored regularised
        inverse, so that the force uses s_i L_i, the adjoint of G L (CODE_DESCRIPTION 6.5)."""
        i = wp.tid()
        rf = rforce[i]
        Es = wp.mat33(rf[1], rf[2], rf[3], rf[2], rf[4], rf[5], rf[3], rf[5], rf[6])
        si = dev_transmitted(s[i], pressure[i], damage_t[i], cm, mat_id[i], OFF_DMG)
        if wp.static(KC == 1):
            tau_skew[i] = si * (Es - wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        elif wp.static(KC == 3):
            tau_skew[i] = congruence_stress_inc(si, Es, rf[0], THREE)
        else:
            tau_skew[i] = rpic_skew_stress(si, Es, rf[0], THREE)

    return rpic_skew_kernel


def _make_forces_kernel(C):
    AVON = C["AVON"]
    BND = C.get("BND", 0)
    AXCR = C["AXCR"]
    AXCX = C["AXCX"]
    DIM = C["DIM"]
    FRAME0, _DMG0 = _hsv_slots(C)
    BGATE = C.get("BGATE", 0)
    HGI = C["HGI"]
    MMASK = C["MMASK"]
    PALE = C["PALE"]
    VISC = C["VISC"]
    VARH = C.get("VARH", 0)
    RIEMANN = C.get("RIEMANN", 0)
    RLIM = C.get("RLIM", 0)
    RCUR = C.get("RCUR", 0)
    CTAN = C.get("CTAN", 0)
    CRN = C.get("CRN", 0)
    ALLOW_NEG = C.get("ALLOW_NEG", 1)
    ORTHO = C.get("ORTHO", 0)
    RFORCE = C.get("RFORCE", 0)
    CPEN = C.get("CPEN", 0)
    OFF_EL, _OFF_ST, OFF_EOS, OFF_DMG = _cm_offsets(C)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def forces_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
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
        cm: wp.array2d(dtype=float),
        msp: wp.array2d(dtype=float),
        temperature: wp.array(dtype=float),
        gravity: wp.vec3,
        dt: float,
        h: float,
        h_p: wp.array(dtype=float),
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
        hg_V0: float,
        hg_w0: float,
        damping: float,
        a: wp.array(dtype=wp.vec3),
        de_int: wp.array(dtype=float),
        de_visc: wp.array(dtype=float),
        av_mu_max: wp.array(dtype=float),
        bnd: BndArgs,
        hg_pow: wp.array(dtype=float),
        hsv: wp.array2d(dtype=float),
        tau_skew: wp.array(dtype=wp.mat33),
        ale_pow: wp.array(dtype=float),
        c_now: wp.array(dtype=float),
        surf_n: wp.array(dtype=wp.vec3),
    ):
        """SOLID.compute_stress_accel_task summed over neighbours, plus the axisymmetric
        geometric source and the damping term.  `HGI` adds the one-stage rate hourglass
        damper (no super-time-stepping) over the same-material pairs, with each material's
        alpha from `cm`; av_alpha or av_beta > 0 adds Monaghan's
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
        si = dev_transmitted(s[i], pressure[i], damage_t[i], cm, mi, OFF_DMG)
        sig_i = si - p_tot_i * eye33()
        du_i = wp.vec3(0.0, 0.0, 0.0)
        if PALE != 0:
            du_i = shift[i] / dt
        eta2 = 0.01 * h * h
        gv_i = grad_v[i]
        D_i = damage[i]
        rho0_i = cm[mi, CM_RHO0]
        cp_i = msp[mi, MSP_C_P]
        # the wave speed of the Riemann impedance: c_p, or under RCUR the present one
        cr_i = cp_i
        if wp.static(RCUR != 0):
            cr_i = c_now[i]

        acc = wp.vec3(0.0, 0.0, 0.0)
        acc_hg = wp.vec3(0.0, 0.0, 0.0)
        acc_ale = wp.vec3(0.0, 0.0, 0.0)
        de = float(0.0)
        dvis = float(0.0)
        mu_max = float(0.0)
        kmom = wp.vec3(0.0, 0.0, 0.0)
        has_nbr = int(0)
        k = nstart[i]
        while k < nstart[i + 1]:
            e = nbr_at(nbr, k)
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
            hh = h
            if wp.static(VARH != 0):
                hh = 0.5 * (h_p[i] + h_p[j])
            if wp.length(r) < hh:
                has_nbr = 1
                gate = int(0)
                if BGATE != 0:
                    if body_id[j] != body_id[i]:
                        gate = 1
                if wp.static(CPEN != 0) and gate != 0:
                    r_len = wp.length(r)
                    d0 = wp.sqrt(hg_V0)
                    if wp.static(DIM == 0):
                        d0 = wp.pow(hg_V0, 1.0 / 3.0)
                    if wp.static(VARH != 0):
                        d0 = d0 * (hh / h)
                    if r_len < d0:
                        delta = d0 - r_len
                        r_hat = r / wp.max(r_len, 1.0e-12)
                        v_n = wp.dot(vj - vi, r_hat)
                        m_eff = (mass_i * m[j]) / wp.max(mass_i + m[j], 1.0e-30)
                        c_bar = 0.5 * (cp_i + msp[mat_id[j], MSP_C_P])
                        omega_c = c_bar / d0
                        fn = wp.max(0.0, m_eff * (omega_c * omega_c * delta + 0.7 * omega_c * v_n))
                        F_c = fn * r_hat
                        acc = acc + F_c / mass_i
                        de = de - 0.5 * wp.dot(F_c, vi - vj) / mass_i
                else:
                    gW = kern_gW(r, hh, DIM)
                    wj = qw(V[j], yj, DIM, r_min)
                    sj = dev_transmitted(sj, pressure[j], damage_t[j], cm, mat_id[j], OFF_DMG)
                    sig_ip = sig_i
                    si_f = si
                    if wp.static(RFORCE != 0):
                        # the skew part beta S of the adjoint force (Solver.rpicForce, CODE_DESCRIPTION
                        # 6.5), on the pairs of one body only: the moment matrix of the rpic
                        # correction counts no other pairs under Contact.gateKinematics
                        own = int(1)
                        if BGATE != 0:
                            if body_id[j] != body_id[i]:
                                own = 0
                        if own != 0:
                            ts_j = tau_skew[j]
                            if mir >= 1:
                                ts_j = mir_cm(ts_j, mir)
                            sj = sj + ts_j
                            sig_ip = sig_i + tau_skew[i]
                            si_f = si + tau_skew[i]
                    if wp.static(RIEMANN != 0):
                        r_len = wp.length(r)
                        r_hat = r / wp.max(r_len, 1.0e-12)
                        cp_j = msp[mat_id[j], MSP_C_P]
                        rho_j = m[j] / V[j]
                        c_dir_i = cr_i
                        c_dir_j = cp_j
                        if wp.static(RCUR != 0):
                            c_dir_j = c_now[j]
                        if wp.static(ORTHO != 0):
                            if cm[mi, CM_K_ELASTIC] > 0.5:
                                c_dir_i = ortho_sound_speed(r_hat, load_mat33(hsv, FRAME0, i), rho_i, cm, mi, OFF_EL)
                            if cm[mat_id[j], CM_K_ELASTIC] > 0.5:
                                r_hat_j = mir_c(r_hat, mir) if mir >= 1 else r_hat
                                c_dir_j = ortho_sound_speed(r_hat_j, load_mat33(hsv, FRAME0, j), rho_j, cm, mat_id[j], OFF_EL)
                        zi = rho_i * c_dir_i
                        zj = rho_j * c_dir_j
                        denom = zi + zj
                        p_star = float(0.0)
                        if denom > 1.0e-12:
                            p_tot_j = pressure[j] + q_visc[j]
                            v_rel_n = wp.dot(vj - vi, r_hat)
                            if wp.static(CRN != 0) and gate != 0:
                                ni = surf_n[i]
                                nj = surf_n[j]
                                if mir >= 1:
                                    nj = mir_c(nj, mir)
                                n_diff = ni - nj
                                nd_len = wp.length(n_diff)
                                if nd_len > 1.0e-6:
                                    n_hat = n_diff / nd_len
                                    if wp.dot(n_hat, r_hat) > 0.0:
                                        v_rel_n = wp.dot(vj - vi, n_hat)
                            lim = float(1.0)
                            if wp.static(RLIM != 0):
                                # Zhang, Hu & Adams (2017): no dissipation in expansion, and
                                # min(eta u_n / c, 1) of it in compression (CODE_DESCRIPTION 6.8)
                                eta = msp[mi, MSP_RIEMANN_ETA]
                                if eta > 0.0 and mat_id[j] == mi:
                                    lim = wp.min(eta * wp.max(v_rel_n, 0.0) / (0.5 * (cp_i + cp_j)), 1.0)
                            p_star = (zi * p_tot_j + zj * p_tot_i + lim * zi * zj * v_rel_n) / denom
                        if wp.static(ALLOW_NEG == 0):
                            p_star = wp.max(p_star, 0.0)
                        f = w_i * wj * ((si_f + sj - 2.0 * p_star * eye33()) * gW)
                    else:
                        sig_j = sj - (pressure[j] + q_visc[j]) * eye33()
                        f = w_i * wj * ((sig_ip + sig_j) * gW)
                    if gate != 0:
                        # r points from j to i: f . r_hat > 0 pushes the pair apart.  A pair that
                        # pulls is dropped and one that pushes is kept whole: its projection onto
                        # r_hat would cut the axial force of a solid in uniaxial compression by
                        # cos^2 on the diagonal pairs (stage 5 record of item 49)
                        r_hat = r / wp.length(r)
                        if wp.dot(f, r_hat) < 0.0:
                            f = wp.vec3(0.0, 0.0, 0.0)
                        elif wp.static(CTAN != 0):
                            # Contact.tangential 'dropped': no shear across the contact
                            f = wp.dot(f, r_hat) * r_hat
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
                        eta2p = eta2
                        if wp.static(VARH != 0):
                            eta2p = 0.01 * hh * hh
                        a_m = (morris_d * viscosity * wj * v_xy / (wp.dot(r, r) + eta2p)) * gW
                        acc = acc + a_m
                        if VISC != 0:
                            w_m = -0.5 * wp.dot(a_m, vi - vj)
                            de = de + w_m
                            dvis = dvis - w_m

                    if AVON != 0:
                        v_ij_r = wp.dot(vi - vj, r)
                        if v_ij_r < 0.0:
                            mu = hh * v_ij_r / (wp.dot(r, r) + av_eps * hh * hh)
                            rho_bar = 0.5 * (rho_i + m[j] / V[j])
                            mj = mat_id[j]
                            c_bar = 0.5 * (cp_i + msp[mj, MSP_C_P])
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

                    if HGI != 0 and gate == 0 and mat_id[j] == mi:
                        Tm_i = cm[mi, CM_TM]
                        molten = Tm_i > 0.0 and (temperature[i] >= Tm_i or temperature[j] >= Tm_i)
                        if not molten:
                            V0p = hg_V0
                            w0p = hg_w0
                            if wp.static(VARH != 0):
                                # the reference cell dx_ij^d and W(dx_ij; h_ij) of the pair (SOLID._hg_pair_lengths)
                                sp = hh / h
                                sd = sp * sp
                                if DIM == 0:
                                    sd = sd * sp
                                V0p = hg_V0 * sd
                                w0p = hg_w0 / sd
                            a_hg = _hg_pair_accel(xi, xj, vi, vj, gv_i, gv_j, wj, rho_i,
                                                  rho0_i, cp_i, D_i, damage[j], msp[mi, MSP_HG_ALPHA],
                                                  hh, V0p, w0p, DIM, AXCX,
                                                  AXCR, ratio)
                            acc = acc + a_hg
                            acc_hg = acc_hg + a_hg

                    if PALE != 0:
                        rho_j = m[j] / V[j]
                        div_rho_v_du = ((rho_j * wp.dot(du_j, gW)) * vj
                                        - (rho_i * wp.dot(du_i, gW)) * vi)
                        div_rho_du = wp.dot(rho_j * du_j - rho_i * du_i, gW)
                        a_ale = wj * (div_rho_v_du - vi * div_rho_du) / rho_i
                        acc = acc + a_ale
                        acc_ale = acc_ale + a_ale
            k += wp.int64(1)

        if wp.static(BND != 0):
            # The boundary particles (mesh_boundary.py): the stress pair force with their
            # extrapolated stress, gated as across two bodies, and Monaghan's term with their velocity and density; no
            # Morris and no hourglass term across the wall, and no ALE term (no shift).  A
            # boundary particle has no e_int, so the whole work of the pair goes to particle i,
            # measured against the wall velocity: KE and e_int then change by the wall's power
            # f . v_w, zero for a static body (CODE_DESCRIPTION 4.6).  The reaction,
            # -m_i times the pair's acceleration, reflected back from an image, goes to fb[b].
            k = bnd.bstart[i]
            while k < bnd.bstart[i + 1]:
                e = nbr_at(bnd.bnbr, k)
                bi = e & NB_MASK
                mir = (e >> NB_SHIFT) & MMASK
                xbb = bnd.xb[bi]
                yj = xbb[1]
                xj = mir_c(xbb, mir)
                vj = mir_c(bnd.vb[bi], mir)
                vw = mir_c(bnd.vwb[bi], mir)
                sig_j = mir_cm(bnd.sigb[bi], mir)
                r = xi - xj
                hb = h
                if wp.static(VARH != 0):
                    hb = 0.5 * (h_p[i] + h)
                if wp.length(r) < hb:
                    has_nbr = 1
                    gW = kern_gW(r, hb, DIM)
                    wj = qw(bnd.Vb[bi], yj, DIM, r_min)
                    if wp.static(RIEMANN != 0):
                        r_len = wp.length(r)
                        r_hat = r / wp.max(r_len, 1.0e-12)
                        zi = rho_i * cr_i
                        if wp.static(ORTHO != 0):
                            if cm[mi, CM_K_ELASTIC] > 0.5:
                                zi = rho_i * ortho_sound_speed(r_hat, load_mat33(hsv, FRAME0, i), rho_i, cm, mi, OFF_EL)
                        pb = -(sig_j[0, 0] + sig_j[1, 1] + sig_j[2, 2]) / 3.0
                        s_b = sig_j + pb * eye33()
                        v_rel_n = wp.dot(vj - vi, r_hat)
                        p_star = 0.5 * (p_tot_i + pb) + 0.5 * zi * v_rel_n
                        if wp.static(ALLOW_NEG == 0):
                            p_star = wp.max(p_star, 0.0)
                        f = w_i * wj * ((si + s_b - 2.0 * p_star * eye33()) * gW)
                    else:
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
                            mu = hb * v_ij_r / (wp.dot(r, r) + av_eps * hb * hb)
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
                k += wp.int64(1)

        if DIM == 2 and has_nbr != 0:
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
        if HGI != 0:
            # the damper's specific power; the step banks m times it into HE with the dt it
            # chooses after this pass, the dt over which the advance applies acc_hg (TODO 62)
            hg_pow[i] = -wp.dot(acc_hg, vi)
        if PALE != 0:
            # the specific power of the ALE momentum transport, which no store books
            # (CODE_DESCRIPTION 7); banked as hg_pow is
            ale_pow[i] = wp.dot(acc_ale, vi)

    return forces_kernel


# --------------------------------------------------------------------------- #
#  timestep  (DSPH.compute_adaptive_dt with SOLID.compute_dt_task)
# --------------------------------------------------------------------------- #
@wp.kernel
def mg_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                 e_int: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                 cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float), off_eos: int,
                 hsv: wp.array2d(dtype=float), out: wp.array(dtype=float),
                 h_p: wp.array(dtype=float), varh: int):
    """SOLID.clamp_dt_mie_gruneisen: max over MG particles of c^2 + (4/3) G / rho, with varh
    divided by h_i^2."""
    i = wp.tid()
    mi = mat_id[i]
    if int(cm[mi, CM_K_EOS]) == EOS_MG:
        rho = m[i] / V[i]
        c_sq = ueos_bulk_csq_mie_gruneisen(rho, cm[mi, CM_RHO0], e_int[i], cm, mi, off_eos, hsv, 0, i)
        if cm[mi, CM_K_ELASTIC] > 0.5:
            rho0 = cm[mi, CM_RHO0]
            cp_max = msp[mi, MSP_C_P]
            C1 = cm[mi, off_eos + MG_C1]
            c_sq = c_sq + wp.max(0.0, (rho0 * cp_max * cp_max - C1) / rho)
        else:
            G = cm[mi, CM_G]
            if G > 0.0:
                c_sq = c_sq + (4.0 / 3.0) * G / rho
        if varh != 0:
            c_sq = c_sq / (h_p[i] * h_p[i])
        wp.atomic_max(out, 0, c_sq)


@wp.kernel
def hjc_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                  hsv: wp.array2d(dtype=float), mat_id: wp.array(dtype=int),
                  cm: wp.array2d(dtype=float), off_eos: int, out: wp.array(dtype=float),
                  h_p: wp.array(dtype=float), varh: int):
    """SOLID.clamp_dt_hjc: max over HJC particles of K_t/rho0 + (4/3) G / rho, with varh
    divided by h_i^2."""
    i = wp.tid()
    mi = mat_id[i]
    if int(cm[mi, CM_K_EOS]) == EOS_HJC:
        rho0 = cm[mi, CM_RHO0]
        rho = m[i] / V[i]
        c_sq = ueos_bulk_csq_hjc(rho, rho0, 0.0, cm, mi, off_eos, hsv, 0, i) + (4.0 / 3.0) * cm[mi, CM_G] / rho
        if varh != 0:
            c_sq = c_sq / (h_p[i] * h_p[i])
        wp.atomic_max(out, 0, c_sq)


@wp.kernel
def ldf_dt_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                  mat_id: wp.array(dtype=int), cm: wp.array2d(dtype=float), off_eos: int,
                  out: wp.array(dtype=float), h_p: wp.array(dtype=float), varh: int):
    """The foam counterpart of clamp_dt_hjc: max over LDF particles of the signal speed squared
    of ldf_sound_speed_sq (skeleton K / rho, air tangent, and the (4/3) G / rho shear, all three
    already inside), with varh divided by h_i^2.  The air term grows without bound as the cells
    close, so this clamp, not the host-side c_signal, is what keeps the step stable in the crush."""
    i = wp.tid()
    mi = mat_id[i]
    if int(cm[mi, CM_K_EOS]) == EOS_LDF:
        rho0 = cm[mi, CM_RHO0]
        rho = m[i] / V[i]
        c_sq = ldf_sound_speed_sq(rho, rho0, cm, mi, off_eos)
        if varh != 0:
            c_sq = c_sq / (h_p[i] * h_p[i])
        wp.atomic_max(out, 0, c_sq)


@wp.kernel
def sound_speed_kernel(V: wp.array(dtype=float), m: wp.array(dtype=float),
                       e_int: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                       cm: wp.array2d(dtype=float), msp: wp.array2d(dtype=float), off_eos: int,
                       hsv: wp.array2d(dtype=float), c_now: wp.array(dtype=float)):
    """The present signal speed of every particle, for the impedance rho c of the Riemann solver
    under Solver.riemannSoundSpeed 'current': the speeds that bound the time step for the
    state-dependent EOS (ldf_dt_kernel, mg_dt_kernel, hjc_dt_kernel), and the fixed c_p of the
    material for every other EOS."""
    i = wp.tid()
    mi = mat_id[i]
    c = msp[mi, MSP_C_P]
    kind = int(cm[mi, CM_K_EOS])
    rho = m[i] / V[i]
    rho0 = cm[mi, CM_RHO0]
    if kind == EOS_LDF:
        c = wp.sqrt(wp.max(ldf_sound_speed_sq(rho, rho0, cm, mi, off_eos), 0.0))
    elif kind == EOS_MG:
        c_sq = ueos_bulk_csq_mie_gruneisen(rho, rho0, e_int[i], cm, mi, off_eos, hsv, 0, i)
        if cm[mi, CM_K_ELASTIC] > 0.5:
            cp_max = msp[mi, MSP_C_P]
            C1 = cm[mi, off_eos + MG_C1]
            c_sq = c_sq + wp.max(0.0, (rho0 * cp_max * cp_max - C1) / rho)
        else:
            c_sq = c_sq + (4.0 / 3.0) * cm[mi, CM_G] / rho
        c = wp.sqrt(wp.max(c_sq, 0.0))
    elif kind == EOS_HJC:
        c_sq = ueos_bulk_csq_hjc(rho, rho0, 0.0, cm, mi, off_eos, hsv, 0, i) + (4.0 / 3.0) * cm[mi, CM_G] / rho
        c = wp.sqrt(wp.max(c_sq, 0.0))
    c_now[i] = c


@wp.kernel
def erosion_cap_kernel(m: wp.array(dtype=float), mat_id: wp.array(dtype=int),
                       cm: wp.array2d(dtype=float), j_min: float, j_max: float,
                       V: wp.array(dtype=float)):
    """SOLID.apply_erosion under mode 'cap': J = V rho0/m clamped into [j_min, j_max], and a
    NaN J reset to 1."""
    i = wp.tid()
    V0 = m[i] / cm[mat_id[i], CM_RHO0]
    J = V[i] / V0
    nan_J = wp.isnan(J)
    if nan_J or J < j_min or J > j_max:
        V_new = wp.min(wp.max(J, j_min), j_max) * V0
        if nan_J:
            V_new = V0
        V[i] = V_new


@wp.kernel
def bulk_dt_kernel(grad_v: wp.array(dtype=wp.mat33), mat_id: wp.array(dtype=int),
                   msp: wp.array2d(dtype=float), q_bulk: float, q_length: float,
                   out: wp.array(dtype=float), h_p: wp.array(dtype=float), h_ref: float,
                   varh: int):
    """SOLID.clamp_dt_bulk_viscosity: max over compressing particles of Q + sqrt(Q^2 + c_p^2),
    Q = C_Q l |div v|; with varh l is the particle's own and the maximum is of the speed / h_i."""
    i = wp.tid()
    div_v = wp.trace(grad_v[i])
    if div_v < 0.0:
        ql = q_length
        if varh != 0:
            ql = q_length * (h_p[i] / h_ref)
        q_c = q_bulk * ql * (-div_v)
        c_i = msp[mat_id[i], MSP_C_P]
        c_e = q_c + wp.sqrt(q_c * q_c + c_i * c_i)
        if varh != 0:
            c_e = c_e / h_p[i]
        wp.atomic_max(out, 0, c_e)


@wp.func
def _finite3(a: wp.vec3) -> bool:
    return not (wp.isnan(a[0]) or wp.isnan(a[1]) or wp.isnan(a[2])
                or wp.isinf(a[0]) or wp.isinf(a[1]) or wp.isinf(a[2]))


def _make_dt_reduce_kernel(C):
    MMASK = C["MMASK"]
    PAIR = C["PAIR"]
    VARH = C.get("VARH", 0)
    RIEMANN = C.get("RIEMANN", 0)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def dt_reduce_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        pressure: wp.array(dtype=float),
        a: wp.array(dtype=wp.vec3),
        mat_id: wp.array(dtype=int),
        h: float,
        h_p: wp.array(dtype=float),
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
        if wp.static(VARH == 0):
            wp.atomic_max(max_accel, 0, wp.length(ai))
        else:
            # with a per-particle h the maxima are of a_i/h_i and (c_i/h_i)^2, so that the
            # step is min_i over the particle's own CFL h_i/c_i (DSPH.compute_adaptive_dt)
            hi_ = h_p[i]
            wp.atomic_max(max_accel, 0, wp.length(ai) / hi_)
            if PAIR == 0:
                wp.atomic_max(max_c_sq, 0, c_signal * c_signal / (hi_ * hi_))
        if PAIR != 0:
            c_sq = c_signal * c_signal
            p_i = pressure[i]
            rho_i = m[i] / V[i]
            k = nstart[i]
            while k < nstart[i + 1]:
                e = nbr_at(nbr, k)
                j = e & NB_MASK
                mir = (e >> NB_SHIFT) & MMASK
                xj = x[j]
                if mir >= 1:
                    xj = mir_c(xj, mir)
                hh = h
                if wp.static(VARH != 0):
                    hh = 0.5 * (h_p[i] + h_p[j])
                if wp.length(xi - xj) < hh:
                    if PAIR == 2 or mat_id[j] == mat_id[i]:
                        drho = wp.abs(rho_i - m[j] / V[j])
                        if drho > rho_eps:
                            c2 = wp.abs(p_i - pressure[j]) / drho
                            if c2 > c_sq:
                                c_sq = c2
                k += wp.int64(1)
            if wp.static(VARH != 0):
                c_sq = c_sq / (h_p[i] * h_p[i])
            wp.atomic_max(max_c_sq, 0, c_sq)

        if wp.static(RIEMANN != 0):
            c_sq_r = c_signal * c_signal
            vi = v[i]
            k = nstart[i]
            while k < nstart[i + 1]:
                e = nbr_at(nbr, k)
                j = e & NB_MASK
                mir = (e >> NB_SHIFT) & MMASK
                xj = x[j]
                vj = v[j]
                if mir >= 1:
                    xj = mir_c(xj, mir)
                    vj = mir_c(vj, mir)
                hh = h
                if wp.static(VARH != 0):
                    hh = 0.5 * (h_p[i] + h_p[j])
                r = xi - xj
                r_len = wp.length(r)
                if r_len < hh and r_len > 1.0e-12:
                    r_hat = r / r_len
                    v_app = wp.dot(vj - vi, r_hat)
                    if v_app > 0.0:
                        v_sig = c_signal + v_app
                        v_sig_sq = v_sig * v_sig
                        if v_sig_sq > c_sq_r:
                            c_sq_r = v_sig_sq
                k += wp.int64(1)
            if wp.static(VARH != 0):
                c_sq_r = c_sq_r / (h_p[i] * h_p[i])
            wp.atomic_max(max_c_sq, 0, c_sq_r)

    return dt_reduce_kernel


# --------------------------------------------------------------------------- #
#  hourglass operator  (SOLID.compute_hg_accel, sts_stage, advect_*)
# --------------------------------------------------------------------------- #
def _make_hg_star_rate_kernel(C):
    BGATE = C.get("BGATE", 0)
    DIM = C["DIM"]
    MMASK = C["MMASK"]
    VARH = C.get("VARH", 0)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def hg_star_rate_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        damage: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        body_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        msp: wp.array2d(dtype=float),
        temperature: wp.array(dtype=float),
        h: float,
        h_p: wp.array(dtype=float),
        V0: float,
        w0: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        star_rate: wp.array(dtype=float),
    ):
        """Local Gershgorin star-rate bound R_i = (2/m_i) lambda_max(sum_j K_ij e_ij (x) e_ij)."""
        i = wp.tid()
        xi = x[i]
        Vi = V[i]
        wi = qw(Vi, xi[1], DIM, r_min)
        mi = mat_id[i]
        rho0_i = cm[mi, CM_RHO0]
        cp_i = msp[mi, MSP_C_P]
        hg_i = msp[mi, MSP_HG_ALPHA]
        D_i = damage[i]
        Tm_i = cm[mi, CM_TM]
        xx = float(0.0)
        yy = float(0.0)
        zz = float(0.0)
        xy = float(0.0)
        xz = float(0.0)
        yz = float(0.0)
        k = nstart[i]
        while k < nstart[i + 1]:
            e = nbr_at(nbr, k)
            j = e & NB_MASK
            mir = (e >> NB_SHIFT) & MMASK
            xj = x[j]
            if mir >= 1:
                xj = mir_c(xj, mir)
            gate = int(0)
            if BGATE != 0:
                if body_id[j] != body_id[i]:
                    gate = 1
            if mat_id[j] != mi:
                gate = 1
            hh = h
            if wp.static(VARH != 0):
                hh = 0.5 * (h_p[i] + h_p[j])
            rv = xj - xi
            rn = wp.length(rv)
            if rn > 1.0e-9 and rn < hh and gate == 0:
                molten = Tm_i > 0.0 and (temperature[i] >= Tm_i or temperature[j] >= Tm_i)
                if not molten:
                    V0p = V0
                    w0p = w0
                    if wp.static(VARH != 0):
                        sp = hh / h
                        sd = sp * sp
                        if DIM == 0:
                            sd = sd * sp
                        V0p = V0 * sd
                        w0p = w0 / sd
                    Vj = V[j]
                    wj = qw(Vj, xj[1], DIM, r_min)
                    W_ij = kern_W(rn, hh, DIM)
                    K_ij = hg_i * (cp_i / hh) * (W_ij / w0p) / V0p * rho0_i * 0.5 * (Vi * wj + Vj * wi) * (1.0 - wp.max(D_i, damage[j]))
                    eh = rv / rn
                    xx += K_ij * eh[0] * eh[0]
                    yy += K_ij * eh[1] * eh[1]
                    xy += K_ij * eh[0] * eh[1]
                    if DIM == 0:
                        zz += K_ij * eh[2] * eh[2]
                        xz += K_ij * eh[0] * eh[2]
                        yz += K_ij * eh[1] * eh[2]
            k += wp.int64(1)
        lmax = _sym3_lambda_max(xx, yy, zz, xy, xz, yz, DIM)
        star_rate[i] = (2.0 / m[i]) * wp.max(lmax, 0.0)

    return hg_star_rate_kernel


def _make_hg_accel_kernel(C):
    AXCR = C["AXCR"]
    AXCX = C["AXCX"]
    BGATE = C.get("BGATE", 0)
    DIM = C["DIM"]
    HG_BOUNDED = C.get("HG_BOUNDED", 0)
    HG_GATE = C.get("HG_GATE", 0)
    MMASK = C["MMASK"]
    VARH = C.get("VARH", 0)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def hg_accel_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        yb: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        grad_v: wp.array(dtype=wp.mat33),
        damage: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        body_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        msp: wp.array2d(dtype=float),
        temperature: wp.array(dtype=float),
        h: float,
        h_p: wp.array(dtype=float),
        V0: float,
        w0: float,
        dim_mode: int,
        mmask: int,
        r_min: float,
        axi_cx: int,
        axi_cr: int,
        sub: float,
        star_rate: wp.array(dtype=float),
        lim_beta: float,
        theta_over_sub: float,
        hg_a: wp.array(dtype=wp.vec3),
    ):
        """hg_a <- M hg_yb (SOLID.compute_hg_accel with _hg_rate_accel) over the
        same-material pairs, with the material's alpha; no term across two materials, nor
        across two bodies under Contact.bodies (BGATE, as in forces_kernel).  Each pair term
        is scaled by _hg_pair_limit for the sub-step length `sub`."""
        i = wp.tid()
        xi = x[i]
        vi = yb[i]
        gv_i = grad_v[i]
        rho_i = m[i] / V[i]
        mi = mat_id[i]
        rho0_i = cm[mi, CM_RHO0]
        cp_i = msp[mi, MSP_C_P]
        hg_i = msp[mi, MSP_HG_ALPHA]
        D_i = damage[i]
        ri = r_axi(xi[1], r_min)
        acc = wp.vec3(0.0, 0.0, 0.0)
        k = nstart[i]
        while k < nstart[i + 1]:
            e = nbr_at(nbr, k)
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
            if mat_id[j] != mi:
                gate = 1
            hh = h
            if wp.static(VARH != 0):
                hh = 0.5 * (h_p[i] + h_p[j])
            if wp.length(xi - xj) < hh and gate == 0:
                Tm_i = cm[mi, CM_TM]
                molten = Tm_i > 0.0 and (temperature[i] >= Tm_i or temperature[j] >= Tm_i)
                if not molten:
                    V0p = V0
                    w0p = w0
                    if wp.static(VARH != 0):
                        sp = hh / h
                        sd = sp * sp
                        if DIM == 0:
                            sd = sd * sp
                        V0p = V0 * sd
                        w0p = w0 / sd
                    ratio = float(1.0)
                    if DIM == 2:
                        ratio = 0.5 * (ri + r_axi(yj, r_min)) / ri
                    Vi = V[i]
                    wi = qw(Vi, xi[1], DIM, r_min)
                    Vj = V[j]
                    wj = qw(Vj, yj, DIM, r_min)
                    if wp.static(HG_BOUNDED != 0):
                        rv_b = xj - xi
                        rn_b = wp.length(rv_b)
                        if rn_b > 1.0e-9:
                            eh_b = rv_b / rn_b
                            u_b = wp.dot(vj - vi, eh_b)
                            d_b = wp.dot((vj - vi) - 0.5 * (gv_i + gv_j) * rv_b, eh_b)
                            if d_b * u_b > 0.0:
                                sgn_b = float(1.0)
                                if u_b < 0.0:
                                    sgn_b = -1.0
                                d_lim = sgn_b * wp.min(d_b * sgn_b, (1.0 + lim_beta) * wp.abs(u_b))
                                W_b = kern_W(rn_b, hh, DIM)
                                K_b = hg_i * (cp_i / hh) * (W_b / w0p) / V0p * rho0_i * 0.5 * (Vi * wj + Vj * wi) * (1.0 - wp.max(D_i, damage[j]))
                                f_b = float(1.0)
                                rmax_b = wp.max(star_rate[i], star_rate[j])
                                if theta_over_sub > 0.0 and rmax_b > 0.0:
                                    f_b = wp.min(1.0, theta_over_sub / rmax_b)
                                acc = acc + (f_b * K_b / m[i]) * d_lim * eh_b
                    else:
                        f = _hg_pair_limit(xi, xj, wi, wj, rho_i,
                                           m[j] / Vj, rho0_i, cp_i, D_i, damage[j], hg_i, hh,
                                           V0p, w0p, DIM, sub)
                        if wp.static(HG_GATE != 0):
                            rv_g = xj - xi
                            rn_g = wp.length(rv_g)
                            if rn_g > 1.0e-9:
                                eh_g = rv_g / rn_g
                                vp_g = wp.dot(vj - vi, eh_g)
                                dg_g = wp.dot((vj - vi) - 0.5 * (gv_i + gv_j) * rv_g, eh_g)
                                if dg_g * vp_g > 0.0:
                                    acc = acc + f * _hg_pair_accel(xi, xj, vi, vj, gv_i, gv_j, wj, rho_i,
                                                                   rho0_i, cp_i, D_i, damage[j], hg_i, hh, V0p,
                                                                   w0p, DIM, AXCX, AXCR, ratio)
                        else:
                            acc = acc + f * _hg_pair_accel(xi, xj, vi, vj, gv_i, gv_j, wj, rho_i,
                                                           rho0_i, cp_i, D_i, damage[j], hg_i, hh, V0p,
                                                           w0p, DIM, AXCX, AXCR, ratio)
            k += wp.int64(1)
        hg_a[i] = acc

    return hg_accel_kernel


def _make_gnog_kernel(C):
    BGATE = C.get("BGATE", 0)
    DIM = C["DIM"]
    VARH = C.get("VARH", 0)

    @wp.kernel(enable_backward=False, module="unique",
               module_options={"fast_math": bool(C.get("FAST", 1))})
    def gnog_kernel(
        nstart: wp.array(dtype=wp.int64),
        nbr: wp.array2d(dtype=int),
        x: wp.array(dtype=wp.vec3),
        v: wp.array(dtype=wp.vec3),
        V: wp.array(dtype=float),
        m: wp.array(dtype=float),
        grad_v: wp.array(dtype=wp.mat33),
        damage: wp.array(dtype=float),
        mat_id: wp.array(dtype=int),
        body_id: wp.array(dtype=int),
        cm: wp.array2d(dtype=float),
        temperature: wp.array(dtype=float),
        h: float,
        h_p: wp.array(dtype=float),
        xi_g: float,
        dt: float,
        da: wp.array(dtype=wp.vec3),
        r_acc: wp.array(dtype=wp.float64),
    ):
        """Hourglass.form "gnogA" (Zhang et al. 2026, Eq. 44 to 49, Algorithm 2; CODE_DESCRIPTION
        6.9): the increment da_i = xi_G G (dt / rho_i) Sum_j (vh_ij . e_ij) / r_ij V_j grad_i W_ij of
        the penalty acceleration, vh_ij = v_ij - (grad v_i + grad v_j) r_ij / 2, over the pairs the
        damper takes (one material, one body under BGATE, not molten, weighted by 1 - max D); and
        the Rodrigues rotation of the spin of grad v_i over dt, added into r_acc (9 components)."""
        i = wp.tid()
        xi = x[i]
        vi = v[i]
        gv_i = grad_v[i]
        mi = mat_id[i]
        D_i = damage[i]
        acc = wp.vec3(0.0, 0.0, 0.0)
        if m[i] > 0.0:
            k = nstart[i]
            while k < nstart[i + 1]:
                j = nbr_at(nbr, k) & NB_MASK
                xj = x[j]
                gate = int(0)
                if BGATE != 0:
                    if body_id[j] != body_id[i]:
                        gate = 1
                if mat_id[j] != mi:
                    gate = 1
                hh = h
                if wp.static(VARH != 0):
                    hh = 0.5 * (h_p[i] + h_p[j])
                r = xi - xj
                rn = wp.length(r)
                if rn > 1.0e-9 and rn < hh and gate == 0:
                    Tm_i = cm[mi, CM_TM]
                    molten = Tm_i > 0.0 and (temperature[i] >= Tm_i or temperature[j] >= Tm_i)
                    if not molten:
                        vh = (vi - v[j]) - 0.5 * (gv_i + grad_v[j]) * r
                        acc = acc + (wp.dot(vh, r) / (rn * rn) * V[j]
                                     * (1.0 - wp.max(D_i, damage[j]))) * kern_gW(r, hh, DIM)
                k += wp.int64(1)
            da[i] = (xi_g * cm[mi, CM_G] * dt * V[i] / m[i]) * acc
        else:
            da[i] = acc
        Om = 0.5 * (gv_i - wp.transpose(gv_i))
        w = wp.length(wp.vec3(Om[2, 1], Om[0, 2], Om[1, 0]))
        R = wp.identity(n=3, dtype=float)
        if w * dt > 1.0e-12:
            R = R + (wp.sin(w * dt) / w) * Om + ((1.0 - wp.cos(w * dt)) / (w * w)) * (Om * Om)
        for a in range(3):
            for b in range(3):
                wp.atomic_add(r_acc, acc_slot(3 * a + b, i), wp.float64(R[a, b]))

    return gnog_kernel


@wp.kernel
def gnog_rbar_kernel(r_acc: wp.array(dtype=wp.float64), inv_n: float, rbar: wp.array(dtype=wp.mat33)):
    """rbar[0] = (1/N) Sum_i R_i, the average rotation of Zhang et al. (2026), Eq. 41, summed over
    the slots in a fixed order."""
    R = wp.mat33(0.0)
    for a in range(3):
        for b in range(3):
            t = wp.float64(0.0)
            for k in range(ACC_SLOTS):
                t = t + r_acc[(3 * a + b) * ACC_SLOTS + k]
            R[a, b] = float(t) * inv_n
    rbar[0] = R


@wp.kernel
def gnog_apply_kernel(rbar: wp.array(dtype=wp.mat33), da: wp.array(dtype=wp.vec3),
                      m: wp.array(dtype=float), v: wp.array(dtype=wp.vec3), dt: float,
                      ahat: wp.array(dtype=wp.vec3), a: wp.array(dtype=wp.vec3),
                      w_acc: wp.array(dtype=wp.float64)):
    """ahat_i <- Rbar ahat_i + da_i (Zhang et al. 2026, Eq. 47), added to the acceleration; its work
    Sum dt m v . ahat, which no store books, into w_acc (SolidStep.gnog_work)."""
    i = wp.tid()
    ah = rbar[0] * ahat[i] + da[i]
    ahat[i] = ah
    a[i] = a[i] + ah
    wp.atomic_add(w_acc, acc_slot(0, i), wp.float64(dt * m[i]) * wp.float64(wp.dot(ah, v[i])))


@wp.kernel
def sts_stage_kernel(yb: wp.array(dtype=wp.vec3), hg_a: wp.array(dtype=wp.vec3), sub: float):
    """SOLID.sts_stage at (mu, nu) = (1, 0): every particle, constrained ones included."""
    i = wp.tid()
    yb[i] = yb[i] + sub * hg_a[i]


@wp.kernel
def hg_hold_kernel(bc_flag: wp.array(dtype=int), m: wp.array(dtype=float),
                   yb: wp.array(dtype=wp.vec3), sub: float, hg_a: wp.array(dtype=wp.vec3),
                   w_grip: wp.array(dtype=wp.float64)):
    """Hourglass.superTimeStepping.holdConstrained: no damper acceleration on the components a
    displacement constraint prescribes, so that they keep through the sub-steps the prescribed
    velocity the damper is given for them (SolidStep._damper_apply). w_grip accumulates the work
    a moving constraint does on the material through the damper in this sub-step,
    -sub m a.v over the held components: the kinetic-energy drop of the free particles is the
    dissipation minus this work, so _hg_grip_bank_kernel adds it to HE and to the constraint work."""
    i = wp.tid()
    flag = bc_flag[i]
    if flag != 0:
        a = hg_a[i]
        v = yb[i]
        w = float(0.0)
        for d in range(3):
            if (flag & (1 << d)) != 0:
                w = w - sub * m[i] * a[d] * v[d]
                a[d] = 0.0
        hg_a[i] = a
        if w != 0.0:
            wp.atomic_add(w_grip, 0, wp.float64(w))


@wp.kernel
def _hg_grip_bank_kernel(w_grip: wp.array(dtype=wp.float64), he: wp.array(dtype=wp.float64),
                         bc_work: wp.array(dtype=wp.float64)):
    """holdConstrained: the work of a moving constraint through the damper into HE (so that HE is
    the dissipation) and into the constraint work (so that the balance closes)."""
    w = w_grip[0]
    he[0] = he[0] + w
    bc_work[0] = bc_work[0] + w
    w_grip[0] = wp.float64(0.0)


@wp.kernel
def hg_restore_kernel(bc_flag: wp.array(dtype=int), v_before: wp.array(dtype=wp.vec3),
                      yb: wp.array(dtype=wp.vec3)):
    """holdConstrained: the constrained components of yb set to those of v_before (the
    prescribed velocity at the start of the step on entry to the damper, the particle's own
    velocity on exit)."""
    i = wp.tid()
    flag = bc_flag[i]
    if flag != 0:
        v = yb[i]
        vb = v_before[i]
        for d in range(3):
            if (flag & (1 << d)) != 0:
                v[d] = vb[d]
        yb[i] = v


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
    NLEV = C.get("NLEV", 1)
    VARH = C.get("VARH", 0)
    XVR = float(C.get("XVR", 0.0))
    # Shifting.pairs 'sameMaterial': no neighbour of another material enters the shift
    PSAME = C.get("PSAME", 0)
    # Shifting.gripHold: hold the surface particles flagged in ghold
    GHOLD = C.get("GHOLD", 0)
    # the initial relaxation (DSPH._relax_pass): the drive -h_i^2 S_i in place of the shift
    RELAX = C.get("RELAX", 0)
    # Contact.gateKinematics: the shift counts the particle's own body only, and a particle with
    # a neighbour of another body takes its surface treatment from the gated moment matrix
    # (CODE_DESCRIPTION 6.10)
    SGATE = int(C.get("KGATE", 0) != 0 and RELAX == 0)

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
        cm: wp.array2d(dtype=float),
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
        grids: wp.array(dtype=wp.uint64),
        lev_off: wp.array(dtype=int),
        lev_h: wp.array(dtype=float),
        lev_lo: wp.array(dtype=wp.vec3),
        lev_hi: wp.array(dtype=wp.vec3),
        h_p: wp.array(dtype=float),
        h_max: float,
        ghold: wp.array(dtype=int),
        relax_beta: float,
        relax_res: wp.array(dtype=float),
        body_id: wp.array(dtype=int),
    ):
        """First pass of DSPH.apply_pst: the shift of every particle, stored in `shift`.
        With BND the boundary particles count as neighbours, so that the shift does not take
        a mesh wall for a free surface.  With VARH the neighbours are found on the grid levels
        of the list (CODE_DESCRIPTION 4.3), each pair at h_ij and W(dx_ij; h_ij), and the
        prefactor and the cap use the particle's own h_i and dx_i (DSPH.apply_pst).  With RELAX
        it is DSPH._relax_pass: the drive g = -h_i^2 S_i under the same constraints, its
        residual |g| / dx_i in relax_res, and the move relax_beta g capped at max_shift dx_i.

        With SGATE (Contact.gateKinematics) a neighbour of another body is skipped, as in the
        velocity gradient and the volume rate, and a particle that has such a neighbour is
        treated by the smallest eigenvalue of its gated moment matrix Eg = Sum_j w_j (x_j - x_i)
        (x) grad W_ij, with the direction of Sum_j w_j grad W_ij as its surface normal: to its own
        body a contact face is a free surface, which the ungated lambda does not see."""
        i = wp.tid()
        xi = x[i]
        W_dx0 = kern_W(dx0, h, DIM)
        raw = wp.vec3(0.0, 0.0, 0.0)
        Eg = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ng = wp.vec3(0.0, 0.0, 0.0)
        other = int(0)
        hi = h
        if wp.static(VARH != 0):
            hi = h_p[i]
        if wp.static(VARH == 0):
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
                            keep = vr_keep(i, j, V, mat_id, XVR)
                            if wp.static(SGATE != 0):
                                if r_norm < h and body_id[j] != body_id[i]:
                                    keep = 0
                                    other = 1
                            if wp.static(PSAME != 0):
                                if mat_id[j] != mat_id[i]:
                                    keep = 0
                            if r_norm < h and keep != 0:
                                gW = kern_gW(r, h, DIM)
                                W_ij = kern_W(r_norm, h, DIM)
                                f_ij = float(0.0)
                                if W_dx0 > 1.0e-10:
                                    f_ij = pst_R * wp.pow(W_ij / W_dx0, pst_n)
                                if wp.static(SGATE != 0):
                                    wgj = qw(V[j], yj, DIM, r_min)
                                    Eg = Eg + wgj * wp.outer(-r, gW)
                                    ng = ng + wgj * gW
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
        else:
            for mir in range(4):
                do_loop = int(1)
                qp = xi
                if mir >= 1:
                    do_loop = mir_on(xi, mir, MMASK, 0.5 * (hi + h_max))
                    qp = mir_c(xi, mir)
                if do_loop != 0:
                    for lev in range(NLEV):
                        off = lev_off[lev]
                        rq = 0.5 * (hi + lev_h[lev])
                        # the bounds are of the positions the grids were built from, before
                        # the drift; the margin covers the step's displacement
                        if level_reached(qp, 1.1 * rq, lev_lo[lev], lev_hi[lev]) != 0:
                            q = wp.hash_grid_query(grids[lev], qp, rq)
                            kq = int(0)
                            while wp.hash_grid_query_next(q, kq):
                                j = kq + off
                                if j != i or mir >= 1:
                                    xj = x[j]
                                    yj = xj[1]
                                    if mir >= 1:
                                        xj = mir_c(xj, mir)
                                    r = xi - xj
                                    r_norm = wp.length(r)
                                    hh = 0.5 * (hi + h_p[j])
                                    keep = vr_keep(i, j, V, mat_id, XVR)
                                    if wp.static(SGATE != 0):
                                        if r_norm < hh and body_id[j] != body_id[i]:
                                            keep = 0
                                            other = 1
                                    if wp.static(PSAME != 0):
                                        if mat_id[j] != mat_id[i]:
                                            keep = 0
                                    if r_norm < hh and keep != 0:
                                        sp = hh / h
                                        W0p = W_dx0 / (sp * sp)
                                        if DIM == 0:
                                            W0p = W0p / sp
                                        gW = kern_gW(r, hh, DIM)
                                        W_ij = kern_W(r_norm, hh, DIM)
                                        f_ij = float(0.0)
                                        if W0p > 1.0e-10:
                                            f_ij = pst_R * wp.pow(W_ij / W0p, pst_n)
                                        if wp.static(SGATE != 0):
                                            wgj = qw(V[j], yj, DIM, r_min)
                                            Eg = Eg + wgj * wp.outer(-r, gW)
                                            ng = ng + wgj * gW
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

        c0_i = cm[mat_id[i], CM_C0]
        ma = float(0.0)
        if MAMODE == 1:
            ma = ma_fixed
        elif MAMODE == 2:
            ma = v_global / c0_i
        else:
            ma = wp.length(v[i]) / c0_i

        dr = wp.vec3(0.0, 0.0, 0.0)
        if COLLE != 0:
            dv = -2.0 * hi * c0_i * ma * raw
            if CLV != 0:
                v_cap = m_delta * wp.length(v[i])
                dvn = wp.length(dv)
                if dvn > v_cap:
                    dv = dv * (v_cap / wp.max(dvn, 1.0e-30))
            dr = dv * dt
        else:
            dr = -cfl * ma * hi * hi * raw
        if CLD != 0:
            ms = max_shift * dx0
            if wp.static(VARH != 0):
                ms = ms * (hi / h)
            drn = wp.length(dr)
            if drn > ms:
                dr = dr * (ms / drn)

        if wp.static(RELAX != 0):
            dr = -hi * hi * raw

        # pst_constrain
        lam_i = lam[i]
        n_g = lam_grad[i]
        if wp.static(SGATE != 0):
            if other != 0:
                # the boundary particles (BND) are not in Eg: a gated deck with mesh walls keeps
                # them out of the surface test here, as the velocity gradient does
                if DIM == 0:
                    Es = 0.5 * (Eg + wp.transpose(Eg))
                    Qg, dg = wp.eig3(Es)
                    lam_i = wp.min(1.0, wp.max(0.0, wp.min(dg[0], wp.min(dg[1], dg[2]))))
                else:
                    a_ = Eg[0, 0]
                    b_ = 0.5 * (Eg[0, 1] + Eg[1, 0])
                    d_ = Eg[1, 1]
                    det_ = wp.sqrt((a_ - d_) * (a_ - d_) + 4.0 * b_ * b_)
                    lam_i = wp.min(1.0, wp.max(0.0, 0.5 * (a_ + d_ - det_)))
                # Sum_j w_j grad W_ij points towards the own body's neighbours, along the inward
                # normal of its surface; the projection below does not depend on the sign
                n_g = ng
        if lam_i < lam_hi:
            if SURFNONE != 0:
                dr = wp.vec3(0.0, 0.0, 0.0)
            elif lam_i < lam_lo:
                dr = wp.vec3(0.0, 0.0, 0.0)
            else:
                n_s = n_g
                if DIM != 0:
                    n_s = wp.vec3(n_s[0], n_s[1], 0.0)
                nn = wp.length(n_s)
                if nn > 1.0e-10:
                    n_hat = n_s / nn
                    dr = dr - wp.dot(dr, n_hat) * n_hat
        if wp.static(GHOLD != 0):
            # Shifting.gripHold: a surface particle next to a grip is not shifted
            if ghold[i] != 0 and lam_i < lam_hi:
                dr = wp.vec3(0.0, 0.0, 0.0)
        if DIM != 0:
            dr = wp.vec3(dr[0], dr[1], 0.0)
        if bc_flag[i] != 0:
            dr = wp.vec3(0.0, 0.0, 0.0)
        if wp.static(RELAX != 0):
            dxi = dx0 * (hi / h)
            relax_res[i] = wp.length(dr) / dxi
            dr = relax_beta * dr
            cap = max_shift * dxi
            drn = wp.length(dr)
            if drn > cap:
                dr = dr * (cap / drn)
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
    hsv: wp.array2d(dtype=float),
    frame0: int,
    mat_id: wp.array(dtype=int),
    cm: wp.array2d(dtype=float),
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
                if cm[mat_id[i], CM_K_ELASTIC] > 0.5:
                    R = load_mat33(hsv, frame0, i)
                    c0 = wp.vec3(R[0, 0], R[1, 0], R[2, 0])
                    c1 = wp.vec3(R[0, 1], R[1, 1], R[2, 1])
                    if k == 1:
                        c0 = wp.vec3(c0[0], -c0[1], c0[2])
                        c1 = wp.vec3(c1[0], -c1[1], c1[2])
                    elif k == 2:
                        c0 = wp.vec3(c0[0], c0[1], -c0[2])
                        c1 = wp.vec3(c1[0], c1[1], -c1[2])
                    c2 = wp.cross(c0, c1)
                    store_mat33(hsv, frame0, i, wp.mat33(
                        c0[0], c1[0], c2[0],
                        c0[1], c1[1], c2[1],
                        c0[2], c1[2], c2[2]
                    ))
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


GS_NCOMP = 13   # the components of global_sums_kernel


@wp.kernel
def global_sums_kernel(
    m: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    e_int: wp.array(dtype=float),
    acc: wp.array(dtype=wp.float64),
):
    """The sums over the particles that WarpSPHSolver.global_sums reads, in float64 into the
    slotted counter acc (GS_NCOMP components): 0 M = Sum m; 1-3 Sum m x; 4-6 P = Sum m v;
    7 KE = Sum m |v|^2 / 2; 8 IE = Sum m e; 9-11 Sum m x x v, about the origin; 12 Sum m |x|^2."""
    i = wp.tid()
    mi = wp.float64(m[i])
    xi = x[i]
    vi = v[i]
    x0 = wp.float64(xi[0])
    x1 = wp.float64(xi[1])
    x2 = wp.float64(xi[2])
    v0 = wp.float64(vi[0])
    v1 = wp.float64(vi[1])
    v2 = wp.float64(vi[2])
    wp.atomic_add(acc, acc_slot(0, i), mi)
    wp.atomic_add(acc, acc_slot(1, i), mi * x0)
    wp.atomic_add(acc, acc_slot(2, i), mi * x1)
    wp.atomic_add(acc, acc_slot(3, i), mi * x2)
    wp.atomic_add(acc, acc_slot(4, i), mi * v0)
    wp.atomic_add(acc, acc_slot(5, i), mi * v1)
    wp.atomic_add(acc, acc_slot(6, i), mi * v2)
    wp.atomic_add(acc, acc_slot(7, i), wp.float64(0.5) * mi * (v0 * v0 + v1 * v1 + v2 * v2))
    wp.atomic_add(acc, acc_slot(8, i), mi * wp.float64(e_int[i]))
    wp.atomic_add(acc, acc_slot(9, i), mi * (x1 * v2 - x2 * v1))
    wp.atomic_add(acc, acc_slot(10, i), mi * (x2 * v0 - x0 * v2))
    wp.atomic_add(acc, acc_slot(11, i), mi * (x0 * v1 - x1 * v0))
    wp.atomic_add(acc, acc_slot(12, i), mi * (x0 * x0 + x1 * x1 + x2 * x2))


# --------------------------------------------------------------------------- #
#  per-deck specialisation
# --------------------------------------------------------------------------- #
SPECIALISED = ('nbr_count_kernel', 'nbr_fill_kernel', 'lam_grad_kernel', 'grad_v_kernel', 'stress_rate_kernel', 'stress_update_kernel', 'depsvol_kernel', 'pressure_damage_kernel', 'forces_kernel', 'rpic_skew_kernel', 'dt_reduce_kernel', 'hg_star_rate_kernel', 'hg_accel_kernel', 'pst_kernel')


def build_kernels(C):
    """The neighbour kernels compiled for one deck.  C maps each switch below to an int,
    which the kernels read as a compile-time constant, so that the branches a deck does
    not take are not compiled at all (Taichi does the same with ti.static):
      DIM 0/1/2 (3D, plane strain, axisymmetry); MMASK the image planes (bit 0 y, bit 1 z);
      KC kernel correction; ALE the ALE transport of the stress and the histories;
      PST shifting; DSAME delta-SPH over same-material pairs only; AXCX, AXCR the
      conservative axisymmetric forms; PALE the ALE momentum; AVON Monaghan's viscosity;
      VISC the Morris viscosity; HGI the one-stage hourglass damper inside the force loop;
      BGATE (default 0) the Contact card's gate across bodies; NLEV (default 1) the number
      of grid levels of the neighbour search; VARH (default 0) a smoothing length that differs
      between particles, read per particle from h_p (with 0, h_max is the one h);
      PAIR the pair sound-speed mode; COLLE, MAMODE, CLD, CLV, SURFNONE the shift options;
      FAST (default 1) compiles them with fast math, as Taichi compiles its kernels by default.
    The constitutive kernels stress_update_kernel and pressure_damage_kernel read PLASTS,
    DMGS, EOSS (the model kinds of the deck's materials; absent means every model), ORTHO
    and GK, and are always compiled without fast math, as the module-level kernels they
    replace were (constitutive interface, Stage 2).
    Returns an object with one attribute per kernel in SPECIALISED."""
    class K:
        pass
    for name in SPECIALISED:
        setattr(K, name, globals()["_make_" + name](C))
    # the first velocity gradient of a step also forms lambda (DSPH.compute_lam, pass 1)
    K.grad_v_lam_kernel = _make_grad_v_kernel(C, LAM=1)
    # the same-material gradient that the damper subtracts on a deck with several materials
    K.grad_v_same_kernel = _make_grad_v_kernel(C, SAME=1)
    return K


class _Levels:
    """The device arrays of the grid levels (SolidStep._init_state): off, the first particle
    of each level and the particle count after the last; h, the largest h of each level;
    lo and hi, the bounding box of each level's particles; and grid_ids, the id of each
    level's hash grid."""
    pass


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
                           msp: wp.array2d(dtype=float), alpha: float, beta: float,
                           out: wp.array(dtype=float), h_p: wp.array(dtype=float), varh: int):
    """SOLID.clamp_dt_monaghan: max over particles with an approaching neighbour of
    c_p + 1.2 (alpha c_p + beta max_j |mu_ij|), with varh divided by h_i."""
    i = wp.tid()
    mu = mu_max[i]
    if mu > 0.0:
        c_i = msp[mat_id[i], MSP_C_P]
        c_e = c_i + 1.2 * (alpha * c_i + beta * mu)
        if varh != 0:
            c_e = c_e / h_p[i]
        wp.atomic_max(out, 0, c_e)


@wp.kernel
def _he_bank_kernel(ke: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                    dke_max: wp.array(dtype=wp.float64)):
    """SOLID.hg_ke_bank: HE += KE before the damper - KE after it; track max(KE_after - KE_before)."""
    dke = ke[1] - ke[0]
    out[0] = out[0] - dke
    if dke > dke_max[0]:
        dke_max[0] = dke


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

    # the ratio of h across one grid level of the neighbour search (_init_state), and whether a
    # query skips a level whose bounding box it cannot reach (_build_neighbour_list); sqrt(2)
    # and the skip were the fastest of the variants measured in
    # reports/variable_h_dogbone_investigations_2026-10/variable_h_dogbone_investigations_2026-10.md (Part II)
    level_ratio = 2.0 ** 0.5
    level_cull = True
    # a skin of the neighbour list, as a fraction of h: the list then holds the pairs within
    # (1 + nbr_skin) h, which every pass rejects or weights by zero.  It is still rebuilt at
    # every step, so it only measures what longer rows cost (Stage 3 of
    # plans/PLAN_memory_and_neighbour_list_2026-10-22.md, tools/skin_estimate.py); one level
    # of h only
    nbr_skin = 0.0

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
        #
        # A smoothing length per particle, h_p (plans/PLAN_variable_smoothing_length_2026-10-20.md):
        # a pair is (i, j) with r < (h_i + h_j)/2.  The particles are grouped into levels of h,
        # each a band of ratio level_ratio (sqrt 2) above the smallest h, with a hash grid of its own
        # whose cell width is the largest h on the level, lev_h[L].  The re-sort keeps each
        # level contiguous (lev_off), so that its grid is built on a slice of x.  With all h
        # equal there is one level, and its grid, of cell width h over all of x, is the grid
        # this step had before the levels existed.
        N_ = sd.num_particles
        hp = (np.full(N_, self.h, dtype=np.float32) if sd.h_particles is None
              else np.asarray(sd.h_particles, dtype=np.float32).reshape(N_))
        h_lo = float(hp.min()) if N_ else self.h
        band = (np.floor(np.log(hp.astype(np.float64) / h_lo) / math.log(self.level_ratio)
                         + 1e-9).astype(np.int64) if N_ else np.zeros(0, np.int64))
        bands = np.unique(band)
        lev = np.searchsorted(bands, band).astype(np.int32)
        self.nlev = max(1, len(bands))
        self.lev_count = np.bincount(lev, minlength=self.nlev).astype(np.int64)
        self.lev_h_host = np.array([float(hp[lev == L].max()) for L in range(self.nlev)]
                                   if N_ else [self.h], dtype=np.float32)
        self.h_max = float(self.lev_h_host.max())
        self.var_h = bool(N_) and float(hp.min()) != float(hp.max())
        self.h_min = float(hp.min()) if N_ else self.h
        if self.var_h and self.nlev > 1:
            lev_ratios = self.lev_h_host[1:] / np.maximum(self.lev_h_host[:-1], 1e-12)
            max_ratio = float(np.max(lev_ratios)) if len(lev_ratios) else 1.0
            if max_ratio >= 1.999:
                print(f"warp_sph: warning: sharp jump in smoothing length h (ratio {max_ratio:.2f} >= 2.0); see CODE_DESCRIPTION §6.18")
        self.h_p = wp.array(hp, dtype=float, device=self.device)
        self.lev_p = wp.array(lev, dtype=int, device=self.device)
        off = np.concatenate([[0], np.cumsum(self.lev_count)]).astype(np.int32)
        # the per-level arrays live in a holder, so that _particle_arrays never takes one of
        # them for a particle array on a deck of nlev or nlev + 1 particles
        self.levels = _Levels()
        self.levels.off = wp.array(off, dtype=int, device=self.device)
        self.levels.h = wp.array(self.lev_h_host, dtype=float, device=self.device)
        # the bounding box of each level, formed at every list build on decks of several levels
        # (level_bounds_kernel), so that a query skips a level its box cannot reach; without
        # level_cull, or with one level, it stays infinite and nothing is skipped
        self.levels.lo = wp.full(self.nlev, wp.vec3(-1.0e30, -1.0e30, -1.0e30), dtype=wp.vec3,
                                 device=self.device)
        self.levels.hi = wp.full(self.nlev, wp.vec3(1.0e30, 1.0e30, 1.0e30), dtype=wp.vec3,
                                 device=self.device)
        # the particles are put in level order by the first re-sort, before the first list
        self.levels_sorted = self.nlev == 1
        pos = np.asarray(sd.positions, dtype=np.float64).reshape(-1, 3)
        self.grids = []
        for L in range(self.nlev):
            ext = np.ptp(pos[lev == L], axis=0) if self.nlev > 1 else np.ptp(pos, axis=0)
            cell = float(self.lev_h_host[L]) if self.var_h else self.h
            self.grids.append(self.make_hash_grid(ext, cell, hash_grid_dim))
        # the shift and the boundary particles still query one grid with one h (stages 4, 5)
        self.grid = self.grids[0]
        self.levels.grid_ids = wp.array(np.array([g.id for g in self.grids], dtype=np.uint64),
                                        dtype=wp.uint64, device=self.device)

        # Particle state: the arrays the step reads (the step's own work arrays
        # follow in _init_step)
        self.x = wp.array(sd.positions, dtype=wp.vec3, device=self.device)
        self.lev_x = ([self.x] if self.nlev == 1 else
                      [self.x[int(off[L]):int(off[L + 1])] for L in range(self.nlev)])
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

        if getattr(sd, "initial_s", None) is not None:
            self.s = wp.array(sd.initial_s, dtype=wp.mat33, device=self.device)
        else:
            self.s = wp.zeros(N, dtype=wp.mat33, device=self.device)
        self._alloc_model_state()
        self.d_eps_prod = wp.zeros(N, dtype=float, device=self.device)
        self.von_mises = wp.zeros(N, dtype=float, device=self.device)
        self.e_int = wp.zeros(N, dtype=float, device=self.device)
        self.temp = wp.full(N, 293.0, dtype=float, device=self.device)
        self.grad_v = wp.zeros(N, dtype=wp.mat33, device=self.device)
        self.de_visc = wp.zeros(N, dtype=float, device=self.device)
        # the specific powers of the inline damper and of the ALE momentum transport, written
        # by forces_kernel and banked after the step's dt is chosen
        self.hg_pow = wp.zeros(N, dtype=float, device=self.device)
        self.ale_pow = wp.zeros(N, dtype=float, device=self.device)

        self.mat_ids = wp.array(sd.mat_ids, dtype=int, device=self.device)
        self.ortho_on = any(getattr(m, "is_orthotropic", False) for m in sd.materials)
        # the material frame: nine slots of hsv, row-major (constitutive/common.py load_mat33)
        k_fr = self.layout.find("mat_frame")
        assert (k_fr is not None) == self.ortho_on
        self.frame0 = k_fr if k_fr is not None else 0
        if self.ortho_on:
            if getattr(sd, "material_frames", None) is not None:
                frames_np = np.asarray(sd.material_frames, dtype=np.float32).reshape(N, 3, 3)
            else:
                frames_np = np.tile(np.eye(3, dtype=np.float32), (N, 1, 1))
            self.hsv[k_fr:k_fr + 9].assign(np.ascontiguousarray(frames_np.reshape(N, 9).T))
        # p_c and its rate are slots of hsv and hscr (_alloc_model_state)
        k_pc, k_dpc = self.layout.find("p_c"), self.layout.find("d_pc", "hscr")
        self.p_c = self.hsv[k_pc] if k_pc is not None else wp.zeros(1, dtype=float, device=self.device)
        self.d_pc = self.hscr[k_dpc] if k_dpc is not None else wp.zeros(1, dtype=float, device=self.device)
        # the shared block (with p_c) also exists on decks with the HJC history only
        assert k_pc is not None or not self.ortho_on
        # the first slot of the damage block: the orthotropic damage vector's eight slots there
        self.dmg0 = self.layout.block0["damage"]

        # Constraints
        self.constraint_count = len(sd.constraints)
        self.num_constraints = self.constraint_count
        self.constraints_list = sd.constraints
        self.load_s = ScalarHolder(0.0)
        self.constraint_forces = wp.zeros(max(1, self.constraint_count), dtype=wp.vec3, device=self.device)
        # energy put in by the displacement constraints (apply_displacement_constraints_kernel)
        self.bc_work = wp.zeros(1, dtype=wp.float64, device=self.device)
        self.constraint_disps = wp.zeros(max(1, self.constraint_count), dtype=wp.vec3, device=self.device)
        self.impulse_ext = np.zeros(3, dtype=np.float64)
        self._total_mass_f64 = float(self.m.numpy().astype(np.float64).sum())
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

    def _model_kinds(self):
        """The model identifiers of each kind that the deck's materials use, and the solver
        features that declare per-particle properties (constitutive/registry.py)."""
        ms = self.scene_data.materials
        kinds = {
            "elastic": {1 if getattr(m, "is_orthotropic", False) else 0 for m in ms},
            "strength": {int(m.plasticity_type) for m in ms},
            "eos": {int(m.eos_type) for m in ms},
            "damage": {int(m.damage_type) for m in ms},
        }
        features = []
        if any(((m.raw_cfg.get("strength") or {}).get("plasticity") or {}).get("scatter")
               for m in ms):
            features.append("strength_scatter")
        if any((m.raw_cfg.get("damage") or {}).get("scatter") is not None
               and m.damage_type == mat.DAMAGE_JOHNSON_COOK for m in ms):
            features.append("failure_scatter")
        return kinds, tuple(features)

    def _alloc_model_state(self):
        """The per-particle state of the material models: the slot-major arrays hsv (history),
        hprop (properties) and hscr (scratch), shape (slots, N), laid out per deck by
        constitutive/registry.py (plans/PLAN_constitutive_interface_2026-10-30.md 2.5).  The
        scalar entries are kept as attributes that are views of their slots, so that the
        kernels, the re-sort (which gathers every per-particle array, views included), the
        restart and the readers of solver.damage and the like are unchanged.  An entry that the
        deck's models do not declare has no slot; its attribute is a one-entry array that no
        kernel reads, as before."""
        N = self.num_particles
        dev = self.device
        kinds, features = self._model_kinds()
        self.model_kinds = kinds
        self.layout = L = cregistry.build_layout(kinds, features)
        # the output fields (plan 2.6): every declared entry with an output name, with the
        # materials that declare it
        ms = self.scene_data.materials
        self.mat_models = [{"elastic": 1 if getattr(m, "is_orthotropic", False) else 0,
                            "strength": int(m.plasticity_type), "eos": int(m.eos_type),
                            "damage": int(m.damage_type)} for m in ms]
        self.output_fields = cregistry.output_fields(self.mat_models, L)
        self.hsv = wp.zeros((L.n_hsv, N), dtype=float, device=dev)
        self.hprop = wp.zeros((max(1, L.n_hprop), N if L.n_hprop else 1), dtype=float, device=dev)
        self.hscr = wp.zeros((max(1, L.n_hscr), N if L.n_hscr else 1), dtype=float, device=dev)

        def view(arr, name, table="hsv"):
            k = L.find(name, table)
            return arr[k] if k is not None else wp.zeros(1, dtype=float, device=dev)

        self.damage = view(self.hsv, "damage")
        self.damage_t = view(self.hsv, "damage_t")
        self.eps_p = view(self.hsv, "eps_p")
        self.omega = view(self.hsv, "omega")
        self.mu_max = view(self.hsv, "mu_max")
        self.porosity = view(self.hsv, "porosity")
        self.sigma_h_peak = view(self.hsv, "sigma_h_peak")

    def output_numpy(self, f):
        """The output field `f` (registry.OutputField) on the host, in device order: shape (N,)
        for a scalar, (N, n) otherwise; 0 for particles whose material does not declare the
        entry."""
        arr = self.hsv if f.array == "hsv" else self.hprop
        b = arr.numpy()[f.slot:f.slot + f.entry.ncomp]
        vals = b[0] if f.entry.ncomp == 1 else b.T
        if not all(f.mat_mask):
            sel = np.asarray(f.mat_mask, dtype=bool)[self.mat_ids.numpy()]
            vals = np.where(sel if vals.ndim == 1 else sel[:, None], vals, np.float32(0.0))
        return np.ascontiguousarray(vals, dtype=np.float32)

    def entry_numpy(self, name):
        """The entry `name` of hsv on the host, in device order: shape (N,) for a scalar,
        (N, 3, 3) for a matrix, (N, n) for a vector; None if the deck does not declare it."""
        k = self.layout.find(name)
        if k is None:
            return None
        e = self.layout.entries[next(key for key, s in self.layout.hsv.items()
                                     if s == k and (key == name or (isinstance(key, tuple) and key[2] == name)))]
        b = self.hsv.numpy()[k:k + e.ncomp].T
        if e.ncomp == 1:
            return np.ascontiguousarray(b[:, 0])
        if e.ncomp == 9:
            return np.ascontiguousarray(b.reshape(-1, 3, 3))
        return np.ascontiguousarray(b)

    def ortho_damage_host(self):
        """The orthotropic damage vector on the host, (N, 8) in device order: the eight slots of
        the damage block for particles whose material has the orthotropic damage, zero for every
        other particle (the block holds other models' entries there)."""
        N = self.num_particles
        od = self.entry_numpy("ortho_damage")
        if od is None:
            return np.zeros((N, 8), np.float32)
        ortho_mats = [k for k, m in enumerate(self.scene_data.materials)
                      if m.damage_type == mat.DAMAGE_ORTHOTROPIC]
        sel = np.isin(self.mat_ids.numpy(), ortho_mats)
        return np.where(sel[:, None], od, np.float32(0.0)).astype(np.float32)

    def _prop_view(self, name, values):
        """The slot of the property `name` in hprop, filled with `values` (N entries), or, when
        the deck declares no such property, a one-entry array holding values[0], which no
        kernel reads."""
        k = self.layout.find(name, "hprop")
        if k is None:
            return wp.array(np.asarray(values[:1], dtype=np.float32), dtype=float, device=self.device)
        v = self.hprop[k]
        v.assign(np.asarray(values, dtype=np.float32))
        return v

    @staticmethod
    def _riemann_limiter_eta(m) -> float:
        """eta of Materials[].riemannLimiter: absent or false 0 (off), true 3, a number > 0
        itself (CODE_DESCRIPTION 6.8)."""
        v = (m.raw_cfg or {}).get("riemannLimiter", False)
        if v is True:
            return 3.0
        if v is False or v is None:
            return 0.0
        return float(v)

    @staticmethod
    def _melt_cutoff(m) -> bool:
        """Materials[].meltCutoff: true makes a particle at T >= Tm carry neither tension nor
        deviatoric stress (pressure_damage_kernel, temperature_kernel); absent or false: off."""
        return (m.raw_cfg or {}).get("meltCutoff", False) is True

    def _lattice_neighbours(self) -> int:
        """The neighbours within the support h of a particle inside the reference lattice of
        spacing dx0 (square in 2D, cubic in 3D): the scale of the rpic count guard."""
        q = self.h / self.dx0
        R = int(math.ceil(q))
        g = np.arange(-R, R + 1, dtype=float)
        pts = np.stack(np.meshgrid(g, g, g if self.dim_mode == 0 else [0.0]), -1).reshape(-1, 3)
        r = np.linalg.norm(pts, axis=1)
        return int(np.count_nonzero((r > 0.0) & (r < q)))

    def make_hash_grid(self, ext, cell, dim=None):
        """A hash grid for particles spread over the extent `ext` (3 lengths), queried with the
        radius `cell`, which is also the radius to pass to its build().  The solver builds one per
        level of h; a non-local average over a length l > h would build a further one with
        cell = l (plans/PLAN_constitutive_interface_2026-10-30.md 2.8).  `dim` overrides the
        number of cells per axis."""
        if dim is None:
            cap = 256 if self.dim_mode == 0 else 4096
            dims = [min(cap, 1 << max(4, int(math.ceil(math.log2(2.0 * e / cell + 4.0)))))
                    for e in ext]
        else:
            dims = [dim] * 3
        if self.dim_mode != 0:
            dims[2] = 1
        return wp.HashGrid(dim_x=dims[0], dim_y=dims[1], dim_z=dims[2], device=self.device)

    def _unsupported_reasons(self) -> List[str]:
        """What, in this deck, the step does not implement (an empty list: nothing)."""
        sd = self.scene_data
        r = []
        for mi, m in enumerate(sd.materials):
            if m.eos_type not in (mat.EOS_LINEAR, mat.EOS_TAIT, mat.EOS_MIE_GRUNEISEN, mat.EOS_HJC, mat.EOS_JWL,
                                  mat.EOS_LDF, mat.EOS_FOAM_PLASTICITY):
                r.append(f"material '{m.name}': EOS type {m.eos_type}")
            if m.plasticity_type not in (mat.PLASTICITY_NONE, mat.PLASTICITY_LINEAR, mat.PLASTICITY_JOHNSON_COOK,
                                         mat.PLASTICITY_HJC, mat.PLASTICITY_ZERILLI_ARMSTRONG, mat.PLASTICITY_LDF,
                                         mat.PLASTICITY_FOAM_PLASTICITY):
                r.append(f"material '{m.name}': plasticity type {m.plasticity_type}")
            if m.damage_type not in (mat.DAMAGE_NONE, mat.DAMAGE_JOHNSON_COOK, mat.DAMAGE_COCKS_ASHBY,
                                     mat.DAMAGE_HJC, mat.DAMAGE_GRADY_KIPP, mat.DAMAGE_THRESHOLD,
                                     mat.DAMAGE_ORTHOTROPIC, mat.DAMAGE_COCKCROFT_LATHAM):
                r.append(f"material '{m.name}': damage type {m.damage_type}")
            hjc_parts = (m.eos_type == mat.EOS_HJC, m.plasticity_type == mat.PLASTICITY_HJC,
                         m.damage_type in (mat.DAMAGE_HJC, mat.DAMAGE_GRADY_KIPP))
            if any(hjc_parts) and not all(hjc_parts):
                r.append(f"material '{m.name}': HJC equation of state, strength and damage "
                         "not declared together")
            ldf_parts = (m.eos_type == mat.EOS_LDF, m.plasticity_type == mat.PLASTICITY_LDF)
            if any(ldf_parts) and not all(ldf_parts):
                r.append(f"material '{m.name}': low density foam equation of state and strength "
                         "not declared together")
            fp_parts = (m.eos_type == mat.EOS_FOAM_PLASTICITY,
                        m.plasticity_type == mat.PLASTICITY_FOAM_PLASTICITY)
            if any(fp_parts) and not all(fp_parts):
                r.append(f"material '{m.name}': foam_plasticity equation of state and strength "
                         "not declared together")
            if m.damage_type == mat.DAMAGE_COCKS_ASHBY and m.damage_params[19] < 0.0 and not (
                    m.plasticity_type == mat.PLASTICITY_JOHNSON_COOK and m.plasticity_params[3] > 0.0):
                r.append(f"material '{m.name}': Cocks-Ashby m \"strength\" needs Johnson-Cook "
                         "plasticity with C > 0 (C = 0 makes m infinite)")
            rl = (m.raw_cfg or {}).get("riemannLimiter", False)
            if not (isinstance(rl, bool) or (isinstance(rl, (int, float)) and rl > 0.0)):
                r.append(f"material '{m.name}': riemannLimiter must be true, false or a "
                         "positive eta")
            elif rl is not False and not getattr(sd, "riemann_solver", False):
                r.append(f"material '{m.name}': riemannLimiter needs Solver.riemannSolver")
            mc = (m.raw_cfg or {}).get("meltCutoff", False)
            if not isinstance(mc, bool):
                r.append(f"material '{m.name}': meltCutoff must be true or false")
            elif mc:
                T0_ = float(m.plasticity_params[5]) if m.plasticity_type in (
                    mat.PLASTICITY_JOHNSON_COOK, mat.PLASTICITY_ZERILLI_ARMSTRONG) else 293.0
                if not float(m.plasticity_params[6]) > T0_ or not m.cv > 0.0:
                    r.append(f"material '{m.name}': meltCutoff needs a melting temperature Tm "
                             "above T0 (Johnson-Cook card) and a specificHeat > 0, from which "
                             "the temperature is computed")
            if getattr(m, "is_orthotropic", False):
                kc_val = {False: "off", True: "full"}.get(getattr(sd, "kernel_correction", False),
                                                          getattr(sd, "kernel_correction", False))
                if str(kc_val).lower() in ("off", "none", "false", "0"):
                    r.append(f"material '{m.name}': orthotropic constitutive model requires "
                             "Solver.kernelCorrection: true (to prevent spurious rotational spin at boundaries)")
                if self.dim_mode == 2:
                    r.append(f"material '{m.name}': orthotropic constitutive model is not supported in axisymmetry")
                if m.plasticity_type != mat.PLASTICITY_NONE:
                    r.append(f"material '{m.name}': orthotropic plasticity is not supported")
                if m.eos_type not in (mat.EOS_LINEAR, mat.EOS_MIE_GRUNEISEN):
                    r.append(f"material '{m.name}': orthotropic constitutive model supports only linear EOS or Mie-Grüneisen EOS")
                mmask = (int(bool(getattr(sd, "sym_y", False))) | (2 * int(bool(getattr(sd, "sym_z", False)))))
                if mmask != 0:
                    frames_to_check = []
                    if getattr(sd, "material_frames", None) is not None and getattr(sd, "mat_ids", None) is not None:
                        mask = (sd.mat_ids == mi)
                        if np.any(mask):
                            m_frames = np.asarray(sd.material_frames, dtype=np.float32).reshape(-1, 3, 3)[mask]
                            for R_chk in np.unique(m_frames.reshape(-1, 9), axis=0).reshape(-1, 3, 3):
                                frames_to_check.append(R_chk)
                    if not frames_to_check:
                        R_m = getattr(m, "material_frame", None)
                        if R_m is not None:
                            frames_to_check.append(R_m)
                    for R_chk in frames_to_check:
                        # A Cartesian symmetry plane is an orthotropic symmetry plane iff its normal
                        # is parallel to one of the principal material axes (columns of R_chk).
                        if (mmask & 1) != 0 and max(abs(R_chk[1, 0]), abs(R_chk[1, 1]), abs(R_chk[1, 2])) < 1.0 - 1e-4:
                            r.append(f"material '{m.name}': orthotropic frame is misaligned with y-symmetry plane")
                        if (mmask & 2) != 0 and max(abs(R_chk[2, 0]), abs(R_chk[2, 1]), abs(R_chk[2, 2])) < 1.0 - 1e-4:
                            r.append(f"material '{m.name}': orthotropic frame is misaligned with z-symmetry plane")
            ef_card = (m.raw_cfg.get("damage") or {}).get("scatter")
            if ef_card is not None:
                if m.damage_type != mat.DAMAGE_JOHNSON_COOK:
                    r.append(f"material '{m.name}': damage.scatter, the failure-strain scatter, "
                             "needs the Johnson-Cook damage model")
                else:
                    try:
                        parse_failure_scatter(ef_card)
                    except ValueError as e:
                        r.append(f"material '{m.name}': {e}")
        if self.erosion_mode not in ("off", "cap"):
            r.append(f"erosion mode '{self.erosion_mode}'")
        if "rpicGuard" in ((sd.raw_config or {}).get("Solver", {}) or {}) and \
                sd.kernel_correction != "rpic":
            r.append("Solver.rpicGuard needs Solver.kernelCorrection 'rpic'")
        l_eig_tol = ((sd.raw_config or {}).get("Solver", {}) or {}).get("lEigTol", 0.1)
        if isinstance(l_eig_tol, (int, float)) and float(l_eig_tol) != 0.1 and \
                sd.kernel_correction == "rpic" and \
                str(((sd.raw_config or {}).get("Solver", {}) or {}).get("rpicGuard", "eig")).lower() != "eig":
            # the guards without eigenvalues have their own thresholds (kernel_math)
            r.append("Solver.lEigTol other than 0.1 with a Solver.rpicGuard other than 'eig'")
        # boundary particles behind a mesh body (wallModel "particles", mesh_boundary.py) enter the
        # neighbour sums; the penalty contact acts as an external force on the particle and does not
        bnd_particles = getattr(sd, "boundary_type", "") == "reflect" or any(
            str(b.get("wallModel", "penalty")).lower() == "particles" for b in (sd.mesh_bodies or []))
        if getattr(sd, "rpic_force", False):
            # the derivation of reports/velocity_gradient_corrections_2026-10-29.md §5.1 covers a free body
            # whose force pairs are the pairs of the moment matrix
            if sd.kernel_correction != "rpic":
                r.append("Solver.rpicForce needs Solver.kernelCorrection 'rpic'")
            if str(((sd.raw_config or {}).get("Solver", {}) or {}).get("rpicGuard", "eig")).lower() != "eig":
                r.append("Solver.rpicForce with a Solver.rpicGuard other than 'eig'")
            if self.dim_mode == 2:
                r.append("Solver.rpicForce in axisymmetry")
            if sd.contact_bodies != "weld" and not getattr(sd, "contact_gate_kinematics", False):
                # without the kinematic gate the moment matrix counts the pairs across bodies
                # that the force drops when they pull
                r.append("Solver.rpicForce with Contact.bodies but without Contact.gateKinematics")
            if bnd_particles:
                r.append("Solver.rpicForce with boundary particles behind a mesh body")
        if sd.kernel_correction == "congruence" and not getattr(sd, "full_force", False):
            # with the bare force the congruence correction made the Type II EFP deck and the
            # stabilised spinning cube unstable (CODE_DESCRIPTION 6.5)
            r.append("Solver.kernelCorrection 'congruence' without Solver.fullForce")
        if getattr(sd, "rotation_completion", False):
            # the rotation-completed guarded correction (CODE_DESCRIPTION 6.5): the spin of the
            # 3D rpic solve on top of the full correction
            if {False: "off", True: "full"}.get(sd.kernel_correction, sd.kernel_correction) != "full":
                r.append("Solver.rotationCompletion needs Solver.kernelCorrection true")
            if self.dim_mode != 0:
                r.append("Solver.rotationCompletion in 2D or axisymmetry")
        if getattr(sd, "full_force", False):
            # the consistent force of the full or congruence correction
            if sd.kernel_correction not in ("full", "congruence"):
                r.append("Solver.fullForce needs Solver.kernelCorrection true or 'congruence'")
            if self.dim_mode == 2:
                r.append("Solver.fullForce in axisymmetry")
            if sd.contact_bodies != "weld" and not getattr(sd, "contact_gate_kinematics", False):
                # under the kinematic gate the inverse is that of the gated moment matrix
                r.append("Solver.fullForce with Contact.bodies but without Contact.gateKinematics")
            if bnd_particles:
                r.append("Solver.fullForce with boundary particles behind a mesh body")
        if str(getattr(sd, "hourglass_form", "rate")).lower() == "gnoga":
            # the penalty of Zhang et al. (2026) replaces the rate damper; its average rotation is
            # that of the particles of the deck, which images and the hoop direction do not have
            if self._hg_any():
                r.append("Hourglass.form 'gnogA' with a damper amplitude (Hourglass.alpha or a "
                         "material's hourglassAlpha)")
            if self.dim_mode == 2:
                r.append("Hourglass.form 'gnogA' in axisymmetry")
            if getattr(sd, "sym_y", False) or getattr(sd, "sym_z", False):
                r.append("Hourglass.form 'gnogA' with symmetry planes")
            if bnd_particles:
                r.append("Hourglass.form 'gnogA' with boundary particles behind a mesh body")
        elif str(getattr(sd, "hourglass_form", "rate")).lower() == "rayleigh":
            # hg_rayleigh.py: the sub-stepped damper only, over one smoothing length, without
            # boundary particles, with the uncorrected or the "full" gradient
            if str(getattr(sd, "hg_sts_mode", "off")).lower() != "subcycle":
                r.append("Hourglass.form 'rayleigh' without superTimeStepping.mode 'subcycle'")
            if getattr(self, "var_h", False):
                r.append("Hourglass.form 'rayleigh' with a per-particle smoothing length")
            if bnd_particles:
                r.append("Hourglass.form 'rayleigh' with boundary particles")
            if sd.kernel_correction not in ("off", "full"):
                r.append(f"Hourglass.form 'rayleigh' with Solver.kernelCorrection "
                         f"'{sd.kernel_correction}'")
        elif str(getattr(sd, "hourglass_form", "rate")).lower() in ("mm_viscous", "epj_viscous"):
            # hg_poserr.py: the viscous position-error forms of the C2 comparison, sub-stepped
            # only, over one smoothing length, without boundary particles, in plane strain or
            # axisymmetry
            if str(getattr(sd, "hg_sts_mode", "off")).lower() != "subcycle":
                r.append(f"Hourglass.form '{sd.hourglass_form}' without superTimeStepping.mode "
                         f"'subcycle'")
            if getattr(self, "var_h", False):
                r.append(f"Hourglass.form '{sd.hourglass_form}' with a per-particle smoothing length")
            if bnd_particles:
                r.append(f"Hourglass.form '{sd.hourglass_form}' with boundary particles")
            if sd.dim_mode == 0:
                r.append(f"Hourglass.form '{sd.hourglass_form}' in three dimensions")
        elif str(getattr(sd, "hourglass_form", "rate")).lower() == "rate_bounded":
            if str(getattr(sd, "hg_sts_mode", "off")).lower() != "subcycle":
                r.append("Hourglass.form 'rate_bounded' without superTimeStepping.mode 'subcycle'")
        elif str(getattr(sd, "hourglass_form", "rate")).lower() not in ("rate", "rate_gated"):
            r.append(f"Hourglass.form '{sd.hourglass_form}'")
        if getattr(sd, "riemann_sound_speed", "reference") == "current" and not sd.riemann_solver:
            r.append("Solver.riemannSoundSpeed 'current' needs Solver.riemannSolver")
        if getattr(sd, "contact_tangential", "kept") == "dropped" and sd.contact_bodies != "frictionless":
            r.append("Contact.tangential 'dropped' needs Contact.bodies 'frictionless'")
        if getattr(sd, "contact_riemann_normal", "pairline") == "interface":
            if sd.contact_bodies != "frictionless":
                r.append("Contact.riemannNormal 'interface' needs Contact.bodies 'frictionless'")
            if not sd.riemann_solver:
                r.append("Contact.riemannNormal 'interface' needs Solver.riemannSolver")
        if getattr(sd, "contact_gate_kinematics", False):
            # without a pair dissipation that sees the approach speed, gated bodies pass
            # through each other (CODE_DESCRIPTION 6.8)
            if sd.contact_bodies != "frictionless":
                r.append("Contact.gateKinematics needs Contact.bodies 'frictionless'")
            if not (sd.riemann_solver or sd.av_alpha > 0.0 or sd.av_beta > 0.0):
                r.append("Contact.gateKinematics needs Solver.riemannSolver or Monaghan's "
                         "artificial viscosity")
        if self.dim_mode == 2 and self.axi_image_radius == "signed":
            r.append("Domain.axialImageRadius 'signed'")
        if self.bulk_q > 0.0 and self.scene_data.bulk_len not in ("dx0", "h"):
            r.append(f"bulkViscosity.lengthScale '{self.scene_data.bulk_len}'")
        if self._hg_any() and self.hg_sts_mode not in ("off", "subcycle"):
            r.append(f"hourglass superTimeStepping mode '{self.hg_sts_mode}'")
        sts_cfg = ((sd.raw_config or {}).get("Hourglass", {}) or {}).get("superTimeStepping", {}) or {}
        _apply_every_cfg = getattr(sd, "hg_apply_every", None)
        apply_every = int(_apply_every_cfg if _apply_every_cfg is not None else sts_cfg.get("applyEvery", 1))
        if apply_every < 1:
            r.append(f"Hourglass.superTimeStepping.applyEvery ({apply_every}) must be at least 1")
        elif apply_every > 1:
            sts_mode = str(getattr(sd, "hg_sts_mode", "off")).lower()
            sts_split = str(getattr(sd, "hg_sts_split", None) or sts_cfg.get("split", "kick")).lower()
            if sts_mode != "subcycle" or sts_split != "start":
                r.append("Hourglass.superTimeStepping.applyEvery > 1 requires "
                         "superTimeStepping.mode 'subcycle' and split 'start'")
        hp = sd.h_particles
        if (hp is not None and len(hp) and float(np.min(hp)) != float(np.max(hp))
                and not getattr(self, "neighbour_list_only", False)):
            # what a per-particle h (plans/PLAN_variable_smoothing_length_2026-10-20.md) has not
            # been carried into: the boundary particles' extrapolation and the bodies' contact
            # are written for one h, and mass scaling's target step was checked at one h
            if sd.mesh_bodies or sd.boundary_type == "reflect":
                r.append("mesh bodies or the walls of Domain.boundary 'reflect' with a smoothing "
                         "length that differs between particles")
            if sd.shell_bodies:
                r.append("shell bodies with a smoothing length that differs between particles")
            if float(getattr(sd, "mass_scaling", 1.0)) != 1.0:
                r.append("Time.massScaling with a smoothing length that differs between particles")
        # a non-local material model (plans/PLAN_constitutive_interface_2026-10-30.md 2.8) needs
        # the averaging kernel, which does not exist yet
        kinds, _features = self._model_kinds()
        for m_ in cregistry.nonlocal_models(kinds):
            r.append(f"{m_.kind} model '{m_.name}' is non-local (it declares "
                     f"{', '.join(sorted(m_.nonlocal_fields))}), and the solver has no averaging "
                     "kernel for non-local models yet")
        return r

    def _hg_alpha(self, m) -> float:
        """The hourglass damper amplitude of material record `m`: its hourglassAlpha, else
        Hourglass.alpha; 0 on a deltaPlusSPH deck (CODE_DESCRIPTION 6.9)."""
        if getattr(self, "is_dsph", False):
            return 0.0
        return float(self.hourglass_alpha if m.hourglass_alpha is None else m.hourglass_alpha)

    def _grad_v_same(self, ba):
        """The same-material velocity gradient of the damper (grad_v_same_kernel) into dsig,
        from the current velocity.  The variant forms neither lambda nor L; it only takes
        their arrays as arguments."""
        wp.launch(self.sk.grad_v_same_kernel, dim=self.num_particles, device=self.device,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.h, self.h_p,
                       self.dim_mode, self.mmask, self.axi_r_min, int(self.kernel_correction),
                       self.corr_tol, self.dsig, self.lam_tol, self.lam, self.L, ba,
                       self.mat_ids, self.body_id, self.rdiag, self.rforce, self.surf_n])

    def _hg_any(self) -> bool:
        """Whether any material that particles use has a damper."""
        used = set(int(k_) for k_ in np.unique(np.asarray(self.scene_data.mat_ids)))
        return any(self._hg_alpha(m) > 0.0 for k, m in enumerate(self.scene_data.materials)
                   if k in used)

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
        rows = []          # one dict of named constants per material (registry.pack_material_table)
        gk_cards = {}
        c_signal = 0.0
        rho0_max = 0.0
        hg_mats = []        # (alpha, c_p) of every used material with a damper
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
            elif m.eos_type == mat.EOS_LDF:
                # LAMÉ 4.26: the skeleton is the nu = 0 hypoelastic one, K = 2 G / 3; the air
                # tangent is state dependent and enters through ldf_dt_kernel, not this floor
                S = 0.0
                gam = 1.0
                K_eff = (2.0 / 3.0) * float(m.G)
                c0e = math.sqrt(K_eff / rho0)
            elif m.eos_type == mat.EOS_FOAM_PLASTICITY:
                S = 0.0
                gam = 1.0
                K_eff = float(m.eos_params[12])
                c0e = math.sqrt(K_eff / rho0)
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
            if getattr(m, "is_orthotropic", False):
                cp = float(m.c_p_max)
                c0e = float(m.c0)
                G = float(m.ortho_C[5, 5])
            if k in used_mats:
                c_signal = max(c_signal, cp)
                rho0_max = max(rho0_max, rho0)
                if self._hg_alpha(m) > 0.0:
                    hg_mats.append((self._hg_alpha(m), cp))
            pp = m.plasticity_params
            dp = m.damage_params
            row = {}
            rows.append(row)
            row["rho0"] = rho0
            row["S"] = S
            row["GAMMA"] = gam
            row["G"] = G
            row["c0"] = c0e
            row["c_p"] = cp
            row["cv"] = m.cv
            row["T0"] = float(pp[5]) if m.plasticity_type in (mat.PLASTICITY_JOHNSON_COOK,
                                                              mat.PLASTICITY_ZERILLI_ARMSTRONG) else 293.0
            row["E0"] = float(m.eos_params[8]) if mg is not None else 0.0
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
                row["E0"] = float(m.eos_params[16])
                row["JWL_A"] = float(m.eos_params[11])
                row["JWL_B"] = float(m.eos_params[12])
                row["JWL_R1"] = float(m.eos_params[13])
                row["JWL_R2"] = float(m.eos_params[14])
                row["JWL_OMEGA"] = omega
                row["JWL_D"] = float(m.eos_params[17])
                row["JWL_VCJ"] = v_cj
                row["JWL_VMIN"] = float(ecfg.get("vMin", 0.1))
                if m.cv > 0.0:
                    # temperature_kernel: the reference curve e_ref(V) carries T_ref (V_CJ/V)^w,
                    # chosen so that the CJ state e_CJ = e0 + D^2 (1 - V_CJ)^2 / 2 has cjTemperature
                    if "cjTemperature" not in ecfg:
                        raise ValueError(f"material {m.name!r}: a JWL material with a specificHeat "
                                         "needs eos.cjTemperature (CODE_DESCRIPTION §6.6)")
                    D_ = float(m.eos_params[17])
                    e_cj = float(m.eos_params[16]) + 0.5 * D_ * D_ * (1.0 - v_cj) ** 2
                    e_ref_cj = (float(m.eos_params[11]) / float(m.eos_params[13])
                                * math.exp(-float(m.eos_params[13]) * v_cj)
                                + float(m.eos_params[12]) / float(m.eos_params[14])
                                * math.exp(-float(m.eos_params[14]) * v_cj)) / rho0
                    row["JWL_TREF"] = float(ecfg["cjTemperature"]) - (e_cj - e_ref_cj) / m.cv
            row["k_eos"] = m.eos_type
            if m.eos_type == mat.EOS_LDF:
                # the eight card constants materials.py packed into eos_params[3:11]; the strength
                # and EOS slices hold the same names at the same columns (registry._LDF), so one
                # row entry fills both halves
                for k_, key in enumerate(("LDF_A", "LDF_B", "LDF_C", "LDF_EPSA",
                                          "LDF_NAIR", "LDF_P0", "LDF_PHI", "LDF_JMIN")):
                    row[key] = float(m.eos_params[3 + k_])
            elif m.eos_type == mat.EOS_FOAM_PLASTICITY:
                for k_, key in enumerate(("FP_PHI0", "FP_A0", "FP_A1", "FP_A2",
                                          "FP_B0", "FP_B1", "FP_B2", "FP_BETA", "FP_P0", "FP_K")):
                    row[key] = float(m.eos_params[3 + k_])
            if mg is not None:
                for k_, c_ in enumerate(mg):
                    row[f"MG_C{k_}"] = c_
                row["MG_LIN"] = m.eos_params[9]
                row["MG_CREF"] = c0e
            # materials.py sigma_y0: JC A, or the linear yield stress
            row["SY0"] = pp[0] if m.plasticity_type != mat.PLASTICITY_NONE else 0.0
            if hjc is not None:
                hrow, K_h, _ = hjc
                for col, key in (("HJC_PC", _EHJC_PC), ("HJC_MUC", _EHJC_MUC),
                                 ("HJC_K", _EHJC_K), ("HJC_KLOCK", _EHJC_KLOCK),
                                 ("HJC_MUPL", _EHJC_MUPL), ("HJC_MUL", _EHJC_MUL),
                                 ("HJC_K1", _EHJC_K1), ("HJC_K2", _EHJC_K2),
                                 ("HJC_K3", _EHJC_K3), ("HJC_K1MU", _EHJC_K1MU),
                                 ("HJC_MUPB", _EHJC_MUPB), ("HJC_T", _EHJC_T)):
                    row[col] = hrow[key]
                st = derive_hjc_strength(m.raw_cfg["strength"]["plasticity"])
                row["A"] = st["A"]
                row["B"] = st["B"]
                row["N"] = st["N"]
                row["C"] = st["C"]
                row["EPS0"] = st["eps0_dot"]
                row["HJC_FC"] = st["fc"]
                row["HJC_SMAX"] = st["Smax"]
                row["SY0"] = st["A"] * st["fc"]
                dcard = m.raw_cfg.get("damage") or {}
                dm_ = derive_hjc_damage(dcard)
                row["D1"] = dm_["D1"]
                row["D2"] = dm_["D2"]
                row["EFMIN"] = dm_["EFMIN"]
                tcard = dcard.get("tension")
                if tcard:
                    gk = derive_grady_kipp(tcard, K_h, G, rho0, hrow[_EHJC_T])
                    row["GK_ON"] = 1.0
                    row["GK_M"] = gk["m"]
                    row["GK_E"] = gk["E"]
                    row["GK_CG"] = gk["c_g"]
                    row["GK_CAP"] = 1.0 if gk["flawCap"] else 0.0
                    row["GK_RS"] = gk["crackGrowthLength"]
                    gk_cards[k] = gk
            if m.damage_type == mat.DAMAGE_COCKS_ASHBY or m.damage_type == mat.DAMAGE_THRESHOLD:
                for name_, v_ in zip(("CA_C1", "CA_C2", "CA_C4", "CA_C5", "CA_A1", "CA_FN0", "CA_SHM",
                                      "CA_SHS", "CA_M", "CA_FMAX"), dp[11:21]):
                    row[name_] = v_
                row["CA_RATE"] = dp[23]
                row["SPALL"] = dp[22]
            row["delta"] = self.delta_sph if m.delta is None else m.delta
            row["hg_alpha"] = self._hg_alpha(m)
            row["p_min"] = float(getattr(m, "p_min", -1.0e30))
            row["riemann_eta"] = self._riemann_limiter_eta(m)
            row["melt_cutoff"] = 1.0 if self._melt_cutoff(m) else 0.0
            row["k_strength"] = m.plasticity_type
            row["A"] = pp[0]
            row["B"] = pp[1]
            row["N"] = pp[2]
            row["C"] = pp[3]
            row["EPS0"] = pp[4]
            if m.plasticity_type == mat.PLASTICITY_ZERILLI_ARMSTRONG:
                za = derive_zerilli_armstrong(m.raw_cfg["strength"]["plasticity"])
                for k_ in ("C0", "C1", "C2", "C3", "C4", "C5"):
                    row["ZA_" + k_] = za[k_]
                row["ZA_N"] = za["n"]
            row["Tm"] = pp[6]
            row["M"] = pp[7]
            row["k_damage"] = m.damage_type
            if m.damage_type == mat.DAMAGE_JOHNSON_COOK:
                for k_, v_ in enumerate(dp[0:5]):
                    row[f"D{k_ + 1}"] = v_
                row["EFMIN"] = dp[6]
                row["UF"] = dp[5]
                row["SPALL"] = dp[22]
            if m.damage_type == mat.DAMAGE_COCKCROFT_LATHAM:
                # materials.py: W_cr in [0], u_f in [5], the spall pressure in [22]
                row["WCR"] = dp[0]
                row["UF"] = dp[5]
                row["SPALL"] = dp[22]
            if getattr(m, "is_orthotropic", False):
                row["k_elastic"] = 1.0
                row["C11"] = float(m.ortho_C[0, 0])
                row["C22"] = float(m.ortho_C[1, 1])
                row["C33"] = float(m.ortho_C[2, 2])
                row["C12"] = float(m.ortho_C[0, 1])
                row["C23"] = float(m.ortho_C[1, 2])
                row["C31"] = float(m.ortho_C[2, 0])
                row["G23"] = float(m.ortho_C[3, 3])
                row["G31"] = float(m.ortho_C[4, 4])
                row["G12"] = float(m.ortho_C[5, 5])

                row["S11"] = float(m.ortho_S[0, 0])
                row["S22"] = float(m.ortho_S[1, 1])
                row["S33"] = float(m.ortho_S[2, 2])
                row["SC12"] = float(m.ortho_S[0, 1])
                row["SC23"] = float(m.ortho_S[1, 2])
                row["SC31"] = float(m.ortho_S[2, 0])
                row["SG23"] = float(m.ortho_S[3, 3])
                row["SG31"] = float(m.ortho_S[4, 4])
                row["SG12"] = float(m.ortho_S[5, 5])

                if getattr(m, "ortho_damage", None) is not None:
                    od = m.ortho_damage
                    row["ORTHO_DMG_ON"] = 1.0
                    row["XT"] = float(od.get("XT", 1e30))
                    row["XC"] = float(od.get("XC", 1e30))
                    row["YT"] = float(od.get("YT", 1e30))
                    row["YC"] = float(od.get("YC", 1e30))
                    row["ZT"] = float(od.get("ZT", 1e30))
                    row["S12"] = float(od.get("S12", 1e30))
                    row["S23"] = float(od.get("S23", 1e30))
                    row["S31"] = float(od.get("S31", 1e30))
                    gf_def = float(od.get("Gf", 1.0e4))
                    row["GF_XT"] = float(od.get("Gf_XT", gf_def))
                    row["GF_XC"] = float(od.get("Gf_XC", gf_def))
                    row["GF_YT"] = float(od.get("Gf_YT", gf_def))
                    row["GF_YC"] = float(od.get("Gf_YC", gf_def))
                    row["GF_ZT"] = float(od.get("Gf_ZT", od.get("Gf_delam", gf_def)))
                    row["GF_S12"] = float(od.get("Gf_S12", od.get("Gf_shear", gf_def)))
                    row["GF_S23"] = float(od.get("Gf_S23", od.get("Gf_shear", gf_def)))
                    row["GF_S31"] = float(od.get("Gf_S31", od.get("Gf_shear", gf_def)))
                    row["ORTHO_CRIT"] = float(od.get("criterion", 0.0))
        # the material table cm (plan 2.4) and the parameters of the solver per material; the
        # named constants are kept for tools/dump_material_rows.py
        self.material_constants = rows
        self.cm_layout, cm_rows = cregistry.pack_material_table(rows, self.mat_models)
        self.cm = wp.array(np.array(cm_rows, dtype=np.float32), dtype=float, device=dev)
        self.mat_solver_params = wp.array(
            np.array([[row.get(n, 0.0) for n in cregistry.SOLVER_PARAMS] for row in rows],
                     dtype=np.float32), dtype=float, device=dev)
        self.msp = self.mat_solver_params
        self.cm_off = tuple(self.cm_layout.offset[k_] for k_ in cregistry.KINDS)
        self.ortho_on = any(getattr(m, "is_orthotropic", False) for m in sd.materials)
        self.c_signal = c_signal
        self.rho_eps = 1.0e-3 * rho0_max
        self.has_damage = any(m.damage_type != mat.DAMAGE_NONE for m in sd.materials)
        self.thermal_on = any(m.cv > 0.0 for m in sd.materials)
        self.ale_history = self.pst_enabled and bool(sd.pst_ale_history)
        self.transport_e = self.pst_enabled and bool(sd.pst_ale_energy)
        self.pst_ale_diffusion = float(sd.pst_ale_diffusion)
        self.pst_ale_advection = {"neighbour": 0, "samematerial": 1, "ownshift": 2}[
            str(getattr(sd, "pst_ale_advection", "sameMaterial")).lower()]
        # 0 off, 1 full (regularised inverse of E), 2 rpic, 3 congruence, 4 contractive (CODE_DESCRIPTION 6.5)
        self.kernel_correction = {"off": 0, "full": 1, "rpic": 2, "congruence": 3, "contractive": 4}[
            {False: "off", True: "full"}.get(sd.kernel_correction, sd.kernel_correction)]
        # the guard of the rpic mode (Solver.rpicGuard) and the per-particle diagnostics of
        # the correction (Output.rpicDiagnostics; kernel_math.correction_diag)
        cfg_ = sd.raw_config or {}
        self.rpic_guard = {"eig": 0, "none": 1, "kmin": 2, "ratio": 3, "count": 4}[
            str((cfg_.get("Solver", {}) or {}).get("rpicGuard", "eig")).lower()]
        self.rpic_diag = bool((cfg_.get("Output", {}) or {}).get("rpicDiagnostics", False))
        self.rdiag = wp.zeros(self.num_particles if self.rpic_diag else 1, dtype=vec8,
                              device=self.device)
        # Solver.rpicForce (CODE_DESCRIPTION 6.5): the stored (beta, E_s) of the velocity-gradient
        # pass and the skew stress beta S of the force; scratch, not in the restart file
        self.rpic_force = bool(getattr(sd, "rpic_force", False))
        # Solver.fullForce: the same arrays hold L and s (L - I) of the full correction
        self.full_force = bool(getattr(sd, "full_force", False))
        # Solver.rotationCompletion: the full correction completed by the rpic spin where its guard acts
        self.rotation_completion = bool(getattr(sd, "rotation_completion", False))
        n_rf = self.num_particles if (self.rpic_force or self.full_force) else 1
        self.rforce = wp.zeros(n_rf, dtype=vec8, device=self.device)
        self.tau_skew = wp.zeros(n_rf, dtype=wp.mat33, device=self.device)
        self.damping = float(sd.damping)
        self.hg_sts_refresh = bool(sd.hg_sts_refresh)
        self.pst_colle = sd.pst_mode == "colle"
        self.pst_ma_mode_i = {"local": 0, "fixed": 1, "global": 2}.get(sd.pst_ma_mode, 0)
        self.pst_ma_fixed = float(sd.pst_ma_fixed)
        self.pst_clamp_disp = sd.pst_clamp in ("displacement", "both")
        self.pst_clamp_vel = sd.pst_clamp in ("velocity", "both")
        self.pst_m_delta = float(sd.pst_m_delta)
        self.pst_surface_none = sd.pst_surface_shift == "none"
        # Shifting.pairs: 'all', or 'sameMaterial' (lambda, its gradient and the shift over the
        # particle's own material, so that a material interface acts on the shift as a surface)
        self.pst_pairs_same = str(getattr(sd, "pst_pairs", "all")).lower() == "samematerial"
        self.delta_same_only = sd.delta_pairs == "samematerial"
        self.dt_pair_mode_i = {"off": 0, "samematerial": 1, "all": 2}.get(sd.dt_pair_mode, 1)
        if self.is_dsph:
            # DSPH: the pair estimate over every pair, and none of the solid-only settings
            self.dt_pair_mode_i = 2
            self.kernel_correction = 0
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
        # SOLID.l_eig_tol (kernelCorrection): Solver.lEigTol, 0.1 by default
        self.corr_tol = float((sd.raw_config.get("Solver", {}) or {}).get("lEigTol", 0.1))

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
            # the largest pair support bounds (r_i + r_j) / (2 r_i): h_max with a per-particle h
            ratio = 1.0 + (self.h_max if self.var_h else self.h) / (2.0 * self.axi_r_min)
        # at h_min with a per-particle h: the finest pair relaxes fastest (SOLID, hg_rate)
        h_hg = self.h_min if self.var_h else self.h
        # the damper acts within each material with that material's alpha and c_p, so the
        # fastest material sets the rate (with one alpha on every material this is the
        # former alpha c_signal / h S ratio, to the bit)
        self.hg_on = len(hg_mats) > 0
        self.hg_rate = max([a_ * (c_ / h_hg) * self.hg_S * ratio for a_, c_ in hg_mats],
                           default=0.0)
        self.hg_sts = self.hg_subcycle and self.hg_on
        # with several materials the damper subtracts the gradient over its own pairs, the
        # same-material ones, which grad_v_same_kernel writes into dsig (idle after the
        # stress update); with one material that gradient is grad_v itself
        self.hg_same_grad = self.hg_on and len(used_mats) > 1
        self.hg_sts_last = 1
        sts_card = ((sd.raw_config or {}).get("Hourglass", {}) or {}).get("superTimeStepping", {}) or {}
        self.hg_split = str(getattr(sd, "hg_sts_split", None) or sts_card.get("split", "kick")).lower()
        _apply_every = getattr(sd, "hg_apply_every", None)
        self.hg_apply_every = max(1, int(_apply_every if _apply_every is not None else sts_card.get("applyEvery", 1)))
        self.hg_tau_prev = 0.0
        self.hg_tau_acc = 0.0

        self.dt = self.cfl * (self.h_min if self.var_h else self.h) / c_signal
        if self.viscosity > 0.0:
            h_visc = self.h_min if self.var_h else self.h
            d_dim = 2.0 if self.dim_mode != 0 else 3.0
            dt_visc = (h_visc * h_visc) / (2.0 * (d_dim + 2.0) * self.viscosity)
            self.dt = min(self.dt, float(np.float32(dt_visc)))
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            self.dt = min(self.dt, self.shell_mgr.compute_dt_shell(self.cfl))
        self.V_lo = wp.zeros(N, dtype=float, device=dev)
        self.dsig = wp.zeros(N, dtype=wp.mat33, device=dev)
        # the arrays of a model or a transport that the deck does not have get one entry, which
        # no kernel reads (reports/memory_neighbour_search_investigations_2026-10.md (Part II)); has_n gives the length
        has_n = lambda on: N if on else 1
        # the ALE transport of the history (plan 2.7): the transported entries of the deck, the
        # mask of the entries each material transports, and their rates, one row per entry
        self.transport, masks = cregistry.transport_entries(self.mat_models, self.layout)
        n_tr = len(self.transport) if self.ale_history else 0
        self.tmask = wp.array(np.asarray(masks, dtype=np.int32), dtype=int, device=dev)
        self.dh = wp.zeros((max(1, n_tr), has_n(n_tr > 0)), dtype=float, device=dev)
        self.de_int = wp.zeros(N, dtype=float, device=dev)
        self.ale_e_rate = wp.zeros(N, dtype=wp.vec2, device=dev)
        # the damper's subcycled velocity and acceleration (hg_sts only)
        self.hg_yb = wp.zeros(has_n(self.hg_sts), dtype=wp.vec3, device=dev)
        self.hg_a = wp.zeros(has_n(self.hg_sts), dtype=wp.vec3, device=dev)
        # Hourglass.form "rayleigh" (hg_rayleigh.py): L, the damper's own gradient, Q, the
        # direct force and 1/4 sum K delta^2 per particle
        self.hg_rayleigh = self.hg_sts and str(getattr(sd, "hourglass_form", "rate")).lower() == "rayleigh"
        n_rl = has_n(self.hg_rayleigh)
        lq_dtype = wp.mat33 if self.dim_mode == 0 else wp.mat22
        self.rl_L = wp.zeros(n_rl, dtype=lq_dtype, device=dev)
        if self.hg_rayleigh:
            from . import hg_rayleigh as rl
            g_dtype = rl.vec6 if self.dim_mode == 0 else wp.vec3
        else:
            g_dtype = wp.vec3
        self.rl_G = wp.zeros(n_rl, dtype=g_dtype, device=dev)
        self.rl_Q = wp.zeros(n_rl, dtype=lq_dtype, device=dev)
        self.rl_fA = wp.zeros(n_rl, dtype=wp.vec3, device=dev)
        self.rl_R4 = wp.zeros(n_rl, dtype=float, device=dev)
        self.rl_xw = wp.zeros(n_rl, dtype=wp.vec4, device=dev)
        self.rl_aux = wp.zeros(n_rl, dtype=wp.vec2, device=dev)
        # superTimeStepping.integrator "implicit": backward Euler for the Rayleigh form, solved
        # by preconditioned conjugate gradients (hg_rayleigh.py), instead of explicit sub-steps
        sts = ((sd.raw_config or {}).get("Hourglass", {}) or {}).get("superTimeStepping", {}) or {}
        # (an in-memory SceneData without a deck may set hg_sts_integrator and hg_cg_tol)
        integ = getattr(sd, "hg_sts_integrator", None) or sts.get("integrator", "explicit")
        self.hg_implicit = str(integ).lower() == "implicit" and self.hg_rayleigh
        self.hg_cg_tol = float(getattr(sd, "hg_cg_tol", None) or sts.get("cgTol", 1.0e-5))
        _cg_start = getattr(sd, "hg_cg_start", None)
        self.hg_cg_start = str(_cg_start if _cg_start is not None else sts.get("cgStart", "v")).lower()
        _cg_iters = getattr(sd, "hg_cg_iters", None)
        self.hg_cg_iters_fixed = int(_cg_iters if _cg_iters is not None else sts.get("cgIters", 0))
        _pre_every = getattr(sd, "hg_precond_every", None)
        self.hg_precond_every = max(1, int(_pre_every if _pre_every is not None else sts.get("precondEvery", 1)))
        self._rl_solve_count = 0
        self._rl_precond_solve = -10 ** 9
        self._rl_precond_tau = 0.0
        self._rl_precond_N = -1
        self.hg_cg_iters = 0
        self.hg_cg_iters_max = 0
        self.hg_ke_delta_max_dev = wp.zeros(1, dtype=wp.float64, device=dev)
        n_cg = has_n(self.hg_implicit)
        self.cg_r = wp.zeros(n_cg, dtype=wp.vec3, device=dev)
        self.cg_z = wp.zeros(n_cg, dtype=wp.vec3, device=dev)
        self.cg_p = wp.zeros(n_cg, dtype=wp.vec3, device=dev)
        self.cg_Sp = wp.zeros(n_cg, dtype=wp.vec3, device=dev)
        if self.hg_implicit:
            from . import hg_rayleigh as rl
            d3_dtype = rl.vec6 if self.dim_mode == 0 else wp.vec3
        else:
            d3_dtype = wp.vec3
        self.cg_d3 = wp.zeros(n_cg, dtype=d3_dtype, device=dev)
        self.cg_scal = wp.zeros(7, dtype=wp.float64, device=dev)
        self.cg_ctrl = wp.zeros(2, dtype=wp.int32, device=dev)
        self._cg_graph = None
        self._cg_graph_sig = None
        # superTimeStepping.count "measured": the sub-step count from the largest eigenvalue of
        # the damper operator, estimated by a warm-started power iteration every countEvery
        # steps (default 5, 8 iterations), times countSafety (default 1.3), instead of the fixed
        # lattice rate with the axis factor
        # superTimeStepping.holdConstrained: the constrained components keep their prescribed
        # velocity through the damper's sub-steps (hg_hold_kernel)
        hold = getattr(sd, "hg_hold_constrained", None)
        if hold is None:
            hold = sts.get("holdConstrained", False)
        self.hg_hold_constrained = bool(hold) and self.constraint_count > 0
        # the velocity at the start of the step, which on the constrained components is the
        # prescribed one; taken after the re-sort, before any kick
        self.hg_vhold = wp.zeros(has_n(self.hg_hold_constrained), dtype=wp.vec3, device=dev)
        self.hg_w_grip = wp.zeros(1, dtype=wp.float64, device=dev)
        cnt = getattr(sd, "hg_sts_count", None) or sts.get("count", "lattice")
        self.hg_count_measured = str(cnt).lower() == "measured" and self.hg_sts
        self.hg_count_every = int(sts.get("countEvery", 5))
        self.hg_count_safety = float(sts.get("countSafety", 1.3))
        self.hg_lam_est = 0.0
        self.hg_lam_last_step = -10 ** 9
        n_pi = has_n(self.hg_count_measured)
        self.pi_v = wp.zeros(n_pi, dtype=wp.vec3, device=dev)
        self.pi_w = wp.zeros(n_pi, dtype=wp.vec3, device=dev)
        self.pi_scal = wp.zeros(2, dtype=wp.float64, device=dev)
        self.pi_seeded = False
        # Hourglass.form "mm_viscous" / "epj_viscous" (hg_poserr.py): the reference
        # configuration X (a per-particle array, so the re-sort carries it), F against it, and
        # the step's largest rate, zeta_eff and pair displacement
        form = str(getattr(sd, "hourglass_form", "rate")).lower()
        self.hg_bounded = self.hg_sts and form == "rate_bounded"
        hg_card_b = (sd.raw_config or {}).get("Hourglass", {}) or {}
        self.hg_lim_beta = float(getattr(sd, "hourglass_limiter_beta", None) if getattr(sd, "hourglass_limiter_beta", None) is not None else hg_card_b.get("limiterBeta", 0.5))
        self.hg_star_rate = wp.zeros(has_n(self.hg_bounded), dtype=float, device=dev)
        self.hg_poserr = self.hg_sts and form in ("mm_viscous", "epj_viscous")
        self.pe_strict = int(form == "mm_viscous")
        hg_card = (sd.raw_config or {}).get("Hourglass", {}) or {}
        self.pe_reanchor = int(getattr(sd, "hg_reanchor", None) or hg_card.get("reanchorEvery", 0) or 0)
        n_pe = has_n(self.hg_poserr)
        self.pe_X = wp.zeros(n_pe, dtype=wp.vec3, device=dev)
        self.pe_F = wp.zeros(n_pe, dtype=wp.mat33, device=dev)
        self.pe_out = wp.zeros(3, dtype=float, device=dev)
        self.pe_seeded = False
        self.pe_step = 0
        self.pe_reanchor_count = 0
        self.pe_zeta_eff_max = 0.0
        self.rl_grp = wp.zeros(has_n(self.hg_rayleigh or self.hg_poserr), dtype=int, device=dev)
        # neighbour list: counts (entry N stays 0), their exclusive scan, the entries
        # memory order: re-sort every resort_every steps (0: never)
        # (not on tiny decks, where a per-material or per-constraint table could have
        # the particle count's length and nothing is gained)
        self.resort_every = 20 if N >= 4096 else 0
        # per-phase timing of _advance, off by default (_mark)
        self.phase_timing = None
        self.kernel_timing = None
        self._phase_marks = []
        self._sort_keys = None
        self.orig_id = wp.array(np.arange(N, dtype=np.int32), dtype=int, device=dev)
        # the Contact card (CODE_DESCRIPTION 6.8): a block's `body`, by default its objectId
        bodies = sd.body_ids if getattr(sd, "body_ids", None) is not None else sd.object_ids
        self.body_id = wp.array(np.asarray(bodies, dtype=np.int32), dtype=int, device=dev)
        self.contact_bodies = sd.contact_bodies == "frictionless"
        self.contact_gate_kinematics = bool(getattr(sd, "contact_gate_kinematics", False))
        self.n_body = int(np.max(np.asarray(bodies))) + 1 if N > 0 else 1
        if N >= 1 << 29:  # NB_SHIFT: the packed entry holds the particle index in 29 bits
            raise ValueError(f"{N} particles: the neighbour list packs the particle index in "
                             f"29 bits, the deck is capped at {1 << 29}")
        # int64 offsets: a deck of a few 10^7 particles with 10^2 neighbours each passes
        # the 2^31-1 entries an int32 offset array can index; the entries themselves stay
        # the packed int32 above (the 29-bit cap on N is guarded above)
        self.ncnt = wp.zeros(N + 1, dtype=wp.int64, device=dev)
        self.nstart = wp.zeros(N + 1, dtype=wp.int64, device=dev)
        self.nbr = wp.empty((1, NB_ROW), dtype=int, device=dev)
        # image sweeps: bit 0 the y mirror (the axis, or a y symmetry plane), bit 1 z
        self.mmask = 1 if self.dim_mode == 2 else (int(bool(self.sym_y)) | (2 * int(bool(self.sym_z))))
        self.mg_on = any(m.eos_type == mat.EOS_MIE_GRUNEISEN for m in sd.materials)
        self.hjc_on = any(m.eos_type == mat.EOS_HJC for m in sd.materials)
        self.ldf_on = any(m.eos_type == mat.EOS_LDF for m in sd.materials)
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
            V_ = m_np[sel] / float(sd.materials[k_].density0)
            if gk["flawCellSize"] > 0.0:
                # flawCellSize: flaws on a fixed grid of cubic cells (CODE_DESCRIPTION 6.7);
                # a cell is a volume only in 3D
                if self.dim_mode != 0:
                    raise ValueError(f"material {sd.materials[k_].name!r}: damage.tension."
                                     "flawCellSize needs a 3D deck (CODE_DESCRIPTION 6.7)")
                e0_, e1_, n_ = assign_flaws_grid(np.asarray(sd.positions, np.float64)[sel], V_,
                                                 gk["k"], gk["m"], gk["seed"], gk["flawCellSize"],
                                                 gk["flawsPerCell"])
            else:
                e0_, e1_, n_ = assign_flaws(V_, gk["k"], gk["m"], gk["seed"])
            fe0[sel] = e0_
            fe1[sel] = e1_
            fn[sel] = n_
        self.gk_on = bool(gk_cards)
        # read only under a material's Grady-Kipp card (GK_ON of the damage slice of cm)
        self.flaw_eps_min = self._prop_view("flaw_eps_min", fe0)
        self.flaw_eps_max = self._prop_view("flaw_eps_max", fe1)
        self.flaw_n = self._prop_view("flaw_n", fn)
        # the kernels index the flaw, scatter and history arrays by particle when these switches
        # are on, so the layout must hold their slots exactly then
        assert (self.layout.find("flaw_eps_min", "hprop") is not None) == self.gk_on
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
        self.sys_on = bool((sys_ != 1.0).any()) or any(
            ((m_.raw_cfg.get("strength") or {}).get("plasticity") or {}).get("scatter")
            for m_ in sd.materials)
        self.sy_scale = self._prop_view("sy_scale", sys_)
        assert (self.layout.find("sy_scale", "hprop") is not None) == self.sys_on
        # the damage card's scatter (CODE_DESCRIPTION 6.7): a multiplier of the Johnson-Cook
        # failure strain per particle, from an independent field (stream 1); N entries only
        # when some material has the card, one otherwise, which the kernel does not read
        efs_ = None
        for k_, m_ in enumerate(sd.materials):
            card = (m_.raw_cfg.get("damage") or {}).get("scatter")
            if card is None or m_.damage_type != mat.DAMAGE_JOHNSON_COOK:
                continue
            dist, cv, ell, seed = parse_failure_scatter(card)
            sel = np.nonzero(mat_np == k_)[0]
            if efs_ is None:
                efs_ = np.ones(N, np.float32)
            g_, n_low = failure_strain_multiplier(x_np[sel], dist, cv, ell, seed,
                                                  3 if self.dim_mode == 0 else 2)
            efs_[sel] = g_
            msg = (f"warp_sph: material {m_.name!r}: failure-strain scatter {dist}, cv {cv:g}, "
                   f"l {ell:g}, seed {seed}: g in [{g_.min():.3f}, {g_.max():.3f}] over "
                   f"{len(sel)} particles")
            if dist == "gumbel":
                msg += f", {n_low} raised to the floor 0.05"
                d1, d2, d4, d5 = (float(m_.damage_params[0]), float(m_.damage_params[1]),
                                  float(m_.damage_params[3]), float(m_.damage_params[4]))
                if cv > 0.0 and d2 == 0.0 and d4 == 0.0 and d5 == 0.0 and d1 > 0.0:
                    msg += (f"; Mott's gamma = pi / (sqrt(6) cv D1) = "
                            f"{math.pi / (math.sqrt(6.0) * cv * d1):.4g}")
            print(msg)
        self.efs_on = efs_ is not None
        self.ef_scale = self._prop_view("ef_scale", efs_ if self.efs_on else np.ones(1, np.float32))
        assert (self.layout.find("ef_scale", "hprop") is not None) == self.efs_on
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
        self.riemann_solver = bool(getattr(sd, "riemann_solver", False))
        if self.is_dsph:
            self.riemann_solver = False
        # Solver.riemannSoundSpeed 'current': the impedance from sound_speed_kernel, each step
        self.riemann_current = (self.riemann_solver
                                and getattr(sd, "riemann_sound_speed", "reference") == "current")
        self.surf_n = wp.zeros(
            N if (self.contact_bodies and self.riemann_solver
                  and getattr(sd, "contact_riemann_normal", "pairline") == "interface") else 1,
            dtype=wp.vec3, device=dev)
        self.c_now = wp.zeros(N if self.riemann_current else 1, dtype=float, device=dev)
        self.max_c_eff = wp.zeros(1, dtype=float, device=dev)
        # max |a|, and in entries 1 and 2 the flags of a non-finite particle (dt_reduce_kernel)
        self.max_accel = wp.zeros(3, dtype=float, device=dev)
        self.ke64 = wp.zeros(2 * ACC_SLOTS, dtype=wp.float64, device=dev)
        self.ke64_tot = wp.zeros(2, dtype=wp.float64, device=dev)
        self.he_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
        # the work of the ALE momentum transport, a budget term only (energy_terms)
        self.ale_w_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
        # Hourglass.form "gnogA": the accumulated penalty acceleration (state, in the restart file),
        # its increment (scratch), the slots of Sum R_i, the average rotation and the penalty's work
        self.gnog = str(getattr(sd, "hourglass_form", "rate")).lower() == "gnoga"
        self.gnog_xi = float(getattr(sd, "hourglass_xi_g", 2.0))
        if self.gnog:
            self.gnog_ahat = wp.zeros(N, dtype=wp.vec3, device=dev)
            self.gnog_da = wp.zeros(N, dtype=wp.vec3, device=dev)
            self.gnog_r = wp.zeros(9 * ACC_SLOTS, dtype=wp.float64, device=dev)
            self.gnog_rbar = wp.zeros(1, dtype=wp.mat33, device=dev)
            self.gnog_w_acc = wp.zeros(ACC_SLOTS, dtype=wp.float64, device=dev)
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
        t0 = np.array([row.get("T0", 0.0) for row in rows], dtype=np.float32)[np.asarray(sd.mat_ids)]
        self.temp = wp.array(t0.astype(np.float32), dtype=float, device=dev)
        # SOLID: e_int starts at the EOS reference energy e0
        e0 = np.array([row.get("E0", 0.0) for row in rows], dtype=np.float32)[np.asarray(sd.mat_ids)]
        self.e_int.assign(e0.astype(np.float32))
        # boundary particles behind the mesh bodies with wallModel "particles" (mesh_boundary.py);
        # a deck without such a body never builds them, its kernels are compiled with BND = 0
        # and get arrays of length 1 that they never read
        self.bnd = None
        mgr = self.mesh_contact_mgr
        if mgr is not None and any(b.wall_model == "particles" for b in mgr.bodies):
            from .mesh_boundary import BoundaryParticles
            self.bnd = BoundaryParticles(mgr.bodies, self._lattice_origin(), self.dx0, self.h,
                                         self.dim_mode, self.mmask, dev, var_h=self.var_h)
            self.bnd_args = self.bnd.args()
        else:
            a = BndArgs()
            a.bstart = wp.zeros(1, dtype=wp.int64, device=dev)
            a.bnbr = wp.zeros((1, 1), dtype=int, device=dev)
            a.xb = wp.zeros(1, dtype=wp.vec3, device=dev)
            a.Vb = wp.zeros(1, dtype=float, device=dev)
            a.vb = wp.zeros(1, dtype=wp.vec3, device=dev)
            a.sigb = wp.zeros(1, dtype=wp.mat33, device=dev)
            a.rhob = wp.zeros(1, dtype=float, device=dev)
            a.vwb = wp.zeros(1, dtype=wp.vec3, device=dev)
            a.grid = wp.uint64(0)
            a.fb = wp.zeros(1, dtype=wp.vec3, device=dev)
            self.bnd_args = a
        # Shifting.gripHold (DSPH.mark_grip_hold): the free particles within gripHold of their
        # own spacing of a gripped particle, from the laid positions; the shift holds those of
        # them it counts as surface.  And the relaxation's residual per particle.
        self.grip_hold = wp.zeros(1, dtype=int, device=dev)
        self.relax_res = wp.zeros(1, dtype=float, device=dev)
        gh = float(sd.pst_grip_hold)
        if gh > 0.0 and self.pst_enabled:
            from scipy.spatial import cKDTree
            xg = self.x.numpy()
            flag = self.bc_flag.numpy()
            dxp = self.h_p.numpy() * (self.dx0 / self.h)
            hold = np.zeros(N, dtype=np.int32)
            if (flag != 0).any():
                d_, _ = cKDTree(xg[flag != 0]).query(xg)
                hold = ((flag == 0) & (d_ < gh * dxp)).astype(np.int32)
            self.grip_hold = wp.array(hold, dtype=int, device=dev)
            print(f"warp_sph: Shifting.gripHold {gh:g}: {int(hold.sum())} free particles within "
                  f"reach of a grip, held when they count as surface")
        self.relax_pending = bool(sd.pst_relax_steps > 0 and self.pst_enabled)
        if self.relax_pending:
            self.relax_res = wp.zeros(N, dtype=float, device=dev)
        # the neighbour kernels, compiled with this deck's switches as constants
        self.kernel_consts = C_ = dict(
            DIM=self.dim_mode, MMASK=self.mmask, KC=int(self.kernel_correction),
            ALE=int(self.ale_history), ALEADV=int(self.pst_ale_advection),
            PST=int(self.pst_enabled),
            DSAME=int(self.delta_same_only), AXCX=int(self.axi_conservative_x),
            AXCR=int(self.axi_conservative_r),
            PALE=int(self.pst_enabled and self.pst_ale_momentum), AVON=int(self.av_on),
            VISC=int(self.viscosity > 0.0),
            HGI=int(self.hg_on and not self.hg_sts),
            HG_GATE=int(str(getattr(sd, "hourglass_form", "rate")).lower() == "rate_gated"),
            HG_BOUNDED=int(self.hg_bounded),
            PAIR=self.dt_pair_mode_i, COLLE=int(self.pst_colle), MAMODE=self.pst_ma_mode_i,
            CLD=int(self.pst_clamp_disp), CLV=int(self.pst_clamp_vel),
            SURFNONE=int(self.pst_surface_none),
            BGATE=int(self.contact_bodies), KGATE=int(self.contact_gate_kinematics),
            CTAN=int(bool(self.contact_bodies)
                     and getattr(sd, "contact_tangential", "kept") == "dropped"),
            CRN=int(bool(self.contact_bodies) and self.riemann_solver
                    and getattr(sd, "contact_riemann_normal", "pairline") == "interface"),
            CPEN=int(self.contact_bodies and getattr(sd, "contact_penalty", False)),
            BND=int(self.bnd is not None), NLEV=self.nlev,
            VARH=int(self.var_h), GHOLD=int(gh > 0.0 and self.pst_enabled),
            TRANSPORT=_transport_consts(self.transport),
            CM_OFF=self.cm_off,
            RIEMANN=int(self.riemann_solver),
            RCUR=int(self.riemann_current),
            PSAME=int(self.pst_enabled and self.pst_pairs_same),
            XVR=float(sd.contact_max_volume_ratio),
            RLIM=int(self.riemann_solver and any(self._riemann_limiter_eta(m) > 0.0
                                                 for m in sd.materials)),
            ALLOW_NEG=int(self.allow_negative_pressure),
            ORTHO=int(self.ortho_on), GK=int(self.gk_on),
            MELT=int(any(self._melt_cutoff(m_) for m_ in sd.materials)),
            HSV_FRAME0=int(self.frame0), HSV_DMG0=int(self.dmg0),
            HSV_STR0=int(self.layout.block0["strength"]), HSV_EOS0=int(self.layout.block0["eos"]),
            PLASTS=tuple(sorted({int(getattr(m_, "plasticity_type", 0)) for m_ in sd.materials})),
            DMGS=tuple(sorted({int(getattr(m_, "damage_type", 0)) for m_ in sd.materials})) if self.has_damage else (0,),
            EOSS=tuple(sorted({int(getattr(m_, "eos_type", 0)) for m_ in sd.materials})),
            RGUARD=self.rpic_guard, RDIAG=int(self.rpic_diag), RFORCE=int(self.rpic_force or self.full_force),
            ROTC=int(self.rotation_completion),
            NREF=self._lattice_neighbours())
        self.sk = build_kernels(C_)
        if self.gnog:
            self.sk.gnog_kernel = _make_gnog_kernel(C_)
        # the shift's relaxation variant (DSPH._relax_pass), only for a deck that relaxes
        self.pst_relax_kernel = _make_pst_kernel(dict(C_, RELAX=1)) if self.relax_pending else None
        print(f"warp_sph: solid path; c_p = {c_signal:.6g}, "
              f"hourglass S = {self.hg_S:.4f}, rate = {self.hg_rate:.6g}, dt0 = {self.dt:.6g}")
        if self.riemann_solver:
            print("warp_sph: Pairwise acoustic Riemann solver active (Godunov SPH)")
            lim = [f"{m.name} (eta {self._riemann_limiter_eta(m):g})" for m in sd.materials
                   if self._riemann_limiter_eta(m) > 0.0]
            if lim:
                print("warp_sph: Riemann dissipation limited in same-material pairs of " + ", ".join(lim))
        melt = [m.name for m in sd.materials if self._melt_cutoff(m)]
        if melt:
            print("warp_sph: melt cutoff (no tension, no deviatoric stress at T >= Tm) in " + ", ".join(melt))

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
        """Every per-particle device array of the solver, once each (by address).  The rows of
        the slot arrays hsv, hprop and hscr are included one by one: a row that is the view of
        an attribute (solver.damage, ...) under that attribute's name, every other row under
        the name of its entry, with the component appended for a vector or matrix entry
        (mat_frame_0 ... mat_frame_8), so that the re-sort moves them and the restart file
        holds them."""
        N = self.num_particles
        seen = {}
        for name, a in vars(self).items():
            if isinstance(a, wp.array) and a.ndim == 1 and a.shape[0] == N and a.ptr not in seen:
                seen[a.ptr] = (name, a)
        L = getattr(self, "layout", None)
        if L is not None:
            for arr_name in ("hsv", "hprop", "hscr"):
                arr = getattr(self, arr_name)
                if arr.shape[1] != N:
                    continue
                for k, nm in self._slot_names(arr_name).items():
                    a = arr[k]
                    if a.ptr not in seen:
                        seen[a.ptr] = (nm, a)
        return list(seen.values())

    def _slot_names(self, arr_name):
        """slot -> name of every row of hsv, hprop or hscr (see _particle_arrays)."""
        L = self.layout
        table = getattr(L, arr_name)
        n = {"hsv": L.n_hsv, "hprop": L.n_hprop, "hscr": L.n_hscr}[arr_name]
        out = {}
        for key, s in sorted(table.items(), key=lambda kv: kv[1]):
            name = key if isinstance(key, str) else key[2]
            ekey = key if arr_name == "hsv" else (arr_name,) + (key if isinstance(key, tuple) else (key,))
            e = L.entries.get(ekey)
            nc = e.ncomp if e is not None else 1
            for c in range(nc):
                out.setdefault(s + c, name if nc == 1 else f"{name}_{c}")
        for k in range(n):
            out.setdefault(k, f"{arr_name}_{k}")
        return out

    def _damper_apply(self, tau, hg_grad, cross_dt, recount):
        """The sub-stepped (or implicit) hourglass damper over tau on self.v, on the current
        positions, with the kinetic-energy drop banked into HE; hg_grad is the frozen gradient
        of the rate form; cross_dt > 0 books the damper-kick cross term of a kick of that length
        that follows on the damped velocity; recount sizes the sub-step count for tau."""
        N, dev = self.num_particles, self.device
        h, dm, mm, rmin = self.h, self.dim_mode, self.mmask, self.axi_r_min
        launch = wp.launch
        sk = self.sk
        self.ke64.zero_()
        launch(ke_kernel, dim=N, device=dev, inputs=[self.m, self.v, self.ke64])
        wp.copy(self.hg_yb, self.v)
        if self.hg_hold_constrained:
            # the damper sees the constrained components at their prescribed velocity, not at
            # the velocity a half kick has added to them (split "kick")
            launch(hg_restore_kernel, dim=N, device=dev, inputs=[self.bc_flag, self.hg_vhold, self.hg_yb])
        if recount and self.hg_rate > 0.0 and not self.hg_implicit:
            n_max = 1024 if self.hg_poserr else 32
            if self.hg_sts_stages > 0:
                # a fixed count (superTimeStepping.stages) is kept in every placement
                self.hg_sts_last = self.hg_sts_stages
            else:
                self.hg_sts_last = min(max(1, int(math.ceil(self.hg_rate * tau / 1.6))), n_max)
        sub = tau / self.hg_sts_last
        if self.hg_rayleigh:
            # Hourglass.form "rayleigh": f = -dR/dv with the gradient of each sub-step's
            # own velocity (hg_rayleigh.py); L once per step, the positions being fixed
            from . import hg_rayleigh as rl
            launch(rl.rl_pack_kernel, dim=N, device=dev,
                   inputs=[self.x, self.V, self.damage, self.mat_ids, self.body_id,
                           int(self.contact_bodies), self.n_body, self.cm, self.temp, dm, rmin,
                           self.rl_grp, self.rl_xw, self.rl_aux])
            launch(rl.rl_lmat_kernel if dm == 0 else rl.rl_lmat_2d_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_grp, h, dm, mm,
                           int(self.kernel_correction == 1), self.corr_tol, self.rl_L])
        if self.hg_implicit:
            self._rl_implicit(tau)
        if self.hg_rayleigh and not self.hg_implicit:
            k_grad = rl.rl_grad_kernel if dm == 0 else rl.rl_grad_2d_kernel
            k_pass_a = rl.rl_pass_a_kernel if dm == 0 else rl.rl_pass_a_2d_kernel
            k_pass_b = rl.rl_pass_b_kernel if dm == 0 else rl.rl_pass_b_2d_kernel
            for _ in range(self.hg_sts_last):
                launch(k_grad, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.rl_xw, self.hg_yb, self.rl_grp,
                               self.rl_L, h, dm, mm, self.rl_G])
                launch(k_pass_a, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_aux, self.hg_yb,
                               self.rl_G, self.mat_ids, self.rl_grp, self.cm, self.msp,
                               h, self.hg_V0, self.hg_w0, dm, mm, self.rl_fA,
                               self.rl_Q, self.rl_R4])
                launch(k_pass_b, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.rl_xw, self.m, self.rl_grp,
                               self.rl_L, self.rl_Q, self.rl_fA, h, dm, mm, self.hg_a])
                self._hg_hold(sub)
                launch(sts_stage_kernel, dim=N, device=dev, inputs=[self.hg_yb, self.hg_a, sub])
        for _ in range(self.hg_sts_last if self.hg_poserr else 0):
            from . import hg_poserr as pe
            launch(pe.pe_accel_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.x, self.pe_X, self.pe_F, self.hg_yb,
                           self.V, self.m, self.damage, self.mat_ids, self.rl_grp, self.cm,
                           self.msp, h, dm, mm, rmin, self.dx0, self.pe_strict,
                           int(self.axi_conservative_x), int(self.axi_conservative_r),
                           self.hg_a])
            self._hg_hold(sub)
            launch(sts_stage_kernel, dim=N, device=dev, inputs=[self.hg_yb, self.hg_a, sub])
        if self.hg_bounded:
            launch(sk.hg_star_rate_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.x, self.V, self.m, self.damage,
                           self.mat_ids, self.body_id, self.cm, self.msp, self.temp,
                           h, self.h_p, self.hg_V0, self.hg_w0, dm, mm, rmin,
                           self.hg_star_rate])
            c_lim = 1.0 + self.hg_lim_beta
            theta_over_sub = (1.6 / c_lim) / sub
        else:
            theta_over_sub = 0.0
        for _ in range(0 if (self.hg_rayleigh or self.hg_poserr) else self.hg_sts_last):
            launch(sk.hg_accel_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.x, self.hg_yb, self.V, self.m, hg_grad, self.damage,
                           self.mat_ids, self.body_id, self.cm, self.msp, self.temp,
                           h, self.h_p, self.hg_V0,
                           self.hg_w0, dm, mm, rmin, int(self.axi_conservative_x),
                           int(self.axi_conservative_r), sub, self.hg_star_rate,
                           self.hg_lim_beta, theta_over_sub, self.hg_a])
            self._hg_hold(sub)
            launch(sts_stage_kernel, dim=N, device=dev, inputs=[self.hg_yb, self.hg_a, sub])
        if self.hg_hold_constrained:
            # the constrained components leave the damper as they entered it
            launch(hg_restore_kernel, dim=N, device=dev, inputs=[self.bc_flag, self.v, self.hg_yb])
        # self.v still holds the velocity before the damper, hg_yb the one after it
        if cross_dt > 0.0:
            # the kick after the damper acts on the damped velocity over cross_dt
            launch(_hg_cross_kernel, dim=N, device=dev,
                   inputs=[self.m, self.a, self.v, self.hg_yb, cross_dt, self.hgx_acc])
        wp.copy(self.v, self.hg_yb)
        launch(_ke_post_kernel, dim=N, device=dev, inputs=[self.m, self.v, self.ke64])
        launch(acc_reduce_kernel, dim=2, device=dev, inputs=[self.ke64, self.ke64_tot])
        launch(_he_bank_kernel, dim=1, device=dev,
               inputs=[self.ke64_tot, self.he_acc, self.hg_ke_delta_max_dev])
        if self.hg_hold_constrained:
            launch(_hg_grip_bank_kernel, dim=1, device=dev,
                   inputs=[self.hg_w_grip, self.he_acc, self.bc_work])

    def _hg_hold(self, sub):
        """Hourglass.superTimeStepping.holdConstrained: zero the damper's acceleration on the
        constrained components before a sub-step of length sub, and accumulate the work of a
        moving constraint through the damper (hg_hold_kernel)."""
        if self.hg_hold_constrained:
            wp.launch(hg_hold_kernel, dim=self.num_particles, device=self.device,
                      inputs=[self.bc_flag, self.m, self.hg_yb, sub, self.hg_a, self.hg_w_grip])

    def _rl_apply(self, vel):
        """a = -M^-1 A vel for the Rayleigh form (three passes), into self.hg_a."""
        from . import hg_rayleigh as rl
        N, dev = self.num_particles, self.device
        h, dm, mm = self.h, self.dim_mode, self.mmask
        k_grad = rl.rl_grad_kernel if dm == 0 else rl.rl_grad_2d_kernel
        k_pass_a = rl.rl_pass_a_kernel if dm == 0 else rl.rl_pass_a_2d_kernel
        k_pass_b = rl.rl_pass_b_kernel if dm == 0 else rl.rl_pass_b_2d_kernel
        wp.launch(k_grad, dim=N, device=dev,
                  inputs=[self.nstart, self.nbr, self.rl_xw, vel, self.rl_grp, self.rl_L, h,
                          dm, mm, self.rl_G])
        wp.launch(k_pass_a, dim=N, device=dev,
                  inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_aux, vel, self.rl_G,
                          self.mat_ids, self.rl_grp, self.cm, self.msp, h,
                          self.hg_V0, self.hg_w0, dm, mm, self.rl_fA, self.rl_Q, self.rl_R4])
        wp.launch(k_pass_b, dim=N, device=dev,
                  inputs=[self.nstart, self.nbr, self.rl_xw, self.m, self.rl_grp, self.rl_L,
                          self.rl_Q, self.rl_fA, h, dm, mm, self.hg_a])

    def _lam_measure(self, iters=8):
        """hg_lam_est <- the largest eigenvalue of M^-1 A of the damper's sub-step operator on the
        current positions (power iteration in the mass inner product, warm-started from the last
        iterate; the first call uses a fixed random start and 30 iterations). For the rate form
        the operator is the linear part of hg_accel_kernel, with a zero frozen gradient and the
        pair limiter inactive; for the Rayleigh form it is the three passes. The sub-step count is
        then n = ceil(rate dt / 1.6) with rate = countSafety lambda / 1.25, so that
        sub lambda <= 2 / countSafety."""
        from . import hg_rayleigh as rl
        N, dev = self.num_particles, self.device
        launch = wp.launch
        if not self.pi_seeded:
            rng = np.random.default_rng(12345)
            v0 = np.zeros((N, 3), np.float32)
            v0[:, :2] = rng.normal(size=(N, 2)).astype(np.float32)
            if self.dim_mode == 0:
                v0[:, 2] = rng.normal(size=N).astype(np.float32)
            self.pi_v.assign(v0)
            self.pi_seeded = True
            iters = 30
        if self.hg_rayleigh:
            launch(rl.rl_pack_kernel, dim=N, device=dev,
                   inputs=[self.x, self.V, self.damage, self.mat_ids, self.body_id,
                           int(self.contact_bodies), self.n_body, self.cm, self.temp,
                           self.dim_mode, self.axi_r_min, self.rl_grp, self.rl_xw, self.rl_aux])
            launch(rl.rl_lmat_kernel if self.dim_mode == 0 else rl.rl_lmat_2d_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_grp, self.h,
                           self.dim_mode, self.mmask,
                           int(self.kernel_correction == 1), self.corr_tol, self.rl_L])
        else:
            if getattr(self, "_pi_G0", None) is None or self._pi_G0.shape[0] != N:
                self._pi_G0 = wp.zeros(N, dtype=wp.mat33, device=dev)
        lam = 0.0
        for _ in range(iters):
            self.pi_scal.zero_()
            launch(rl.pi_norm_kernel, dim=N, device=dev, inputs=[self.m, self.pi_v, self.pi_scal])
            launch(rl.pi_scale_kernel, dim=N, device=dev, inputs=[self.pi_v, self.pi_scal, self.pi_w])
            if self.hg_rayleigh:
                self._rl_apply(self.pi_w)
            else:
                launch(self.sk.hg_accel_kernel, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.x, self.pi_w, self.V, self.m,
                               self._pi_G0, self.damage, self.mat_ids, self.body_id, self.cm,
                               self.msp, self.temp, self.h, self.h_p, self.hg_V0, self.hg_w0,
                               self.dim_mode, self.mmask, self.axi_r_min,
                               int(self.axi_conservative_x), int(self.axi_conservative_r), 0.0,
                               self.hg_star_rate, self.hg_lim_beta, 0.0, self.hg_a])
            launch(rl.pi_quot_kernel, dim=N, device=dev,
                   inputs=[self.m, self.pi_w, self.hg_a, self.pi_v, self.pi_scal])
        lam = float(self.pi_scal.numpy()[1])
        self.hg_lam_est = max(lam, 0.0)

    def _rl_implicit(self, tau):
        """Backward Euler for the Rayleigh form over tau: (M + tau A) v+ = M v, v in hg_yb on
        entry and v+ on return, by conjugate gradients with the Jacobi preconditioner, to the
        relative residual Hourglass.superTimeStepping.cgTol (default 1e-5) against M v, checked
        every fourth iteration, at most 200 iterations (hg_rayleigh.py)."""
        from . import hg_rayleigh as rl
        N, dev = self.num_particles, self.device
        launch = wp.launch
        dm = self.dim_mode
        recompute_precond = (
            self.hg_precond_every <= 1
            or (self._rl_solve_count - self._rl_precond_solve) >= self.hg_precond_every
            or self._rl_precond_tau <= 0.0
            or abs(float(tau) - self._rl_precond_tau) > 0.1 * self._rl_precond_tau
            or self._rl_precond_N != N
        )
        if recompute_precond:
            k_diag3 = rl.rl_diag3_kernel if dm == 0 else rl.rl_diag3_2d_kernel
            launch(k_diag3, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_aux, self.m, self.rl_L,
                           self.mat_ids, self.rl_grp, self.cm, self.msp,
                           self.h, self.hg_V0, self.hg_w0, self.dim_mode, self.mmask,
                           float(tau), self.cg_d3])
            self._rl_precond_solve = self._rl_solve_count
            self._rl_precond_tau = float(tau)
            self._rl_precond_N = N
        self.cg_scal.zero_()
        if self.hg_cg_start == "zero":
            k_start3_z = rl.cg_start3_zero_kernel if dm == 0 else rl.cg_start3_zero_2d_kernel
            launch(k_start3_z, dim=N, device=dev,
                   inputs=[self.m, self.cg_d3, self.hg_yb, self.cg_r, self.cg_z,
                           self.cg_p, self.cg_scal])
        else:
            self._rl_apply(self.hg_yb)
            k_start3 = rl.cg_start3_kernel if dm == 0 else rl.cg_start3_2d_kernel
            launch(k_start3, dim=N, device=dev,
                   inputs=[self.m, self.hg_a, self.hg_yb, self.cg_d3, float(tau), self.cg_r,
                           self.cg_z, self.cg_p, self.cg_scal])
        use_graph = dev.is_cuda and self.phase_timing is None
        h, mm = self.h, self.mmask
        k_grad = rl.rl_grad_kernel if dm == 0 else rl.rl_grad_2d_kernel
        k_pass_a_cg = rl.rl_pass_a_cg_kernel if dm == 0 else rl.rl_pass_a_cg_2d_kernel
        k_pass_b_sp = rl.rl_pass_b_sp_kernel if dm == 0 else rl.rl_pass_b_sp_2d_kernel
        k_pass_b_sp_buf = rl.rl_pass_b_sp_buf_kernel if dm == 0 else rl.rl_pass_b_sp_buf_2d_kernel
        k_update3 = rl.cg_update3_kernel if dm == 0 else rl.cg_update3_2d_kernel
        k_update3_buf = rl.cg_update3_buf_kernel if dm == 0 else rl.cg_update3_buf_2d_kernel
        tol2 = float(self.hg_cg_tol ** 2)
        cg_iters = int(self.hg_cg_iters_fixed)

        if use_graph:
            n_tiles = (N + 255) // 256

            def _cg_one_iter_tiled(compute_rr):
                launch(k_grad, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.rl_xw, self.cg_p, self.rl_grp,
                               self.rl_L, h, dm, mm, self.rl_G])
                launch(k_pass_a_cg, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_aux, self.cg_p,
                               self.rl_G, self.rl_L, self.mat_ids, self.rl_grp, self.cm,
                               self.msp, h, self.hg_V0, self.hg_w0, dm, mm,
                               self.rl_fA, self.rl_Q])
                launch(k_pass_b_sp_buf, dim=N, device=dev,
                       inputs=[self.nstart, self.nbr, self.rl_xw, self.m, self.rl_grp,
                               self.rl_Q, self.rl_fA, self.cg_p, h, dm, mm,
                               self.cg_Sp, self.cg_scal, self.rl_R4])
                wp.launch_tiled(rl.cg_sum_tiled_kernel, dim=[n_tiles], block_dim=256, device=dev,
                                inputs=[self.rl_R4, self.cg_scal, 1])
                launch(k_update3_buf, dim=N, device=dev,
                       inputs=[self.hg_yb, self.cg_r, self.cg_z, self.cg_p, self.cg_Sp,
                               self.cg_d3, self.cg_scal, self.rl_R4])
                wp.launch_tiled(rl.cg_sum_tiled_kernel, dim=[n_tiles], block_dim=256, device=dev,
                                inputs=[self.rl_R4, self.cg_scal, 2])
                launch(rl.cg_dir_kernel, dim=N, device=dev,
                       inputs=[self.cg_z, self.cg_p, self.cg_scal])
                launch(rl.cg_roll_kernel, dim=1, device=dev, inputs=[self.cg_scal])
                if compute_rr and cg_iters == 0:
                    launch(rl.cg_rr_buf_kernel, dim=N, device=dev, inputs=[self.cg_r, self.rl_R4])
                    wp.launch_tiled(rl.cg_sum_tiled_kernel, dim=[n_tiles], block_dim=256,
                                    device=dev, inputs=[self.rl_R4, self.cg_scal, 6])

            def _cg_while_body():
                _cg_one_iter_tiled(False)
                _cg_one_iter_tiled(True)
                launch(rl.cg_step_ctrl_kernel, dim=1, device=dev,
                       inputs=[self.cg_scal, tol2, cg_iters, self.cg_ctrl])

            sig = (N, self.nbr.ptr, self.nstart.ptr, self.rl_xw.ptr, self.rl_aux.ptr,
                   self.hg_yb.ptr, self.m.ptr, self.mat_ids.ptr, self.rl_grp.ptr,
                   self.cm.ptr, self.msp.ptr, self.rl_L.ptr, self.rl_G.ptr, self.rl_Q.ptr,
                   self.rl_fA.ptr, self.rl_R4.ptr, self.cg_r.ptr, self.cg_z.ptr, self.cg_p.ptr,
                   self.cg_Sp.ptr, self.cg_d3.ptr, self.cg_scal.ptr, self.cg_ctrl.ptr,
                   tol2, cg_iters)
            if self._cg_graph is None or self._cg_graph_sig != sig:
                with wp.ScopedCapture(device=dev) as cap:
                    wp.capture_while(self.cg_ctrl, _cg_while_body)
                self._cg_graph = cap.graph
                self._cg_graph_sig = sig

            launch(rl.cg_init_ctrl_kernel, dim=1, device=dev,
                   inputs=[self.cg_scal, float(tau), tol2, cg_iters, self.cg_ctrl])
            wp.capture_launch(self._cg_graph)
            it = int(self.cg_ctrl.numpy()[1])
        else:
            s0 = self.cg_scal.numpy()
            bb = float(s0[4])
            it = 0
            run_loop = (bb > 0.0) if cg_iters > 0 else (bb > 0.0 and float(s0[3]) > tol2 * bb)
            if run_loop:
                launch(rl.cg_clear_kernel, dim=1, device=dev, inputs=[self.cg_scal, float(tau)])
                tol2_bb = tol2 * bb
                limit = cg_iters if cg_iters > 0 else 200
                while it < limit:
                    launch(k_grad, dim=N, device=dev,
                           inputs=[self.nstart, self.nbr, self.rl_xw, self.cg_p, self.rl_grp,
                                   self.rl_L, h, dm, mm, self.rl_G])
                    launch(k_pass_a_cg, dim=N, device=dev,
                           inputs=[self.nstart, self.nbr, self.rl_xw, self.rl_aux, self.cg_p,
                                   self.rl_G, self.rl_L, self.mat_ids, self.rl_grp, self.cm,
                                   self.msp, h, self.hg_V0, self.hg_w0, dm, mm,
                                   self.rl_fA, self.rl_Q])
                    launch(k_pass_b_sp, dim=N, device=dev,
                           inputs=[self.nstart, self.nbr, self.rl_xw, self.m, self.rl_grp,
                                   self.rl_Q, self.rl_fA, self.cg_p, h, dm, mm,
                                   self.cg_Sp, self.cg_scal])
                    launch(k_update3, dim=N, device=dev,
                           inputs=[self.hg_yb, self.cg_r, self.cg_z, self.cg_p, self.cg_Sp,
                                   self.cg_d3, self.cg_scal])
                    it += 1
                    if cg_iters > 0:
                        if it >= cg_iters:
                            break
                    elif it % 2 == 0 and float(self.cg_scal.numpy()[3]) <= tol2_bb:
                        break
                    launch(rl.cg_dir_kernel, dim=N, device=dev,
                           inputs=[self.cg_z, self.cg_p, self.cg_scal])
                    launch(rl.cg_roll_kernel, dim=1, device=dev, inputs=[self.cg_scal])
        self._rl_solve_count += 1
        self.hg_cg_iters = it
        self.hg_cg_iters_max = max(self.hg_cg_iters_max, it)

    def _pe_prepare(self):
        """Hourglass.form "mm_viscous" / "epj_viscous" (hg_poserr.py), once per step on the
        positions of the step, which do not move during the damper sub-steps: anchor X <- x at
        the first step and every reanchorEvery steps, F = E G^-1, and the largest relaxation
        rate, which sets the sub-step count (SOLID.hg_visc_prepare). reanchorEvery = -1 is the
        rule of Ganzenmueller (EPJ section 4.2): re-anchor whenever some pair has moved dx0/2
        against the reference."""
        from . import hg_poserr as pe
        from .hg_rayleigh import rl_group_kernel
        N, dev = self.num_particles, self.device
        launch = wp.launch
        launch(rl_group_kernel, dim=N, device=dev,
               inputs=[self.mat_ids, self.body_id, int(self.contact_bodies), self.n_body,
                       self.rl_grp])
        if not self.pe_seeded or (self.pe_reanchor > 0 and self.pe_step > 0
                                  and self.pe_step % self.pe_reanchor == 0):
            launch(pe.pe_seed_kernel, dim=N, device=dev, inputs=[self.x, self.pe_X])
            self.pe_seeded = True
        self.pe_step += 1

        def measure():
            launch(pe.pe_F_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.x, self.pe_X, self.V, self.rl_grp, self.h,
                           self.dim_mode, self.mmask, self.axi_r_min, self.pe_F])
            self.pe_out.zero_()
            launch(pe.pe_rate_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.x, self.pe_X, self.pe_F, self.V, self.m,
                           self.damage, self.mat_ids, self.rl_grp, self.cm, self.msp, self.h,
                           self.dim_mode, self.mmask, self.axi_r_min, self.dx0,
                           int(self.dim_mode == 2), self.pe_out])
            return self.pe_out.numpy()
        out = measure()
        if self.pe_reanchor < 0 and float(out[2]) > 0.5 * self.dx0:
            launch(pe.pe_seed_kernel, dim=N, device=dev, inputs=[self.x, self.pe_X])
            self.pe_reanchor_count += 1
            out = measure()
        self.hg_rate = float(out[0])
        self.pe_zeta_eff_max = float(out[1])

    def _resort(self):
        """Reorder all particles by grid cell (cell width h, x fastest), so that the
        neighbours of a particle sit close to it in memory and their gathers hit the
        cache.  With more than one grid level the key sorts by level first, with cells of
        the level's largest h, so that each level stays contiguous.  Every per-particle
        array moves; identity is kept by x0 and `orig_id`."""
        N = self.num_particles
        dev = self.device
        if self._sort_keys is None:
            self._sort_keys = wp.empty(2 * N, dtype=int, device=dev)
            self._sort_vals = wp.empty(2 * N, dtype=int, device=dev)
            self._sort_box = (wp.empty(1, dtype=wp.vec3, device=dev),
                              wp.empty(1, dtype=wp.vec3, device=dev))
        # the bounding box on the device: forming it with NumPy from a host copy of x cost
        # 75 to 96% of the re-sort (reports/memory_neighbour_search_investigations_2026-10.md (Part III)); min and max are
        # exact, so the box, the keys and the order are the same as before
        blo, bhi = self._sort_box
        blo.fill_(wp.vec3(1.0e30, 1.0e30, 1.0e30))
        bhi.fill_(wp.vec3(-1.0e30, -1.0e30, -1.0e30))
        wp.launch(bounds_kernel, dim=(N + 1023) // 1024, device=dev,
                  inputs=[self.x, N, 1024, blo, bhi])
        lo = blo.numpy()[0]
        ext = bhi.numpy()[0] - lo
        if self.nlev == 1:
            # at most 1024 cells per axis, so that the key fits an int32
            cell = max(float(self.lev_h_host[0]) if self.var_h else self.h, float(ext.max()) / 1023.0)
            n = [max(1, int(e / cell) + 1) for e in ext]
            wp.launch(cell_key_kernel, dim=N, device=dev,
                      inputs=[self.x, wp.vec3(*lo), 1.0 / cell, n[0], n[1], n[2],
                              self._sort_keys, self._sort_vals])
        else:
            # the levels share the int32 key: at most cap + 1 cells per axis on each,
            # with nlev (cap + 1)^3 < 2^31
            cap = int((2.0 ** 31 / self.nlev) ** (1.0 / 3.0)) - 2
            inv, ncell, base, b = [], [], [], 0
            for L in range(self.nlev):
                cell = max(float(self.lev_h_host[L]), float(ext.max()) / cap)
                n = [max(1, int(e / cell) + 1) for e in ext]
                inv.append(1.0 / cell)
                ncell.append(n)
                base.append(b)
                b += n[0] * n[1] * n[2]
            wp.launch(level_cell_key_kernel, dim=N, device=dev,
                      inputs=[self.x, self.lev_p, wp.vec3(*lo),
                              wp.array(np.array(inv, dtype=np.float32), dtype=float, device=dev),
                              wp.array(np.array(ncell, dtype=np.int32), dtype=wp.vec3i, device=dev),
                              wp.array(np.array(base, dtype=np.int32), dtype=int, device=dev),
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
        self.levels_sorted = True

    def _relax_initial_configuration(self, hook=None):
        """DSPH.relax_initial_configuration: move the particles, before t = 0, to where the
        shift leaves them alone.  Particles laid from a mesh sit at the element centroids,
        which are not a fixed point of the shift, so the first steps of a run would rearrange
        the body while it is loaded.  Each pass rebuilds the list and lambda, forms the drive
        g_i = -h_i^2 S_i of the run's own disorder sum S_i, puts it through the shift's
        constraints (free surface, grips, the grip hold), and moves the particle by beta g_i,
        capped at maxShift dx_i (pst_relax_kernel).  The residual is the largest |g_i| / dx_i,
        which does not depend on beta; the passes stop below Shifting.initialRelaxationTolerance
        or after Shifting.initialRelaxation of them.  Volumes and masses are held.  The relaxed
        positions become x0, and the stored shift is cleared, so that the first step's
        continuity equation does not read the relaxation as a flux.  hook(k, residual, final)
        receives pass k at the positions it was computed from (_relaxation_writer)."""
        sd = self.scene_data
        N = self.num_particles
        dev = self.device
        steps = int(sd.pst_relax_steps)
        tol = float(sd.pst_relax_tol)
        # beta: the pass diverges at 0.2 on the mesh dogbone and converges at 0.1 (DSPH)
        beta = 0.05
        oid0 = self.orig_id.numpy().copy()
        x_start = np.empty((N, 3), dtype=np.float64)
        x_start[oid0] = self.x.numpy()

        def drive():
            self._build_neighbour_list()
            wp.launch(self.sk.grad_v_lam_kernel, dim=N, device=dev,
                      inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.h, self.h_p,
                              self.dim_mode, self.mmask, self.axi_r_min,
                              int(self.kernel_correction), self.corr_tol, self.grad_v,
                              self.lam_tol, self.lam, self.L, self.bnd_args, self.mat_ids,
                              self.body_id, self.rdiag, self.rforce, self.surf_n])
            wp.launch(self.sk.lam_grad_kernel, dim=N, device=dev,
                      inputs=[self.nstart, self.nbr, self.x, self.V, self.lam, self.L, self.h,
                              self.h_p, self.dim_mode, self.mmask, self.axi_r_min,
                              self.lam_grad, self.mat_ids])
            self.relax_res.zero_()
            wp.launch(self.pst_relax_kernel, dim=N, device=dev,
                      inputs=self._pst_inputs(self.bc_flag, self.dt, 0.0, beta))
            return float(self.relax_res.numpy().max())

        first = last = 0.0
        k = 0
        for k in range(1, steps + 1):
            last = drive()
            if hook is not None:
                hook(k - 1, last)
            wp.launch(displace_kernel, dim=N, device=dev,
                      inputs=[self.pst_shift, self.u, self.x0, self.x])
            if k == 1:
                first = last
            if last < tol:
                break
        if hook is not None:
            # the relaxed positions as the run will start from them, with the drive there
            hook(k, drive(), True)
        self.pst_shift.zero_()
        wp.copy(self.x0, self.x)
        self.u.zero_()
        oid = self.orig_id.numpy()
        x_now = np.empty((N, 3), dtype=np.float64)
        x_now[oid] = self.x.numpy()
        dx_now = np.empty(N, dtype=np.float64)
        dx_now[oid] = self.h_p.numpy() * (self.dx0 / self.h)
        moved = np.linalg.norm(x_now - x_start, axis=1) / dx_now
        state = "converged" if last < tol else "NOT converged"
        print(f"warp_sph: initial relaxation against the shift: {k} pass(es), {state}; residual "
              f"max h^2 |S| / dx {first:.3g} -> {last:.3g} (tolerance {tol:g}); particles moved "
              f"up to {moved.max():.3g} of their own spacing from where they were laid "
              f"(mean {moved.mean():.3g})")
        self.relax_passes = k
        self.relax_residual = last

    def _pst_inputs(self, hold, dt, v_glob, relax_beta=0.0):
        """The arguments of pst_kernel (and of its relaxation variant, with relax_beta)."""
        lv = self.levels
        return [self.grid.id, self.x, self.v, self.V, self.m, self.lam, self.lam_grad, hold,
                self.mat_ids, self.cm, dt, self.h, self.dx0, self.cfl, self.dim_mode, self.mmask,
                self.axi_r_min, int(self.pst_colle), self.pst_ma_mode_i, self.pst_ma_fixed, v_glob,
                self.pst_r, float(self.pst_n), int(self.pst_clamp_disp),
                int(self.pst_clamp_vel), self.pst_m_delta, self.pst_max_shift,
                self.pst_lambda_lo, self.pst_lambda_hi, int(self.pst_surface_none),
                self.pst_shift, self.bnd_args, lv.grid_ids, lv.off, lv.h, lv.lo, lv.hi, self.h_p,
                self.h_max, self.grip_hold, relax_beta, self.relax_res, self.body_id]

    def _build_neighbour_list(self):
        """Rebuild the hash grid of each level from the current positions, and the step's
        neighbour list (nstart, nbr) from them.  The first call on a deck of several levels
        puts the particles in level order first, which the per-level grids need."""
        N = self.num_particles
        dev = self.device
        if not self.levels_sorted:
            self._resort()
        self._mark("hash grid build")
        lv = self.levels
        if self.nlev > 1 and self.level_cull:
            lv.lo.fill_(wp.vec3(1.0e30, 1.0e30, 1.0e30))
            lv.hi.fill_(wp.vec3(-1.0e30, -1.0e30, -1.0e30))
            wp.launch(level_bounds_kernel, dim=(N + 63) // 64, device=dev,
                      inputs=[self.x, self.lev_p, N, 64, lv.lo, lv.hi])
        for g, xs, hL in zip(self.grids, self.lev_x, self.lev_h_host):
            g.build(points=xs, radius=float(hL) if self.var_h else self.h)
        self._mark("neighbour count")
        h_list = self.h_max * (1.0 + self.nbr_skin)
        wp.launch(self.sk.nbr_count_kernel, dim=N, device=dev,
                  inputs=[lv.grid_ids, lv.off, lv.h, lv.lo, lv.hi, self.x, self.h_p, self.V,
                          self.mat_ids, h_list,
                          self.mmask, self.ncnt])
        self._mark("neighbour scan")
        wp.utils.array_scan(self.ncnt, self.nstart, inclusive=False)
        n_nbr = int(self.nstart[N:].numpy()[0])
        self._mark("neighbour fill")
        # the row-major entry array (nbr_at/nbr_put): it grows in rows and, with rows of
        # 2^20 entries, only Warp's own per-dimension shape cap (2^31 rows) stops it
        if n_nbr >= self.nbr.shape[0] * NB_ROW:
            rows = int(1.25 * n_nbr) // NB_ROW + 1
            if rows >= (1 << 31):
                raise ValueError(f"{n_nbr} neighbour entries: beyond the 2^51 entries the "
                                 "row-major list holds; this deck is beyond the solver")
            self.nbr = wp.empty((rows, NB_ROW), dtype=int, device=dev)
        wp.launch(self.sk.nbr_fill_kernel, dim=N, device=dev,
                  inputs=[lv.grid_ids, lv.off, lv.h, lv.lo, lv.hi, self.x, self.h_p, self.V,
                          self.mat_ids, h_list,
                          self.mmask, self.nstart, self.nbr])

    def external_impulse(self):
        """The impulse J and the angular impulse H about the origin that the outside has given
        the particles since the start (float64, 3 each).  J holds gravity, the grips
        (impulse_ext) and the penalty contacts of the mesh bodies (MeshContactManager.
        contact_impulse); H holds only the penalty contacts.  Not in either: the reaction of
        boundary particles, shell bodies, and in H gravity and the grips (CODE_DESCRIPTION 6.5)."""
        J = np.array(self.impulse_ext, dtype=np.float64)
        H = np.zeros(3, dtype=np.float64)
        mgr = getattr(self, "mesh_contact_mgr", None)
        if mgr is not None and mgr.has_bodies:
            Jc, Hc = mgr.contact_impulse()
            J += Jc
            H += Hc
        return J, H

    def angular_balance_complete(self):
        """True when external_impulse() books every external torque on the particles: no
        gravity, no grips, no boundary-particle walls and no shell bodies."""
        mgr = getattr(self, "mesh_contact_mgr", None)
        shells = getattr(self, "shell_mgr", None)
        return (self.gravity == wp.vec3(0.0, 0.0, 0.0) and self.constraint_count == 0
                and not (mgr is not None and any(b.wall_model == "particles" for b in mgr.bodies))
                and not (shells is not None and shells.has_bodies))

    def _mark(self, name):
        """Phase timing of _advance (off unless self.phase_timing is a dict): record a CUDA
        event at the start of phase `name`; name None closes the step, and the time between
        consecutive events is added to phase_timing[phase] in ms.  Events only, so the step
        is not synchronised more often than it already is (it reads the timestep reductions
        back to the host)."""
        if self.phase_timing is not None:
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
        if name is None and self.kernel_timing is not None and getattr(self, "_kernel_events", None):
            for kname, (e0, e1) in self._kernel_events.items():
                wp.synchronize_event(e1)
                self.kernel_timing[kname] = self.kernel_timing.get(kname, 0.0) + wp.get_event_elapsed_time(e0, e1)
            self._kernel_events = {}

    def _advance(self):
        """One time step: SOLID.HypoElasticSolver.substep + SPHBase.step, kernel for kernel."""
        if self.neighbour_list_only:
            raise RuntimeError("this solver was built with neighbour_list_only=True: a smoothing "
                               "length that differs between particles is implemented only in the "
                               "neighbour list, which _build_neighbour_list builds")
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
        # every neighbour pass before the drift reads this list, built once per step
        self._build_neighbour_list()
        if self.bnd is not None:
            self._mark("boundary lists")
            # the boundary neighbours of each particle, and the boundary particles' fields
            # from the material's: their velocity is read by the velocity gradient and the
            # continuity equation below, their stress again after the pressure
            self.bnd.build_lists(self.x, self.h_p)
            self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc,
                                 self.damage_t, self.mat_ids, self.cm, self.cm_off[3], self.gravity, rmin)
            self.bnd_args = self.bnd.args()
        ba = self.bnd_args

        if self.hg_hold_constrained:
            wp.copy(self.hg_vhold, self.v)
        if self.hg_sts and self.hg_split == "start":
            # Hourglass.superTimeStepping.split "start": merged Strang splitting over
            # m = applyEvery acoustic steps (tau sums the m steps since the previous damper
            # call, with m dt_0 / 2 at step 0); only the rate forms read hg_grad (rayleigh
            # forms its own gradient and L, and poserr reads x and pe_F)
            if self.step_count % self.hg_apply_every == 0:
                self._mark("hourglass damper (start of step)")
                hg_grad = self.grad_v
                if not (self.hg_rayleigh or self.hg_poserr):
                    launch(sk.grad_v_kernel, dim=N, device=dev,
                           inputs=[self.nstart, self.nbr, self.x, self.v, self.V, h, self.h_p, dm, mm, rmin,
                                   int(self.kernel_correction), self.corr_tol, self.grad_v, self.lam_tol,
                                   self.lam, self.L, ba, self.mat_ids, self.body_id, self.rdiag, self.rforce, self.surf_n])
                    if self.hg_same_grad:
                        self._grad_v_same(ba)
                        hg_grad = self.dsig
                tau = self.hg_tau_acc if self.hg_tau_acc > 0.0 else 0.5 * self.hg_apply_every * dt_old
                self.hg_tau_acc = 0.0
                self._damper_apply(tau, hg_grad, 0.0, True)
                if self.bnd is not None:
                    # the boundary velocity from the damped velocity
                    self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc,
                                         self.damage_t, self.mat_ids, self.cm, self.cm_off[3], self.gravity, rmin)
            else:
                self.hg_cg_iters = 0
        self._mark("velocity gradient and lambda")
        launch(sk.grad_v_lam_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, h, self.h_p, dm, mm, rmin,
                       int(self.kernel_correction), self.corr_tol, self.grad_v, self.lam_tol,
                       self.lam, self.L, ba, self.mat_ids, self.body_id, self.rdiag, self.rforce, self.surf_n])
        launch(sk.lam_grad_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.V, self.lam, self.L, h, self.h_p, dm, mm, rmin, self.lam_grad,
                       self.mat_ids])
        self.ale_sums.zero_()
        self._mark("stress rate and update")
        launch(sk.stress_rate_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.V, self.m, self.grad_v, self.s,
                       self.pst_shift, self.mat_ids, self.cm, dt_old, h, self.h_p, dm, mm, rmin,
                       int(self.ale_history), self.dsig, self.dh, self.e_int,
                       self.dx0, self.pst_ale_diffusion, self.ale_e_rate, self.ale_sums,
                       self.ale_split, self.hsv, self.d_pc, self.p])
        if self.ale_e_cons:
            launch(acc_reduce_kernel, dim=2, device=dev, inputs=[self.ale_sums, self.ale_sums_tot])
        if self.kernel_timing is not None:
            if not hasattr(self, "_kernel_events"):
                self._kernel_events = {}
            ev_su0 = wp.Event(device=dev, enable_timing=True)
            ev_su1 = wp.Event(device=dev, enable_timing=True)
            wp.record_event(ev_su0)
        launch(sk.stress_update_kernel, dim=N, device=dev,
               inputs=[self.dsig, self.dh, self.tmask, self.temp, self.mat_ids, self.cm,
                       self.sy_scale, int(self.sys_on), dt_old, int(self.ale_history),
                       int(self.has_damage), self.p, self.grad_v, self.s,
                       self.d_eps_prod, self.von_mises, self.hsv, self.p_c, self.d_pc])
        if self.kernel_timing is not None:
            wp.record_event(ev_su1)
            self._kernel_events["stress_update"] = (ev_su0, ev_su1)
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
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.cm, self.cm_off[2],
                           int(self.allow_negative_pressure), self.burn_f, self.damage, self.msp,
                           self.temp])
        self._mark("volume, pressure and damage")
        launch(sk.depsvol_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.pst_shift, self.mat_ids, self.cm, self.msp,
                       dt_old, h, self.h_p, dm, mm, rmin, int(self.pst_enabled), int(self.delta_same_only),
                       self.damage_t, self.damage, self.p, self.divergence, self.wd_acc,
                       int(self.wd_out), self.e_int, ba, self.body_id])
        launch(volume_update_kernel, dim=N, device=dev,
               inputs=[self.divergence, dt_old, self.V, self.V_lo])
        if self.erosion_mode == "cap":
            # SOLID.apply_erosion, before the EOS reads V
            launch(erosion_cap_kernel, dim=N, device=dev,
                   inputs=[self.m, self.mat_ids, self.cm, self.erosion_min_v,
                           self.erosion_max_v, self.V])
        if self.jwl_on:
            # SOLID.update_burn at the step's start time, in float32 as Taichi's sim_time
            launch(burn_kernel, dim=N, device=dev,
                   inputs=[float(np.float32(self.time)), self.m, self.V, self.mat_ids, self.cm, self.cm_off[2],
                           self.t_light, self.burn_len, int(self.burn_volume), self.burn_f,
                           self.h_p, self.h, int(self.var_h)])
        if self.kernel_timing is not None:
            ev_pd0 = wp.Event(device=dev, enable_timing=True)
            ev_pd1 = wp.Event(device=dev, enable_timing=True)
            wp.record_event(ev_pd0)
        launch(sk.pressure_damage_kernel, dim=N, device=dev,
               inputs=[self.V, self.m, self.s, self.d_eps_prod, self.temp, self.mat_ids, self.cm,
                       dt_old, self.l_c, int(self.allow_negative_pressure), int(self.has_damage),
                       self.e_int, self.grad_v, self.q_l2, self.porosity, self.sigma_h_peak,
                       self.mu_max, self.damage_t, self.flaw_eps_min, self.flaw_eps_max, self.flaw_n,
                       self.gk_rs, self.omega, self.damage, self.p, self.q_visc, self.de_int, self.de_visc,
                       self.burn_f, self.h_p, self.h, int(self.var_h), self.ef_scale,
                       int(self.efs_on), self.p_c, self.hsv, self.msp])
        if self.kernel_timing is not None:
            wp.record_event(ev_pd1)
            self._kernel_events["pressure_damage"] = (ev_pd0, ev_pd1)
        if self.bnd is not None:
            # the boundary particles' stress and density from the material's new pressure
            self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc,
                                 self.damage_t, self.mat_ids, self.cm, self.cm_off[3], self.gravity, rmin)
            self.bnd.fb.zero_()
        hg_grad = self.grad_v
        if self.hg_same_grad and not self.hg_sts:
            self._grad_v_same(ba)
            hg_grad = self.dsig
        self._mark("forces")
        if self.rpic_force or self.full_force:
            launch(sk.rpic_skew_kernel, dim=N, device=dev,
                   inputs=[self.rforce, self.s, self.p, self.damage_t, self.mat_ids, self.cm,
                           self.tau_skew])
        if self.riemann_current:
            launch(sound_speed_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.cm, self.msp, self.cm_off[2],
                           self.hsv, self.c_now])
        launch(sk.forces_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.s, self.p, self.q_visc, self.pst_shift,
                       hg_grad, self.damage, self.damage_t, self.mat_ids, self.body_id,
                       self.cm, self.msp, self.temp, self.gravity,
                       dt_old, h, self.h_p,
                       dm, mm, rmin, int(self.axi_conservative_x), int(self.axi_conservative_r),
                       self.viscosity, self.morris_d, self.av_alpha, self.av_beta, self.av_eps,
                       int(self.pst_enabled and self.pst_ale_momentum), self.hg_V0,
                       self.hg_w0, self.damping, self.a, self.de_int, self.de_visc,
                       self.av_mu_max, ba, self.hg_pow, self.hsv, self.tau_skew, self.ale_pow,
                       self.c_now, self.surf_n])

        self._mark("timestep")
        # compute_adaptive_dt
        # with a per-particle h the reductions are of c_i/h_i and a_i/h_i, so that the length
        # in the bounds below is 1 and dt = min_i CFL h_i / c_i (DSPH.compute_adaptive_dt)
        hl = 1.0 if self.var_h else h
        if self.var_h:
            self.max_c_sq.fill_(self.c_signal * self.c_signal / (self.h_max * self.h_max))
        else:
            self.max_c_sq.fill_(self.c_signal * self.c_signal)
        self.max_accel.fill_(1.0e-10)
        launch(sk.dt_reduce_kernel, dim=N, device=dev,
               inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.p, self.a,
                       self.mat_ids, h, self.h_p, dm, mm, self.c_signal, self.rho_eps, self.dt_pair_mode_i,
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
        dt = min(self.cfl * hl / c_max, self.cfl * math.sqrt(hl / a_max))
        # Taichi holds dt in a float32 field
        dt = float(np.float32(dt))
        # the acoustic (Courant) limit alone, for the status line: CFL h / c over the
        # largest signal speed, the EOS and viscosity clamps below included
        dt_cfl = self.cfl * hl / c_max
        if self.jwl_on:
            # SOLID.clamp_dt_jwl, the first of the clamps
            self.dt_red.zero_()
            launch(jwl_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.cm, self.cm_off[2], self.hsv,
                           self.dt_red, self.h_p, int(self.var_h)])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * hl / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * hl / math.sqrt(c_sq))
        if self.mg_on:
            # SOLID.clamp_dt_mie_gruneisen
            self.dt_red.zero_()
            launch(mg_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.e_int, self.mat_ids, self.cm, self.msp, self.cm_off[2],
                           self.hsv,
                           self.dt_red, self.h_p, int(self.var_h)])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * hl / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * hl / math.sqrt(c_sq))
        if self.hjc_on:
            # SOLID.clamp_dt_hjc
            self.dt_red.zero_()
            launch(hjc_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.hsv, self.mat_ids, self.cm, self.cm_off[2], self.dt_red,
                           self.h_p, int(self.var_h)])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * hl / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * hl / math.sqrt(c_sq))
        if self.ldf_on:
            # the foam counterpart of clamp_dt_hjc, with the air tangent inside c_sq
            self.dt_red.zero_()
            launch(ldf_dt_kernel, dim=N, device=dev,
                   inputs=[self.V, self.m, self.mat_ids, self.cm, self.cm_off[2], self.dt_red,
                           self.h_p, int(self.var_h)])
            c_sq = float(self.dt_red.numpy()[0])
            if c_sq > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * hl / math.sqrt(c_sq))))))
                dt_cfl = min(dt_cfl, self.cfl * hl / math.sqrt(c_sq))
        if self.bulk_q > 0.0:
            # SOLID.clamp_dt_bulk_viscosity
            self.dt_red.zero_()
            launch(bulk_dt_kernel, dim=N, device=dev,
                   inputs=[self.grad_v, self.mat_ids, self.msp, self.bulk_q, self.q_length,
                           self.dt_red, self.h_p, self.h, int(self.var_h)])
            c_eff = float(self.dt_red.numpy()[0])
            if c_eff > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * hl / c_eff)))))
                dt_cfl = min(dt_cfl, self.cfl * hl / c_eff)
        if self.av_on:
            # SOLID.clamp_dt_monaghan
            self.max_c_eff.zero_()
            launch(_monaghan_c_eff_kernel, dim=N, device=dev,
                   inputs=[self.av_mu_max, self.mat_ids, self.msp, self.av_alpha, self.av_beta,
                           self.max_c_eff, self.h_p, int(self.var_h)])
            c_eff = float(self.max_c_eff.numpy()[0])
            if c_eff > 0.0:
                dt = float(np.float32(min(dt, float(np.float32(self.cfl * hl / c_eff)))))
                dt_cfl = min(dt_cfl, self.cfl * hl / c_eff)
        if self.viscosity > 0.0:
            h_visc = self.h_min if self.var_h else self.h
            d_dim = 2.0 if self.dim_mode != 0 else 3.0
            dt_visc = float(np.float32((h_visc * h_visc) / (2.0 * (d_dim + 2.0) * self.viscosity)))
            dt = min(dt, dt_visc)
        if self.hg_poserr:
            self._pe_prepare()
            if self.hg_rate <= 0.0:
                self.hg_sts_last = 1
        if self.hg_count_measured and not self.hg_implicit and not self.hg_poserr:
            if self.step_count - self.hg_lam_last_step >= self.hg_count_every:
                self._lam_measure()
                self.hg_lam_last_step = self.step_count
            self.hg_rate = self.hg_count_safety * self.hg_lam_est / 1.25
        if self.hg_implicit:
            self.hg_sts_last = 1
        elif self.hg_on and self.hg_rate > 0.0:
            if self.hg_sts:
                eff_rate = self.hg_rate * (self.hg_apply_every if self.hg_split == "start" else 1)
                want = eff_rate * dt
                s_st = self.hg_sts_stages if self.hg_sts_stages > 0 else max(1, int(math.ceil(want / 1.6)))
                s_st = min(s_st, 1024 if self.hg_poserr else 32)
                cap = s_st * 1.6 / eff_rate
                dt = min(dt, cap)
                self.hg_sts_last = s_st
                self.hg_current_stages = s_st
            else:
                dt = min(dt, 1.6 / self.hg_rate)
        if self.shell_mgr is not None and self.shell_mgr.has_bodies:
            # the shells' explicit limit
            dt = min(dt, self.shell_mgr.compute_dt_shell(self.cfl))
        if getattr(self, "blast", None) is not None:
            dt = min(dt, self.blast.compute_timestep())
        # Taichi holds dt in a float32 field
        dt = float(np.float32(dt))
        self.dt = dt
        self.dt_cfl = dt_cfl
        # The budget terms of the force pass, banked with this step's dt, the dt over which the
        # advance applies the accelerations of that pass (TODO 62): the viscous work, the work of
        # the inline hourglass damper and that of the ALE momentum transport.  Nothing reads
        # them back.  Banked with the previous step's dt, as before 2026-11-11, each lagged by
        # Sum m P (dt^n - dt^(n-1)) per step.  (Taichi banks the viscous work one step later,
        # with the same dt.)
        if self.viscosity > 0.0 or self.av_on:
            launch(_bank_kernel, dim=N, device=dev, inputs=[self.m, self.de_visc, dt, self.visc_acc])
        if self.hg_on and not self.hg_sts:
            launch(_bank_kernel, dim=N, device=dev, inputs=[self.m, self.hg_pow, dt, self.he_acc])
        if self.pst_enabled and self.pst_ale_momentum:
            launch(_bank_kernel, dim=N, device=dev, inputs=[self.m, self.ale_pow, dt, self.ale_w_acc])
        if self.gnog:
            # Hourglass.form "gnogA": the penalty acceleration of Zhang et al. (2026) with this step's dt
            self.gnog_r.zero_()
            launch(sk.gnog_kernel, dim=N, device=dev,
                   inputs=[self.nstart, self.nbr, self.x, self.v, self.V, self.m, self.grad_v, self.damage,
                           self.mat_ids, self.body_id, self.cm, self.temp, h, self.h_p, self.gnog_xi,
                           dt, self.gnog_da, self.gnog_r])
            launch(gnog_rbar_kernel, dim=1, device=dev, inputs=[self.gnog_r, 1.0 / N, self.gnog_rbar])
            launch(gnog_apply_kernel, dim=N, device=dev,
                   inputs=[self.gnog_rbar, self.gnog_da, self.m, self.v, dt, self.gnog_ahat, self.a,
                           self.gnog_w_acc])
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
        if getattr(self, "blast", None) is not None:
            self.blast.advance(self, dt)
        self._mark("integration and hourglass damper")
        if self.hg_sts:
            # Hourglass.superTimeStepping.split: "kick" (default) applies the damper over dt
            # between the two half kicks; "pre" applies it before the kick over
            # tau = (dt_prev + dt)/2 (the stress of the step is then formed from the undamped
            # velocity); "start" applies it at the start of the step, before the velocity
            # gradient, over dt_prev (dt/2 at the first step), which is the Strang splitting
            # D(dt/2) P(dt) D(dt/2) with the halves of consecutive steps merged, so that the
            # whole physical step acts on the damped velocity
            split = self.hg_split
            hg_grad = self.grad_v
            if split == "kick":
                if self.hg_same_grad and not self.hg_sts_refresh and not (self.hg_rayleigh or self.hg_poserr):
                    # from the velocity grad_v was formed from, as grad_v itself
                    self._grad_v_same(ba)
                    hg_grad = self.dsig
                launch(kick_kernel, dim=N, device=dev, inputs=[0.5 * dt, self.a, self.v])
                if self.hg_sts_refresh and not (self.hg_rayleigh or self.hg_poserr):
                    if self.bnd is not None:
                        # the boundary velocity from the kicked velocity
                        self.bnd.extrapolate(g, self.x, self.v, self.V, self.m, self.s, self.p,
                                             self.q_visc, self.damage_t, self.mat_ids, self.cm, self.cm_off[3],
                                             self.gravity, rmin)
                    launch(sk.grad_v_kernel, dim=N, device=dev,
                           inputs=[self.nstart, self.nbr, self.x, self.v, self.V, h, self.h_p, dm, mm, rmin, int(self.kernel_correction),
                                   self.corr_tol, self.grad_v, self.lam_tol, self.lam, self.L, ba, self.mat_ids, self.body_id, self.rdiag, self.rforce, self.surf_n])
                    if self.hg_same_grad:
                        self._grad_v_same(ba)
                        hg_grad = self.dsig
                self._damper_apply(dt, hg_grad, 0.5 * dt, False)
                launch(kick_kernel, dim=N, device=dev, inputs=[0.5 * dt, self.a, self.v])
            elif split == "pre":
                if self.hg_same_grad and not (self.hg_rayleigh or self.hg_poserr):
                    self._grad_v_same(ba)
                    hg_grad = self.dsig
                tau = 0.5 * (self.hg_tau_prev + dt) if self.hg_tau_prev > 0.0 else 0.5 * dt
                self._damper_apply(tau, hg_grad, dt, True)
                launch(kick_kernel, dim=N, device=dev, inputs=[dt, self.a, self.v])
            else:
                launch(kick_kernel, dim=N, device=dev, inputs=[dt, self.a, self.v])
            self.hg_tau_prev = dt
            self.hg_tau_acc += dt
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
            launch(sk.pst_kernel, dim=N, device=dev, inputs=self._pst_inputs(hold, dt, v_glob))
            launch(displace_kernel, dim=N, device=dev,
                   inputs=[self.pst_shift, self.u, self.x0, self.x])

        launch(axis_constraint_kernel, dim=N, device=dev,
               inputs=[dm, mm, self.x0, self.u, self.x, self.v, self.a, self.s,
                       self.hsv, self.frame0, self.mat_ids, self.cm])
        if self.bnd is not None:
            # particles that have crossed a surface with boundary particles (plan 3.6)
            self.bnd.count_crossings(self.x, self.m)

        # Accumulate external impulse: gravity, constraints, mesh contacts (TODO Item 58)
        if self.gravity != wp.vec3(0.0, 0.0, 0.0):
            g_arr = np.array([self.gravity[0], self.gravity[1], self.gravity[2]], dtype=np.float64)
            self.impulse_ext += self._total_mass_f64 * g_arr * dt
        if self.constraint_count > 0:
            cf = self.constraint_forces.numpy().astype(np.float64).sum(axis=0)
            scale = 6.283185307179586 if self.dim_mode == 2 else 1.0
            self.impulse_ext -= (cf / scale) * dt
        if getattr(self, "blast", None) is not None:
            self.blast.book(self, dt)
        # the mesh contacts book their impulse on the device (external_impulse); body_f was
        # read here until 2026-10-28, after integrate() and advance_kinematic() had zeroed it

        self._mark(None)
        self.time += dt
        self.step_count += 1
