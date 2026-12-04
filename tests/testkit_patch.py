# -*- coding: utf-8 -*-
"""
Tier 1: SPH Representative Kernel Cell (Kinematic Patch Test).

Constructs a minimal SPH patch on a regular lattice where outer rim particles
act as kinematic drivers following a prescribed affine deformation gradient
history (x_j = F X_j, v_j = L x_j), while an autonomous central probe particle
possessing full, untruncated kernel support reconstructs grad(v) == L(t) and
advances its constitutive state through the full production SPH solver.
"""
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import warp as wp

# Ensure src and tests are on sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
_TESTS_DIR = os.path.join(_REPO_ROOT, "tests")
for p in (_SRC_DIR, _TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from warp_sph.scene_loader import SceneData
from warp_sph.materials import (
    MaterialRecord,
    EOS_LINEAR,
    EOS_TAIT,
    EOS_FOAM_PLASTICITY,
    PLASTICITY_NONE,
    PLASTICITY_LINEAR,
    PLASTICITY_JOHNSON_COOK,
    PLASTICITY_FOAM_PLASTICITY,
)
from warp_sph.solver import WarpSPHSolver


def make_kernel_cell_patch(
    dx0: float = 0.01,
    mat_record: Optional[MaterialRecord] = None,
    density0: float = 1000.0,
    E: float = 1.0e7,
    nu: float = 0.3,
    yield_stress: float = 0.0,
    hardening_modulus: float = 0.0,
    plasticity_model: str = "none",
    jc_params: Optional[Dict[str, float]] = None,
    fp_params: Optional[Dict[str, float]] = None,
    eos_type: str = "linear",
    c0: float = 100.0,
    gamma_eos: float = 1.0,
    patch_cells: int = 7,  # 7x7 patch (k = 3 on regular grid)
    dim_mode: int = 1,     # 1: 2D Plane Strain
    device: str = "cuda:0",
) -> Tuple[WarpSPHSolver, int, np.ndarray, np.ndarray]:
    """
    Construct an SPH solver containing a Representative Kernel Cell patch.

    Returns:
        solver: Initialized WarpSPHSolver
        probe_idx: Index of central particle (always 0)
        rim_mask: Boolean array of shape (N,) True for rim particles
        X0: Initial reference positions of all particles (N, 3)
    """
    k = (patch_cells - 1) // 2
    # Place probe particle (0, 0, 0) first at index 0
    grid_coords = [(0, 0, 0)]
    z_range = range(-k, k + 1) if dim_mode == 0 else (0,)
    for iz in z_range:
        for iy in range(-k, k + 1):
            for ix in range(-k, k + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                grid_coords.append((ix, iy, iz))

    n_p = len(grid_coords)
    pts = np.zeros((n_p, 3), dtype=np.float32)
    rim_mask = np.zeros(n_p, dtype=bool)

    for idx, (ix, iy, iz) in enumerate(grid_coords):
        pts[idx, 0] = ix * dx0
        pts[idx, 1] = iy * dx0
        pts[idx, 2] = iz * dx0
        # Particles on the boundary rim (distance >= k-1 in grid units)
        if abs(ix) >= k - 1 or abs(iy) >= k - 1 or (dim_mode == 0 and abs(iz) >= k - 1):
            rim_mask[idx] = True

    probe_idx = 0
    X0 = pts.copy()

    # Create MaterialRecord if not supplied
    if mat_record is None:
        G = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))
        eos_code = EOS_TAIT if eos_type == "tait" else EOS_LINEAR
        eos_params = np.zeros(20, dtype=np.float32)
        eos_params[0] = float(c0)
        eos_params[1] = float(density0)
        eos_params[2] = float(gamma_eos)

        plast_code = PLASTICITY_NONE
        plast_params = np.zeros(12, dtype=np.float32)
        if plasticity_model == "linear" and yield_stress > 0:
            plast_code = PLASTICITY_LINEAR
            plast_params[0] = float(yield_stress)
            plast_params[1] = float(hardening_modulus)
        elif plasticity_model == "johnson_cook":
            plast_code = PLASTICITY_JOHNSON_COOK
            p = jc_params or {}
            plast_params[0] = float(p.get("A", yield_stress or 300.0e6))
            plast_params[1] = float(p.get("B", 0.0))
            plast_params[2] = float(p.get("n", 1.0))
            plast_params[3] = float(p.get("C", 0.0))
            plast_params[4] = float(p.get("eps0_dot", 1.0))
            plast_params[5] = float(p.get("T0", 293.15))
            plast_params[6] = float(p.get("Tm", 1793.15))
            plast_params[7] = float(p.get("m", 1.0))
            plast_params[8] = float(p.get("Cp", 500.0))
        elif plasticity_model == "foam_plasticity":
            from warp_sph.material_cards import derive_foam_plasticity
            fp = derive_foam_plasticity(fp_params or {})
            eos_code = EOS_FOAM_PLASTICITY
            plast_code = PLASTICITY_FOAM_PLASTICITY
            c0 = math.sqrt(K / density0)
            eos_params[0] = float(c0)
            for i_, key in enumerate(("phi", "A0", "A1", "A2", "B0", "B1", "B2", "beta", "p0")):
                eos_params[3 + i_] = float(fp[key])
            eos_params[12] = float(K)

        mat_record = MaterialRecord(
            name="patch_mat",
            mat_id=0,
            density0=float(density0),
            c0=float(c0),
            G=float(G),
            K=float(K),
            is_solid=True,
            eos_type=eos_code,
            eos_params=eos_params,
            plasticity_type=plast_code,
            plasticity_params=plast_params,
        )

    # Volumes and masses
    vols = np.full(n_p, dx0 * dx0 if dim_mode == 1 else dx0 * dx0 * dx0, dtype=np.float32)
    masses = vols * float(mat_record.density0)
    densities = np.full(n_p, float(mat_record.density0), dtype=np.float32)
    velocities = np.zeros((n_p, 3), dtype=np.float32)
    obj_ids = np.zeros(n_p, dtype=np.int32)
    mat_ids = np.zeros(n_p, dtype=np.int32)
    colors = np.full((n_p, 3), 128.0, dtype=np.float32)

    half_span = (k + 3) * dx0
    domain_start = np.array([-half_span, -half_span, -half_span], dtype=np.float64)
    domain_end = np.array([half_span, half_span, half_span], dtype=np.float64)

    h = 3.0 * dx0

    sd = SceneData(
        domain_start=domain_start,
        domain_end=domain_end,
        particle_radius=dx0 / 2.0,
        dx0=dx0,
        support_radius_factor=6.0,
        h=h,
        dim_mode=dim_mode,
        boundary_type="open",
        axi_r_min=dx0 / 2.0,
        z_layer=dx0,
        cfl=0.3,
        duration=1.0,
        max_steps=10000,
        solver_type="hypoElastic",
        density0=float(mat_record.density0),
        c0=float(mat_record.c0),
        gamma_eos=float(gamma_eos),
        materials=[mat_record],
        pst_enabled=False,
        kernel_correction=True,
        hourglass_alpha=0.0,
        viscosity=0.0,
        num_particles=n_p,
        positions=pts,
        velocities=velocities,
        masses=masses,
        volumes=vols,
        densities=densities,
        object_ids=obj_ids,
        mat_ids=mat_ids,
        colors=colors,
    )

    solver = WarpSPHSolver(sd, device=device)
    return solver, probe_idx, rim_mask, X0


def apply_kinematic_patch_step(
    solver: WarpSPHSolver,
    F_current: np.ndarray,
    L_current: np.ndarray,
    X0: np.ndarray,
    probe_idx: int = 0,
):
    """
    Impose affine kinematic motion on all surrounding particles (j != probe_idx)
    and execute the full production solver step.
    x_j = F X_0,j
    v_j = L x_j
    """
    x_h = solver.x.numpy()
    v_h = solver.v.numpy()

    for j in range(solver.num_particles):
        if j != probe_idx:
            xj = F_current @ X0[j]
            vj = L_current @ xj
            x_h[j] = xj
            v_h[j] = vj

    # Upload kinematically enforced surrounding cloud
    solver.x = wp.array(x_h, dtype=wp.vec3, device=solver.device)
    solver.v = wp.array(v_h, dtype=wp.vec3, device=solver.device)

    # Step full production solver
    solver.step()
