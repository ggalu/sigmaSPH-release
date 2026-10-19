# -*- coding: utf-8 -*-
"""
Shared test utilities and synthetic scene generators for the Warp SPH test suite.

Provides helpers to construct lightweight, in-memory SceneData configurations and
WarpSPHSolver instances without disk I/O, alongside analytical reference formulas
for mathematical verification and physical validation.
"""
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Ensure src is on sys.path
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from warp_sph.scene_loader import SceneData
from warp_sph.materials import MaterialRecord, EOS_LINEAR, EOS_TAIT, PLASTICITY_NONE, PLASTICITY_LINEAR, PLASTICITY_JOHNSON_COOK
from warp_sph.geometry import lattice_points
from warp_sph.solver import WarpSPHSolver


def make_scene_data(
    lower: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: Tuple[float, float, float] = (0.2, 0.2, 0.01),
    dx0: float = 0.01,
    dim_mode: int = 1,  # 1: 2D Plane Strain, 0: 3D, 2: Axisymmetric
    is_solid: bool = True,
    density0: float = 1000.0,
    E: float = 1.0e7,
    nu: float = 0.3,
    yield_stress: float = 0.0,
    hardening_modulus: float = 0.0,
    plasticity_model: str = "none",  # "none", "linear", "johnson_cook"
    jc_params: Optional[Dict[str, float]] = None,
    eos_type: str = "linear",  # "linear" or "tait"
    c0: float = 100.0,
    gamma_eos: float = 7.0,
    boundary: str = "open",
    pst_enabled: bool = False,
    kernel_correction: bool = True,
    hourglass_alpha: float = 0.0,
    viscosity: float = 0.0,
) -> SceneData:
    """
    Construct an in-memory SceneData instance with a single rectangular particle block.
    """
    lower_arr = np.array(lower, dtype=np.float64)
    size_arr = np.array(size, dtype=np.float64)
    pts = lattice_points(lower_arr, size_arr, dx0, dim=3)
    n_p = len(pts)

    if dim_mode == 1:
        vols = np.full(n_p, dx0 * dx0, dtype=np.float32)
    elif dim_mode == 2:
        vols = (dx0 * dx0 * np.maximum(pts[:, 1], dx0 / 2.0)).astype(np.float32)
    else:
        vols = np.full(n_p, dx0 * dx0 * dx0, dtype=np.float32)

    masses = vols * density0
    densities = np.full(n_p, density0, dtype=np.float32)
    velocities = np.zeros((n_p, 3), dtype=np.float32)
    obj_ids = np.zeros(n_p, dtype=np.int32)
    mat_ids = np.zeros(n_p, dtype=np.int32)
    colors = np.full((n_p, 3), 128.0, dtype=np.float32)

    # Calculate G and K
    G = E / (2.0 * (1.0 + nu)) if is_solid else 0.0
    K = E / (3.0 * (1.0 - 2.0 * nu)) if is_solid else (density0 * c0 * c0)

    # Setup MaterialRecord
    eos_code = EOS_TAIT if eos_type == "tait" else EOS_LINEAR
    eos_params = np.zeros(20, dtype=np.float32)
    eos_params[0] = float(c0)
    eos_params[1] = float(density0)
    eos_params[2] = float(gamma_eos)
    if eos_code == EOS_LINEAR:
        # the bulk modulus K of p = K (rho/rho0 - 1), which the solid step reads from slot 3
        eos_params[3] = float(K)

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
        plast_params[1] = float(p.get("B", 400.0e6))
        plast_params[2] = float(p.get("n", 0.3))
        plast_params[3] = float(p.get("C", 0.01))
        plast_params[4] = float(p.get("eps0_dot", 1.0))
        plast_params[5] = float(p.get("T0", 293.15))
        plast_params[6] = float(p.get("Tm", 1793.15))
        plast_params[7] = float(p.get("m", 1.0))
        plast_params[8] = float(p.get("Cp", 500.0))

    mat_record = MaterialRecord(
        name="test_mat",
        mat_id=0,
        density0=float(density0),
        c0=float(c0),
        G=float(G),
        K=float(K),
        is_solid=bool(is_solid),
        eos_type=eos_code,
        eos_params=eos_params,
        plasticity_type=plast_code,
        plasticity_params=plast_params,
    )

    domain_margin = 4.0 * dx0
    domain_start = lower_arr - domain_margin
    domain_end = lower_arr + size_arr + domain_margin

    h = 3.0 * dx0

    sd = SceneData(
        domain_start=domain_start,
        domain_end=domain_end,
        particle_radius=dx0 / 2.0,
        dx0=dx0,
        support_radius_factor=6.0,
        h=h,
        dim_mode=dim_mode,
        boundary_type=boundary,
        axi_r_min=dx0 / 2.0,
        z_layer=dx0,
        cfl=0.3,
        duration=1.0,
        max_steps=10000,
        solver_type="hypoElastic" if is_solid else "deltaPlusSPH",
        density0=density0,
        c0=c0,
        gamma_eos=gamma_eos,
        materials=[mat_record],
        pst_enabled=pst_enabled,
        kernel_correction=kernel_correction,
        hourglass_alpha=hourglass_alpha,
        viscosity=viscosity,
        num_particles=n_p,
        positions=pts.astype(np.float32),
        velocities=velocities,
        masses=masses.astype(np.float32),
        volumes=vols.astype(np.float32),
        densities=densities,
        object_ids=obj_ids,
        mat_ids=mat_ids,
        colors=colors,
    )
    return sd


def make_solver(
    lower: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: Tuple[float, float, float] = (0.2, 0.2, 0.01),
    dx0: float = 0.01,
    dim_mode: int = 1,
    is_solid: bool = True,
    density0: float = 1000.0,
    E: float = 1.0e7,
    nu: float = 0.3,
    yield_stress: float = 0.0,
    hardening_modulus: float = 0.0,
    plasticity_model: str = "none",
    jc_params: Optional[Dict[str, float]] = None,
    eos_type: str = "linear",
    c0: float = 100.0,
    gamma_eos: float = 7.0,
    boundary: str = "open",
    pst_enabled: bool = False,
    kernel_correction: bool = True,
    hourglass_alpha: float = 0.0,
    viscosity: float = 0.0,
    device: str = "cuda:0",
) -> WarpSPHSolver:
    """Build and return an initialized WarpSPHSolver on the specified in-memory scene."""
    sd = make_scene_data(
        lower=lower,
        size=size,
        dx0=dx0,
        dim_mode=dim_mode,
        is_solid=is_solid,
        density0=density0,
        E=E,
        nu=nu,
        yield_stress=yield_stress,
        hardening_modulus=hardening_modulus,
        plasticity_model=plasticity_model,
        jc_params=jc_params,
        eos_type=eos_type,
        c0=c0,
        gamma_eos=gamma_eos,
        boundary=boundary,
        pst_enabled=pst_enabled,
        kernel_correction=kernel_correction,
        hourglass_alpha=hourglass_alpha,
        viscosity=viscosity,
    )
    return WarpSPHSolver(sd, device=device)


def interior_mask(
    positions: np.ndarray,
    lower: Tuple[float, float, float],
    size: Tuple[float, float, float],
    margin: float,
) -> np.ndarray:
    """
    Return a boolean array selecting particles located at least `margin` inside
    the bounding box [lower, lower + size].
    """
    x = positions[:, 0]
    y = positions[:, 1]
    x_min, x_max = lower[0] + margin, lower[0] + size[0] - margin
    y_min, y_max = lower[1] + margin, lower[1] + size[1] - margin
    mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    return mask


def analytical_fourier_rotating_patch_pressure(
    x: np.ndarray,
    y: np.ndarray,
    lower: Tuple[float, float],
    L: float,
    omega_z: float,
    rho0: float,
    n_terms: int = 21,
) -> np.ndarray:
    """
    Compute the exact 2D Poisson analytical solution for centrifugal pressure in a
    square patch [lower[0], lower[0]+L] x [lower[1], lower[1]+L] with p=0 on boundaries:
    p(x, y) = rho0 * Sum_{m,n odd} C_mn sin(m pi x* / L) sin(n pi y* / L)
    with C_mn = -32 omega_z^2 / (m n pi^2 ((m pi / L)^2 + (n pi / L)^2)).
    """
    x_star = x - lower[0]
    y_star = y - lower[1]
    p = np.zeros_like(x_star, dtype=np.float64)
    for m in range(1, n_terms + 1, 2):
        for n in range(1, n_terms + 1, 2):
            k_m = m * math.pi / L
            k_n = n * math.pi / L
            c_mn = -32.0 * (omega_z ** 2) / (m * n * (math.pi ** 2) * (k_m ** 2 + k_n ** 2))
            p += rho0 * c_mn * np.sin(k_m * x_star) * np.sin(k_n * y_star)
    return p.astype(np.float32)
