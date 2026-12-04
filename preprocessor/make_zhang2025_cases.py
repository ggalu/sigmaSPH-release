# -*- coding: utf-8 -*-
"""
Generate NetCDF ParticlesFile inputs for Zhang et al. (2025) verification decks.

Produces:
  - data/particles/zhang2025_oscillating_plate_h{10,20,30}.nc (other H/dp with --plate-divisions)
    2D plane-strain cantilever plate (L = 0.2, H = 0.02, clamped base x in [-0.01, 0])
    with initial vertical velocity v_y(x) = v_f * c_0 * f(x) / f(L) (Eqs. 35-36).
  - data/particles/zhang2025_colliding_balls.nc
    Two 3D hollow rubber balls (R_in = 0.03, R_out = 0.04, dp = 0.001) at
    centers (-0.045, 0, 0) and (+0.045, 0, 0) moving towards each other at v_0 = 0.08 * c_0.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OUT_DIR = _REPO_ROOT / "data" / "particles"


def write_particles_netcdf(nc_path: Path, positions: np.ndarray,
                           velocities: np.ndarray, densities: np.ndarray,
                           object_ids: np.ndarray) -> None:
    """Write uniform-spacing particle state matching sigmaSPH ParticlesFile schema."""
    n = len(positions)
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(nc_path), "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("particle", n)
        ds.createDimension("spatial_dim", 3)

        v_pos = ds.createVariable("position", "f8", ("particle", "spatial_dim"))
        v_vel = ds.createVariable("velocity", "f4", ("particle", "spatial_dim"))
        v_rho = ds.createVariable("density", "f8", ("particle",))
        v_obj = ds.createVariable("object_id", "i4", ("particle",))

        v_pos[:] = positions.astype(np.float64)
        v_vel[:] = velocities.astype(np.float32)
        v_rho[:] = densities.astype(np.float64)
        v_obj[:] = object_ids.astype(np.int32)


def _beam_mode_f(x: np.ndarray, L: float, kL: float = 1.875) -> np.ndarray:
    """Cantilever first bending mode shape f(x) from Zhang et al. (2025) Eq. (36)."""
    k = kL / L
    c1 = math.sin(kL) + math.sinh(kL)
    c2 = math.cos(kL) + math.cosh(kL)
    kx = k * x
    return c1 * (np.cos(kx) - np.cosh(kx)) - c2 * (np.sin(kx) - np.sinh(kx))


def make_oscillating_plate(h_div_dp: int = 20, vf: float = 0.05) -> Path:
    """Generate 2D oscillating plate ParticlesFile for H/dp = h_div_dp."""
    L = 0.2
    H = 0.02
    L_fix = 0.01  # > h = 3*dp for H/dp >= 10
    rho0 = 1000.0
    E = 2.0e6
    nu = 0.3975
    K = E / (3.0 * (1.0 - 2.0 * nu))
    c0 = math.sqrt(K / rho0)

    dp = H / float(h_div_dp)
    nx_fix = int(round(L_fix / dp))
    nx_free = int(round(L / dp))
    ny = int(round(H / dp))

    xs = np.concatenate([
        -L_fix + (np.arange(nx_fix) + 0.5) * dp,
        (np.arange(nx_free) + 0.5) * dp,
    ])
    ys = -0.5 * H + (np.arange(ny) + 0.5) * dp
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    x_flat = gx.ravel()
    y_flat = gy.ravel()
    n = len(x_flat)

    positions = np.zeros((n, 3), dtype=np.float64)
    positions[:, 0] = x_flat
    positions[:, 1] = y_flat

    velocities = np.zeros((n, 3), dtype=np.float32)
    free_mask = x_flat > 0.0
    f_L = float(_beam_mode_f(np.array([L]), L)[0])
    f_x = _beam_mode_f(x_flat[free_mask], L)
    velocities[free_mask, 1] = (vf * c0 * f_x / f_L).astype(np.float32)

    densities = np.full(n, rho0, dtype=np.float64)
    object_ids = np.zeros(n, dtype=np.int32)

    out_path = _OUT_DIR / f"zhang2025_oscillating_plate_h{h_div_dp}.nc"
    write_particles_netcdf(out_path, positions, velocities, densities, object_ids)
    print(f"Wrote {out_path} ({n} particles, dp={dp:.6g}, c0={c0:.4f}, v_tip={vf*c0:.4f})")
    return out_path


def make_colliding_balls(dp: float = 0.001, v_frac: float = 0.08) -> Path:
    """Generate 3D hollow colliding rubber balls ParticlesFile."""
    r_in = 0.03
    r_out = 0.04
    center_dist = 0.09
    rho0 = 1200.0
    E = 1.0e7
    nu = 0.4
    K = E / (3.0 * (1.0 - 2.0 * nu))
    c0 = math.sqrt(K / rho0)
    v0 = v_frac * c0

    n_side = int(round(2.0 * r_out / dp))
    coords = -r_out + (np.arange(n_side) + 0.5) * dp
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    r2 = np.sum(pts ** 2, axis=1)
    shell_pts = pts[(r2 >= r_in ** 2) & (r2 <= r_out ** 2)]
    n_ball = len(shell_pts)

    left_pos = shell_pts + np.array([-0.5 * center_dist, 0.0, 0.0])
    right_pos = shell_pts + np.array([0.5 * center_dist, 0.0, 0.0])
    positions = np.vstack([left_pos, right_pos])

    velocities = np.zeros((2 * n_ball, 3), dtype=np.float32)
    velocities[:n_ball, 0] = v0
    velocities[n_ball:, 0] = -v0

    densities = np.full(2 * n_ball, rho0, dtype=np.float64)
    object_ids = np.zeros(2 * n_ball, dtype=np.int32)
    object_ids[n_ball:] = 1

    out_path = _OUT_DIR / "zhang2025_colliding_balls.nc"
    write_particles_netcdf(out_path, positions, velocities, densities, object_ids)
    print(f"Wrote {out_path} ({2*n_ball} particles, {n_ball}/ball, dp={dp}, c0={c0:.4f}, v0={v0:.4f})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Zhang et al. (2025) ParticlesFile inputs.")
    parser.add_argument("--case", choices=["plate", "balls", "all"], default="all")
    parser.add_argument("--plate-divisions", type=int, nargs="+", default=[10, 20, 30],
                        help="particles across the plate thickness H, one file per value "
                             "(the hourglass paper also uses 40)")
    args = parser.parse_args()

    if args.case in ("plate", "all"):
        for h_div in args.plate_divisions:
            make_oscillating_plate(h_div_dp=h_div)
    if args.case in ("balls", "all"):
        make_colliding_balls()


if __name__ == "__main__":
    main()
