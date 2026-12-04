#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Headless simulation runner for the unified NVIDIA Warp SPH solver.

Usage:
    python3 src/run_warp_simulation.py --scene_file data/scenes/19-00_dambreak2d_dsph.json --steps 200
"""
import argparse
import sys
import time
from pathlib import Path

import warp as wp
from warp_sph import WarpSPHSolver
from warp_sph.solid_step import NonFiniteStateError
from warp_sph.deck_check import DeckKeyError, DeckRefusedError
from warp_sph.console import EnergyBalance, settings_frame, write_run_summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified SPH simulation runner using NVIDIA Warp (Headless)."
    )
    parser.add_argument(
        "--scene_file",
        type=str,
        required=True,
        help="Path to the JSON scene configuration deck.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Maximum number of timesteps to run (overrides scene deck).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Maximum physical duration to simulate in seconds (overrides scene deck).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Warp device to run on (e.g. 'cuda:0' or 'cpu').",
    )
    parser.add_argument(
        "--print_interval",
        type=int,
        default=50,
        help="Interval of steps between console status updates (default: 50).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    scene_path = Path(args.scene_file)
    if not scene_path.exists():
        print(f"Error: scene file not found at {scene_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 78)
    print(" unified Warp SPH Solver -- Headless Runner")
    print("=" * 78)
    print(f"Scene configuration : {scene_path}")
    print(f"Target device       : {args.device}")

    # Instantiate solver
    init_start = time.perf_counter()
    try:
        solver = WarpSPHSolver(scene=scene_path, device=args.device)
    except (DeckKeyError, DeckRefusedError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
    init_time = time.perf_counter() - init_start
    solver.enable_deck_output(scene_path.stem)
    print(settings_frame(solver), end="")

    dim_str = (
        "3D Cartesian"
        if solver.dim_mode == 0
        else ("2D Plane Strain" if solver.dim_mode == 1 else "2D Axisymmetric")
    )
    print(f"Dimension mode      : {dim_str}")
    print(f"Particle count      : {solver.num_particles:,d}")
    print(f"Kernel radius (h)   : {solver.h:.4f} m (dx0={solver.dx0:.4f} m)")
    print(f"Initial dt          : {solver.dt*1e6:.2f} us (CFL={solver.cfl})")
    print(f"PST shifting        : {'Enabled (Sun et al.)' if solver.pst_enabled else 'Disabled'}")
    print(f"Boundary type       : {solver.boundary_type}")
    print(f"Initialization time : {init_time*1e3:.2f} ms")
    print("-" * 78)

    target_steps = args.steps if args.steps is not None else solver.max_steps
    target_duration = args.duration if args.duration is not None else solver.duration
    print(f"Starting simulation: target {target_steps} steps or {target_duration:.4f} s...")
    print("-" * 78)

    balance = EnergyBalance(solver)
    dt_stats = {"dt_min": None, "dt_max": None, "min_ratio": None}

    def _track_dt(s):
        dt = float(s.dt)
        if dt > 0.0:
            dt_stats["dt_min"] = dt if dt_stats["dt_min"] is None else min(dt_stats["dt_min"], dt)
            dt_stats["dt_max"] = dt if dt_stats["dt_max"] is None else max(dt_stats["dt_max"], dt)
            if s.dt_cfl > 0.0:
                r = dt / float(s.dt_cfl)
                dt_stats["min_ratio"] = r if dt_stats["min_ratio"] is None else min(dt_stats["min_ratio"], r)

    t_start = solver.time  # solver.run counts `duration` from here
    t_wall_start = time.perf_counter()
    run_status = "completed"
    run_error = None
    try:
        solver.run(
            steps=target_steps,
            duration=target_duration,
            callback=_track_dt,
            print_interval=args.print_interval,
        )
        wp.synchronize()
    except NonFiniteStateError as exc:
        run_status = "non_finite"
        run_error = str(exc)
        raise
    except KeyboardInterrupt:
        run_status = "interrupted"
        run_error = "KeyboardInterrupt"
        raise
    except Exception as exc:
        run_status = "error"
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        t_wall_end = time.perf_counter()
        elapsed = t_wall_end - t_wall_start
        he_warns = getattr(getattr(solver, "_metrics", None), "he_warnings", 0)
        try:
            write_run_summary(
                solver,
                balance,
                scene_path.stem,
                status=run_status,
                wall_time_s=elapsed,
                dt_min=dt_stats["dt_min"],
                dt_max=dt_stats["dt_max"],
                min_dt_cfl_ratio=dt_stats["min_ratio"],
                he_decrease_warnings=he_warns,
                error=run_error,
                target_time=t_start + target_duration,
                target_steps=target_steps,
                step_limit_from_option=args.steps is not None,
            )
        except Exception:
            pass
        solver.close_output()
    steps_done = solver.step_count
    ms_per_step = (elapsed / max(steps_done, 1)) * 1000.0
    steps_per_sec = max(steps_done, 1) / max(elapsed, 1e-6)

    final_stats = solver.get_stats()
    print("=" * 78)
    print(" Simulation Run Finished Successfully")
    print("=" * 78)
    print(f"Total steps executed: {steps_done}")
    print(f"Total simulated time: {final_stats['time']*1e3:.3f} ms")
    print(f"Total wall time     : {elapsed:.3f} s")
    print(f"Performance         : {steps_per_sec:.1f} steps/s ({ms_per_step:.2f} ms/step)")
    print(f"Final Kinetic Energy: {final_stats['ke']:.4f} J")
    print(f"Final Density Range : [{final_stats['rho_min']:.2f}, {final_stats['rho_max']:.2f}] kg/m^3")
    print(f"Final Max Pressure  : {final_stats['p_max']:.2f} Pa")
    print(f"Final Max Velocity  : {final_stats['v_max']:.4f} m/s")
    print("=" * 78)


if __name__ == "__main__":
    main()
