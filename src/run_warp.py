#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sigmaSPH Simulation Runner & Visualizer.
Runs unified Warp SPH simulations with real-time interactive GUI visualization.

Usage:
    python3 src/run_warp.py --scene_file data/scenes/02-00_tensile_axi_dogbone.json
    python3 src/run_warp.py --scene_file data/scenes/02-00_tensile_axi_dogbone.json --field eps_plastic
    python3 src/run_warp.py --scene_file data/scenes/06-04_hvi_axi_al2017_sphere_on_disc.json

The terminal shows a status table every --print-every steps (wall-clock time, simulated time,
dt, dt over the acoustic limit, kinetic and internal energy).  Warp's messages and the solver's
own prints go to <scene>_messages.log in the current directory, unless --verbose is given.  The
global metrics (energy stores, momentum) go to <scene>_metrics.csv, a row every 100 steps unless
the deck or --metrics-every says otherwise, and --no-metrics switches them off.

With --restart <scene>_restart.nc (written when the deck sets Output.restart), the run continues
from a frame of that file (--restart-frame, default the last) and reaches the particle state of
the run that wrote it bit for bit (warp_sph/restart.py).  Its output files are named
<scene>_from<frame> unless --output-stem says otherwise, so that the files of the original run are
kept.  --max-steps and the deck's duration count from the start of the original run.
"""
import argparse
import sys
import time
from pathlib import Path

from warp_sph.solver import WarpSPHSolver
from warp_sph.solid_step import NonFiniteStateError
from warp_sph.deck_check import DeckKeyError, DeckRefusedError
from warp_sph.console import EnergyBalance, StatusPrinter, redirect_messages, settings_frame, write_run_summary


def main():
    parser = argparse.ArgumentParser(description="sigmaSPH Simulation Runner & Interactive Visualizer")
    parser.add_argument(
        "--scene_file",
        type=str,
        default="data/scenes/02-00_tensile_axi_dogbone.json",
        help="Path to JSON scene file (default: data/scenes/02-00_tensile_axi_dogbone.json)",
    )
    parser.add_argument(
        "--field",
        type=str,
        default="eps_plastic",
        help="Scalar field for color coding (default: eps_plastic): eps_plastic, von_mises, "
             "pressure, velocity, temperature, an output field of the deck's material models "
             "(damage, damage_t, jc_omega, porosity, flaw_eps_min, ef_scale, ...), or one of "
             "d_fibre, d_matrix, d_delam, d_shear on a deck with an orthotropic damage card; "
             "a name the deck does not have falls back to eps_plastic",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=10,
        help="Number of solver substeps per rendered frame (default: 10)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable axisymmetric mirror reflection across y=0",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run headless, without opening the viewer window",
    )
    parser.add_argument(
        "--no-netcdf",
        action="store_true",
        help="Do not write the NetCDF trajectory, even when the deck's Output.netcdf asks for it",
    )
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Do not write the global metrics <scene>_metrics.csv",
    )
    parser.add_argument(
        "--metrics-every",
        type=int,
        default=None,
        help="Steps between rows of the global metrics (default: the deck's "
             "Output.metricsInterval, or 100)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum solver timesteps to execute",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Target physical duration to simulate",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="turbo",
        help="Matplotlib colormap name (default: turbo)",
    )
    parser.add_argument(
        "--gl",
        choices=["auto", "default"],
        default="auto",
        help="Graphics card for the viewer window: auto tries the NVIDIA GPU (PRIME render "
             "offload) and falls back to the default card; default skips the attempt",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=100,
        help="Steps between rows of the status table (default: 100)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Leave Warp's messages on the terminal instead of writing them to the log file",
    )
    parser.add_argument(
        "--pause-on-finish",
        action="store_true",
        help="Pause and keep the viewer window open when the simulation finishes",
    )
    parser.add_argument(
        "--restart",
        type=str,
        default=None,
        help="Continue from a restart file (<scene>_restart.nc, written with Output.restart)",
    )
    parser.add_argument(
        "--restart-frame",
        type=int,
        default=-1,
        help="Frame of the restart file to continue from (default: the last, -1)",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default=None,
        help="Stem of the output files (default: the scene's name, or <scene>_from<frame> "
             "with --restart)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Warp compute device (default: cuda:0)",
    )

    args = parser.parse_args()

    scene_path = Path(args.scene_file)
    if not scene_path.exists():
        print(f"Error: Scene file not found: {scene_path}", file=sys.stderr)
        sys.exit(1)

    stem = args.output_stem or scene_path.stem
    if args.restart and not args.output_stem:
        stem = f"{scene_path.stem}_from{args.restart_frame if args.restart_frame >= 0 else 'last'}"
    if args.verbose:
        term = sys.stdout
    else:
        log_path = f"{stem}_messages.log"
        term = redirect_messages(log_path)
    print(f"=== sigmaSPH Initializing Scene: {scene_path.name} ===")
    try:
        solver = WarpSPHSolver(str(scene_path), device=args.device)
    except (DeckKeyError, DeckRefusedError) as e:
        print(f"Error: {e}", file=sys.stderr)
        if not args.verbose:
            term.write(f"Error: {e}\n")
        sys.exit(2)
    term.write(f"{scene_path.name}: {solver.num_particles} particles"
               + ("" if args.verbose else f", messages in {log_path}") + "\n")
    frame = settings_frame(solver)
    term.write(frame)
    if not args.verbose:
        print(frame, end="")

    if args.restart:
        t_r = solver.load_restart(args.restart, args.restart_frame)
        msg = (f"restart: frame {args.restart_frame} of {args.restart}, t = {t_r:.9g}, "
               f"step {solver.step_count}; output stem {stem}")
        print(msg)
        term.write(msg + "\n")
    solver.enable_deck_output(stem, netcdf=not args.no_netcdf,
                              metrics=not args.no_metrics, metrics_every=args.metrics_every)

    recorder = None
    out_cfg = solver.scene_data.raw_config.get("Output", {}) or {}
    if solver.num_constraints > 0 and out_cfg.get("constraints") is not False:
        from warp_sph.constraint_recorder import ConstraintRecorder
        scene_name = stem
        recorder = ConstraintRecorder(scene_name, solver,
                                      interval=int(out_cfg.get("constraintsInterval") or 1))

    from warp_sph.constraint_recorder import MeshForceRecorder
    mesh_recorder = MeshForceRecorder(stem, solver,
                                      interval=int(out_cfg.get("constraintsInterval") or 1))

    status = None
    balance = EnergyBalance(solver)
    dt_stats = {"dt_min": None, "dt_max": None, "min_ratio": None}

    def record_cb(s):
        dt = float(s.dt)
        if dt > 0.0:
            dt_stats["dt_min"] = dt if dt_stats["dt_min"] is None else min(dt_stats["dt_min"], dt)
            dt_stats["dt_max"] = dt if dt_stats["dt_max"] is None else max(dt_stats["dt_max"], dt)
            if s.dt_cfl > 0.0:
                r = dt / float(s.dt_cfl)
                dt_stats["min_ratio"] = r if dt_stats["min_ratio"] is None else min(dt_stats["min_ratio"], r)
        if recorder is not None:
            recorder.record(s.step_count, s.time)
        mesh_recorder.record(s.step_count, s.time)
        if status is not None:
            status(s)

    run_status = "completed"
    run_error = None
    # what solver.run and viewer.run stop at: the step cap counts from the start of the original
    # run, the end time is the deck's duration or the present time plus --duration
    target_steps = args.max_steps if args.max_steps is not None else solver.max_steps
    target_time = solver.time + args.duration if args.duration is not None else solver.duration
    t_wall_start = time.perf_counter()
    try:
        if args.no_gui:
            print(f"Running headless for up to {args.max_steps or solver.max_steps} steps...")
            status = StatusPrinter(solver, term, args.print_every)
            solver.run(steps=args.max_steps, duration=args.duration, callback=record_cb, print_interval=0)
            print("Headless simulation completed.")
        else:
            if args.gl == "auto":
                # before the first window: the offload variables are read when it opens
                from warp_sph.gl_select import prefer_nvidia
                ok, msg = prefer_nvidia()
                if ok:
                    term.write(f"viewer: {msg}\n")
                else:
                    term.write(f"viewer: WARNING: {msg};\n"
                               "        falling back to the default graphics card.\n")
            from warp_sph.viewer import SPHViewer

            scene_title = f"sigmaSPH - {scene_path.name}"
            viewer = SPHViewer(
                solver=solver,
                field=args.field,
                title=scene_title,
                substeps_per_frame=args.substeps,
                mirror_axis=not args.no_mirror,
                cmap_name=args.cmap,
                step_callback=record_cb,
                pause_on_finish=args.pause_on_finish,
            )

            print(f"Opening interactive visualization window in XY-plane...")
            print(f"Color-coding: {args.field} (Colormap: {args.cmap})")
            print("Controls: space pause, N step, F field, M mirror, +/- point size, ]/[ steps per frame;\n"
                  "          left drag rotates, scroll zooms, W A S D move the camera, Esc closes.")
            gl_name, interop = viewer.gl_report()
            if interop:
                term.write(f"viewer: drawing on {gl_name}, particle data shared with CUDA directly\n")
            else:
                term.write(f"viewer: WARNING: drawing on {gl_name} without CUDA/OpenGL sharing;\n"
                           "        the particle data is copied through host memory every frame "
                           "(slower drawing, same results).\n")
            status = StatusPrinter(solver, term, args.print_every)
            viewer.run(max_steps=args.max_steps, duration=args.duration)
    except NonFiniteStateError as exc:
        run_status = "non_finite"
        run_error = str(exc)
        term.write(f"Error: {exc}\n")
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
        wall_elapsed = time.perf_counter() - t_wall_start
        if status is not None and run_status == "completed":
            status.finish()
        if run_status == "completed":
            balance.report(term)
        he_warns = getattr(getattr(solver, "_metrics", None), "he_warnings", 0)
        try:
            write_run_summary(
                solver,
                balance,
                stem,
                status=run_status,
                wall_time_s=wall_elapsed,
                dt_min=dt_stats["dt_min"],
                dt_max=dt_stats["dt_max"],
                min_dt_cfl_ratio=dt_stats["min_ratio"],
                he_decrease_warnings=he_warns,
                error=run_error,
                target_time=target_time,
                target_steps=target_steps,
                step_limit_from_option=args.max_steps is not None,
            )
        except Exception:
            pass
        if recorder is not None:
            recorder.close()
        mesh_recorder.close()
        solver.close_output()


if __name__ == "__main__":
    main()
