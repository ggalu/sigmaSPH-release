#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sigmaSPH Simulation Runner & Visualizer.
Runs unified Warp SPH simulations with real-time interactive GUI visualization.

Usage:
    python3 src/run_warp.py --scene_file data/scenes/tensile_axi_dogbone.json
    python3 src/run_warp.py --scene_file data/scenes/tensile_axi_dogbone.json --field eps_plastic
    python3 src/run_warp.py --scene_file data/scenes/hvi_axi_al2017_sphere_on_disc_mm_GPa_ms.json

The terminal shows a status table every --print-every steps (wall-clock time, simulated time,
dt, dt over the acoustic limit, kinetic and internal energy).  Warp's messages and the solver's
own prints go to <scene>_messages.log in the current directory, unless --verbose is given.
"""
import argparse
import sys
from pathlib import Path

from warp_sph.solver import WarpSPHSolver
from warp_sph.deck_check import DeckKeyError
from warp_sph.console import EnergyBalance, StatusPrinter, redirect_messages


def main():
    parser = argparse.ArgumentParser(description="sigmaSPH Simulation Runner & Interactive Visualizer")
    parser.add_argument(
        "--scene_file",
        type=str,
        default="data/scenes/tensile_axi_dogbone.json",
        help="Path to JSON scene file (default: data/scenes/tensile_axi_dogbone.json)",
    )
    parser.add_argument(
        "--field",
        type=str,
        default="eps_plastic",
        choices=["eps_plastic", "von_mises", "pressure", "velocity", "temperature", "jc_omega", "damage", "damage_t"],
        help="Scalar field for color coding (default: eps_plastic); jc_omega is Johnson-Cook "
             "damage initiation, damage_t is Grady-Kipp tensile damage (on decks with a Grady-Kipp card)",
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

    if args.verbose:
        term = sys.stdout
    else:
        log_path = f"{scene_path.stem}_messages.log"
        term = redirect_messages(log_path)
    print(f"=== sigmaSPH Initializing Scene: {scene_path.name} ===")
    try:
        solver = WarpSPHSolver(str(scene_path), device=args.device)
    except DeckKeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        if not args.verbose:
            term.write(f"Error: {e}\n")
        sys.exit(2)
    term.write(f"{scene_path.name}: {solver.num_particles} particles"
               + ("" if args.verbose else f", messages in {log_path}") + "\n")

    if not args.no_netcdf:
        solver.enable_deck_output(scene_path.stem)

    recorder = None
    out_cfg = solver.scene_data.raw_config.get("Output", {}) or {}
    if solver.num_constraints > 0 and out_cfg.get("constraints") is not False:
        from warp_sph.constraint_recorder import ConstraintRecorder
        scene_name = scene_path.stem
        recorder = ConstraintRecorder(scene_name, solver,
                                      interval=int(out_cfg.get("constraintsInterval") or 1))

    from warp_sph.constraint_recorder import MeshForceRecorder
    mesh_recorder = MeshForceRecorder(scene_path.stem, solver,
                                      interval=int(out_cfg.get("constraintsInterval") or 1))

    status = None
    balance = EnergyBalance(solver)

    def record_cb(s):
        if recorder is not None:
            recorder.record(s.step_count, s.time)
        mesh_recorder.record(s.step_count, s.time)
        status(s)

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
    status.finish()
    balance.report(term)
    if recorder is not None:
        recorder.close()
    mesh_recorder.close()
    solver.close_output()


if __name__ == "__main__":
    main()
