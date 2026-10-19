#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sigmaSPH Test Suite Runner.

Runs verification and validation tests in isolated child processes to ensure clean GPU memory
deallocation between modules, prevent CUDA context pollution, and enforce execution budgets.

Usage:
    python3 tests/run_tests.py                  # Run all tests
    python3 tests/run_tests.py verif            # Run only verification tests
    python3 tests/run_tests.py valid            # Run only validation tests
    python3 tests/run_tests.py dogbone normals  # Run selected test modules
    python3 tests/run_tests.py --timeout 20     # Enforce custom per-module timeout
"""
import argparse
import os
import subprocess
import sys
import time
from typing import List, Tuple

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)

# Inventory of all maintained test modules:
# (module_filename, category, description, timeout_seconds)
TEST_MODULES: List[Tuple[str, str, str, float]] = [
    # ------------------------------------------------------------- Verification
    ("test_verif_normals.py", "Verification",
     "Surface detection and inward normal vector computation", 15.0),
    ("test_verif_kernel_completeness.py", "Verification",
     "Partition of unity and 0th/1st-order gradient completeness", 15.0),
    ("test_verif_jaumann_rate.py", "Verification",
     "Jaumann stress rate and frame indifference under rigid rotation", 15.0),
    ("test_verif_plasticity.py", "Verification",
     "Radial return plasticity (Linear J2 and Johnson-Cook)", 15.0),
    ("test_verif_momentum_conservation.py", "Verification",
     "Linear momentum conservation of SPH pair forces", 15.0),
    ("test_verif_velocity_gradient.py", "Verification",
     "Velocity gradient reconstruction and kinematic decomposition", 15.0),
    ("test_verif_velocity_gradient_axi.py", "Verification",
     "Axisymmetric velocity gradient at the axis and at free surfaces, with and without correction", 15.0),
    ("test_verif_mesh_contact.py", "Verification",
     "SPH-mesh contact mechanics, BVH queries, and rigid body dynamics", 15.0),
    ("test_verif_mesh_kinematic.py", "Verification",
     "Kinematic mesh bodies, contact at a convex edge, the shift hold in contact", 30.0),
    ("test_verif_mesh_boundary.py", "Verification",
     "Boundary particles behind a mesh: lattice continuation, support at faces, corners and curves", 120.0),
    ("test_verif_mass_scaling.py", "Verification",
     "Mass scaling: the deck transformation, identity at s = 1, the bar period doubles at s = 4", 30.0),
    ("test_verif_deck_keys.py", "Verification",
     "Key registry defaults agree with the scene loader", 15.0),
    ("test_verif_axis_mirror.py", "Verification",
     "The axis is not a free surface; both radial forms in equilibrium; the hoop stress power", 20.0),
    ("test_verif_symmetry_planes.py", "Verification",
     "Symmetry planes: patch test with control, pair completeness, momentum", 20.0),
    ("test_verif_ale_energy.py", "Verification",
     "ALE transport of e_int: consistency, conservation, amplification", 30.0),
    ("test_verif_energy_leftover.py", "Verification",
     "Energy balance: leftover sign and order, closure of the IE split", 30.0),
    ("test_verif_walls.py", "Verification",
     "Walls of reflect as boundary particles: the box, a rebound independent of dt, water at rest", 30.0),
    ("test_verif_jwl_burn.py", "Verification",
     "JWL EOS against its closed form; the programmed burn; the plane front at D", 60.0),
    ("test_verif_dsph_on_solid_step.py", "Verification",
     "deltaPlusSPH decks on the solid step: DSPH conventions; stop on a non-finite particle", 30.0),
    ("test_verif_hourglass_nullspace.py", "Verification",
     "Hourglass damper and shifting against the kinematic null space", 40.0),
    ("test_verif_contact_gate.py", "Verification",
     "Bodies separate under Contact.bodies; a failed band must be about 2h wide", 30.0),
    ("test_verif_flow_scatter.py", "Verification",
     "Flow-stress scatter: field statistics, sampling independence, scaled return map", 10.0),
    ("test_fem_stage1.py", "FEM",
     "Thin-walled shell kinematics, J2 plasticity, and virtual work", 15.0),
    ("test_fem_stage2.py", "FEM",
     "Two-way shell FSI contact, rigid wall penalty, and momentum conservation", 15.0),
    ("test_mesh_output.py", "FEM",
     "VTP/PVD mesh trajectory: triangle topology, uncompressed arrays, frame/step bookkeeping", 5.0),
    ("test_fem_erosion.py", "FEM",
     "Shell element erosion by plastic strain: switched-off elements, contact mesh, energy", 10.0),
    ("test_fem_stage3.py", "FEM",
     "Shell structural dynamics, scene deck schema, and synchronous solver integration", 15.0),
    # --------------------------------------------------------------- Validation
    ("test_valid_dogbone.py", "Validation",
     "Axisymmetric dogbone tensile test validated against FEM reference", 25.0),
    ("test_valid_rotating_patch.py", "Validation",
     "2D rotating fluid patch pressure validated against Fourier series", 20.0),
    ("test_valid_oscillation.py", "Validation",
     "Hypoelastic bar longitudinal oscillation and energy conservation", 20.0),
    # ------------------------------------------------------------- Constitutive
    ("test_constitutive_j2_cyclic.py", "Constitutive",
     "Linear J2 plasticity, hardening, and cyclic reverse yielding", 15.0),
    ("test_constitutive_johnson_cook.py", "Constitutive",
     "Johnson-Cook strain hardening, rate sensitivity, and adiabatic heating", 15.0),
    ("test_constitutive_damage.py", "Constitutive",
     "JC failure DAM004, Cocks-Ashby DAM001, and Grady-Kipp DAM003", 15.0),
    ("test_constitutive_hjc.py", "Constitutive",
     "HJC concrete 3-phase compaction EOS and confined yield strength", 15.0),
    ("test_constitutive_eos.py", "Constitutive",
     "Linear, Tait, and Mie-Grüneisen Hugoniot and thermal EOS", 15.0),
    ("test_constitutive_patch_cell.py", "Constitutive",
     "Tier 1 SPH Kernel Cell vs Tier 2 Material Point Driver cross-verification", 15.0),
]


def run_module(filepath: str, timeout: float) -> Tuple[bool, str, float]:
    """Execute a single test module in an isolated Python process."""
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(_REPO_ROOT, "src") + os.pathsep + env.get("PYTHONPATH", "")

    try:
        proc = subprocess.run(
            [sys.executable, filepath],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.time() - t0
        passed = (proc.returncode == 0)
        output = proc.stdout + "\n" + proc.stderr
        return passed, output, elapsed
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - t0
        # TimeoutExpired carries the partial output as bytes even under text=True
        def _s(b):
            return b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
        output = _s(exc.stdout) + "\n" + _s(exc.stderr) + f"\nTIMEOUT after {timeout:.1f}s"
        return False, output, elapsed
    except Exception as exc:
        elapsed = time.time() - t0
        return False, str(exc), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("filters", nargs="*", help="Filter patterns matching test names or categories")
    parser.add_argument("--timeout", type=float, default=None, help="Override default timeout for all tests")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print module output even on success")
    args = parser.parse_args()

    # Filter tests
    selected = []
    for mod, cat, desc, default_timeout in TEST_MODULES:
        if not args.filters:
            selected.append((mod, cat, desc, default_timeout))
            continue
        # Check if any filter matches
        mod_stem = mod.replace(".py", "").replace("test_", "")
        matches = any(f.lower() in mod.lower() or f.lower() in cat.lower() or f.lower() in mod_stem.lower()
                      for f in args.filters)
        if matches:
            selected.append((mod, cat, desc, default_timeout))

    if not selected:
        print(f"No tests matched filters: {args.filters}")
        return 1

    print("=" * 86, flush=True)
    print(f"{'SIGMA SPH TEST SUITE':^86}", flush=True)
    print("=" * 86, flush=True)
    print(f"Running {len(selected)} test module(s) in isolated processes...", flush=True)
    print("-" * 86, flush=True)
    print(f"{'Test Module':<36} | {'Type':<12} | {'Status':<8} | {'Time (s)':<8} | Description", flush=True)
    print("-" * 86, flush=True)

    total_passed = 0
    total_time = 0.0
    failures = []

    for mod, cat, desc, default_timeout in selected:
        timeout = args.timeout or default_timeout
        filepath = os.path.join(_TESTS_DIR, mod)
        passed, output, elapsed = run_module(filepath, timeout)
        total_time += elapsed

        status_str = "PASS" if passed else "FAIL"
        if passed:
            total_passed += 1
        else:
            failures.append((mod, output))

        print(f"{mod:<36} | {cat:<12} | {status_str:<8} | {elapsed:7.2f}s | {desc}", flush=True)
        if args.verbose or not passed:
            # Print indentation for failures
            if not passed:
                print("\n" + "=" * 80, flush=True)
                print(f"FAILURE DETAILS for {mod}:", flush=True)
                print("-" * 80, flush=True)
                print(output.strip(), flush=True)
                print("=" * 80 + "\n", flush=True)

    print("-" * 86, flush=True)
    all_ok = (total_passed == len(selected))
    summary = f"Summary: {total_passed}/{len(selected)} passed in {total_time:.2f}s"
    print(f"{summary:<50} [ {'ALL PASS' if all_ok else 'SOME FAILED'} ]", flush=True)
    print("=" * 86, flush=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
