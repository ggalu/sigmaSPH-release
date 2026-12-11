#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sigmaSPH Test Suite Runner.

Runs verification and validation tests in isolated child processes to ensure clean GPU memory
deallocation between modules, prevent CUDA context pollution, and enforce execution budgets.

The modules form two sets.  The short set is every module except those of EXTENDED_MODULES,
and it is what a plain call runs: it is the run to make whenever the suite is to be run.  The
extended set holds the four modules that took longest on 2026-11-05 (together about half of the
wall time of the whole suite) and is run only on request, with --extended, which runs both sets.
A filter that names an extended module, that is, matches its file name and not its category
(mesh_boundary), selects it without --extended; a filter that matches the category (verif,
constitutive) selects from the short set only.

Usage:
    python3 tests/run_tests.py                  # Run the short set
    python3 tests/run_tests.py --extended       # Run the short and the extended set
    python3 tests/run_tests.py verif            # Run the verification tests of the short set
    python3 tests/run_tests.py valid            # Run the validation tests of the short set
    python3 tests/run_tests.py dogbone normals  # Run selected test modules
    python3 tests/run_tests.py mesh_boundary    # An extended module, selected by its name
    python3 tests/run_tests.py --timeout 20     # Enforce custom per-module timeout

A listed module whose file is absent is skipped, and the count of such modules is printed: a
release ships only the modules that run on its files.
"""
import argparse
import json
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
    ("test_verif_angular_momentum.py", "Verification",
     "Angular momentum of a free elastic disc in rigid rotation", 20.0),
    ("test_verif_rpic.py", "Verification",
     "RPIC co-rotational velocity gradient correction on degenerate and free-surface stencils", 15.0),
    ("test_verif_rpic_force.py", "Verification",
     "Consistent forces of the rpic and the full correction: zero torque and stress power on a free lattice block", 60.0),
    ("test_verif_gnog.py", "Verification",
     "Penalty of Zhang et al. (gnogA): none for a rigid rotation, opposes the hourglass mode, momentum", 15.0),
    ("test_restart.py", "Verification",
     "Restart file: a run continued from it is bit-identical, with re-sorts on either side", 30.0),
    ("test_hg_pair_limit.py", "Verification",
     "Sub-stepped hourglass damper: an isolated expanded pair is damped, the lattice unchanged", 20.0),
    ("test_eulerian_blast.py", "Verification",
     "3D Eulerian compressible blast solver: 1D Sod shock tube, 3D JWL detonation, structured VTK output and the Gurney cylinder deck", 480.0),
    ("test_eulerian_blast_physics.py", "Verification",
     "Eulerian blast physics benchmarks: gas ledger, exact Riemann, reflection, CJ, Sedov, HE charge", 300.0),
    ("test_metrics_log.py", "Verification",
     "Global metrics log: bit-identical runs, columns, agreement with energy_terms and NumPy sums", 20.0),
    ("test_probe_log.py", "Verification",
     "Point probes (Output.probes): bit-identical runs, rows, agreement with NumPy means of the dump", 20.0),
    ("test_verif_velocity_gradient.py", "Verification",
     "Velocity gradient reconstruction and kinematic decomposition", 15.0),
    ("test_verif_velocity_gradient_axi.py", "Verification",
     "Axisymmetric velocity gradient at the axis and at free surfaces, with and without correction", 15.0),
    ("test_verif_mesh_contact.py", "Verification",
     "SPH-mesh contact mechanics, BVH queries, and rigid body dynamics", 15.0),
    ("test_verif_mesh_contact_axi.py", "Verification",
     "Default penalty stiffness of a static mesh wall in axisymmetry", 15.0),
    ("test_verif_mesh_kinematic.py", "Verification",
     "Kinematic mesh bodies, contact at a convex edge, the shift hold in contact", 30.0),
    ("test_verif_mesh_boundary.py", "Verification",
     # 47 s on an RTX 4050 and 63 s on an idle L40, but 122 s on an L40 shared with another user
     # (2026-10-26), which ran over the earlier limit of 120 s
     "Boundary particles behind a mesh: lattice continuation, support at faces, corners and curves", 240.0),
    ("test_verif_mass_scaling.py", "Verification",
     "Mass scaling: the deck transformation, identity at s = 1, the bar period doubles at s = 4", 30.0),
    ("test_verif_deck_keys.py", "Verification",
     "Key registry defaults agree with the scene loader", 15.0),
    ("test_doc_index.py", "Verification",
     "reports/INDEX.md covers every section and record, and CODE_DESCRIPTION § references resolve", 15.0),
    ("test_derived_deck.py", "Verification",
     "Derived scene decks with Base and Override directives", 15.0),
    ("test_tool_study.py", "Verification",
     "Parameter study management tool (keys, check, make, collect)", 15.0),
    ("test_deck_warnings.py", "Verification",
     "Load-time rotVelocity x/y refusal, deck_check.warnings(), and Solver.acceptWarnings", 15.0),
    ("test_inspect_run.py", "Verification",
     "Post-run health inspector (tools/inspect_run.py) against synthetic fixtures", 15.0),
    ("test_verif_axis_mirror.py", "Verification",
     "The axis is not a free surface; both radial forms in equilibrium; the hoop stress power", 20.0),
    ("test_verif_symmetry_planes.py", "Verification",
     "Symmetry planes: patch test with control, pair completeness, momentum", 20.0),
    ("test_verif_volume_ratio_cut.py", "Verification",
     "Contact.maxVolumeRatio: pairs against brute force, identity below the ratio, momentum", 20.0),
    ("test_verif_failed_temperature.py", "Verification",
     "Temperature of failed material without the cold energy; the melt cutoff; a block pulled apart", 20.0),
    ("test_verif_neighbour_list_variable_h.py", "Verification",
     "Neighbour list with a per-particle h: the pairs r < (h_i + h_j)/2 against brute force", 60.0),
    ("test_verif_variable_h.py", "Verification",
     "Per-particle h: ParticlesFile sizes, momentum, uniform stress on graded blocks, relaxation", 60.0),
    ("test_verif_efp_hex_deck.py", "Verification",
     "3D all-hex (HEX8) EFP warhead deck: O-grid continuity, positive Jacobians, stepping", 30.0),
    ("test_verif_dxf_hex_parity.py", "Verification",
     "CAD DXF ingestion parity: analytical vs DXF-driven all-hex generation", 30.0),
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
    ("test_verif_shock_hugoniot.py", "Verification",
     "Rankine-Hugoniot jump pressure on 1D planar flyer-plate impact in Al 2017-T4", 30.0),
    ("test_verif_riemann_solver.py", "Verification",
     "Pairwise acoustic Riemann solver: shock without artificial viscosity, momentum, the limiter", 30.0),
    ("test_verif_shifting_completeness.py", "Verification",
     "Neighbour completeness of the particle shift pass across large displacements", 30.0),
    ("test_verif_hourglass_nullspace.py", "Verification",
     "Hourglass damper and shifting against the kinematic null space", 40.0),
    ("test_verif_hourglass_poserr.py", "Verification",
     "Viscous position-error hourglass control (mm_viscous and epj_viscous)", 30.0),
    ("test_verif_hourglass_rayleigh.py", "Verification",
     "Rayleigh-dissipation hourglass damper: negative gradient, torque identity, and backward Euler", 30.0),
    ("test_verif_hourglass_rate_bounded.py", "Verification",
     "Bounded rate damper (rate_bounded, gen_minmod): momentum, power, KE bound under long sub-steps, rotation", 40.0),
    ("test_verif_hourglass_hold_constrained.py", "Verification",
     "Sub-stepped damper with holdConstrained: clamp at its prescribed velocity, free particles damped, grip work booked", 30.0),
    ("test_verif_contact_gate.py", "Verification",
     "Bodies separate under Contact.bodies; a failed band must be about 2h wide", 30.0),
    ("test_verif_flow_scatter.py", "Verification",
     "Flow-stress scatter: field statistics, sampling independence, scaled return map", 10.0),
    ("test_verif_hourglass_per_material.py", "Verification",
     "Hourglass damper within a material only: per-material alpha, same-material gradient", 15.0),
    ("test_verif_failure_scatter.py", "Verification",
     "Failure-strain scatter: marginals and Mott hazard, streams, solver reads it, damage step", 15.0),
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
    ("test_constitutive_zerilli_armstrong.py", "Constitutive",
     "Zerilli-Armstrong flow stress against the formula, its history entries and output", 30.0),
    ("test_constitutive_damage.py", "Constitutive",
     "JC failure DAM004, Cocks-Ashby DAM001, and Grady-Kipp DAM003", 15.0),
    ("test_verif_cockcroft_latham.py", "Constitutive",
     "Cockcroft-Latham DAM007: principal-stress work, failure at W_cr, softening, card, driver and a pulled bar", 20.0),
    ("test_verif_gradykipp_length.py", "Constitutive",
     "Grady-Kipp crackGrowthLength and flawCellSize: fixed R_s, grid flaws independent of the spacing", 30.0),
    ("test_constitutive_hjc.py", "Constitutive",
     "HJC concrete 3-phase compaction EOS and confined yield strength", 15.0),
    ("test_constitutive_low_density_foam.py", "Constitutive",
     "LAMÉ 4.26 foam: skeleton and air crush, deviatoric switch, von Mises plateau", 60.0),
    ("test_constitutive_foam_plasticity.py", "Constitutive",
     "LAMÉ 4.27 foam plasticity: Tier 1 3D SPH patch, Tier 2 driver, hydrostatic curve and restart", 60.0),
    ("test_constitutive_layout.py", "Constitutive",
     "Slot layout of the constitutive registry: public, shared and per-kind blocks", 10.0),
    ("test_constitutive_offset.py", "Constitutive",
     "Model functions bit-identical with the material row at a non-zero column offset", 30.0),
    ("test_constitutive_nonlocal.py", "Constitutive",
     "Non-local provisions: refusal of a non-local model, a hash grid of a further cell size", 30.0),
    ("test_constitutive_transport.py", "Constitutive",
     "Generic ALE transport: the table of transported entries, the rule across materials", 30.0),
    ("test_constitutive_eos.py", "Constitutive",
     "Linear, Tait, and Mie-Grüneisen Hugoniot and thermal EOS", 15.0),
    ("test_constitutive_patch_cell.py", "Constitutive",
     "Tier 1 SPH Kernel Cell vs Tier 2 Material Point Driver cross-verification", 15.0),
    ("test_constitutive_orthotropic.py", "Constitutive",
     "Orthotropic linear elasticity, Anderson split, Christoffel wave speeds, and objective frame co-rotation", 25.0),
    ("test_constitutive_orthotropic_damage.py", "Constitutive",
     "Orthotropic directional damage, Hashin criteria, unilateral crack closure, and regularisation", 30.0),
    ("test_constitutive_orthotropic_shock.py", "Constitutive",
     "Orthotropic Mie-Grüneisen EOS coupling, pure shear energy partition, and shock anisotropy", 30.0),
    ("test_constitutive_orthotropic_hvi.py", "Constitutive",
     "3D quarter-symmetry hypervelocity impact on CFRP plate, directional damage, and restart", 30.0),
    ("test_constitutive_orthotropic_csic.py", "Constitutive",
     "Plain-woven C/SiC flyer shock transit and 3D perforation damage confinement", 30.0),
    ("test_constitutive_orthotropic_stage6.py", "Constitutive",
     "Ply-resolved vs homogenised cross-ply laminate comparison and pull-out zone parity", 30.0),
    ("test_constitutive_orthotropic_stage7.py", "Constitutive",
     "6 mm C/SiC target plate HVI at 5 km/s, shock pressure, and restart", 30.0),
    ("test_constitutive_orthotropic_review_fixes.py", "Constitutive",
     "Orthotropic review fixes: crack closure, softening envelope, symmetry frames, cap trace", 30.0),
]


# The extended set: the four longest modules, run only with --extended or when named.  Wall
# times of the two complete runs of 2026-11-05 with a warm kernel cache (RTX 4060 Ti, shared
# with another process); the short set took about 166 s of the 335 s of the second run.
EXTENDED_MODULES = {
    "test_eulerian_blast_physics.py",                 # 96.6 s, 95.9 s
    "test_verif_mesh_boundary.py",                    # 49.8 s, 49.5 s
    "test_constitutive_orthotropic_review_fixes.py",  # 13.4 s, 13.2 s
    "test_verif_hourglass_nullspace.py",              # 11.2 s, 10.8 s
}
assert EXTENDED_MODULES <= {m[0] for m in TEST_MODULES}, "EXTENDED_MODULES names an unknown module"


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
    parser.add_argument("--extended", action="store_true",
                        help="Also run the extended set (the longest modules, EXTENDED_MODULES)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="Emit machine-readable JSON summary instead of ASCII tables")
    args = parser.parse_args()

    # Filter tests
    selected = []
    left_out = []
    # a release ships only the modules that run on its files; the others are listed here but absent
    absent = [m[0] for m in TEST_MODULES if not os.path.exists(os.path.join(_TESTS_DIR, m[0]))]
    for mod, cat, desc, default_timeout in TEST_MODULES:
        if mod in absent:
            continue
        mod_stem = mod.replace(".py", "").replace("test_", "")
        in_name = [f.lower() in mod.lower() or f.lower() in mod_stem.lower() for f in args.filters]
        in_cat = [f.lower() in cat.lower() for f in args.filters]
        if args.filters and not any(n or c for n, c in zip(in_name, in_cat)):
            continue
        # an extended module runs with --extended, or when a filter names it: a filter that
        # matches its file name and not its category ("verif" is a category filter, although
        # it is part of the name test_verif_mesh_boundary.py)
        named = any(n and not c for n, c in zip(in_name, in_cat))
        if mod in EXTENDED_MODULES and not args.extended and not named:
            left_out.append(mod)
            continue
        selected.append((mod, cat, desc, default_timeout))

    if not selected:
        if args.as_json:
            print(json.dumps({"error": f"No tests matched filters: {args.filters}", "passed": 0, "total": 0, "modules": []}, indent=2))
        else:
            print(f"No tests matched filters: {args.filters}")
        return 1

    which = "short and extended set" if args.extended else "short set"
    if not args.as_json:
        print("=" * 86, flush=True)
        print(f"{'SIGMA SPH TEST SUITE':^86}", flush=True)
        print("=" * 86, flush=True)
        print(f"Running {len(selected)} test module(s) of the {which} in isolated processes...", flush=True)
        if absent:
            print(f"Not in this tree: {len(absent)} listed module(s), which this release does not ship", flush=True)
        if left_out:
            print(f"Left out: {len(left_out)} module(s) of the extended set ({', '.join(left_out)}); "
                  f"run them with --extended", flush=True)
        print("-" * 86, flush=True)
        print(f"{'Test Module':<36} | {'Type':<12} | {'Status':<8} | {'Time (s)':<8} | Description", flush=True)
        print("-" * 86, flush=True)

    total_passed = 0
    total_time = 0.0
    failures = []
    json_modules = []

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

        tail = "" if passed else "\n".join(output.strip().splitlines()[-20:])
        json_modules.append({
            "name": mod,
            "category": cat,
            "status": status_str,
            "elapsed_s": round(elapsed, 3),
            "error_tail": tail,
        })

        if not args.as_json:
            print(f"{mod:<36} | {cat:<12} | {status_str:<8} | {elapsed:7.2f}s | {desc}", flush=True)
            if args.verbose or not passed:
                # Print indentation for failures
                if not passed:
                    print("\n" + "=" * 80, flush=True)
                    print(f"FAILURE DETAILS for {mod}:", flush=True)
                    print("-" * 80, flush=True)
                    print(output.strip(), flush=True)
                    print("=" * 80 + "\n", flush=True)

    all_ok = (total_passed == len(selected))
    if args.as_json:
        print(json.dumps({
            "suite": which,
            "passed": total_passed,
            "total": len(selected),
            "all_pass": all_ok,
            "elapsed_s": round(total_time, 3),
            "absent": absent,
            "left_out": left_out,
            "modules": json_modules,
        }, indent=2))
    else:
        print("-" * 86, flush=True)
        summary = f"Summary: {total_passed}/{len(selected)} passed in {total_time:.2f}s"
        print(f"{summary:<50} [ {'ALL PASS' if all_ok else 'SOME FAILED'} ]", flush=True)
        print("=" * 86, flush=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
