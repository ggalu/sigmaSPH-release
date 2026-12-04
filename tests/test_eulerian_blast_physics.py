# -*- coding: utf-8 -*-
"""
Physics benchmarks for the 3D Eulerian blast solver, stage 0 of
plans/PLAN_eulerian_blast_benchmarks_2026-11-03.md: the conservation ledger of
the pure gas. Stage 0a holds a strong diaphragm wave inside a transmissive
domain and checks that the cell sums of mass, total energy and momentum do not
move and that nothing was booked out of the domain; stage 0b lets a hot sphere
loose through the faces and checks the ledger against the outflow counter that
the energy rows of metrics_log depend on. References come from
tests/blast_ref_solutions.py; tolerances are the frozen values recorded in
reports/eulerian_blast_benchmarks_2026-11-03.md beside their measurements.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from warp_sph.eulerian_blast import EulerianBlastSolver
import blast_ref_solutions as ref

DEVICE = "cuda:0"

# Frozen 2026-11-03 on the RTX 4050 Laptop GPU from the measurements of
# reports/eulerian_blast_benchmarks_2026-11-03.md (measured -> frozen):
# 0a mass 2.2e-5 -> 1e-4, energy 3.0e-5 -> 1.5e-4, |momentum| 1.3e-2 -> 5e-2,
# outflow 3.7e-6 -> 1.5e-5; these are float32 accumulation over the ~2.2e4
# steps to T = 0.13 (the drifts shrink with dx^2 and with t), and the outflow
# is the flux of the face noise |u| ~ 2e-5 of the quiescent cells, not a wave.
# 0b ledger 9.9e-8 -> 1e-6.
TOL_0A_MASS = 1.0e-4
TOL_0A_ENERGY = 1.5e-4
TOL_0A_MOMENTUM = 5.0e-2
TOL_0A_OUTFLOW = 1.5e-5
TOL_0B_LEDGER = 1.0e-6


def _gas_column_solver(nx, ny, nz, dx, origin=(0.0, 0.0, 0.0), cfl=0.35):
    """Pure-air solver (no preset, no solids), transmissive on every face."""
    wp.init()
    return EulerianBlastSolver(
        nx=nx, ny=ny, nz=nz, dx=dx, origin=origin,
        gamma_air=1.4, rho_air=1.0, p_air=1.0, cfl=cfl, device=DEVICE,
    )


def _assign_gas(solver, rho, p):
    """Uniform-velocity-free assignment of (rho, p) arrays, then primitives.
    The conserved E is the volumetric total energy: p = (gamma - 1) E."""
    solver.grid.rho.assign(rho.astype(np.float32))
    solver.grid.E.assign((p / (1.4 - 1.0)).astype(np.float32))
    solver.grid.rhou.fill_(0.0)
    solver.grid.rhov.fill_(0.0)
    solver.grid.rhow.fill_(0.0)
    solver.grid.rho_phi.fill_(0.0)
    solver._update_primitives(0.0)


def _sums(solver, dV):
    """Cell sums of mass, total energy and the three momentum components."""
    g = solver.grid
    rho = g.rho.numpy().astype(np.float64)
    E = g.E.numpy().astype(np.float64)
    mom = [g.rhou.numpy().astype(np.float64), g.rhov.numpy().astype(np.float64),
           g.rhow.numpy().astype(np.float64)]
    return (rho.sum() * dV, E.sum() * dV,
            [m.sum() * dV for m in mom])


def _march_to(solver, t_end, max_steps=100000):
    """Adaptive stepping to exactly t_end: the last step is cut to the
    remaining time so the state lands on the time the reference is sampled."""
    n = 0
    while solver.time < t_end - 1.0e-15:
        dt = solver.compute_timestep()
        rem = t_end - solver.time
        solver.step(dt if dt < rem else rem)
        n += 1
        if n >= max_steps:
            raise RuntimeError(f"march to t={t_end} exceeded {max_steps} steps")
    return n


def _centerline(solver, field):
    """The j = 0, k = 0 line of a grid field as float64."""
    return getattr(solver.grid, field).numpy()[:, 0, 0].astype(np.float64)


def test_gas_conservation_transmissive():
    """0a: a Sod-type diaphragm wave held inside a transmissive domain loses
    no mass, no energy, no momentum, books no outflow and trips no clamp."""
    nx, ny, nz = 256, 8, 8
    dx = 1.0 / nx
    dV = dx ** 3
    solver = _gas_column_solver(nx, ny, nz, dx)

    x = (np.arange(nx) + 0.5) * dx
    left = (x < 0.5).reshape(nx, 1, 1)
    rho0 = np.where(left, 1000.0, 1.0) * np.ones((nx, ny, nz))
    p0 = np.where(left, 100.0, 1.0) * np.ones((nx, ny, nz))
    _assign_gas(solver, rho0, p0)
    m0, e0, mom0 = _sums(solver, dV)
    solver.reset_clamp_stats()

    t, t_end = 0.0, 0.13
    while t < t_end:
        dt = solver.step()
        assert dt > 0.0 and np.isfinite(dt)
        t += dt

    m1, e1, mom1 = _sums(solver, dV)
    rel_m = abs(m1 - m0) / m0
    rel_e = abs(e1 - e0) / e0
    rel_p = max(abs(p1) for p1 in mom1)
    outflow = solver.total_outflow_energy
    clamps = solver.get_clamp_stats()
    print("stage0a measured: rel_m=%.3e rel_e=%.3e |mom|=%.3e outflow=%.3e clamps=%s"
          % (rel_m, rel_e, rel_p, outflow, clamps))

    assert rel_m < TOL_0A_MASS, f"mass drift {rel_m:.3e}"
    assert rel_e < TOL_0A_ENERGY, f"energy drift {rel_e:.3e}"
    assert rel_p < TOL_0A_MOMENTUM, f"momentum drift {rel_p:.3e}"
    assert outflow < TOL_0A_OUTFLOW, f"outflow booked although waves stayed inside: {outflow}"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"


def test_gas_energy_outflow_balance():
    """0b: a hot sphere loosing several percent of its energy through
    transmissive faces: |dE_grid + E_outflow| stays below the frozen ledger
    tolerance, which is what validates the outflow_power counter."""
    n = 64
    dx = 2.0 / n
    dV = dx ** 3
    origin = (-1.0, -1.0, -1.0)
    solver = _gas_column_solver(n, n, n, dx, origin=origin)

    c = (np.arange(n) + 0.5) * dx - 1.0
    xc, yc, zc = np.meshgrid(c, c, c, indexing="ij")
    hot = (xc - 0.35) ** 2 + yc ** 2 + zc ** 2 <= (3.0 * dx) ** 2
    rho0 = np.ones((n, n, n))
    p0 = np.where(hot, 1000.0, 1.0)
    _assign_gas(solver, rho0, p0)
    m0, e0, _ = _sums(solver, dV)

    step = 0
    while solver.total_outflow_energy < 0.03 * e0 and step < 20000:
        solver.step()
        step += 1
    outflow = solver.total_outflow_energy
    _, e1, _ = _sums(solver, dV)
    ledger = abs((e1 - e0) + outflow) / e0
    print("stage0b measured: steps=%d outflow=%.4f%% of E0 ledger=%.3e"
          % (step, 100.0 * outflow / e0, ledger))

    assert outflow > 0.01 * e0, f"test would be vacuous, outflow {outflow / e0:.2e}"
    assert ledger < TOL_0B_LEDGER, f"outflow ledger error {ledger:.3e}"


# --------------------------------------------------------------------------- #
#  Stage 1: exact Riemann solutions
# --------------------------------------------------------------------------- #
# Stage 1 frozen 2026-11-03 on primeline, NVIDIA L40 (cuda:0), Warp 1.17.0,
# from runs/blast_benchmarks_2026-11-03/calibration/stage1_run{1,2}.log
# (measured -> frozen at about 2x; ratios at half the measured minimum):
# 1a minimum refinement ratio 1.823 -> 0.9 (errors fall at every refinement).
# 1b (n=256) L1 rho 2.58e-2 -> 6e-2 (contact smearing dominates),
#    u 2.52e-3 -> 6e-3, p 2.01e-3 -> 6e-3.
# 1c (n=512) L1 rho 4.22e-1 -> 0.9, u 8.37e-1 -> 1.8, p 2.58e1 -> 55;
#    p_min measured exactly p_r = 0.01, positivity asserted strictly.
# 1d rel_p 1.02e-4 -> 2e-4, |u|max 5.34e-3 m/s -> 1e-2, max |dphi| 7.35e-3 ->
#    1.5e-2; the phi front pinned at its cell and zero clamps are strict.
TOL_1A_RATIO_MIN = 0.9
TOL_1B_L1 = {"rho": 6.0e-2, "u": 6.0e-3, "p": 6.0e-3}
TOL_1C_L1 = {"rho": 0.9, "u": 1.8, "p": 55.0}
TOL_1D_PRESSURE = 2.0e-4
TOL_1D_VELOCITY = 1.0e-2
TOL_1D_PHI = 1.5e-2


def _riemann_line_test(nx, data, t_end, label):
    """Run a 1D Riemann problem (states at rest, interface x = 0.5) on
    nx x 4 x 4 to t_end and return the L1 line errors in rho, u, p against
    the exact solution, plus the measured peak speed and pressure floor."""
    rho_l, p_l, rho_r, p_r = data
    dx = 1.0 / nx
    solver = _gas_column_solver(nx, 4, 4, dx)
    x = (np.arange(nx) + 0.5) * dx
    left = (x < 0.5).reshape(nx, 1, 1)
    rho0 = np.where(left, rho_l, rho_r) * np.ones((nx, 4, 4))
    p0 = np.where(left, p_l, p_r) * np.ones((nx, 4, 4))
    _assign_gas(solver, rho0, p0)
    solver.reset_clamp_stats()

    _march_to(solver, t_end)

    xg = (np.arange(nx) + 0.5) * dx
    rho_e, u_e, p_e = ref.riemann_exact(1.4, rho_l, p_l, rho_r, p_r, 0.5, t_end, xg)
    err = {
        "rho": float(np.mean(np.abs(_centerline(solver, "rho") - rho_e))),
        "u": float(np.mean(np.abs(_centerline(solver, "u") - u_e))),
        "p": float(np.mean(np.abs(_centerline(solver, "p") - p_e))),
    }
    p_min = float(np.min(solver.grid.p.numpy()))
    clamps = solver.get_clamp_stats()
    print("stage1 %s (n=%d) measured: L1 rho=%.4e u=%.4e p=%.4e  p_min=%.4e clamps=%s"
          % (label, nx, err["rho"], err["u"], err["p"], p_min, clamps))
    return err, p_min, clamps


def test_sod_exact():
    """1a: the Sod problem on 64, 128, 256 x 4 x 4 to t = 0.2: the L1 errors
    in rho, u and p fall at every refinement and the refinement ratios stay
    above the frozen minimum."""
    data = (1.0, 1.0, 0.125, 0.1)
    runs = {n: _riemann_line_test(n, data, 0.2, "sod") for n in (64, 128, 256)}
    errs = {n: runs[n][0] for n in runs}

    for n_coarse, n_fine in ((64, 128), (128, 256)):
        for q in ("rho", "u", "p"):
            assert errs[n_fine][q] < errs[n_coarse][q], \
                f"Sod {q} error does not fall from n={n_coarse} to n={n_fine}"
    ratio_min = min(errs[nc][q] / errs[nf][q]
                    for nc, nf in ((64, 128), (128, 256)) for q in ("rho", "u", "p"))
    print("stage1a measured: min refinement ratio = %.3f" % ratio_min)
    assert ratio_min >= TOL_1A_RATIO_MIN, f"refinement ratio {ratio_min:.3f}"
    for n in (64, 128, 256):
        cl = runs[n][2]
        assert cl[0] == 0 and cl[2] == 0 and cl[3] == 0, f"clamps tripped at n={n}: {cl}"


def test_lax_liu_exact():
    """1b: the Lax-Liu problem (0.8859, 1.0)|(1.263, 0.1) on 256 x 4 x 4 to
    t = 0.3: L1 against the exact solution below the frozen tolerances. The
    verified star root is p* = 0.563603, u* = 0.494355; the exact solution at
    t = 0.3 keeps both waves (x = 0.123 and 0.723) well inside the domain."""
    data = (0.8859, 1.0, 1.263, 0.1)
    err, p_min, clamps = _riemann_line_test(256, data, 0.3, "lax-liu")
    assert p_min > 0.0, f"non-positive pressure: {p_min:.3e}"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"
    for q, tol in TOL_1B_L1.items():
        assert err[q] < tol, f"Lax-Liu L1 {q} = {err[q]:.3e} >= {tol:.1e}"


def test_einfeldt_1234():
    """1c: the strongly asymmetric Einfeldt problem 1234, (1, 1000)|(10, 0.01)
    with verified star root p* = 740.6029, u* = 7.8559, on 512 x 4 x 4 to
    t = 0.018: L1 against the exact solution below the frozen tolerances and
    a strictly positive pressure in every cell (the standard HLLC stress)."""
    data = (1.0, 1000.0, 10.0, 0.01)
    err, p_min, clamps = _riemann_line_test(512, data, 0.018, "1234")
    assert p_min > 0.0, f"HLLC stress failed: minimum pressure {p_min:.3e}"
    assert np.isfinite(err["rho"]) and np.isfinite(err["u"]) and np.isfinite(err["p"]), \
        f"non-finite L1 error: {err}"
    for q, tol in TOL_1C_L1.items():
        assert err[q] < tol, f"Einfeldt 1234 L1 {q} = {err[q]:.3e} >= {tol:.1e}"


def test_stationary_products_air_contact():
    """1d: the stationary products-air contact, matched pressure p = 1e5 Pa in
    SI units with the PBX9404 preset: JWL products fully burnt at lambda = 1
    (rho = rho0/20, E = p/omega, rho_phi = rho) against air (rho = 1.225),
    u = 0 on both sides, on 200 x 4 x 4 for 300 steps. The state is an exact
    steady solution, so the phi profile must stay at its interface, the
    pressure stay uniform and the velocity stay negligible; any drift
    localises to the EOS mixing or the phi transport."""
    import warp_sph.eulerian_blast.solver as _s

    preset = _s.JWL_PRESETS["PBX9404"]
    rho_air, p_match, omega = 1.225, 1.0e5, preset["omega"]
    rho_prod = preset["rho0"] / 20.0

    nx, dx = 200, 1.0e-3
    wp.init()
    solver = EulerianBlastSolver(
        nx=nx, ny=4, nz=4, dx=dx, origin=(0.0, 0.0, 0.0),
        gamma_air=1.4, rho_air=rho_air, p_air=p_match,
        explosive_preset="PBX9404", det_pos=(0.0, 0.0, 0.0), det_time=-1.0e-4,
        cfl=0.35, device=DEVICE,
    )

    x = (np.arange(nx) + 0.5) * dx
    prod = (x < 0.1).reshape(nx, 1, 1) * np.ones((nx, 4, 4))
    rho0 = np.where(prod, rho_prod, rho_air)
    E0 = np.where(prod, p_match / omega, p_match / 0.4)
    solver.grid.rho.assign(rho0.astype(np.float32))
    solver.grid.E.assign(E0.astype(np.float32))
    solver.grid.rhou.fill_(0.0)
    solver.grid.rhov.fill_(0.0)
    solver.grid.rhow.fill_(0.0)
    solver.grid.rho_phi.assign((rho0 * prod).astype(np.float32))
    solver._update_primitives(0.0)
    phi0 = solver.grid.phi_he.numpy().copy()
    p_after_init = float(np.max(solver.grid.p.numpy()))
    solver.reset_clamp_stats()

    for _ in range(300):
        solver.step()

    phi = solver.grid.phi_he.numpy()
    p = solver.grid.p.numpy()
    umax = max(float(np.max(np.abs(solver.grid.u.numpy()))),
               float(np.max(np.abs(solver.grid.v.numpy()))),
               float(np.max(np.abs(solver.grid.w.numpy()))))
    rel_p = float(np.max(np.abs(p - p_match)) / p_match)
    dphi = float(np.max(np.abs(phi - phi0)))
    front0 = int(np.argmax(phi0[:, 0, 0] < 0.5)) if np.any(phi0[:, 0, 0] < 0.5) else nx
    front = int(np.argmax(phi[:, 0, 0] < 0.5)) if np.any(phi[:, 0, 0] < 0.5) else nx
    clamps = solver.get_clamp_stats()
    print("stage1d measured: rel_p=%.3e |u|max=%.3e dphi=%.3e front %d -> %d "
          "p(init after assign)=%.6e clamps=%s"
          % (rel_p, umax, dphi, front0, front, p_after_init, clamps))

    assert front == front0, f"phi front moved from cell {front0} to {front}"
    assert rel_p < TOL_1D_PRESSURE, f"pressure non-uniformity {rel_p:.3e}"
    assert umax < TOL_1D_VELOCITY, f"velocity grew to {umax:.3e} m/s"
    assert dphi < TOL_1D_PHI, f"phi drifted by {dphi:.3e}"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"


# --------------------------------------------------------------------------- #
#  Stage 2: normal shock reflection against Rankine-Hugoniot
# --------------------------------------------------------------------------- #
#  Frozen 2026-11-03 from the 768 x 4 x 4 calibration (report section "Stage
#  2"); the measured worst values are quoted in the test's print. The design
#  deviates from the plan (a diaphragm at x = 0.5 against the wall): that
#  layout has no steady first-reflection plateau, because the contact sits
#  0.042 from the wall and the incident shock loses 6 per cent of its speed
#  with a post-shock pressure dip on the way. Dated finding in the report.
TOL_2_PRESSURE = 2.0e-3         # relative, plateau mean against first p3
TOL_2_DENSITY = 1.5e-4          # relative, plateau mean against first rho3
TOL_2_VELOCITY = 1.5e-1         # absolute, max |u| on the plateau
TOL_2_UNIFORMITY = 5.0e-2       # relative spread of p across the window
TOL_2_SPIKE = 2.0e-1            # p_max history against the first p3
TOL_2_YZ = 2.0e-5               # y/z deviation of p (float32 sub-cell noise)


def _set_uniform_gas(solver, rho, p, u):
    """Uniform conserved state (rho, p, u along x) on the whole grid."""
    g = solver.grid
    sh = g.rho.numpy().shape
    g.rho.assign(np.full(sh, rho, dtype=np.float32))
    g.E.assign(np.full(sh, p / (1.4 - 1.0) + 0.5 * rho * u * u, dtype=np.float32))
    g.rhou.assign(np.full(sh, rho * u, dtype=np.float32))
    g.rhov.fill_(0.0)
    g.rhow.fill_(0.0)
    g.rho_phi.fill_(0.0)
    solver._update_primitives(0.0)


def test_shock_reflection_rankine_hugoniot():
    """2: a uniform supersonic column (the post-shock state rho = 4.649,
    p = 19.909, u = 3.852 of the wall-test diaphragm, driver 10/100 into
    air 1/1) against a reflective wall, on 768 x 4 x 4 over [0,1] with a
    reflective x_min, marched to T = 0.05. All characteristics of the column
    run to the right (u2 > c2), so the wall influence cannot reach x_min and
    the reflected shock settles to the steady first-reflection state: the
    plateau between the reflected front (lab speed u2 - S_r = -1.826) and
    the wall must satisfy the Rankine-Hugoniot relations for u2 = 3.852 into
    state 2: p3 = 121.616, rho3 = 14.456, u = 0. The test checks the plateau
    mean in pressure and density, the velocity, the plateau uniformity, the
    front position, the wall-pressure maximum, y/z symmetry and the clamps."""
    nx = 768
    dx = 1.0 / nx
    T_END = 0.05

    st = ref.incident_shock_state(1.4, 10.0, 100.0, 1.0, 1.0)
    p2, u2 = st["p_star"], st["u_star"]
    first = ref.reflected_shock_state(1.4, st["rho_r_star"], p2, u2)

    wp.init()
    solver = EulerianBlastSolver(
        nx=nx, ny=4, nz=4, dx=dx, origin=(0.0, 0.0, 0.0),
        gamma_air=1.4, rho_air=1.0, p_air=1.0, cfl=0.35, device=DEVICE,
        boundary_conditions={"x_min": "reflective", "x_max": "reflective"},
    )
    x = (np.arange(nx) + 0.5) * dx
    _set_uniform_gas(solver, st["rho_r_star"], p2, u2)
    solver.reset_clamp_stats()

    p_max_hist = 0.0
    while solver.time < T_END - 1.0e-15:
        dt = solver.compute_timestep()
        rem = T_END - solver.time
        solver.step(dt if dt < rem else rem)
        p_max_hist = max(p_max_hist, float(np.max(solver.grid.p.numpy())))

    p = _centerline(solver, "p")
    rho = _centerline(solver, "rho")
    u = _centerline(solver, "u")

    mid = 0.5 * (p2 + p[-3])
    front = nx - 3
    while p[front - 1] > mid and front > 5:
        front -= 1
    lo, hi = front + 6, nx - 1
    n_win = hi - lo
    assert n_win >= 20, f"plateau window too small ({n_win} cells)"

    p_pl = float(np.mean(p[lo:hi]))
    rho_pl = float(np.mean(rho[lo:hi]))
    u_pl = float(np.max(np.abs(u[lo:hi])))
    unif_p = float(np.max(np.abs(p[lo:hi] - p_pl)) / p_pl)
    p_dev_3d = float(np.max(np.abs(solver.grid.p.numpy() - p[:, None, None]))
                     / np.abs(solver.grid.p.numpy()).max())
    clamps = solver.get_clamp_stats()
    rel_p = abs(p_pl - first["p3"]) / first["p3"]
    rel_rho = abs(rho_pl - first["rho3"]) / first["rho3"]
    rel_spike = abs(p_max_hist - first["p3"]) / first["p3"]
    front_ideal = 1.0 + (u2 - first["S_r"]) * T_END
    front_err = abs(x[front] - front_ideal)
    print("stage2 measured: front cell %d (%.4f, ideal %.4f, err %.1e = %.1f dx) "
          "window [%d,%d] p=%.4f (%.3e rel to %.4f) rho=%.4f (%.3e rel to %.4f) "
          "|u|max=%.3e unif=%.3e 3d=%.3e p_max=%.4f (%.3e rel to %.4f) clamps=%s"
          % (front, x[front], front_ideal, front_err, front_err / dx,
             lo, hi, p_pl, rel_p, first["p3"],
             rho_pl, rel_rho, first["rho3"], u_pl, unif_p, p_dev_3d,
             p_max_hist, rel_spike, first["p3"], clamps))

    assert rel_p < TOL_2_PRESSURE, f"plateau pressure {p_pl:.4f} vs {first['p3']:.4f}"
    assert rel_rho < TOL_2_DENSITY, f"plateau density {rho_pl:.4f} vs {first['rho3']:.4f}"
    assert u_pl < TOL_2_VELOCITY, f"plateau velocity {u_pl:.3e}"
    assert unif_p < TOL_2_UNIFORMITY, f"plateau not uniform: {unif_p:.3e}"
    assert front_err < 2.0 * dx, f"reflected front at {x[front]:.4f}, ideal {front_ideal:.4f}"
    assert p_dev_3d < TOL_2_YZ, f"y/z asymmetry: {p_dev_3d:.3e}"
    assert rel_spike < TOL_2_SPIKE, f"wall spike {p_max_hist:.4f} vs first p3 {first['p3']:.4f}"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"


# --------------------------------------------------------------------------- #
#  Stage 3: the 1D detonation against the JWL Chapman-Jouguet state
# --------------------------------------------------------------------------- #
#  Frozen 2026-11-03 from the 512 x 4 x 4 run at dx = 0.1 mm to t = 0.004 ms
#  (window 20 cells behind the front), with the 1024-cell refinement of the
#  same run as the convergence assertion; measurements in the report.
TOL_3_FRONT = 1.0e-2            # relative, front against D * t
TOL_3_PRESSURE = 6.0e-2         # relative, plateau mean against p_CJ
TOL_3_VELOCITY = 6.0e-2         # relative, plateau mean against u_CJ
TOL_3_DENSITY = 2.0e-2          # relative, plateau mean against rho_CJ


def _he_column_solver(nx, dx, cfl=0.35):
    """HE8701 tube (mm-GPa-ms), ignited at x = 0 from t = 0, transmissive
    ends, filled with unreacted explosive."""
    wp.init()
    solver = EulerianBlastSolver(
        nx=nx, ny=4, nz=4, dx=dx, origin=(0.0, 0.0, 0.0),
        explosive_preset="HE8701_MM_GPA_MS", det_pos=(0.0, 0.0, 0.0),
        det_time=0.0, gamma_air=1.4, rho_air=1.225e-9, p_air=1.01325e-4,
        cfl=cfl, device=DEVICE,
    )
    hp = solver.he_params
    solver.grid.rho.assign(np.full((nx, 4, 4), hp["rho0"], dtype=np.float32))
    solver.grid.E.assign(np.full((nx, 4, 4), hp["E0"], dtype=np.float32))
    solver.grid.rho_phi.assign(np.full((nx, 4, 4), hp["rho0"], dtype=np.float32))
    solver._update_primitives(0.0)
    return solver, hp


def _detonation_run(nx, dx, t_end):
    """March the HE8701 tube to t_end and return the centre-line fields, the
    burn front cell and the solver."""
    solver, hp = _he_column_solver(nx, dx)
    solver.reset_clamp_stats()
    n = 0
    while solver.time < t_end - 1.0e-15:
        dt = solver.compute_timestep()
        rem = t_end - solver.time
        solver.step(dt if dt < rem else rem)
        n += 1
    p = _centerline(solver, "p")
    u = _centerline(solver, "u")
    rho = _centerline(solver, "rho")
    burn = _centerline(solver, "burn_fraction")
    front = int(np.where(burn > 0.5)[0].max())
    return solver, hp, p, u, rho, front, n


def test_detonation_1d_vs_cj():
    """3: the HE8701 preset (D = 8800 mm/ms, burn width 2.5 dx) on a 512 x 4
    x 4 tube at dx = 0.1 mm, ignited at x = 0 and marched to t = 0.004 ms
    (2.3e3 steps). The programmed-burn front must sit at D * t within 1 per
    cent (measured 0.47 per cent). Behind the front the resolved plateau
    relaxes from the CJ value toward the head of the tube through the
    rarefaction launched at the open face, so the test samples the 20 cells
    directly behind the front and compares pressure, particle velocity and
    density against the CJ solve of the preset (v = 0.8026, p_CJ = 25.675
    GPa, u_CJ = 1737 m/s); at dx = 0.1 mm the plateau is 2 to 3 per cent
    below CJ, and the same run at dx = 0.05 mm must halve that deficit — the
    convergence toward CJ the plan asks for. The report carries the plateau
    numbers and the review's 12.3 GPa constant-volume comparison."""
    dx_coarse, dx_fine = 0.1, 0.05
    nx_coarse = int(51.2 / dx_coarse)
    nx_fine = int(51.2 / dx_fine)
    t_end = 0.004

    solver, hp, p, u, rho, front, n = _detonation_run(nx_coarse, dx_coarse, t_end)
    cj = ref.jwl_cj(hp)
    d = float(hp["D"])

    lo, hi = front - 25, front - 5
    p_pl = float(np.mean(p[lo:hi]))
    u_pl = float(np.mean(u[lo:hi]))
    rho_pl = float(np.mean(rho[lo:hi]))
    front_x = (front + 0.5) * dx_coarse
    rel_front = abs(front_x - d * solver.time) / (d * solver.time)
    rel_p = abs(p_pl - cj["p_cj"]) / cj["p_cj"]
    rel_u = abs(u_pl - cj["u_cj"]) / cj["u_cj"]
    rel_rho = abs(rho_pl - cj["rho_cj"]) / cj["rho_cj"]
    clamps = solver.get_clamp_stats()
    print("stage3 measured: t=%.5f steps=%d front=%.2f D*t=%.2f rel=%.3e | "
          "p_CJ=%.4f plateau p=%.4f (rel %.3e) u=%.1f (rel %.3e) rho=%.4e "
          "(rel %.3e) p_max=%.4f clamps=%s"
          % (solver.time, n, front_x, d * solver.time, rel_front,
             cj["p_cj"], p_pl, rel_p, u_pl, rel_u, rho_pl, rel_rho,
             float(p.max()), clamps))

    assert rel_front < TOL_3_FRONT, f"front {front_x:.2f} vs D*t {d * solver.time:.2f}"
    assert rel_p < TOL_3_PRESSURE, f"plateau pressure {p_pl:.4f} vs CJ {cj['p_cj']:.4f}"
    assert rel_u < TOL_3_VELOCITY, f"plateau velocity {u_pl:.1f} vs CJ {cj['u_cj']:.1f}"
    assert rel_rho < TOL_3_DENSITY, f"plateau density {rho_pl:.4e} vs CJ {cj['rho_cj']:.4e}"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"

    solver_f, _, p_f, _, _, front_f, n_f = _detonation_run(nx_fine, dx_fine, t_end)
    lo_f, hi_f = front_f - 25, front_f - 5
    rel_p_fine = abs(float(np.mean(p_f[lo_f:hi_f])) - cj["p_cj"]) / cj["p_cj"]
    print("stage3 refinement: nx=%d steps=%d plateau p rel to CJ %.3e (coarse %.3e)"
          % (nx_fine, n_f, rel_p_fine, rel_p))
    assert rel_p_fine < rel_p, f"plateau does not converge to CJ: fine {rel_p_fine:.3e} coarse {rel_p:.3e}"
    assert rel_p_fine < 1.5e-2, f"fine plateau not near CJ: {rel_p_fine:.3e}"


# --------------------------------------------------------------------------- #
#  Stage 4: the 3D Sedov-Taylor point explosion
# --------------------------------------------------------------------------- #
#  Frozen 2026-11-03 from the 128^3 run at dx = 2/128 to t = 0.13 (4231 steps,
#  20 s wall) on primeline L40; measurements and their interpretation in the
#  report. The published constant is lambda_3 = 1.033 for gamma = 1.4. The
#  finite initial deposit leaves a virtual-origin trace R = C (E (t+t0)^2)^(1/5)
#  with t0 = 0.0019, which makes the plain-window fits read C 7.7 per cent
#  high and the log-log exponent 0.374; the virtual-origin fit at E fixed to
#  the deposited energy reads C 5.4 per cent high. The axis equality is exact
#  because the initial data are a smooth isotropic Gaussian and the detection
#  interpolates the threshold crossing.
TOL_4_EXPONENT = 0.06           # absolute, against 0.4, window R in [0.35, 0.55]
TOL_4_LAMBDA = 0.16             # relative, plain similarity fit, R in [0.25, 0.55]
TOL_4_LAMBDA_VO = 0.12          # relative, virtual-origin fit at E = E0
TOL_4_SPREAD_CELLS = 1.0        # max spread of R across the three axes, in dx


def _sedov_history(nx=128, t_end=0.13):
    """Run the 3D blast: an isotropic Gaussian overpressure of peak 40000 and
    width 1.5 dx at the centre of a transmissive domain of quiescent gas
    (rho = p = 1, gamma = 1.4); march to t_end recording the interpolated
    p = 1.5 crossing along the three grid axes through the centre. Returns
    the deposited energy (the discrete sum of the overpressure over (gamma -
    1) times the cell volume), the (t, Rx, Ry, Rz) history and the solver."""
    dx = 2.0 / nx
    solver = _gas_column_solver(nx, nx, nx, dx, origin=(-1.0, -1.0, -1.0))
    g = solver.grid
    xg = (np.arange(nx) + 0.5) * dx - 1.0
    X, Y, Z = np.meshgrid(xg, xg, xg, indexing="ij")
    exc = 40000.0 * np.exp(-(X * X + Y * Y + Z * Z) / (1.5 * dx) ** 2)
    g.rho.assign(np.ones((nx, nx, nx), dtype=np.float32))
    g.E.assign(((1.0 + exc) / 0.4).astype(np.float32))
    g.rhou.fill_(0.0)
    g.rhov.fill_(0.0)
    g.rhow.fill_(0.0)
    g.rho_phi.fill_(0.0)
    solver._update_primitives(0.0)
    E0 = float(exc.sum()) * dx ** 3 / 0.4
    c = nx // 2
    cc = c - 0.5

    def cross_R(line, thr=1.5):
        for k in range(len(line) - 1, 0, -1):
            if line[k] <= thr and line[k - 1] > thr:
                f = (line[k - 1] - thr) / (line[k - 1] - line[k])
                return (abs(k - 1 - cc) + 1.0 - f) * dx
        return 0.0

    solver.reset_clamp_stats()
    hist = []
    while solver.time < t_end - 1.0e-15:
        solver.step(solver.compute_timestep())
        P = g.p.numpy()
        hist.append((solver.time, cross_R(P[c, c, :]), cross_R(P[c, :, c]),
                     cross_R(P[:, c, c])))
    return E0, np.array(hist), solver


def test_sedov_taylor_3d():
    """4: a point explosion of deposited energy E0 in 3D must follow
    R = lambda_3 (E0 t^2 / rho0)^(1/5) with lambda_3 = 1.033 (gamma = 1.4).
    The 128^3 run above is fitted over R in [0.25, 0.55] (the plan's window
    upper end of 0.6 where the post-shock pressure, at 6.5 times ambient,
    still exceeds the detection threshold comfortably). The plain fit of the
    published law reads lambda 7.7 per cent high and the log-log exponent,
    over R in [0.35, 0.55], 0.374: both are the virtual origin the finite
    initial deposit imprints (R = C (E0 (t+t0)^2)^(1/5), t0 = 0.0019, whose
    predicted exponent deficit 0.4*(1-t0/t) over this window matches 0.374
    to one digit), not a dimensional error. The decisive dimensional check
    is that C of the plain fit is invariant under a change of the deposited
    energy at fixed source shape — the runs of the report at E0 = 7.17 and
    28.68 (the same Gaussian, amplitude x4) give C = 1.1118 and 1.1071,
    while an effective 2D geometry would drift the fit as E0^(1/10), 15 per
    cent between those energies. The test asserts the plain
    fit within 16 per cent of lambda_3, the virtual-origin fit at E = E0
    within 12 per cent, the exponent within 0.06 of 0.4, and equality of the
    three axis radii within one cell (measured 0.00)."""
    from scipy.optimize import curve_fit
    E0, h, solver = _sedov_history()
    w = h[(h[:, 1] >= 0.25) & (h[:, 1] <= 0.55)]
    we = h[(h[:, 1] >= 0.35) & (h[:, 1] <= 0.55)]
    lam = 1.033
    C, _ = ref.sedov_fit_lambda(w[:, 0], w[:, 1], E=E0, rho0=1.0)
    exp = ref.sedov_fit_exponent(we[:, 0], we[:, 1])

    def law_vo(t, C0, t0):
        return C0 * (E0 * (np.asarray(t) + t0) ** 2) ** 0.2

    (C0, t0), _ = curve_fit(law_vo, w[:, 0], w[:, 1], p0=(1.03, 0.002),
                            bounds=((0.5, -0.05), (2.0, 0.5)))
    spread = float((h[:, 1:4].max(axis=1) - h[:, 1:4].min(axis=1)).max() / (2.0 / 128))
    clamps = solver.get_clamp_stats()
    print("stage4 measured: E0=%.4f C=%.4f (dev %.3e) C_VO=%.4f t0=%.5f (dev %.3e) "
          "exp=%.4f spread=%.2f cells clamps=%s"
          % (E0, C, abs(C - lam) / lam, C0, t0, abs(C0 - lam) / lam, exp, spread, clamps))

    assert abs(C - lam) / lam < TOL_4_LAMBDA, f"lambda {C:.4f} vs 1.033"
    assert abs(C0 - lam) / lam < TOL_4_LAMBDA_VO, f"lambda_VO {C0:.4f} vs 1.033"
    assert abs(exp - 0.4) < TOL_4_EXPONENT, f"exponent {exp:.4f} vs 0.4"
    assert spread < TOL_4_SPREAD_CELLS, f"axis spread {spread:.2f} cells"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"


# ---------------------------------------------------------------------------
# Stage 5: spherical HE charge in air, Sedov scaling of the shock radius
# ---------------------------------------------------------------------------
# Frozen 2026-11-03 on primeline L40 from the measurements of
# reports/eulerian_blast_benchmarks_2026-11-03.md (measured -> frozen):
# exponent deviation 0.047 -> 0.12 (the window lower bound at 8 or 12 dx
# swings the fit between 0.384 and 0.447), lambda deviation 0.017 -> 0.05
# (C = 1.0151, or 1.0436 with the narrower window), budget ratio 0.946 ->
# 1.0 (the plan's constant 2.052 is the hard ceiling). The plan's charge,
# box and pressure window are over-determined — a 20 mm sphere in the 0.192 m
# box still holds ~3 MPa at the face, so the 0.5 MPa end of the window never
# appears inside it (report); the deposit is therefore the point charge of
# one HE cell (E = E0 dx^3 = 81.6 J), for which the observable window is
# p' in [0.5, 1.9] MPa at R in [8, 14.5] dx. Because a single-cell deposit is
# dimensionless-identical at every dx, the runs at nx = 96, 128 and 192 agree
# to the four digits quoted and the test runs at 96^3 in ~3 s.
TOL_5_EXPONENT = 0.12           # absolute, against 0.4, window p' in [0.5, 5] MPa
TOL_5_LAMBDA = 0.05             # relative, plain similarity fit at E = E0
TOL_5_BUDGET = 1.0              # R_num / (2.052 E t^2 / rho_air)^(1/5)
TOL_5_MIN_POINTS = 40           # window points under the fit


def _spherical_charge_history(nx=96, L=0.192, t_end=2.0e-4):
    """Run the charge-in-air case: one cell of PBX9404 (rho0, E0 from the
    preset) at the centre cell of a 0.192 m box of ambient air (1.225 kg/m^3,
    101325 Pa), ignited at t = 0, transmissive faces. March to t_end
    recording on the x axis through the centre the interpolated crossing of
    the 0.5 MPa overpressure and the overpressure just behind it. Returns the
    deposited energy (E0 dx^3, the full chemical energy of the cell), the
    (t, R, p_behind) history and the solver."""
    dx = L / nx
    xg = (np.arange(nx) + 0.5) * dx
    solver = EulerianBlastSolver(nx=nx, ny=nx, nz=nx, dx=dx, origin=(0.0, 0.0, 0.0),
                                 explosive_preset="PBX9404",
                                 det_pos=(xg[nx // 2],) * 3, det_time=0.0,
                                 gamma_air=1.4, rho_air=1.225, p_air=101325.0,
                                 cfl=0.35, device=DEVICE)
    hp = solver.he_params
    g = solver.grid
    rho = np.full((nx, nx, nx), 1.225, dtype=np.float32)
    En = np.full((nx, nx, nx), 101325.0 / 0.4, dtype=np.float32)
    phi = np.zeros((nx, nx, nx), dtype=np.float32)
    c = nx // 2
    rho[c, c, c] = float(hp["rho0"])
    En[c, c, c] = float(hp["E0"])
    phi[c, c, c] = float(hp["rho0"])
    g.rho.assign(rho)
    g.E.assign(En)
    g.rhou.fill_(0.0)
    g.rhov.fill_(0.0)
    g.rhow.fill_(0.0)
    g.rho_phi.assign(phi)
    solver._update_primitives(0.0)
    E0 = float(hp["E0"]) * dx ** 3
    cc = c - 0.5

    solver.reset_clamp_stats()
    hist = []
    while solver.time < t_end:
        solver.step(solver.compute_timestep())
        po = g.p.numpy()[c, c, :] - 101325.0
        R = 0.0
        pe = 0.0
        for k in range(nx - 1, 0, -1):
            if po[k] <= 5.0e5 and po[k - 1] > 5.0e5:
                f = (po[k - 1] - 5.0e5) / (po[k - 1] - po[k])
                R = (abs(k - 1 - cc) + 1.0 - f) * dx
                pe = po[max(0, k - 4):k].max()
                break
        hist.append((solver.time, R, pe))
    return E0, np.array(hist), solver


def test_spherical_charge_sedov_scaling():
    """5: a spherical HE charge in air must give a shock radius that follows
    the point-blast scaling R = lambda (E t^2 / rho_air)^(1/5) and never
    passes the energy budget R_max = (2.052 E t^2 / rho_air)^(1/5) (the
    plan writes this bound with exponent 1/3 on E t^2 / rho_air, which is not
    a length — the fifth root is what the constant 2.052 belongs to). The
    fitted window is where the shock overpressure lies between 0.5 and 5 MPa
    and the radius is at least 8 dx, measured 0.5 to 1.9 MPa at R in [8,
    14.5] dx. The log-log exponent over that window reads 0.447 and the
    plain similarity fit at the deposited energy reads lambda = 1.0151, 1.7
    per cent below the published 1.033 — the near-asymptotic regime, in
    which the deposit's virtual origin and the moderate shock Mach (~2 to 5)
    pull the exponent in both directions and leave it close to 0.4. The
    budget ratio peaks at 0.946 in the first microseconds while the products
    still drive the shock, below the ceiling the full chemical energy sets.
    The test asserts the exponent within 0.12 of 0.4, lambda within 5 per
    cent of 1.033, the budget ceiling everywhere, at least 40 window points
    and that no clamp tripped. The ConRAIG / UNIFAC comparison of the plan
    is report material and not asserted here."""
    E0, h, solver = _spherical_charge_history()
    dx = 0.192 / 96
    w = h[(h[:, 2] >= 5.0e5) & (h[:, 2] <= 5.0e6) & (h[:, 1] >= 8.0 * dx)
          & (h[:, 1] <= 0.42 * 0.192)]
    assert len(w) >= TOL_5_MIN_POINTS, f"window has only {len(w)} points"
    exp = ref.sedov_fit_exponent(w[:, 0], w[:, 1])
    lam = 1.033
    C, _ = ref.sedov_fit_lambda(w[:, 0], w[:, 1], E=E0, rho0=1.225)
    bud = (2.052 * E0 * h[:, 0] ** 2 / 1.225) ** 0.2
    m = h[:, 1] > 0.0
    ratio = float(np.max(h[m, 1] / bud[m]))
    clamps = solver.get_clamp_stats()
    print("stage5 measured: E0=%.2f J win=%d pts R[%.4f,%.4f] exp=%.4f C=%.4f "
          "maxR/budget=%.3f clamps=%s"
          % (E0, len(w), w[0, 1], w[-1, 1], exp, C, ratio, clamps))

    assert abs(exp - 0.4) < TOL_5_EXPONENT, f"exponent {exp:.4f} vs 0.4"
    assert abs(C - lam) / lam < TOL_5_LAMBDA, f"lambda {C:.4f} vs 1.033"
    assert ratio < TOL_5_BUDGET, f"shock passed the energy budget: ratio {ratio:.3f}"
    assert clamps[0] == 0 and clamps[2] == 0 and clamps[3] == 0, f"clamps tripped: {clamps}"


if __name__ == "__main__":
    import time
    STAGE0 = [("test_gas_conservation_transmissive", test_gas_conservation_transmissive),
              ("test_gas_energy_outflow_balance", test_gas_energy_outflow_balance)]
    for name, fn in STAGE0 + [
            ("test_sod_exact", test_sod_exact),
            ("test_lax_liu_exact", test_lax_liu_exact),
            ("test_einfeldt_1234", test_einfeldt_1234),
            ("test_stationary_products_air_contact", test_stationary_products_air_contact),
            ("test_shock_reflection_rankine_hugoniot", test_shock_reflection_rankine_hugoniot),
            ("test_detonation_1d_vs_cj", test_detonation_1d_vs_cj),
            ("test_sedov_taylor_3d", test_sedov_taylor_3d),
            ("test_spherical_charge_sedov_scaling", test_spherical_charge_sedov_scaling)]:
        t0 = time.time()
        try:
            fn()
            print(f"PASS: {name}  [{time.time() - t0:.1f} s]")
        except AssertionError as e:
            print(f"FAIL: {name}: {e}")
