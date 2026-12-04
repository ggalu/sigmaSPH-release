# -*- coding: utf-8 -*-
"""
The global metrics of a run, a CSV row every `every` steps: the energy stores of the ledger and
their sum, the parts of the internal energy, and the linear and angular momentum of the particles.

What a row holds.  The energies are those of WarpSPHSolver.energy_terms(), which the end-of-run
balance prints (CODE_DESCRIPTION §7), so that the last row of the file and the "final" column of
the balance are the same numbers.  The momenta come from WarpSPHSolver.global_sums(), one float64
reduction on the device, with the stored half-step velocity, for which the symplectic step
conserves the angular momentum exactly (§6.11); a drift of L is therefore the torque of the
discrete forces (§6.5).  The angular momentum is taken about the current mass centre x_c,
    L = Sum m (x - x_c) x v = Sum m x x v - x_c x P,
which on a free body (P = 0) is the same about every point.  The file is a plain CSV whose first
line holds the column names; the deck, the particle count and the code version are printed to
the messages log when it is opened.  The columns are fixed by the first row and contain only the
terms the deck has (an empty field is a value that is not defined, see below):

  step, t, dt        the step count, the simulated time, and the step size the solver will use
                     next (the dt of the status table)
  KE IE HE WD CE CD PE mLW mW_BC mW_tool
                     the stores whose sum is conserved; mLW is -LW, the integrator's leftover
                     entered negatively, and mW_BC and mW_tool the negated work of the grips and
                     of the kinematic mesh bodies
  E_total, dE_rel    their sum, and (E - E0) / |E0| (empty when E0 = 0, as in a tensile test)
  ie_pair VW ie_ale ie_ale_adv ie_ale_diff ie_ale_fix ie_ale_mir ie_ale_xmat WD_in_IE
  SE SE_vol SE_dev ie_sources
                     the rows that take IE apart (inside IE, not to be added to E_total)
  LW_hg_kick         the damper-kick cross term, a part of mLW (sub-stepped damper only)
  shell_*            the shell bodies' energies, which are not in E_total
  M, xc yc zc        the mass and the mass centre
  Px Py Pz, Lx Ly Lz the linear momentum and the angular momentum about the mass centre
  Rg                 the radius of gyration about the mass centre
  dP_rel             |P - P0| / sqrt(2 M KE0)
  dL_rel             |L - L0| / |L0|, negative when L - L0 points against L0, as in
                     tools/trajectory_momentum.py
  Jx_ext Jy_ext Jz_ext
                     the impulse the outside has given the particles: gravity, the grips, and
                     (since 2026-10-28) the penalty contacts of all mesh bodies, static ones
                     included; a deck with gravity, grips or mesh bodies has the columns
  Hx_ext Hy_ext Hz_ext
                     the angular impulse about the origin of the penalty contacts (3D decks with
                     mesh bodies), sum of dt x x f at the positions the contact forces act on
  dLx_res dLy_res dLz_res, dL_res_rel
                     the residual of the angular momentum balance about the origin,
                     L_O - L_O0 - H_ext with L_O = Sum m x x v, and its norm over
                     sqrt(2 M KE0) Rg0; written only when H_ext books every external torque
                     (no gravity, grips, boundary-particle walls or shells).  It is the torque
                     of the internal forces (§6.5) and of the velocity changes of the shift
The scale of dP_rel is that of the initial motion: sqrt(2 M KE0) = M omega Rg for a rigid
rotation and |P0| for a translation.  A run that starts at rest has no such scale, and dP_rel is
empty.  dL_rel is empty when the run starts without a rotation, |L0| <= 1e-6 Rg0 sqrt(2 M KE0);
the components Lx, Ly, Lz are written in every case.

In an axisymmetric deck the masses, the energies and the momentum are per radian (§6.12).  The
solver has no azimuthal velocity, so the angular momentum vanishes by construction and the
radial momentum cancels by symmetry; the file holds only M, xc and Px (axial), and dP_rel.

What it does not establish.  P and L are those of the SPH particles only.  Grips, mesh contact
and gravity exchange momentum with the outside, so on such a deck a change of P or L is expected;
J_ext and H_ext book it as far as listed above, and the reaction of boundary-particle walls and
shell bodies is not booked.  Positions and velocities are float32, so a relative drift below
about 1e-7 of the scales is round-off, and the float64 atomic sums are not bit-reproducible
between runs (the order of the additions varies).  The inline hourglass damper's work is
booked in HE since TODO item 55, with the dt of its own step since item 62.

A warning.  HE is the kinetic energy the damper removes, so it does not decrease in a healthy
run.  When it decreases between two rows by more than 1e-6 of max(|E0|, |HE|), the damper has
added energy; the balance still closes, because HE books the addition, so row() prints a warning
to the messages log.  On the fine EFP decks such a decrease preceded every collapse of a copper
particle (reports/efp_investigations_2026-10/efp_investigations_2026-10.md Part X).
"""
import math
import os
import subprocess

import numpy as np
import warp as wp

# energy_terms() labels -> column names
_STORE = {"KE": "KE", "IE": "IE", "HE": "HE", "WD": "WD", "CE": "CE", "CD": "CD", "PE": "PE",
          "-LW": "mLW", "-W_BC": "mW_BC", "-W_tool": "mW_tool", "-W_blast": "mW_blast"}
_INSIDE = {
    "pair-force work (ie_pair)": "ie_pair",
    "of which artificial viscosity (VW)": "VW",
    "ALE transport of e (ie_ale)": "ie_ale",
    "advection": "ie_ale_adv",
    "diffusion": "ie_ale_diff",
    "conservative fix-up": "ie_ale_fix",
    "of which from mirror images (adv. + diff.)": "ie_ale_mir",
    "of which advection across materials": "ie_ale_xmat",
    "delta-SPH diffusion pressure work WD (e_int not changed by it)": "WD_in_IE",
    "recoverable elastic energy (SE)": "SE",
    "volumetric, p^2 V / (2 K_unload)": "SE_vol",
    "deviatoric, s:s V / (4 G)": "SE_dev",
}
_INSTR = {
    "of which in -LW: damper-kick cross term": "LW_hg_kick",
    "CFD blast gas total energy": "E_blast_gas",
    "CFD blast boundary outflow energy": "E_blast_outflow",
    "CFD blast work delivered to metal": "W_blast_metal",
    "CFD blast energy balance: E_gas + W_blast + E_outflow": "E_blast_balance",
}
# the angular impulse of the mesh contacts and the residual of the angular momentum balance
_ANG = ("Hx_ext", "Hy_ext", "Hz_ext", "dLx_res", "dLy_res", "dLz_res", "dL_res_rel")

def _slug(label):
    return "".join(c if c.isalnum() else "_" for c in label).strip("_")


def _commit():
    try:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        out = subprocess.run(["git", "-C", root, "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class MetricsLog:
    """Writes `path`; row() appends the present state.  WarpSPHSolver.step calls row() after
    every `every`-th step, and once before the first step for the state at t = 0."""

    def __init__(self, solver, path, every=100):
        self.solver = solver
        self.path = path
        self.every = max(1, int(every))
        self.axi = solver.dim_mode == 2
        self.cols = None
        self.last_step = -1
        self.he_warnings = 0
        self.last_ke = self.last_ie = None
        self.last_he = None
        self.f = open(path, "w")

    def _values(self):
        s = self.solver
        gs = s.global_sums()
        et = s.energy_terms(gs)
        d = {"step": s.step_count, "t": s.time, "dt": s.dt}
        for k, v in et["stores"].items():
            name = k.split()[0]
            d[_STORE.get(name, _slug(name))] = v
        E = sum(et["stores"].values())
        d["E_total"] = E
        for k, v, _depth in et["inside_ie"]:
            d[_INSIDE.get(k, _slug(k))] = v
        d["ie_sources"] = et["ie_sources"]
        for k, v in et["instruments"]:
            d[_INSTR.get(k, _slug(k))] = v
        for k, v in (et.get("shell") or {}).items():
            d[k] = v

        M = gs["M"]
        xc = gs["mx"] / M
        P = gs["P"]
        d["M"] = M
        J_ext, H_ext = s.external_impulse()
        mgr = getattr(s, "mesh_contact_mgr", None)
        has_mesh = mgr is not None and mgr.has_bodies
        has_ext = (np.linalg.norm(J_ext) > 0.0 or getattr(s, "constraint_count", 0) > 0 or has_mesh
                   or (getattr(s, "gravity", None) is not None and s.gravity != wp.vec3(0.0, 0.0, 0.0)))
        if has_ext:
            if self.axi:
                d["Jx_ext"] = J_ext[0]
            else:
                d["Jx_ext"], d["Jy_ext"], d["Jz_ext"] = J_ext[0], J_ext[1], J_ext[2]

        if self.axi:
            d["xc"], d["Px"] = xc[0], P[0]
        else:
            L = gs["L_O"] - np.cross(xc, P)
            Rg = math.sqrt(max(gs["mxx"] / M - float(xc @ xc), 0.0))
            d.update(xc=xc[0], yc=xc[1], zc=xc[2], Px=P[0], Py=P[1], Pz=P[2],
                     Lx=L[0], Ly=L[1], Lz=L[2], Rg=Rg)
            if has_mesh:
                d["Hx_ext"], d["Hy_ext"], d["Hz_ext"] = H_ext[0], H_ext[1], H_ext[2]
        if self.cols is None:
            # the reference state: E0 and the scales of the initial motion
            self.E0 = E
            self.P0 = P.copy()
            self.p_scale = math.sqrt(2.0 * M * gs["KE"])
            if not self.axi:
                self.L0 = L.copy()
                n0 = float(np.linalg.norm(L))
                self.l_scale = n0 if n0 > 1.0e-6 * d["Rg"] * self.p_scale else 0.0
                self.LO0 = gs["L_O"].copy()
                self.res_scale = self.p_scale * d["Rg"]
                self.res_on = has_mesh and s.angular_balance_complete()
        nan = float("nan")
        d["dE_rel"] = (E - self.E0) / abs(self.E0) if self.E0 != 0.0 else nan
        dP_eff = P - self.P0 - J_ext
        if self.axi:
            d["dP_rel"] = abs(dP_eff[0]) / self.p_scale if self.p_scale > 0.0 else nan
        else:
            d["dP_rel"] = float(np.linalg.norm(dP_eff)) / self.p_scale if self.p_scale > 0.0 else nan
        if not self.axi:
            dL = L - self.L0
            sign = -1.0 if float(dL @ self.L0) < 0.0 else 1.0
            d["dL_rel"] = (sign * float(np.linalg.norm(dL)) / self.l_scale
                           if self.l_scale > 0.0 else nan)
            if self.res_on:
                # the torque of the internal forces and the shift: L_O - L_O0 - H_ext
                res = gs["L_O"] - self.LO0 - H_ext
                d["dLx_res"], d["dLy_res"], d["dLz_res"] = res[0], res[1], res[2]
                d["dL_res_rel"] = (float(np.linalg.norm(res)) / self.res_scale
                                   if self.res_scale > 0.0 else nan)
        return d

    def _header(self, d):
        s = self.solver
        energy = [c for c in d if c not in ("step", "t", "dt", "E_total", "dE_rel")
                  and c in _STORE.values()]
        rest = [c for c in d if c not in energy and c not in
                ("step", "t", "dt", "E_total", "dE_rel", "M", "xc", "yc", "zc", "Px", "Py", "Pz",
                 "Jx_ext", "Jy_ext", "Jz_ext", "Lx", "Ly", "Lz", "Rg", "dP_rel", "dL_rel") + _ANG]
        mom = [c for c in ("M", "xc", "yc", "zc", "Px", "Py", "Pz", "Jx_ext", "Jy_ext", "Jz_ext",
                           "Lx", "Ly", "Lz", "Rg", "dP_rel", "dL_rel") + _ANG if c in d]
        self.cols = ["step", "t", "dt"] + energy + ["E_total", "dE_rel"] + rest + mom
        mode = {0: "3D", 1: "plane strain, per unit depth",
                2: "axisymmetric, per radian"}[s.dim_mode]
        # a plain CSV, the column names on its first line (numpy.genfromtxt, pandas, gnuplot);
        # the provenance goes to the messages log
        print(f"warp_sph: metrics {self.path}: {s.scene_name}, {s.num_particles} particles, {mode}, "
              f"code {_commit()}, a row every {self.every} steps; columns " + " ".join(self.cols))
        self.f.write(",".join(self.cols) + "\n")

    def row(self):
        d = self._values()
        if self.cols is None:
            self._header(d)
        out = []
        for c in self.cols:
            v = d.get(c, float("nan"))
            if c == "step":
                out.append(str(int(v)))
            elif isinstance(v, float) and math.isnan(v):
                out.append("")
            else:
                out.append(f"{float(v):.12e}")
        self.f.write(",".join(out) + "\n")
        self.f.flush()
        he = d.get("HE")
        if he is not None and self.last_he is not None:
            # HE is the energy the damper removed; a decrease is energy it added, which the
            # balance books exactly and so does not show (CODE_DESCRIPTION 9)
            scale = max(abs(self.E0), abs(self.last_he), 1.0e-30)
            if he < self.last_he - 1.0e-6 * scale:
                self.he_warnings += 1
                print(f"warp_sph: WARNING: the hourglass damper added {self.last_he - he:.4e} "
                      f"of energy between steps {self.last_step} and {self.solver.step_count} "
                      f"(HE {self.last_he:.6e} -> {he:.6e}); see CODE_DESCRIPTION 9", flush=True)
        self.last_he = he
        self.last_step = self.solver.step_count
        self.last_ke, self.last_ie = d["KE"], d["IE"]

    def close(self):
        """The last row, unless the run stopped on a logged step, and the file closed."""
        if self.f is None:
            return
        if self.solver.step_count != self.last_step:
            self.row()
        self.f.close()
        self.f = None
