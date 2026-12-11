# -*- coding: utf-8 -*-
"""
The registry of deck keys: for every key the Warp solver reads, which step paths honour it,
which values, its default, and what it means.

Why it exists.  The load-time check (`deck_check.py`) needs to know which keys each path
honours, and the manual's parameter tables (`documentation/generate_params_latex.py`) and
CODE_DESCRIPTION §5 need each key's default and meaning.  Kept in two places, the two drift
apart, which is what happened to the tables generated from the Taichi solver's registry.  This
module is the one place: `deck_check.RULES` is built from KEYS, the manual's tables are generated
from it, and `tests/test_verif_deck_keys.py` checks that every default stated here is what
`scene_loader.load_json_scene` actually sets.

An entry is a `Key`.  `pattern` is a dotted key path ("[]" marks the entries of a list, "*" a
subtree); `paths` the step paths that honour it ("solid", the unified step implementation; an
empty tuple marks a key no path reads); `pred` a
predicate on the value, or None for any value; `reason` the text of the refusal when the value
or the path is not honoured.  A key
may have several entries, one per group of paths with a different predicate; `deck_check` finds
all entries matching a key and accepts it when one for the deck's path accepts the value.  The
documentation fields (`card`, `default`, `meaning`, `attr`) sit on the first entry of a key.
`attr` names the `SceneData` attribute the loader fills, and `check` the value it should hold
for a deck that omits the key (None: not checked, because it depends on other keys or is not
stored on `SceneData`).

The table describes the code as it is.  When a path gains a feature, widen its entry here, and
the check, the manual and the default test follow.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

ALL = ("solid",)
SOLID = ("solid",)
NONE = ()


def _one_of(*vals) -> Callable[[Any], bool]:
    low = {str(v).lower() for v in vals}
    return lambda v: str(v).lower() in low


def _equals(ref) -> Callable[[Any], bool]:
    return lambda v: v == ref or (isinstance(v, (int, float)) and isinstance(ref, (int, float))
                                  and float(v) == float(ref))


def _falsy(v) -> bool:
    return v in (False, 0, 0.0, None, "false", "False", "off", "none")


def _zero(v) -> bool:
    try:
        return float(v) == 0.0
    except (TypeError, ValueError):
        return False


def _z_rotation(v) -> bool:
    """[0, 0, omega]: the loader applies only the z component of rotVelocity (CODE_DESCRIPTION 9)."""
    try:
        return len(v) == 3 and float(v[0]) == 0.0 and float(v[1]) == 0.0 and float(v[2]) == float(v[2])
    except (TypeError, ValueError):
        return False


_UNSET = object()


@dataclass
class Key:
    pattern: str
    paths: Sequence[str]
    pred: Optional[Callable[[Any], bool]] = None
    reason: str = ""
    card: str = ""
    default: str = ""
    meaning: str = ""
    attr: Optional[str] = None
    check: Any = field(default=_UNSET)


def _k(pattern, paths, pred=None, reason="", default="", meaning="", attr=None, check=_UNSET):
    card = pattern.split(".")[0].replace("[]", "").rstrip("*")
    return Key(pattern, paths, pred, reason, card, default, meaning, attr, check)


KEYS = [
    # ------------------------------------------------ Base & Override (derived decks)
    _k("Base", ALL, default="", meaning="path to the base scene deck relative to this deck", attr=None),
    _k("Override*", ALL, default="{}", meaning="dotted key overrides applied to the base scene deck", attr=None),

    # ---------------------------------------------------------------- Domain
    _k("Domain.start", ALL, default="[0, 0, 0]",
       meaning="lower corner of the domain box; under 'open' it bounds nothing, under 'reflect' "
               "the walls stand one support radius inside the box",
       attr="domain_start", check=[0.0, 0.0, 0.0]),
    _k("Domain.end", ALL, default="[1, 1, 1]", meaning="upper corner of the domain box",
       attr="domain_end", check=[1.0, 1.0, 1.0]),
    _k("Domain.particleRadius", ALL, default="required",
       meaning="half the lattice spacing: dx0 = 2 particleRadius"),
    _k("Domain.supportRadiusFactor", ALL, default="4.0",
       meaning="h = particleRadius x factor, the kernel support radius; 4 (h = 2 dx0) suits "
               "fluids, the solid decks use 6 (h = 3 dx0)",
       attr="support_radius_factor", check=4.0),
    _k("Domain.planeStrain", ALL, default="false",
       meaning="one particle layer in x-y, z motion suppressed"),
    _k("Domain.axisymmetric", ALL, default="false",
       meaning="one layer read as the meridional half-plane revolved about x: x axial, y the radius"),
    _k("Domain.symmetryPlanes", ALL, default='""',
       meaning='Cartesian symmetry planes of a 3D deck, a subset of "yz"',
       attr="sym_y", check=False),
    _k("Domain.boundary", ALL, default='"open"',
       meaning='"open", or "reflect" for walls one support radius inside the domain: since '
               '2026-10-18 boundary particles behind an inward mesh box, a frictionless wall '
               'that does not pull (CODE_DESCRIPTION 6.16)',
       attr="boundary_type", check="open"),
    _k("Domain.restitution", ALL, lambda v: False,
       "the walls of Domain.boundary 'reflect' are boundary particles since 2026-10-18 and "
       "have no restitution; remove the key",
       default="(removed)",
       meaning="the restitution of the reflecting walls before 2026-10-18; refused since"),
    _k("Domain.axisRadiusMin", ALL, default="0.5",
       meaning="floor on the radius of the 1/r terms and weights, in units of dx0"),
    _k("Domain.conservativeAxialMomentum", ALL, default="true",
       meaning="axisymmetry: carry the pair radius in the axial pair forces"),
    _k("Domain.conservativeRadialForce", SOLID, None,
       "the conservative radial force exists only in the specialised solid step",
       default="false",
       meaning="axisymmetry: carry the pair radius in the radial pair forces too, with the "
               "first-moment correction of the radial source", attr="axi_conservative_r",
       check=False),
    _k("Domain.axialImageRadius", ALL, _one_of("ring"),
       "only the 'ring' image radius is implemented", default='"ring"',
       meaning="radius an axial mirror image is read at; only the ring radius",
       attr="axi_image_radius", check="ring"),
    _k("Domain.variableSmoothingLength", ALL, _falsy,
       "a per-particle smoothing length is not implemented", default="false",
       meaning="must be false: a per-particle h is not implemented"),
    # ------------------------------------------------------------------ Time
    _k("Time.CFL", ALL, default="0.3",
       meaning="Courant number of the acoustic and acceleration limits", attr="cfl", check=0.3),
    _k("Time.duration", ALL, default="1.0", meaning="stop time", attr="duration", check=1.0),
    _k("Time.maxSteps", ALL, default="100000", meaning="step cap", attr="max_steps", check=100000),
    _k("Time.stepsPerRenderUpdate", ALL, default="1",
       meaning="with Output.interval, the spacing of NetCDF frames in steps"),
    _k("Time.pairSoundSpeed", SOLID, None,
       "the pair sound-speed setting is read only by the specialised solid step",
       default='"samematerial"',
       meaning='pairs the finite-difference sound speed is taken over: "samematerial", "all", "off"',
       attr="dt_pair_mode", check="samematerial"),
    _k("Time.massScaling", SOLID, lambda v: isinstance(v, (int, float)) and float(v) >= 1.0,
       "the mass scaling factor must be a number of at least 1", default="1",
       meaning="uniform mass scaling: densities x s, specific heat / s, linear c0, Monaghan "
               "alpha, the hourglass alpha and the mesh contact damping ratio / sqrt(s), "
               "Monaghan beta, Morris viscosity, damping and bulk viscosity / s, the delta-SPH "
               "delta x sqrt(s); the timestep grows by sqrt(s) or more, and the explicit "
               "diffusion bounds s (CODE_DESCRIPTION 6.17)",
       attr="mass_scaling", check=1.0),
    _k("Time.stepSize", SOLID, lambda v: v is None,
       "a fixed step size is not implemented; the timestep is always adaptive",
       default="none", meaning="must be absent: the timestep is always adaptive",
       attr="step_size", check=None),
    # ---------------------------------------------------------------- Solver
    _k("Solver.type", ALL, default='"hypoElastic"',
       meaning='"deltaPlusSPH" (fluid) or "hypoElastic" (solid); which keys apply',
       attr="solver_type", check="hypoElastic"),
    _k("Solver.viscosity", ALL, default="0",
       meaning="Morris viscosity coefficient (a kinematic viscosity)", attr="viscosity", check=0.0),
    _k("Solver.allowNegativePressure", ALL, default="true", meaning="permit p < 0",
       attr="allow_negative_pressure", check=True),
    _k("Solver.trackViscousWork", ALL, default="true",
       meaning="accepted and ignored; the viscous work is always counted on the solid step"),
    _k("Solver.displacementPositions", SOLID, lambda v: not _falsy(v),
       "positions are always carried as displacements", default="true",
       meaning="only true: x = x0 + u"),
    _k("Solver.compensatedVolume", SOLID, lambda v: not _falsy(v),
       "the volume is always integrated with compensated summation", default="true",
       meaning="only true: the volume's rounding residual is carried"),
    _k("Solver.objectiveRate", SOLID, _one_of("jaumann"), "only the Jaumann rate is implemented",
       default='"jaumann"', meaning="only the Jaumann rate"),
    _k("Solver.lEigTol", SOLID,
       lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0.0,
       "Solver.lEigTol must be a number greater than zero", default="0.1",
       meaning="tolerance tol of the eigenvalue guard of the velocity-gradient correction (full, "
               "and rpic with rpicGuard 'eig'): a particle with lambda_min(E) < tol keeps the bare "
               "gradient, one above 2 tol is corrected in full, smoothstep between; a value other "
               "than 0.1 is refused with another rpicGuard, which does not use it "
               "(plans/PLAN_rpic_tolerance_cube_2026-10-29.md); with kernelCorrection 'congruence' "
               "it sets the same band, in which the gain of C G M follows the guard of 'full'"),
    _k("Solver.dampingCoefficient", SOLID, default="0",
       meaning="velocity damping -c v, for dynamic relaxation", attr="damping", check=0.0),
    _k("Solver.kernelCorrection", SOLID, _one_of(False, True, "off", "full", "rpic", "congruence", "contractive"),
       "Solver.kernelCorrection must be 'off' (false), 'rpic', 'congruence', 'contractive' or 'full' (true)",
       default="false",
       meaning="velocity-gradient correction: 'off' (bare SPH), 'full' (regularised inverse of the "
               "moment matrix), 'rpic' (only the spin of a rigid rotation, without an inverse), "
               "'congruence' (C G M with M = E^-1/2 w(E)^1/2 and C = E M, from one eigensolution of E) or "
               "'contractive' (contractive congruence E_s G with neighborhood angular velocity spin: "
               "sym(G) = 0 under rigid rotation without eigenvalue division; "
               "plans/PLAN_contractive_congruence_corotational_2026-11-01.md)",
       attr="kernel_correction", check="off"),
    _k("Solver.rpicGuard", SOLID, _one_of("eig", "none", "kmin", "ratio", "count"),
       "Solver.rpicGuard must be 'eig', 'none', 'kmin', 'ratio' or 'count'", default='"eig"',
       meaning="guard of the rpic correction (only with kernelCorrection 'rpic'): 'eig' blends by "
               "the smallest eigenvalue of E as the full correction does; 'none' (for diagnosis "
               "only), 'kmin' (a bound of the smallest eigenvalue of K), 'ratio' (the size of the "
               "correction against the bare gradient) and 'count' (the neighbour count) need no "
               "eigenvalues (plans/PLAN_rpic_stability_2026-10-28.md)"),
    _k("Solver.rpicForce", SOLID, default="false",
       meaning="with kernelCorrection 'rpic': the stress pair force uses sigma + beta S, with a "
               "skew S chosen so that the force is the adjoint of the rpic velocity gradient and "
               "exerts no torque where beta = 1; refused in axisymmetry, with Contact.bodies unless "
               "Contact.gateKinematics is set, and with boundary particles behind a mesh body "
               "(CODE_DESCRIPTION 6.5, reports/velocity_gradient_corrections_2026-10-29.md §5.1)",
       attr="rpic_force", check=False),
    _k("Solver.fullForce", SOLID, default="false",
       meaning="with kernelCorrection true: the stress pair force uses s L, L the regularised inverse "
               "that the full correction applies to the velocity gradient, so that the force is the "
               "adjoint of the corrected gradient (Bonet and Lok 1999) and exerts no torque where no "
               "direction of L is regularised; with kernelCorrection 'congruence' it uses C s M, the "
               "adjoint of C G M, which exerts no torque on any particle; under "
               "Contact.gateKinematics L (or C and M) is formed from the "
               "moment matrix of the pairs of the particle's own body; refused in axisymmetry, with "
               "Contact.bodies unless Contact.gateKinematics is set, and with boundary particles "
               "behind a mesh body (CODE_DESCRIPTION 6.5, plans/PLAN_rpic_vs_full_2026-10-29.md)",
       attr="full_force", check=False),
    _k("Solver.rotationCompletion", SOLID, default="false",
       meaning="with kernelCorrection true, in 3D: the rotation-completed guarded correction "
               "G L + Omega (I - E_s L), with L the regularised inverse of the full correction and "
               "Omega the spin of the rpic solve (tr E_s I - E_s) omega = axial(G - G^T) of the "
               "uncorrected gradient G; the added term vanishes where the guard does not act (E_s L = I) "
               "and is switched off where that solve is singular (a collinear stencil); it restores "
               "the exact rigid rotation on a sheet one particle thick, which the guard alone gets "
               "wrong; the force is that of the full correction (Solver.fullForce), which is not the "
               "adjoint of the added term; refused in 2D and axisymmetry (CODE_DESCRIPTION 6.5)",
       attr="rotation_completion", check=False),
    _k("Solver.riemannSolver", SOLID, default="false",
       meaning="pairwise approximate acoustic Riemann solver along the pair line of centres",
       attr="riemann_solver", check=False),
    _k("Solver.riemannSoundSpeed", SOLID, _one_of("reference", "current"),
       "Solver.riemannSoundSpeed must be 'reference' or 'current'", default='"reference"',
       meaning="the wave speed in the impedance rho c of the Riemann solver: 'reference', the "
               "material's fixed c_p = sqrt((K + 4/3 G) / rho0); 'current', the particle's present "
               "signal speed for the state-dependent EOS (low density foam, Mie-Grueneisen, HJC, "
               "the same speeds that bound the time step), c_p for the others (CODE_DESCRIPTION 6.8)",
       attr="riemann_sound_speed", check="reference"),
    _k("Solver.bulkViscosity.quadratic", SOLID, default="0",
       meaning="C_Q of the von Neumann-Richtmyer q = C_Q rho l^2 (div v)^2 in compression",
       attr="bulk_q", check=0.0),
    _k("Solver.bulkViscosity.lengthScale", SOLID, _one_of("dx0", "h"),
       "the bulk-viscosity length is 'dx0' or 'h', read only by the specialised solid step",
       default='"dx0"', meaning='the length l in q: "dx0" or "h"', attr="bulk_len", check="dx0"),
    _k("Solver.artificialViscosity.alpha", SOLID, default="0",
       meaning="alpha of Monaghan's Pi_ij (the linear term)", attr="av_alpha", check=0.0),
    _k("Solver.artificialViscosity.beta", SOLID, default="0",
       meaning="beta of Monaghan's Pi_ij (the quadratic term)", attr="av_beta", check=0.0),
    _k("Solver.artificialViscosity.epsilon", SOLID, None,
       "Monaghan's epsilon is read only by the specialised solid step", default="0.01",
       meaning="epsilon of mu_ij = h v.r / (r^2 + epsilon h^2)", attr="av_eps", check=0.01),
    _k("Solver.stiffness", ALL, default="c0^2 rho0 / gamma",
       meaning="used only for the rotating patch's initial pressure field"),
    _k("Solver.acceptWarnings", SOLID, default="[]",
       meaning="list of deck_check warning codes that this deck intentionally accepts"),
    # ------------------------------------------------------------------ Load
    _k("Load.gravitation", ALL, default="[0, 0, 0]", meaning="body acceleration",
       attr="gravity", check=[0.0, 0.0, 0.0]),
    _k("Load.rampTime", ALL, default="0",
       meaning="smoothstep ramp of the displacement constraints", attr="ramp_time", check=0.0),
    # ------------------------------------------------------------- Diffusion
    _k("Diffusion.delta", ALL, default="0", meaning="delta of the delta-SPH density diffusion",
       attr="delta_sph", check=0.0),
    _k("Diffusion.pairs", SOLID, None,
       "the diffusion pair set is read only by the specialised solid step",
       default='"samematerial"', meaning='pairs the diffusion acts over: "samematerial" or "all"',
       attr="delta_pairs", check="samematerial"),
    _k("Diffusion.workIntoIE", SOLID, None,
       "where the diffusion's work goes is evaluated only in the solid step",
       default="true",
       meaning="true: the diffusion does not change e_int and its pressure work WD is only reported; "
               "false: WD is taken out of e_int and banked as a store, which does not conserve the "
               "energy of the particles"),
    _k("Diffusion.gamma.coefficient", ALL, _zero, "gamma-SPH is not implemented", default="0",
       meaning="must be 0: gamma-SPH is not implemented"),
    _k("Diffusion.gamma.*", NONE, None, "gamma-SPH is not implemented",
       meaning="not implemented"),
    # -------------------------------------------------------------- Shifting
    _k("Shifting.enabled", ALL, default="true (the card absent: off)",
       meaning="particle shifting; omitting the card turns it off", attr="pst_enabled", check=False),
    _k("Shifting.R", ALL, default="0.2", meaning="R of the tensile correction 1 + R (W/W(dx0))^n",
       attr="pst_r", check=0.2),
    _k("Shifting.n", ALL, default="4", meaning="n of the tensile correction", attr="pst_n", check=4),
    _k("Shifting.maxShift", ALL, default="0.05",
       meaning="displacement cap per step, in units of dx0", attr="pst_max_shift", check=0.05),
    _k("Shifting.lambdaLo", ALL, default="0.4 (sun), 0.2 (colle)",
       meaning="below it, no shift", attr="pst_lambda_lo", check=0.4),
    _k("Shifting.lambdaHi", ALL, default="0.75",
       meaning="between lambdaLo and it, the tangential part of the shift only",
       attr="pst_lambda_hi", check=0.75),
    _k("Shifting.aleMomentum", ALL, default="true", meaning="ALE transport of momentum",
       attr="pst_ale_momentum", check=True),
    _k("Shifting.mode", SOLID, _one_of("sun", "colle"), "the shift is 'sun' or 'colle'",
       default='"sun"',
       meaning='"sun" (position correction) or "colle" (shifting velocity; solid step only)',
       attr="pst_mode", check="sun"),
    _k("Shifting.maMode", SOLID, _one_of("local", "fixed", "global"),
       "the Mach mode is 'local', 'fixed' or 'global'", default='"local"',
       meaning='reference Mach number: |v_i|/c0, max|v|/c0, or maFixed',
       attr="pst_ma_mode", check="local"),
    _k("Shifting.maFixed", SOLID, default="0.1", meaning="the fixed Mach number",
       attr="pst_ma_fixed", check=0.1),
    _k("Shifting.pairs", SOLID, _one_of("all", "sameMaterial"),
       "Shifting.pairs must be 'all' or 'sameMaterial'", default='"all"',
       meaning="the neighbours the shift, the surface indicator lambda and its gradient are "
               "summed over: 'all', or 'sameMaterial', so that a material interface acts on the "
               "shift as a free surface and no particle is moved into a body of another material",
       attr="pst_pairs", check="all"),
    _k("Shifting.surfaceShift", SOLID, _one_of("tangential", "none"),
       "the surface shift is 'tangential' or 'none'", default='"tangential"',
       meaning='"tangential", or "none": no shift for lambda below lambdaHi',
       attr="pst_surface_shift", check="tangential"),
    _k("Shifting.clamp", SOLID, _one_of("displacement", "velocity", "both"),
       "the clamp is 'displacement', 'velocity' or 'both'",
       default='"both" under colle unless maMode is fixed, else "displacement"',
       meaning='"displacement" caps |dr|, "velocity" caps |dv| at mDelta |v_i|, or "both"',
       attr="pst_clamp", check="displacement"),
    _k("Shifting.mDelta", SOLID, default="0.4", meaning="fraction of the velocity clamp",
       attr="pst_m_delta", check=0.4),
    _k("Shifting.aleHistory", SOLID, default="true",
       meaning="ALE transport of the deviatoric stress, the history variables and e_int "
               "", attr="pst_ale_history", check=True),
    _k("Shifting.aleEnergy", SOLID, default="true",
       meaning="ALE transport of e_int into the particle state; if false, banked in ie_ale without modifying e_int",
       attr="pst_ale_energy", check=True),
    _k("Shifting.aleDiffusion", SOLID, default="1.0",
       meaning="xi of the upwind diffusion of the e_int transport", attr="pst_ale_diffusion",
       check=1.0),
    _k("Shifting.aleAdvection", SOLID, default='"sameMaterial"',
       meaning="operand of the ALE advection of e_int, the stress and the history variables: "
               "'sameMaterial' (rho_j du_j over same-material pairs; default), "
               "'neighbour' (the same over all pairs) or 'ownShift' (the particle's "
               "own rho_i du_i)",
       attr="pst_ale_advection", check="sameMaterial"),
    _k("Shifting.aleEnergyConservative", SOLID, default="false",
       meaning="global fix-up making the e_int advection conserve Sum m e",
       attr="pst_ale_e_conservative", check=False),
    _k("Shifting.lEigTolLam", SOLID, default="0.02",
       meaning="eigenvalue guard of the regularised inverse L used for grad lambda"),
    _k("Shifting.normal", SOLID, _one_of("gradlam"),
       "only the grad-lambda surface normal is implemented", default='"gradlam"',
       meaning="only the grad-lambda surface normal"),
    _k("Shifting.initialRelaxation", ALL, default="0",
       meaning="at most this many passes of the shift's own drive, -beta h_i^2 S_i, applied to "
               "the body at rest before t = 0, so that particles laid from a mesh start at a "
               "fixed point of the shift", attr="pst_relax_steps", check=0),
    _k("Shifting.initialRelaxationTolerance", ALL, default="0.03",
       meaning="the relaxation stops when the largest h_i^2 |S_i| / dx_i falls below this",
       attr="pst_relax_tol", check=0.03),
    _k("Shifting.gripHold", ALL, default="0",
       meaning="hold still the surface particles within this many of their own spacings of "
               "a gripped particle", attr="pst_grip_hold", check=0.0),
    # ------------------------------------------------------------- Hourglass
    _k("Hourglass.alpha", ALL, default="0", meaning="amplitude of the rate damper, for every "
       "material without its own hourglassAlpha; the damper acts within a material only",
       attr="hourglass_alpha", check=0.0),
    _k("Hourglass.form", SOLID, _one_of("rate", "rate_gated", "rate_bounded", "gnogA", "rayleigh", "mm_viscous", "epj_viscous"),
       "Hourglass.form must be 'rate', 'rate_gated', 'rate_bounded', 'rayleigh', 'gnogA', 'mm_viscous' or 'epj_viscous'",
       default='"rate"', meaning='"rate", the rate damper; "rate_gated", the rate damper with a pair '
       'passed only while its non-affine and its full normal velocity have one sign; "rate_bounded", the gen_minmod '
       'bounded sign-definite rate damper with local star-rate limiter, the fast Rayleigh damper of the CPC article, '
       'which needs superTimeStepping.mode "subcycle" (reports/hourglass_fast_sign_definite_2026-12-08.md); '
       '"rayleigh", the damper derived from the '
       'dissipation function R = 1/4 sum K_ij delta_ij^2 (f = -dR/dv, so that it never adds '
       'energy; src/warp_sph/hg_rayleigh.py); or "gnogA", the accumulated penalty '
       'acceleration of Zhang et al. (2026, SPH-GNOG-A), rotated each step by the average rotation '
       'of all particles, in place of the damper; "rayleigh" needs superTimeStepping.mode '
       '"subcycle" and is refused with a per-particle smoothing length, boundary particles and a '
       'kernel correction other than "off" or "full"; '
       '"mm_viscous" and "epj_viscous" are the viscous position-error forms of Ganzenmueller '
       '(2015) and Mohseni-Mofidi and Bierwisch (2021), gated with < 0 and <= 0, with alpha '
       'carrying zeta, for the comparison study of the hourglass article '
       '(src/warp_sph/hg_poserr.py; sub-stepped only, planar or axisymmetric, one smoothing '
       'length, no boundary particles); '
       '"gnogA" is refused with a damper amplitude, in '
       'axisymmetry, with symmetry planes and with boundary particles behind a mesh body '
       '(CODE_DESCRIPTION 6.9, plans/PLAN_rpic_vs_full_2026-10-29.md, step 4)',
       attr="hourglass_form", check="rate"),
    _k("Hourglass.limiterBeta", SOLID,
       lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0,
       "Hourglass.limiterBeta must be in [0, 1]", default="0.5",
       meaning='overshoot parameter beta in [0, 1] for Hourglass.form "rate_bounded" '
               '(beta=0 recovers minmod; upper bound C = 1 + beta)',
       attr="hourglass_limiter_beta", check=0.5),
    _k("Hourglass.limiter", SOLID, _one_of("gen_minmod"),
       "Hourglass.limiter must be 'gen_minmod'; the van Albada limiters were removed on 2026-12-09 "
       "(reports/hourglass_fast_sign_definite_2026-12-08.md)", default='"gen_minmod"',
       meaning='the limiter of Hourglass.form "rate_bounded": "gen_minmod", the asymmetric '
               'generalized minmod with the overshoot Hourglass.limiterBeta, the only one implemented',
       attr=None),
    _k("Hourglass.xiG", SOLID, default="2",
       meaning='the coefficient xi_G of the penalty of Hourglass.form "gnogA" (Zhang et al. 2026)',
       attr="hourglass_xi_g", check=2.0),
    _k("Hourglass.reanchorEvery", SOLID,
       lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= -1,
       "Hourglass.reanchorEvery must be an integer of at least -1", default="0",
       meaning='with Hourglass.form "mm_viscous" or "epj_viscous": re-anchor the reference '
               'configuration every n steps; 0 never; -1 whenever a pair has moved dx0/2 against '
               'it (Ganzenmueller, EPJ ST 2015, section 4.2)'),
    _k("Hourglass.saturate", SOLID, _falsy, "the saturating damper is not implemented",
       default="false", meaning="must be false: not implemented"),
    _k("Hourglass.adaptive.*", NONE, None, "the adaptive hourglass controller is not implemented",
       meaning="not implemented"),
    _k("Hourglass.superTimeStepping.mode", SOLID, _one_of("subcycle"),
       "only the 'subcycle' sub-stepping is implemented", default="off",
       meaning='"subcycle": the damper sub-stepped between two half kicks',
       attr="hg_sts_mode", check="off"),
    _k("Hourglass.superTimeStepping.split", SOLID, _one_of("kick", "pre", "start"),
       "Hourglass.superTimeStepping.split must be 'kick', 'pre' or 'start'", default='"kick"',
       meaning='where the sub-stepped damper sits in the step: "kick", over dt between the two '
               'half kicks; "pre", before the kick over (dt_prev + dt)/2, the stress of the step '
               'being formed from the undamped velocity; "start", at the start of the step over '
               'dt_prev, before the velocity gradient, the Strang splitting with the halves of '
               'consecutive steps merged (the hourglass article, Section 4.6)'),
    _k("Hourglass.superTimeStepping.applyEvery", SOLID,
       lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
       "Hourglass.superTimeStepping.applyEvery must be an integer of at least 1", default="1",
       meaning='with split "start": acoustic steps per merged Strang damper step (tau sums dt '
               'over the m steps since the previous damper call, with m dt_0 / 2 at step 0)'),
    _k("Hourglass.superTimeStepping.integrator", SOLID, _one_of("explicit", "implicit"),
       "Hourglass.superTimeStepping.integrator must be 'explicit' or 'implicit'",
       default='"explicit"',
       meaning='"explicit", forward Euler sub-steps; "implicit", one backward Euler step solved by '
               'preconditioned conjugate gradients, for Hourglass.form "rayleigh" only (ignored '
               'for the other forms), unconditionally stable and dissipative'),
    _k("Hourglass.superTimeStepping.holdConstrained", SOLID, lambda v: isinstance(v, bool),
       "Hourglass.superTimeStepping.holdConstrained must be true or false", default="false",
       meaning='true: the sub-stepped damper sees the components a displacement constraint '
               'prescribes at their velocity at the start of the step (the prescribed one, without '
               'the half kick of split "kick"), gives them no acceleration, returns them unchanged, '
               'and books the work of a moving constraint through the damper into HE and the '
               'constraint work; false: the damper moves the constrained particles until the '
               'constraint resets them at the end of the step'),
    _k("Hourglass.superTimeStepping.cgTol", SOLID, default="1e-5",
       meaning='relative residual of the conjugate-gradient solve of the implicit integrator'),
    _k("Hourglass.superTimeStepping.cgStart", SOLID, _one_of("v", "zero"),
       "Hourglass.superTimeStepping.cgStart must be 'v' or 'zero'", default='"v"',
       meaning='initial iterate of the implicit CG solve: "v" (current velocity) or "zero" (0)'),
    _k("Hourglass.superTimeStepping.cgIters", SOLID, default="0",
       meaning='fixed CG iteration count when positive (no convergence test); 0 runs to cgTol'),
    _k("Hourglass.superTimeStepping.precondEvery", SOLID, default="1",
       meaning='steps between recomputing the 3x3 block-Jacobi preconditioner (recomputed early if tau changes by > 10%)'),
    _k("Hourglass.superTimeStepping.count", SOLID, _one_of("lattice", "measured"),
       "Hourglass.superTimeStepping.count must be 'lattice' or 'measured'", default='"lattice"',
       meaning='"lattice": the sub-step count from the fixed lattice rate alpha (c_p/h) S, times '
               'the axis factor in axisymmetry; "measured": from the largest eigenvalue of the '
               'damper operator, estimated by a warm-started power iteration every countEvery '
               'steps, times countSafety'),
    _k("Hourglass.superTimeStepping.countEvery", SOLID, default="5",
       meaning='with count "measured": steps between two estimates of the largest eigenvalue'),
    _k("Hourglass.superTimeStepping.countSafety", SOLID, default="1.3",
       meaning='with count "measured": factor on the estimated largest eigenvalue'),
    _k("Hourglass.superTimeStepping.stages", SOLID, default="0 (automatic)",
       meaning="number of sub-steps, at most 32", attr="hg_sts_stages", check=0),
    _k("Hourglass.superTimeStepping.refreshGradV", SOLID, default="true",
       meaning="recompute grad v after the first half kick", attr="hg_sts_refresh", check=True),
    _k("Hourglass.superTimeStepping.safety", SOLID, _equals(0.8),
       "the sub-stepping safety factor is fixed at 0.8", default="0.8", meaning="only 0.8"),
    # ---------------------------------------------------------------- Erosion
    _k("Erosion.mode", SOLID, _one_of("off", "cap"),
       "only the 'cap' erosion mode is implemented", default='"off"',
       meaning='"off" or "cap": clamp J = V rho0/m into the window', attr="erosion_mode",
       check="off"),
    _k("Erosion.minVolumeRatio", SOLID, default="0.3", meaning="lower bound of J",
       attr="erosion_min_v", check=0.3),
    _k("Erosion.maxVolumeRatio", SOLID, default="5.0", meaning="upper bound of J",
       attr="erosion_max_v", check=5.0),
    _k("Erosion.maxPlasticStrain", SOLID, _zero,
       "erosion by plastic strain is not implemented", default="0",
       meaning="must be 0: not implemented"),
    # ---------------------------------------------------------------- Contact
    _k("Contact.bodies", SOLID, _one_of("weld", "frictionless"),
       "Contact.bodies is 'weld' or 'frictionless'", default='"weld"',
       meaning='"weld": bodies that touch interact as one body; "frictionless": across two '
               'bodies (the blocks\' body key, by default their objectId) a stress pair force '
               'that pulls the pair together is dropped, one that pushes it apart is passed '
               'whole, and no hourglass or Morris term is passed (CODE_DESCRIPTION 6.8)',
       attr="contact_bodies", check="weld"),
    _k("Contact.maxVolumeRatio", SOLID, default="0 (off)",
       meaning="R > 0: the neighbour list leaves out a pair of two materials whose volumes differ "
               "by more than the ratio R, so that an expanded detonation-product particle, which "
               "keeps its smoothing length, does not dominate the sums of a metal particle "
               "(CODE_DESCRIPTION 6.8)",
       attr="contact_max_volume_ratio", check=0.0),
    _k("Contact.gateKinematics", SOLID, default="false",
       meaning="with Contact.bodies \"frictionless\": the velocity gradient and the volume "
               "rate of a particle sum only over neighbours of its own body, so that the "
               "sliding of another body is not read as strain; needs Solver.riemannSolver "
               "or Monaghan's artificial viscosity to hold the bodies apart "
               "(CODE_DESCRIPTION 6.8)",
       attr="contact_gate_kinematics", check=False),
    _k("Contact.tangential", SOLID, _one_of("kept", "dropped"),
       "Contact.tangential must be 'kept' or 'dropped'", default='"kept"',
       meaning="with Contact.bodies \"frictionless\": 'kept', a pushing pair force of two bodies "
               "is kept whole, its tangential part (the shear stress of both bodies) included; "
               "'dropped', it is projected onto the pair line, f <- (f . r_hat) r_hat, so that "
               "the contact transmits no shear (CODE_DESCRIPTION 6.8)",
       attr="contact_tangential", check="kept"),
    _k("Contact.riemannNormal", SOLID, _one_of("pairline", "interface"),
       "Contact.riemannNormal must be 'pairLine' or 'interface'", default='"pairLine"',
       meaning="with Contact.bodies \"frictionless\" and Solver.riemannSolver: 'pairLine', the "
               "Riemann interface pressure uses (v_j - v_i) . r_hat along each pair line; "
               "'interface', on cross-body pairs it uses (v_j - v_i) . n_ij along the "
               "antisymmetric interface normal n_ij = normalize(n_i - n_j) from each particle's "
               "own-body inward surface normal n_i, so tangential sliding produces no Riemann "
               "dissipation (CODE_DESCRIPTION 6.8)",
       attr="contact_riemann_normal", check="pairline"),
    _k("Contact.penalty", SOLID, default="false",
       meaning="with Contact.bodies \"frictionless\": replace the cross-body stress/Riemann pair "
               "force with a symmetric reduced-mass normal spring-dashpot penalty force on "
               "overlap r < dx0 (CODE_DESCRIPTION 6.8)",
       attr="contact_penalty", check=False),
    # ------------------------------------------------------- Burn, Detonators
    _k("Burn.width", SOLID, default="1.5",
       meaning="b of the programmed burn's lighting-time fraction F1 = (t - t_l) D / (b L)"),
    _k("Burn.lengthScale", SOLID, _one_of("dx0", "h"), "the burn length is 'dx0' or 'h'",
       default='"dx0"', meaning='L of F1: "dx0" or "h"'),
    _k("Burn.volumeBurn", SOLID, default="true",
       meaning="light compressed explosive by F2 = (1 - V)/(1 - V_CJ) as well"),
    _k("Burn.*", NONE, None,
       "the Burn card has only width, lengthScale and volumeBurn",
       meaning="not read"),
    _k("Detonators[].point", ALL, default="[0, 0, 0]",
       meaning="lighting point of the programmed burn; t_l = t_d + |x_0 - x_d| / D"),
    _k("Detonators[].time", ALL, default="0", meaning="lighting time t_d of the detonator"),
    # ---------------------------------------------------------------- Output
    _k("Output.netcdf", ALL, default="false", meaning="write the AMBER NetCDF trajectory"),
    _k("Output.interval", ALL, default="1",
       meaning="frames every interval x stepsPerRenderUpdate steps"),
    _k("Output.timeInterval", ALL, default="none",
       meaning="frames every timeInterval of simulated time, at the first step that reaches "
               "each multiple; replaces Output.interval for the NetCDF frames"),
    _k("Output.restart", ALL, default="false",
       meaning="with Output.netcdf, write the restart file <scene>_restart.nc beside the frames: "
               "the complete state in device order, from which run_warp.py --restart continues "
               "bit-identically (restart.py)"),
    _k("Output.rpicDiagnostics", ALL, default="false",
       meaning="with Output.netcdf, write per particle the diagnostics of the velocity-gradient "
               "correction: beta, the smallest eigenvalue of E, the smallest eigenvalue and the "
               "condition number of K, the size of the correction against the bare gradient, the "
               "neighbour count, the rpic spin and the norm of the bare gradient"),
    _k("Output.restartEvery", ALL, default="1",
       meaning="write the restart with every restartEvery-th NetCDF frame, the first included"),
    _k("Output.mesh", ALL, default="true",
       meaning="with Output.netcdf, write the mesh bodies and shell bodies as triangle surfaces "
               "(mesh_<frame>.vtp and mesh.pvd), one file with each NetCDF frame"),
    _k("Output.meshDir", ALL, default="<scene>_mesh", meaning="directory of the mesh files"),
    _k("Output.constraints", ALL, default="true",
       meaning="write the constraint force and displacement files"),
    _k("Output.constraintsInterval", ALL, default="1", meaning="steps between their rows"),
    _k("Output.metrics", ALL, default="true",
       meaning="write the global metrics <scene>_metrics.csv: the energy stores, the parts of IE, "
               "the linear and the angular momentum (metrics_log.py)"),
    _k("Output.metricsInterval", ALL, default="100", meaning="steps between its rows"),
    _k("Output.probes", ALL, default="[]",
       meaning="point probes written to <scene>_probes.csv: per probe the mass-weighted mean position "
               "and velocity of the particles it selects (probe_log.py)"),
    _k("Output.probes[].name", ALL, default="probe_<k>", meaning="column prefix of the probe"),
    _k("Output.probes[].region", ALL, default="required",
       meaning="[[lower], [upper]]: particles selected once, against their initial positions"),
    _k("Output.probesInterval", ALL, default="5", meaning="steps between the rows of the probe file"),
    _k("Output.colorField", ALL, meaning="accepted and ignored (the viewer has its own options)"),
    _k("Output.cameraMode", ALL, meaning="accepted and ignored"),
    _k("Output.invisibleObjects", ALL, meaning="accepted and ignored"),
    _k("Output.txt", ALL, _falsy, "the extended-XYZ dump is unsupported; only NetCDF is supported",
       meaning="must be false: unsupported (only NetCDF is supported)"),
    _k("Output.ply", ALL, _falsy, "the PLY dump is not implemented",
       meaning="must be false: not implemented"),
    _k("Output.obj", ALL, _falsy, "the OBJ dump is not implemented",
       meaning="must be false: not implemented"),
    _k("Output.frame", ALL, _falsy, "the PNG frames are not implemented",
       meaning="must be false: not implemented"),
    _k("Output.relaxationNetcdf", ALL, default="false",
       meaning="write the passes of initialRelaxation, with each particle's residual, to "
               "<scene>_relaxation_warp.nc", attr="relax_netcdf", check=False),
    _k("Output.relaxationInterval", NONE, None,
       "the relaxation output is not implemented", meaning="not implemented"),
    _k("Output.deformationGradient", ALL, _falsy, "the deformation gradient is not integrated",
       meaning="must be false: not implemented"),
    # ------------------------------------------------------ blocks, constraints
    _k("ParticlesFile", ALL,
       meaning="NetCDF file of the preprocessor (position, velocity, density, object_id, and "
               "area or volume): its particles replace the blocks' lattices, each with the "
               "spacing of its area or volume and h_i = supportRadiusFactor/2 times it"),
    _k("FluidBlocks[].rotVelocity", ALL, _z_rotation,
       "rotVelocity is [0, 0, omega]: only a rotation about z is implemented; orient the body so that its spin axis is z",
       meaning="[0, 0, omega]: solid-body rotation v = omega x (x - centroid), with the rotating patch's pressure field"),
    _k("SolidBlocks[].rotVelocity", ALL, _z_rotation,
       "rotVelocity is [0, 0, omega]: only a rotation about z is implemented; orient the body so that its spin axis is z",
       meaning="[0, 0, omega]: solid-body rotation v = omega x (x - c) about the mass centre c of the block's particles, without pressure modification"),
    _k("FluidBlocks[].divVelocity", ALL,
       meaning="number or vector: v += divVelocity (x - c), a uniform dilatation rate, added to rotVelocity; c the mass centre of a solid block's particles"),
    _k("SolidBlocks[].divVelocity", ALL, meaning="as for FluidBlocks"),
] + [_k(f"{b}[].{k}", ALL, meaning=m, default=d)
     for b in ("FluidBlocks", "SolidBlocks")
     for k, d, m in (("objectId", "0", "group tag, written to the output"),
                     ("body", "the objectId", "the body the block belongs to, for Contact.bodies: "
                                              "blocks of one body interact as one"),
                     ("start", "[0, 0, 0]", "lower corner of the box the lattice is laid in"),
                     ("end", "[1, 1, 1]", "upper corner of that box"),
                     ("translation", "[0, 0, 0]", "added to start"),
                     ("scale", "[1, 1, 1]", "multiplies end - start"),
                     ("velocity", "[0, 0, 0]", "initial velocity"),
                     ("density", "the material's density0", "initial density; m = rho V0"),
                     ("color", "[200, 120, 60]", "RGB 0-255"),
                     ("material", "the first material", "name of the block's material"),
                     ("materialFrame", "the material's frame", "initial 3x3 orientation matrix R"),
                     ("shape.*", "none", "carve the lattice: dogbone, dogbone3d, dogboneaxi, "
                                         "circle, sphere, cylinder"))] + [
    _k("Constraints[].name", ALL, default="constraint_<k>", meaning="name in the output files"),
    _k("Constraints[].region*", ALL, default="required",
       meaning="[[lower], [upper]]: particles selected once, against their initial positions"),
    _k("Constraints[].components", ALL, default='"xyz"',
       meaning="constrained components: any of x, y, z, xy, xz, yz, xyz"),
    _k("Constraints[].displacement", ALL, default="[0, 0, 0]",
       meaning="displacement reached at the end of Load.rampTime, then held"),
    # ----------------------------------------------------------- MeshBodies
    _k("MeshBodies[].wallModel", ALL, _one_of("penalty", "particles"),
       'wallModel is "penalty" or "particles"', default='"penalty"',
       meaning='"particles": boundary particles behind the surface in place of the penalty '
               'contact, a frictionless wall that does not pull, on static, rigid and '
               'kinematic bodies, with a penalty backstop of envelope dx0/4 '
               '(CODE_DESCRIPTION §4.6)'),
    _k("MeshBodies[].boundaryOrigin", ALL, default="the first block's start + translation",
       meaning="a site of the material lattice; the boundary particles are laid on that lattice"),
    _k("MeshBodies[].*", ALL, meaning="triangle-mesh bodies (CODE_DESCRIPTION §4.6)"),
    # ---------------------------------------------------------- ShellBodies
    _k("ShellBodies[].*", ALL, meaning="thin-walled elastoplastic shell bodies with two-way "
                                       "FSI coupling (CODE_DESCRIPTION §4.6.1)"),
    # ----------------------------------------------------------- BlastSolver
    _k("BlastSolver.enabled", ALL, default=False, meaning="coupled 3D Eulerian compressible blast CFD solver"),
    _k("BlastSolver.grid.origin", ALL, default="[0.0, 0.0, 0.0]", meaning="Cartesian grid origin [x0, y0, z0]"),
    _k("BlastSolver.grid.spacing", ALL, meaning="Cartesian cell spacing [dx, dy, dz]"),
    _k("BlastSolver.grid.cells", ALL, meaning="Cartesian cell counts [nx, ny, nz]"),
    _k("BlastSolver.grid.cfl", ALL, default=0.35, meaning="CFD acoustic CFL safety coefficient"),
    _k("BlastSolver.air.gamma", ALL, default=1.4, meaning="ambient air ideal gas ratio of specific heats"),
    _k("BlastSolver.air.density", ALL, default=1.225e-9, meaning="ambient air density"),
    _k("BlastSolver.air.pressure", ALL, default=1.01325e-4, meaning="ambient air static pressure"),
    _k("BlastSolver.charge.type", ALL, default="cylinder", meaning="explosive charge geometry: cylinder or sphere"),
    _k("BlastSolver.charge.preset", ALL, default="HE8701_MM_GPA_MS", meaning="calibrated JWL explosive preset name"),
    _k("BlastSolver.charge.xRange", ALL, default="[0.0, 60.0]", meaning="cylindrical charge axial extent [xmin, xmax]"),
    _k("BlastSolver.charge.center", ALL, default="[0.0, 0.0, 0.0]", meaning="spherical charge center"),
    _k("BlastSolver.charge.radius", ALL, default=36.0, meaning="explosive charge radius"),
    _k("BlastSolver.charge.detonationPosition", ALL, default="[0.0, 0.0, 0.0]", meaning="ignition / detonator coordinates"),
    _k("BlastSolver.charge.detonationTime", ALL, default=0.0, meaning="ignition time"),
    _k("BlastSolver.output.vtk", ALL, default=False, meaning="write structured VTK ImageData (.vti) snapshots"),
    _k("BlastSolver.output.interval", ALL, default=10, meaning="VTK output frequency in steps"),
    _k("BlastSolver.output.outputDir", ALL, default="cfd_blast", meaning="directory for blast VTK files, relative to the run directory"),
    _k("BlastSolver.coupling.referenceDensity", ALL,
       default="the smallest density0 of Materials[]",
       meaning="density used for the nominal cell mass of the coupler "
               "(nominal_cell_mass = referenceDensity x cell volume), below which a cut "
               "cell passes its face forces to its solid neighbours"),
    _k("BlastSolver.coupling.materials", ALL,
       default="all Materials[] names",
       meaning="material names whose particles are drawn onto the blast grid and receive "
               "the gas forces"),
    _k("BlastSolver.boundaryConditions.x_min", ALL, default="transmissive", meaning="boundary condition at x_min"),
    _k("BlastSolver.boundaryConditions.x_max", ALL, default="transmissive", meaning="boundary condition at x_max"),
    _k("BlastSolver.boundaryConditions.y_min", ALL, default="transmissive", meaning="boundary condition at y_min"),
    _k("BlastSolver.boundaryConditions.y_max", ALL, default="transmissive", meaning="boundary condition at y_max"),
    _k("BlastSolver.boundaryConditions.z_min", ALL, default="transmissive", meaning="boundary condition at z_min"),
    _k("BlastSolver.boundaryConditions.z_max", ALL, default="transmissive", meaning="boundary condition at z_max"),
    _k("BlastSolver.faceConsistency.enabled", ALL, default=False,
       meaning="scale the momentum part of gas-face MUSCL-HLLC fluxes next to solids so it never brings "
               "in more kinetic energy than the face energy flux admits (TODO item 77, remedy 1)"),
    _k("BlastSolver.faceConsistency.headroomGate", ALL, default="100 * (charge E0 + p_air / (gamma_air - 1))",
       meaning="internal-energy headroom density rho * (e_int - e_floor) below which a near-solid cell "
               "joins the kinetic-energy consistency limiting; gate misses must stay at zero"),
    # ------------------------------------------------------------- Materials
    _k("Materials[].name", ALL, default="mat_<k>", meaning="what a block's material key refers to"),
    _k("Materials[].density0", ALL, default="required", meaning="reference density rho0"),
    _k("Materials[].specificHeat", ALL, default="0 (Cp of the plasticity card if given)",
       meaning="c_v of T = T0 + (e_int - e_cold - e0)/c_v (JWL: of the products, "
               "CODE_DESCRIPTION §6.6); 0: the temperature stays T0"),
    _k("Materials[].riemannLimiter", SOLID, default="false",
       meaning="with Solver.riemannSolver, the Zhang-Hu-Adams limiter of the Riemann "
               "dissipation in pairs of two particles of this material: true (eta = 3) or eta "
               "(CODE_DESCRIPTION 6.8)"),
    _k("Materials[].meltCutoff", SOLID, default="false",
       meaning="true: a particle at or above the Johnson-Cook Tm of this material carries no "
               "tension (p = max(p, 0)) and no deviatoric stress, and its temperature in "
               "expansion is taken without the cold energy; needs Tm and specificHeat; reversible "
               "when the particle cools below Tm; no latent heat"),
    _k("Materials[].delta", SOLID, None,
       "a per-material delta is read only by the specialised solid step",
       default="Diffusion.delta", meaning="per-material delta of the delta-SPH diffusion"),
    _k("Materials[].hourglassAlpha", SOLID, None,
       "a per-material hourglass amplitude is read only by the specialised solid step",
       default="Hourglass.alpha", meaning="per-material amplitude of the rate damper, which "
       "acts between particles of this material only; 0 switches it off in the material"),
    _k("Materials[].eos.type", SOLID,
       _one_of("linear", "tait", "mie_gruneisen", "hjc", "jwl", "low_density_foam", "foam_plasticity"),
       "the EOS is 'linear', 'tait', 'mie_gruneisen', 'hjc', 'jwl', 'low_density_foam' or "
       "'foam_plasticity' (the aliases 'mg' and 'polynomial_mie_gruneisen' are not recognised)",
       default='"linear"',
       meaning='"linear", "tait", "mie_gruneisen", "hjc", "jwl", "low_density_foam" or "foam_plasticity"'),
] + [_k(f"Materials[].eos.{k}", ALL, meaning=m)
     for k, m in (("c0", "sound speed (Tait, Mie-Grueneisen; linear without a strength card)"),
                  ("exponent", "Tait exponent gamma (default 7)"),
                  ("s", "Mie-Grueneisen Hugoniot slope s"),
                  ("gamma0", "Mie-Grueneisen Gamma0"),
                  ("P0", "Mie-Grueneisen reference pressure (default 0)"),
                  ("e0", "reference specific internal energy (Mie-Grueneisen, JWL; default 0)"),
                  ("linearExpansion", "Mie-Grueneisen: drop C2, C3 in expansion (default true)"),
                  ("crushPressure", "HJC P_crush"), ("crushStrain", "HJC mu_crush"),
                  ("lockPressure", "HJC P_lock"), ("lockStrain", "HJC mu at P_lock"),
                  ("K1", "HJC K1"), ("K2", "HJC K2"), ("K3", "HJC K3"),
                  ("tensileStrength", "HJC tensile strength T"),
                  ("A", "JWL A; low density foam A, the crush stress the deviatoric strain adds"),
                  ("B", "JWL B; low density foam B, the crush stress of the skeleton"),
                  ("C", "low density foam C, the slope of the crush stress in eps_v = J - 1"),
                  ("nair", "low density foam air fraction n_air (default 1; 0 switches the cell "
                           "air off)"),
                  ("p0", "alias of P0; low density foam air pressure at the reference density "
                         "(default 0)"),
                  ("phi", "low density foam relative volume the cells collapse to"),
                  ("jMin", "low density foam floor of J, phi + jMin (1 - phi) (default 1e-3)"),
                  ("epsA", "low density foam deviatoric strain the hardening switch rises over "
                           "(default 0, a hard switch)"),
                  ("A0", "foam plasticity initial deviatoric yield strength A0"),
                  ("A1", "foam plasticity deviatoric hardening modulus A1"),
                  ("A2", "foam plasticity deviatoric hardening exponent A2"),
                  ("B0", "foam plasticity initial hydrostatic yield strength B0"),
                  ("B1", "foam plasticity hydrostatic hardening modulus B1"),
                  ("B2", "foam plasticity hydrostatic hardening exponent B2"),
                  ("beta", "foam plasticity non-associated flow parameter beta in [0, 1] (default 0)"),
                  ("R1", "JWL R1"), ("R2", "JWL R2"),
                  ("omega", "JWL omega"), ("detonationVelocity", "JWL detonation velocity D"),
                  ("cjDensity", "JWL Chapman-Jouguet density"),
                  ("cjTemperature", "JWL products' temperature at the Chapman-Jouguet state; "
                                    "required with a specificHeat (the products' c_v)"))] + [
    _k("Materials[].eos.bulkModulus", ALL,
       meaning="K of a linear EOS without a strength card (refused beside one)"),
    _k("Materials[].eos.spallPressure", ALL,
       meaning="threshold damage (DAMAGE_THRESHOLD): D = 1 when -p exceeds it"),
    _k("Materials[].eos.pMin", ALL,
       meaning="minimum pressure floor in EOS (clamping tension)"),
    _k("Materials[].eos.minPressure", ALL,
       meaning="alias of Materials[].eos.pMin"),
    _k("Materials[].eos.vMin", SOLID, default="0.1",
       meaning="JWL: floor of V = rho0/rho in the pressure and the sound speed"),
    _k("Materials[].strength", ALL, lambda v: v is None, "",
       meaning="its presence makes the material a solid"),
    _k("Materials[].strength.type", ALL, _one_of("hypoElastic", "orthotropic"),
       "the strength model is 'hypoElastic' or 'orthotropic'", default='"hypoElastic"', meaning='"hypoElastic" or "orthotropic"'),
    _k("Materials[].strength.youngsModulus", ALL, meaning="E"),
    _k("Materials[].strength.poissonRatio", ALL, meaning="nu"),
    _k("Materials[].strength.shearModulus", ALL, meaning="G (HJC)"),
    _k("Materials[].strength.E1", ALL, meaning="E1 (orthotropic)"),
    _k("Materials[].strength.E2", ALL, meaning="E2 (orthotropic)"),
    _k("Materials[].strength.E3", ALL, meaning="E3 (orthotropic)"),
    _k("Materials[].strength.nu12", ALL, meaning="nu12 (orthotropic)"),
    _k("Materials[].strength.nu23", ALL, meaning="nu23 (orthotropic)"),
    _k("Materials[].strength.nu31", ALL, meaning="nu31 (orthotropic)"),
    _k("Materials[].strength.G12", ALL, meaning="G12 (orthotropic)"),
    _k("Materials[].strength.G23", ALL, meaning="G23 (orthotropic)"),
    _k("Materials[].strength.G31", ALL, meaning="G31 (orthotropic)"),
    _k("Materials[].strength.materialFrame", ALL, meaning="3x3 initial orientation matrix (orthotropic)"),
    _k("Materials[].strength.plasticity", ALL, lambda v: v is None, "",
       meaning="null: no plasticity, also for a library material that has a card"),
    _k("Materials[].strength.plasticity.model", ALL,
       _one_of("linear", "johnson_cook", "hjc", "zerilli_armstrong", "low_density_foam", "foam_plasticity"),
       "the plasticity is 'linear', 'johnson_cook', 'hjc', 'zerilli_armstrong', "
       "'low_density_foam' or 'foam_plasticity' ('hollomon' and 'power_law' are not implemented); "
       "the foam models pair with their matching eos", default='"linear"',
       meaning='"linear", "johnson_cook", "hjc", "zerilli_armstrong", "low_density_foam" or "foam_plasticity"'),
] + [_k(f"Materials[].strength.plasticity.{k}", ALL, meaning=m)
     for k, m in (("yieldStress", "sigma_y0 (linear); alias of A"),
                  ("hardeningModulus", "H (linear); alias of B"),
                  ("yieldStrain", "eps_y (linear): sigma_y0 = E * eps_y"),
                  ("tangentModulusRatio", "r = E_t / E (linear): H = E * r / (1 - r)"),
                  ("A", "Johnson-Cook A; HJC A (normalised)"), ("B", "Johnson-Cook B; HJC B"),
                  ("n", "Johnson-Cook n; Zerilli-Armstrong n (default 1)"), ("C", "rate coefficient C (Johnson-Cook, HJC)"),
                  ("eps0_dot", "reference strain rate (default 0.001)"),
                  ("T0", "Johnson-Cook and Zerilli-Armstrong T0 (default 293)"), ("Tm", "Johnson-Cook T_m"),
                  ("m", "Johnson-Cook thermal exponent m"),
                  ("Cp", "fallback for Materials[].specificHeat"),
                  ("chi", "Taylor-Quinney factor; deprecated / inert (full conversion assumed)"),
                  ("fc", "HJC f_c"), ("N", "HJC N"), ("Smax", "HJC S_max (default 7)"),
                  ("C0", "Zerilli-Armstrong C0, the athermal stress (default 0)"),
                  ("C1", "Zerilli-Armstrong C1, the thermal stress of the bcc form (default 0)"),
                  ("C2", "Zerilli-Armstrong C2, the thermal hardening of the fcc form (default 0)"),
                  ("C3", "Zerilli-Armstrong C3, in 1/K (default 0)"),
                  ("C4", "Zerilli-Armstrong C4, in 1/K (default 0)"),
                  ("C5", "Zerilli-Armstrong C5, the athermal hardening of the bcc form (default 0)"))] + [_k(f"Materials[].strength.plasticity.scatter.{k}", SOLID, None,
        "the flow-stress scatter is read only by the specialised solid step", default=d, meaning=m)
     for k, d, m in (
         ("cv", "none", "a per-particle multiplier of the linear or Johnson-Cook flow stress, "
                        "drawn at load: lognormal of mean one, cv its coefficient of variation "
                        "(CODE_DESCRIPTION 6.6)"),
         ("correlationLength", "required with cv",
          "l of the Gaussian random field's correlation exp(-r^2 / 2 l^2), in deck lengths"),
         ("seed", "0", "seed of the field"))] + [
    _k("Materials[].damage.model", ALL,
       _one_of("none", "johnson_cook", "hjc", "cocks_ashby", "gradykipp", "grady_kipp", "threshold", "spall", "orthotropic",
               "cockcroft_latham"),
       "the damage model is 'none', 'johnson_cook', 'hjc', 'cocks_ashby', 'threshold', 'spall', 'orthotropic' "
       "or 'cockcroft_latham'",
       default='"none"', meaning='"none", "johnson_cook", "hjc", "cocks_ashby", "threshold", "orthotropic" or '
                                 '"cockcroft_latham"'),
] + [_k(f"Materials[].damage.{k}", ALL, meaning=m)
     for k, m in (("D1", "D1 (Johnson-Cook, HJC)"), ("D2", "D2"), ("D3", "Johnson-Cook D3"),
                  ("D4", "Johnson-Cook D4"), ("D5", "Johnson-Cook D5"),
                  ("EFMIN", "floor on the strain to failure"),
                  ("failureDisplacement", "Johnson-Cook, Cockcroft-Latham or orthotropic u_f of regularised "
                                          "softening; for Cockcroft-Latham the default 0 sets D = 1 at "
                                          "initiation"),
                  ("criticalWork", "Cockcroft-Latham W_cr, the critical plastic work per unit volume "
                                   "(stress unit of the deck): the particle fails once "
                                   "W = sum of max(sigma_1, 0) d eps_p reaches it; required, positive"),
                  ("c1", "Cocks-Ashby c1"), ("c2", "Cocks-Ashby c2"), ("c4", "Cocks-Ashby c4"),
                  ("c5", "Cocks-Ashby c5"), ("a1", "Cocks-Ashby a1 of D = tanh(a1 f)"),
                  ("fn0", "Chu-Needleman f_n0"), ("sigma_hM", "Chu-Needleman mean"),
                  ("sigma_hS", "Chu-Needleman standard deviation"),
                  ("m", "Cocks-Ashby m (default 4), or \"strength\": per particle from the "
                        "Johnson-Cook rate term, m = 1/C + ln(max(1, rate / eps0_dot))"),
                  ("f_max", "largest porosity"),
                  ("rateMode", "Cocks-Ashby driving rate"),
                  ("spallPressure", "Cocks-Ashby, Johnson-Cook and Cockcroft-Latham: D = 1 when -p exceeds it"),
                  ("XT", "longitudinal tensile strength (orthotropic)"),
                  ("XC", "longitudinal compressive strength (orthotropic)"),
                  ("YT", "transverse in-plane tensile strength (orthotropic)"),
                  ("YC", "transverse in-plane compressive strength (orthotropic)"),
                  ("ZT", "through-thickness tensile / delamination strength (orthotropic)"),
                  ("S12", "in-plane shear strength (orthotropic)"),
                  ("S23", "transverse shear strength 23 (orthotropic)"),
                  ("S31", "transverse shear strength 31 (orthotropic)"),
                  ("Gf_XT", "longitudinal tensile fracture energy (orthotropic)"),
                  ("Gf_XC", "longitudinal compressive fracture energy (orthotropic)"),
                  ("Gf_YT", "transverse in-plane tensile fracture energy (orthotropic)"),
                  ("Gf_YC", "transverse in-plane compressive fracture energy (orthotropic)"),
                  ("Gf_ZT", "through-thickness tensile / delamination fracture energy (orthotropic)"),
                  ("Gf_S12", "in-plane shear fracture energy (orthotropic)"),
                  ("Gf_S23", "transverse shear fracture energy 23 (orthotropic)"),
                  ("Gf_S31", "transverse shear fracture energy 31 (orthotropic)"),
                  ("Gf", "generic fracture energy (orthotropic fallback)"),
                  ("Gf_T", "tensile fracture energy (orthotropic fallback)"),
                  ("Gf_C", "compressive fracture energy (orthotropic fallback)"),
                  ("Gf_delam", "delamination fracture energy (orthotropic fallback)"),
                  ("Gf_shear", "shear fracture energy (orthotropic fallback)"),
                  ("criterion", "initiation criterion: 'hashin' or 'max_stress' (orthotropic)"))] + [
    _k("Materials[].damage.tension.model", SOLID, _one_of("gradyKipp"),
       "the tension card is 'gradyKipp', read only by the specialised solid step",
       meaning="gradyKipp, on an HJC material"),
] + [_k(f"Materials[].damage.tension.{k}", SOLID, None,
        "the Grady-Kipp card is read only by the specialised solid step", meaning=m)
     for k, m in (("m", "Weibull modulus (default 8)"),
                  ("referenceStrength", "strength of the reference specimen (default T)"),
                  ("referenceVolume", "volume of the reference specimen (required)"),
                  ("crackSpeedFactor", "crack speed / longitudinal speed (default 0.4)"),
                  ("flawCap", "D_t <= n_active / n (default true)"),
                  ("seed", "seed of the flaw draw (default 0)"),
                  ("crackGrowthLength", "a fixed crack-growth length R_s in deck units, not scaled "
                                        "with h (default: R_s = dx0/2; CODE_DESCRIPTION 6.7)"),
                  ("flawCellSize", "edge of a fixed grid of cubic cells that carry the flaws, "
                                   "anchored at the deck origin, 3D only (default: the Benz-Asphaug "
                                   "draw over the particles; CODE_DESCRIPTION 6.7)"),
                  ("flawsPerCell", "mean number of flaws per cell, the truncation of the grid "
                                   "flaws (needs flawCellSize; default ln N_c + 0.5772 for N_c = "
                                   "V_tot / flawCellSize^3)"))] + [
    _k("Materials[].damage.scatter.distribution", SOLID, _one_of("gumbel", "weibull", "lognormal"),
       "the failure-strain scatter's distribution is 'gumbel', 'weibull' or 'lognormal'",
       default='"gumbel"', meaning="marginal of the Johnson-Cook failure-strain multiplier; the "
       "Gumbel minimum has Mott's exponential hazard (CODE_DESCRIPTION 6.7)"),
] + [_k(f"Materials[].damage.scatter.{k}", SOLID, None,
        "the failure-strain scatter is read only by the specialised solid step", default=d, meaning=m)
     for k, d, m in (
         ("cv", "none", "a per-particle multiplier g of the Johnson-Cook failure strain, drawn at "
                        "load: mean one, cv its coefficient of variation; eps_f = max(g eps_f, "
                        "EFMIN) (CODE_DESCRIPTION 6.7)"),
         ("correlationLength", "required with cv",
          "l of the Gaussian random field's correlation exp(-r^2 / 2 l^2), in deck lengths"),
         ("seed", "0", "seed of the field, independent of the flow-stress scatter's"))]

#: Keys that have no effect on a deltaPlusSPH deck, and so pass there whatever their value.
SOLID_ONLY = ("Time.pairSoundSpeed", "Solver.dampingCoefficient", "Solver.objectiveRate",
              "Solver.kernelCorrection", "Solver.lEigTol", "Solver.riemannSolver", "Solver.riemannSoundSpeed", "Solver.bulkViscosity.*",
              "Solver.artificialViscosity.*", "Burn.*", "Load.rampTime", "Diffusion.pairs",
              "Hourglass.*", "VelocityLimit.*", "Erosion.*", "Output.deformationGradient",
              "Output.constraints", "Output.constraintsInterval", "Materials[].damage.*")

PATH_LETTER = {"solid": "S"}


def documented():
    """One row per key pattern, for the documentation: (card, pattern, paths summary, default,
    meaning).  The paths summary lists, per path, whether the key is honoured with any value
    (the letter), only with some values (the letter with an asterisk), or not at all."""
    rows, seen = [], {}
    for k in KEYS:
        if k.pattern not in seen:
            seen[k.pattern] = [k]
            rows.append(k.pattern)
        else:
            seen[k.pattern].append(k)
    out = []
    for pat in rows:
        ks = seen[pat]
        first = ks[0]
        marks = []
        for p in ALL:
            here = [k for k in ks if p in k.paths]
            if not here:
                continue
            marks.append(PATH_LETTER[p] + ("" if any(k.pred is None for k in here) else "*"))
        out.append((first.card, pat, " ".join(marks) if marks else "-", first.default, first.meaning))
    return out
