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
    _k("Solver.lEigTol", SOLID, _equals(0.1),
       "the kernel-correction eigenvalue guard is fixed at 0.1", default="0.1",
       meaning="only 0.1: eigenvalue guard of the velocity-gradient correction"),
    _k("Solver.dampingCoefficient", SOLID, default="0",
       meaning="velocity damping -c v, for dynamic relaxation", attr="damping", check=0.0),
    _k("Solver.kernelCorrection", SOLID, default="false",
       meaning="correct the velocity gradient with the regularised inverse of the moment matrix",
       attr="kernel_correction", check=False),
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
    _k("Shifting.initialRelaxation", ALL, _zero, "the initial relaxation is not implemented",
       default="0", meaning="must be 0: not implemented"),
    _k("Shifting.initialRelaxationTolerance", NONE, None,
       "the initial relaxation is not implemented", meaning="not implemented"),
    _k("Shifting.gripHold", ALL, _zero, "the grip hold is not implemented", default="0",
       meaning="must be 0: not implemented"),
    # ------------------------------------------------------------- Hourglass
    _k("Hourglass.alpha", ALL, default="0", meaning="amplitude of the rate damper",
       attr="hourglass_alpha", check=0.0),
    _k("Hourglass.form", SOLID, _one_of("rate"),
       "only the rate damper is implemented, not the viscous position-error forms",
       default='"rate"', meaning="only the rate damper"),
    _k("Hourglass.reanchorEvery", NONE, None,
       "the reanchoring damper is not implemented", meaning="not implemented"),
    _k("Hourglass.saturate", SOLID, _falsy, "the saturating damper is not implemented",
       default="false", meaning="must be false: not implemented"),
    _k("Hourglass.adaptive.*", NONE, None, "the adaptive hourglass controller is not implemented",
       meaning="not implemented"),
    _k("Hourglass.superTimeStepping.mode", SOLID, _one_of("subcycle"),
       "only the 'subcycle' sub-stepping is implemented", default="off",
       meaning='"subcycle": the damper sub-stepped between two half kicks',
       attr="hg_sts_mode", check="off"),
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
    _k("Output.mesh", ALL, default="true",
       meaning="with Output.netcdf, write the mesh bodies and shell bodies as triangle surfaces "
               "(mesh_<frame>.vtp and mesh.pvd), one file with each NetCDF frame"),
    _k("Output.meshDir", ALL, default="<scene>_mesh", meaning="directory of the mesh files"),
    _k("Output.constraints", ALL, default="true",
       meaning="write the constraint force and displacement files"),
    _k("Output.constraintsInterval", ALL, default="1", meaning="steps between their rows"),
    _k("Output.colorField", ALL, meaning="accepted and ignored (the viewer has its own options)"),
    _k("Output.cameraMode", ALL, meaning="accepted and ignored"),
    _k("Output.invisibleObjects", ALL, meaning="accepted and ignored"),
    _k("Output.txt", ALL, _falsy, "the extended-XYZ dump is not implemented",
       meaning="must be false: not implemented"),
    _k("Output.ply", ALL, _falsy, "the PLY dump is not implemented",
       meaning="must be false: not implemented"),
    _k("Output.obj", ALL, _falsy, "the OBJ dump is not implemented",
       meaning="must be false: not implemented"),
    _k("Output.frame", ALL, _falsy, "the PNG frames are not implemented",
       meaning="must be false: not implemented"),
    _k("Output.relaxationNetcdf", ALL, _falsy, "the relaxation output is not implemented",
       meaning="must be false: not implemented"),
    _k("Output.relaxationInterval", NONE, None,
       "the relaxation output is not implemented", meaning="not implemented"),
    _k("Output.deformationGradient", ALL, _falsy, "the deformation gradient is not integrated",
       meaning="must be false: not implemented"),
    # ------------------------------------------------------ blocks, constraints
    _k("ParticlesFile*", NONE, None,
       "particles from a ParticlesFile are not read; only the blocks would be laid",
       meaning="not read"),
    _k("FluidBlocks[].rotVelocity", ALL,
       meaning="[0, 0, omega]: solid-body rotation, with the rotating patch's pressure field"),
    _k("SolidBlocks[].rotVelocity", ALL, meaning="as for FluidBlocks"),
    _k("FluidBlocks[].divVelocity", ALL,
       meaning="number or vector: v += divVelocity (x - centre), a uniform dilatation rate"),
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
    # ------------------------------------------------------------- Materials
    _k("Materials[].name", ALL, default="mat_<k>", meaning="what a block's material key refers to"),
    _k("Materials[].density0", ALL, default="required", meaning="reference density rho0"),
    _k("Materials[].specificHeat", ALL, default="0 (Cp of the plasticity card if given)",
       meaning="c_v of T = T0 + (e_int - e_cold - e0)/c_v; 0: the temperature stays T0"),
    _k("Materials[].delta", SOLID, None,
       "a per-material delta is read only by the specialised solid step",
       default="Diffusion.delta", meaning="per-material delta of the delta-SPH diffusion"),
    _k("Materials[].eos.type", SOLID, _one_of("linear", "tait", "mie_gruneisen", "hjc", "jwl"),
       "the EOS is 'linear', 'tait', 'mie_gruneisen', 'hjc' or 'jwl' (the aliases 'mg' and "
       "'polynomial_mie_gruneisen' are not recognised)", default='"linear"',
       meaning='"linear", "tait", "mie_gruneisen", "hjc" or "jwl"'),
] + [_k(f"Materials[].eos.{k}", ALL, meaning=m)
     for k, m in (("c0", "sound speed (Tait, Mie-Grueneisen; linear without a strength card)"),
                  ("exponent", "Tait exponent gamma (default 7)"),
                  ("s", "Mie-Grueneisen Hugoniot slope s"),
                  ("gamma0", "Mie-Grueneisen Gamma0"),
                  ("P0", "Mie-Grueneisen reference pressure (default 0)"),
                  ("p0", "alias of P0"),
                  ("e0", "reference specific internal energy (Mie-Grueneisen, JWL; default 0)"),
                  ("linearExpansion", "Mie-Grueneisen: drop C2, C3 in expansion (default true)"),
                  ("crushPressure", "HJC P_crush"), ("crushStrain", "HJC mu_crush"),
                  ("lockPressure", "HJC P_lock"), ("lockStrain", "HJC mu at P_lock"),
                  ("K1", "HJC K1"), ("K2", "HJC K2"), ("K3", "HJC K3"),
                  ("tensileStrength", "HJC tensile strength T"),
                  ("A", "JWL A"), ("B", "JWL B"), ("R1", "JWL R1"), ("R2", "JWL R2"),
                  ("omega", "JWL omega"), ("detonationVelocity", "JWL detonation velocity D"),
                  ("cjDensity", "JWL Chapman-Jouguet density"))] + [
    _k("Materials[].eos.bulkModulus", ALL,
       meaning="K of a linear EOS without a strength card (refused beside one)"),
    _k("Materials[].eos.spallPressure", ALL, _zero, "the EOS spall pressure is not read",
       meaning="must be 0: not read"),
    _k("Materials[].eos.vMin", SOLID, default="0.1",
       meaning="JWL: floor of V = rho0/rho in the pressure and the sound speed"),
    _k("Materials[].strength", ALL, lambda v: v is None, "",
       meaning="its presence makes the material a solid"),
    _k("Materials[].strength.type", ALL, _one_of("hypoElastic"),
       "the strength model is 'hypoElastic'", default='"hypoElastic"', meaning="only hypoElastic"),
    _k("Materials[].strength.youngsModulus", ALL, meaning="E"),
    _k("Materials[].strength.poissonRatio", ALL, meaning="nu"),
    _k("Materials[].strength.shearModulus", ALL, meaning="G (HJC)"),
    _k("Materials[].strength.plasticity", ALL, lambda v: v is None, "",
       meaning="null: no plasticity, also for a library material that has a card"),
    _k("Materials[].strength.plasticity.model", ALL, _one_of("linear", "johnson_cook", "hjc"),
       "the plasticity is 'linear', 'johnson_cook' or 'hjc' ('hollomon' and 'power_law' "
       "are not implemented)", default='"linear"', meaning='"linear", "johnson_cook" or "hjc"'),
] + [_k(f"Materials[].strength.plasticity.{k}", ALL, meaning=m)
     for k, m in (("yieldStress", "sigma_y0 (linear); alias of A"),
                  ("hardeningModulus", "H (linear); alias of B"),
                  ("A", "Johnson-Cook A; HJC A (normalised)"), ("B", "Johnson-Cook B; HJC B"),
                  ("n", "Johnson-Cook n"), ("C", "rate coefficient C (Johnson-Cook, HJC)"),
                  ("eps0_dot", "reference strain rate (default 0.001)"),
                  ("T0", "Johnson-Cook T0 (default 293)"), ("Tm", "Johnson-Cook T_m"),
                  ("m", "Johnson-Cook thermal exponent m"),
                  ("Cp", "fallback for Materials[].specificHeat"),
                  ("chi", "Taylor-Quinney factor; read but inert"),
                  ("fc", "HJC f_c"), ("N", "HJC N"), ("Smax", "HJC S_max (default 7)"))] + [_k(f"Materials[].strength.plasticity.scatter.{k}", SOLID, None,
        "the flow-stress scatter is read only by the specialised solid step", default=d, meaning=m)
     for k, d, m in (
         ("cv", "none", "a per-particle multiplier of the linear or Johnson-Cook flow stress, "
                        "drawn at load: lognormal of mean one, cv its coefficient of variation "
                        "(CODE_DESCRIPTION 6.6)"),
         ("correlationLength", "required with cv",
          "l of the Gaussian random field's correlation exp(-r^2 / 2 l^2), in deck lengths"),
         ("seed", "0", "seed of the field"))] + [
    _k("Materials[].damage.model", ALL,
       _one_of("none", "johnson_cook", "hjc", "cocks_ashby", "gradykipp", "grady_kipp"),
       "the damage model is 'none', 'johnson_cook', 'hjc' or 'cocks_ashby' (the aliases "
       "'jc' and 'qamar' and the 'threshold' and 'spall' models are not recognised)",
       default='"none"', meaning='"none", "johnson_cook", "hjc", "cocks_ashby"'),
] + [_k(f"Materials[].damage.{k}", ALL, meaning=m)
     for k, m in (("D1", "D1 (Johnson-Cook, HJC)"), ("D2", "D2"), ("D3", "Johnson-Cook D3"),
                  ("D4", "Johnson-Cook D4"), ("D5", "Johnson-Cook D5"),
                  ("EFMIN", "floor on the strain to failure"),
                  ("failureDisplacement", "Johnson-Cook u_f of the regularised softening"),
                  ("c1", "Cocks-Ashby c1"), ("c2", "Cocks-Ashby c2"), ("c4", "Cocks-Ashby c4"),
                  ("c5", "Cocks-Ashby c5"), ("a1", "Cocks-Ashby a1 of D = tanh(a1 f)"),
                  ("fn0", "Chu-Needleman f_n0"), ("sigma_hM", "Chu-Needleman mean"),
                  ("sigma_hS", "Chu-Needleman standard deviation"),
                  ("m", "Cocks-Ashby m (default 4), or \"strength\": per particle from the "
                        "Johnson-Cook rate term, m = 1/C + ln(max(1, rate / eps0_dot))"),
                  ("f_max", "largest porosity"),
                  ("rateMode", "Cocks-Ashby driving rate"),
                  ("spallPressure", "Cocks-Ashby: D = 1 when -p exceeds it"))] + [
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
                  ("seed", "seed of the flaw draw (default 0)"))]

#: Keys that have no effect on a deltaPlusSPH deck, and so pass there whatever their value.
SOLID_ONLY = ("Time.pairSoundSpeed", "Solver.dampingCoefficient", "Solver.objectiveRate",
              "Solver.kernelCorrection", "Solver.lEigTol", "Solver.bulkViscosity.*",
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
