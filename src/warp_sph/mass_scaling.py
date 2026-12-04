# -*- coding: utf-8 -*-
"""
Uniform mass scaling of a deck (`Time.massScaling: s`, CODE_DESCRIPTION §6.17).

Every density is multiplied by s, so the wave speeds drop by sqrt(s) and the acoustic timestep
grows by sqrt(s).  The constants that would otherwise change the response besides the inertia
are rescaled with it, so that every stress-like term stays what it was:

  - the specific heat is divided by s, because the plastic work per unit mass drops by s and
    the temperature (and the Johnson-Cook thermal softening) would drop with it;
  - a linear EOS given by c0 gets c0 / sqrt(s), so that K = rho0 c0^2 is kept;
  - Monaghan's alpha and the hourglass alpha (Hourglass.alpha and a material's
    hourglassAlpha), whose terms are stresses ~ rho c, are divided by
    sqrt(s); Monaghan's beta, the Morris viscosity, the damping coefficient and the quadratic
    bulk viscosity, whose terms are stresses ~ rho, by s;
  - the mass and density of rigid mesh bodies are multiplied by s, and the contact damping
    ratio of every mesh body (default 0.7) is divided by sqrt(s): the damping force
    2 xi sqrt(m k) v_n would otherwise grow by sqrt(s), and on the cutting deck at s = 16 the
    contact particles then chattered and the energy balance lost 10% of the drive's work.

  - the delta-SPH diffusion, a rate proportional to the EOS sound speed, gets delta x sqrt(s)
    (Diffusion.delta and a material's delta), so that it acts as much per unit of time.  On the
    cutting deck the cutting force depends on it: unscaled, Fx rose by 11% at s >= 16, and the
    unscaled deck with delta / 6.8 gave the same force.

Not rescaled: the particle shift, which acts per step; on the cutting deck the force did not
depend on it (Fx within 1% with maFixed and maxShift / 6.8).  Refused: any EOS but linear (Tait, Mie-Grueneisen, HJC and
JWL tie the pressure to rho0 and c0 in ways a uniform scaling does not keep), gravity (the weight
would scale with the mass), shell bodies and deltaPlusSPH decks.

The transformation acts on the parsed deck before anything reads it, so SceneData, raw_config,
the key check and the mesh manager all see the scaled values.  The output's density, e_int and
kinetic energy are therefore the scaled ones.
"""
import copy
import math
from typing import Any, Dict, List


def mass_scaling_factor(cfg: Dict[str, Any]) -> float:
    return float((cfg.get("Time") or {}).get("massScaling", 1.0))


def apply_mass_scaling(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The deck with Time.massScaling applied; the deck itself when the factor is 1."""
    s = mass_scaling_factor(cfg)
    if s == 1.0:
        return cfg
    if not (s > 1.0) or not math.isfinite(s):
        raise ValueError(f"Time.massScaling must be a number of at least 1, got {s!r}")
    from .materials import resolve_material_dict

    reasons = []
    if str((cfg.get("Solver") or {}).get("type", "hypoElastic")) == "deltaPlusSPH":
        reasons.append("Solver.type deltaPlusSPH")
    if any(float(g) != 0.0 for g in (cfg.get("Load") or {}).get("gravitation", [0.0, 0.0, 0.0])):
        reasons.append("Load.gravitation is not zero (the weight would scale with the mass)")
    if cfg.get("ShellBodies"):
        reasons.append("ShellBodies")
    out = copy.deepcopy(cfg)
    mats = [resolve_material_dict(m) for m in out.get("Materials", [])]
    for m in mats:
        eos = str((m.get("eos") or {}).get("type", "linear")).lower()
        if eos != "linear":
            reasons.append(f"material '{m.get('name')}' has EOS '{eos}'; only 'linear' is scaled")
    if reasons:
        raise ValueError("Time.massScaling cannot be applied: " + "; ".join(reasons))

    log: List[str] = []
    rs = math.sqrt(s)

    def scale(d, key, f, label):
        if isinstance(d, dict) and d.get(key) is not None:
            old = float(d[key])
            d[key] = old * f
            log.append(f"{label} {old:g} -> {d[key]:g}")

    for m in mats:
        name = m.get("name")
        scale(m, "density0", s, f"{name}.density0")
        scale(m, "specificHeat", 1.0 / s, f"{name}.specificHeat")
        pl = (m.get("strength") or {}).get("plasticity")
        scale(pl, "Cp", 1.0 / s, f"{name}.plasticity.Cp")
        scale(m.get("eos"), "c0", 1.0 / rs, f"{name}.eos.c0")
        scale(m, "delta", rs, f"{name}.delta")
        scale(m, "mat_delta", rs, f"{name}.mat_delta")
        scale(m, "hourglassAlpha", 1.0 / rs, f"{name}.hourglassAlpha")
    out["Materials"] = mats
    for card in ("SolidBlocks", "FluidBlocks"):
        for i, b in enumerate(out.get(card, []) or []):
            scale(b, "density", s, f"{card}[{i}].density")
    for b in out.get("MeshBodies", []) or []:
        if "rigid" in str(b.get("type", "")).lower() or "6dof" in str(b.get("type", "")).lower():
            scale(b, "mass", s, f"MeshBodies '{b.get('name')}'.mass")
            scale(b, "density", s, f"MeshBodies '{b.get('name')}'.density")
        b.setdefault("contact_damping_ratio", 0.7)       # mesh_contact.MeshBody's default
        scale(b, "contact_damping_ratio", 1.0 / rs, f"MeshBodies '{b.get('name')}'.contact_damping_ratio")
    solver = out.get("Solver") or {}
    scale(solver.get("artificialViscosity"), "alpha", 1.0 / rs, "Solver.artificialViscosity.alpha")
    scale(solver.get("artificialViscosity"), "beta", 1.0 / s, "Solver.artificialViscosity.beta")
    scale(solver, "viscosity", 1.0 / s, "Solver.viscosity")
    scale(solver, "dampingCoefficient", 1.0 / s, "Solver.dampingCoefficient")
    scale(solver.get("bulkViscosity"), "quadratic", 1.0 / s, "Solver.bulkViscosity.quadratic")
    scale(out.get("Hourglass"), "alpha", 1.0 / rs, "Hourglass.alpha")
    scale(out.get("Diffusion"), "delta", rs, "Diffusion.delta")
    print(f"warp_sph: Time.massScaling {s:g}: " + "; ".join(log))
    # The diffusion is explicit.  delta c is kept while dt grows, so its diffusion number
    # delta c dt / h <= delta CFL / (1 + 1.2 alpha) (c <= c_p, the Monaghan clamp) grows; the
    # cutting deck was stable at 0.097 and unstable at 0.121 (CODE_DESCRIPTION 6.17).
    cfl = float((out.get("Time") or {}).get("CFL", 0.3))
    alpha = float(((out.get("Solver") or {}).get("artificialViscosity") or {}).get("alpha", 0.0))
    deltas = [float((out.get("Diffusion") or {}).get("delta", 0.0))]
    deltas += [float(m.get("delta", m.get("mat_delta", 0.0)) or 0.0) for m in mats]
    n_d = max(deltas) * cfl / (1.0 + 1.2 * alpha)
    if n_d > 0.1:
        print(f"warp_sph: WARNING: with Time.massScaling {s:g} the delta-SPH diffusion number "
              f"reaches about {n_d:.3f}; the cutting deck went unstable at 0.121 and was stable "
              f"at 0.097.  Lower massScaling or Diffusion.delta.")
    return out
