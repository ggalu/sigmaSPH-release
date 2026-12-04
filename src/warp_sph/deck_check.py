# -*- coding: utf-8 -*-
"""
Load-time check that the Warp solver honours every key of a scene deck.

Why it exists.  The Warp solver reads a deck with its own loader, and a key that the
loader never reads used to be dropped without a word: a deck that takes its particles
from a ParticlesFile ran with the 64 particles of its placeholder block, a patch test
whose initial velocity is set by rotVelocity started at rest, a deck asking for the
adaptive hourglass controller ran with the fixed damper (the coverage record of 2026-10-04, in the git
history; CODE_DESCRIPTION §4.7).  The solver refuses a deck whose features its step does
not implement, but a key that the loader never reads reaches no such list.

What it checks.  Every leaf key of the deck, with each Materials[] entry expanded against
the material library exactly as the Taichi solver expands it, is looked up in RULES.  A
rule names the paths that honour the key ("solid" for solid_step.py, the only one since the
general path was removed on 2026-10-12) and, where only some values are honoured, the values.
A key passes when a rule for the path accepts its value.
Keys that the Taichi solver itself ignores for the deck's kind -- the solid-only settings
on a deltaPlusSPH deck, which params.py gates with applies=_is_solid -- pass as well,
since they have no effect in either solver.  Everything else is collected, and
check_deck raises DeckKeyError listing each key, its value and why it is refused, so
the run stops before its first step.

What "honoured" means.  The key is read and its effect was checked against the Taichi
solver, or, for the features the Taichi solver lacks (mesh and shell bodies), against the
physical criterion recorded in CODE_DESCRIPTION.  The table describes the code as it is now;
when a feature is added, its rule has to be widened with it.
"""
import fnmatch
from typing import Any, Dict, List, Optional, Sequence, Tuple

# The rules and the solid-only list are built from the key registry (deck_keys.py), which
# also carries each key's default and meaning for the documentation.
from .deck_keys import (ALL, SOLID, KEYS,  # noqa: F401
                        SOLID_ONLY, _one_of, _equals, _falsy, _zero)


class DeckKeyError(ValueError):
    """A deck key that the Warp path running the deck does not honour."""


class DeckRefusedError(ValueError):
    """A deck feature that the Warp solver refuses at load time."""


# (pattern, paths, predicate or None for any value, reason when refused)
# Patterns are dotted key paths; "[]" marks the entries of a list, "*" matches a subtree.
Rule = Tuple[str, Sequence[str], Optional[Any], str]
RULES: List[Rule] = [(k.pattern, tuple(k.paths), k.pred, k.reason) for k in KEYS]


def leaves(d: Any, pre: str = "") -> List[Tuple[str, Any]]:
    """Every leaf of a nested deck, as (dotted path, value); list entries as '[]'."""
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{pre}.{k}" if pre else str(k)
            if isinstance(v, dict) and v:
                out += leaves(v, p)
            elif isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
                for e in v:
                    out += leaves(e, p + "[]")
            else:
                out.append((p, v))
    return out


def _match(path: str, pattern: str) -> bool:
    return fnmatch.fnmatchcase(path, pattern.replace("[]", "[[]]"))


def problems(cfg: Dict[str, Any], path: str) -> List[str]:
    """The keys of `cfg` that the Warp path `path` does not honour, one line each.

    `cfg` is the deck as parsed, before the material library is applied; the Materials[]
    entries are expanded here with the Taichi solver's own expand_material_preset."""
    from .material_library import expand_material_preset
    deck = dict(cfg)
    mats = [expand_material_preset(m) for m in cfg.get("Materials", [])]
    deck["Materials"] = mats
    is_solid_deck = str(cfg.get("Solver", {}).get("type", "")) == "hypoElastic"
    out = []
    for key, val in leaves(deck):
        if not is_solid_deck and any(_match(key, p) for p in SOLID_ONLY):
            continue
        rules = [r for r in RULES if _match(key, r[0])]
        if not rules:
            out.append(f"{key} = {val!r}: not a key the Warp solver reads")
            continue
        here = [r for r in rules if path in r[1]]
        if any(r[2] is None or r[2](val) for r in here):
            continue
        if here:
            reason = next((r[3] for r in here if r[3]), "") or "this value is not honoured"
        else:
            on = sorted({q for r in rules for q in r[1]})
            reason = next((r[3] for r in rules if r[3] and not r[1]), "") or (
                f"not read by the {path} path (honoured only on: {', '.join(on)})"
                if on else "not implemented in the Warp solver")
        out.append(f"{key} = {val!r}: {reason}")
    # the Warp solid materials take K from E and nu; an explicit bulk modulus is not read
    for k, m in enumerate(mats):
        if m.get("strength") and "bulkModulus" in (m.get("eos") or {}):
            out.append(f"Materials[{k}].eos.bulkModulus = {m['eos']['bulkModulus']!r}: "
                       "not read for a material with strength (K comes from E and nu)")
    return out


def check_deck(cfg: Dict[str, Any], path: str, scene: str = "deck") -> None:
    """Raise DeckKeyError if `cfg` holds a key the Warp path `path` does not honour."""
    p = problems(cfg, path)
    if p:
        raise DeckKeyError(
            f"{scene}: {len(p)} key(s) that the Warp solver ({path} path) does not honour; "
            "the run is stopped rather than run without them:\n  " + "\n  ".join(p))


# Upper bound of the shift Mach number 2 maxShift / (CFL supportRadiusFactor), set on 2026-11-19
# between the metal setting (0.0056, used on 34 decks) and the documented failure of an unloaded
# block at the default maxShift (0.056); a precaution from that one case, not a measured limit.
SHIFT_MACH_LIMIT = 0.02


def _nonzero_vec(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, (int, float)):
        return abs(float(v)) > 0.0
    if isinstance(v, (list, tuple)):
        return any(abs(float(x)) > 0.0 for x in v)
    return False


def warnings(cfg: Dict[str, Any], path: str = "solid") -> List[Tuple[str, str]]:
    """Return non-fatal (code, message) trap warnings from CODE_DESCRIPTION §1.1, §1.2, §5.8, and §9.

    Any warning code listed in Solver.acceptWarnings is suppressed.
    """
    from .material_library import expand_material_preset

    solver_cfg = cfg.get("Solver", {}) or {}
    is_solid_deck = str(solver_cfg.get("type", "")) == "hypoElastic"
    accepted = {str(w) for w in (solver_cfg.get("acceptWarnings") or [])}
    out: List[Tuple[str, str]] = []

    domain = cfg.get("Domain", {}) or {}
    axi = bool(domain.get("axisymmetric", False))
    plane_strain = bool(domain.get("planeStrain", False))
    dim = 2 if (axi or plane_strain) else 3
    support_factor = float(domain.get("supportRadiusFactor", 4.0))
    particle_radius = float(domain.get("particleRadius", 0.0))
    h_val = support_factor * particle_radius
    time_cfg = cfg.get("Time", {}) or {}
    cfl = float(time_cfg.get("CFL", 0.3))
    shifting = cfg.get("Shifting")
    shifting_on = isinstance(shifting, dict) and bool(shifting.get("enabled", True))
    contact = cfg.get("Contact", {}) or {}
    mats = [expand_material_preset(m) for m in (cfg.get("Materials") or [])]

    # 1. Velocity-gradient correction choice (AGENTS.md, CODE_DESCRIPTION §1.2)
    if is_solid_deck and "VELOCITY_GRADIENT_CHOICE" not in accepted:
        has_wall_bp = any(
            isinstance(mb, dict) and str(mb.get("wallModel", "penalty")).lower() == "particles"
            for mb in (cfg.get("MeshBodies") or [])
        )
        frictionless_ungated = (
            str(contact.get("bodies", "weld")) == "frictionless"
            and not bool(contact.get("gateKinematics", False))
        )
        full_refused = axi or frictionless_ungated or has_wall_bp
        if not full_refused:
            kc = solver_cfg.get("kernelCorrection", False)
            full_force = bool(solver_cfg.get("fullForce", False))
            l_eig_tol = float(solver_cfg.get("lEigTol", 1.0e-4))
            is_preferred = (kc in (True, "full")) and full_force and (abs(l_eig_tol - 0.05) <= 1.0e-6)
            if not is_preferred:
                out.append((
                    "VELOCITY_GRADIENT_CHOICE",
                    "full kernel correction with fullForce=true and lEigTol=0.05 is preferred "
                    "where accepted (AGENTS.md / CODE_DESCRIPTION §1.2)",
                ))

    # 2. Solid decks under tension: required stabilisers (CODE_DESCRIPTION §1.1, §5.8)
    solid_blocks = cfg.get("SolidBlocks") or []
    erosion_mode = str((cfg.get("Erosion") or {}).get("mode", "off")).lower()
    has_tension_signal = (
        any(_nonzero_vec(b.get("rotVelocity")) or _nonzero_vec(b.get("divVelocity")) for b in solid_blocks)
        or any(bool(m.get("damage")) for m in mats)
        or (erosion_mode != "off")
    )
    if is_solid_deck and has_tension_signal and "TENSION_STABILISERS" not in accepted:
        missing = []
        if not shifting_on:
            missing.append("Shifting")
        riemann = bool(solver_cfg.get("riemannSolver", False))
        av_alpha = float((solver_cfg.get("artificialViscosity") or {}).get("alpha", 0.0))
        if not riemann and av_alpha <= 0.0:
            missing.append("Solver.riemannSolver or Solver.artificialViscosity")
        hg_default = float((cfg.get("Hourglass") or {}).get("alpha", 0.0))
        solid_mats = [m for m in mats if m.get("strength")]
        if solid_mats and any(float(m.get("hourglassAlpha", hg_default)) <= 0.1 for m in solid_mats):
            missing.append("hourglassAlpha > 0.1")
        if support_factor < 6.0:
            missing.append("Domain.supportRadiusFactor >= 6 (support >= 3 dx0)")
        if missing:
            out.append((
                "TENSION_STABILISERS",
                "solid deck has rotation/dilatation/damage/erosion signals but is missing "
                "recommended stabilisers: " + ", ".join(missing) + " (CODE_DESCRIPTION §1.1)",
            ))

    # 3. Shift Mach number (CODE_DESCRIPTION §5.8): the cap maxShift dx0 per step, read as a
    # velocity over dt = CFL h / c with h = (supportRadiusFactor/2) dx0, is the fraction
    # M_s = 2 maxShift / (CFL supportRadiusFactor) of the sound speed; the material drops out
    if is_solid_deck and shifting_on and "SHIFT_VELOCITY_HIGH" not in accepted:
        max_shift = float(shifting.get("maxShift", 0.05))
        if cfl > 0.0 and support_factor > 0.0:
            m_s = 2.0 * max_shift / (cfl * support_factor)
            if m_s > SHIFT_MACH_LIMIT:
                out.append((
                    "SHIFT_VELOCITY_HIGH",
                    f"Shifting.maxShift={max_shift:g} with CFL={cfl:g} and supportRadiusFactor="
                    f"{support_factor:g} gives a shift Mach number 2 maxShift/(CFL factor) = {m_s:.3f} "
                    f"> {SHIFT_MACH_LIMIT:g}; the metal setting 0.005 gives 0.006 at CFL 0.3 "
                    "(CODE_DESCRIPTION §5.8)",
                ))

    # 4. Quasi-static velocity shift clamp (CODE_DESCRIPTION §5.8)
    if is_solid_deck and shifting_on and "QUASISTATIC_SHIFT_CLAMP" not in accepted:
        clamp = shifting.get("clamp")
        if clamp == "velocity" and (cfg.get("Constraints") or shifting.get("maMode") == "fixed"):
            out.append((
                "QUASISTATIC_SHIFT_CLAMP",
                "Shifting.clamp='velocity' vanishes where |v_i|->0 in quasi-static or constrained "
                "solids (CODE_DESCRIPTION §5.8)",
            ))

    # 5. Separate bodies laid closer than h, under any contact mode (CODE_DESCRIPTION §5.8)
    if h_val > 0.0 and "BLOCKS_WITHIN_SUPPORT" not in accepted:
        all_blocks = []
        for kind, lst in (("Solid", solid_blocks), ("Fluid", cfg.get("FluidBlocks") or [])):
            for idx, b in enumerate(lst):
                if isinstance(b, dict) and "start" in b and "end" in b and not b.get("particlesFile"):
                    s_pt = [float(x) for x in b["start"][:dim]]
                    e_pt = [float(x) for x in b["end"][:dim]]
                    lo = [min(a, c) for a, c in zip(s_pt, e_pt)]
                    hi = [max(a, c) for a, c in zip(s_pt, e_pt)]
                    body_key = (
                        ("body", b.get("body"))
                        if b.get("body") is not None
                        else ("mat", kind, b.get("objectId", b.get("material", 0)))
                    )
                    all_blocks.append((f"{kind}Blocks[{idx}]", body_key, lo, hi))
        for i in range(len(all_blocks)):
            n_i, bk_i, lo_i, hi_i = all_blocks[i]
            for j in range(i + 1, len(all_blocks)):
                n_j, bk_j, lo_j, hi_j = all_blocks[j]
                if bk_i == bk_j:
                    continue
                gaps = [max(0.0, lo_i[k] - hi_j[k], lo_j[k] - hi_i[k]) for k in range(dim)]
                d_gap = sum(g * g for g in gaps) ** 0.5
                if 0.0 < d_gap < h_val:
                    out.append((
                        "BLOCKS_WITHIN_SUPPORT",
                        f"{n_i} and {n_j} are separated by {d_gap:g} < h={h_val:g}, so they are "
                        "already in contact at step 0 (CODE_DESCRIPTION §5.8)",
                    ))

    # 6. Restart output with unsupported features (AGENTS.md, CODE_DESCRIPTION §2.3)
    output_cfg = cfg.get("Output", {}) or {}
    if bool(output_cfg.get("restart", False)) and "RESTART_UNSUPPORTED" not in accepted:
        unsupported = [k for k in ("MeshBodies", "ShellBodies", "Constraints") if cfg.get(k)]
        if unsupported:
            out.append((
                "RESTART_UNSUPPORTED",
                "Output.restart=true is not supported with " + ", ".join(unsupported) + " (CODE_DESCRIPTION §2.3)",
            ))

    return out
