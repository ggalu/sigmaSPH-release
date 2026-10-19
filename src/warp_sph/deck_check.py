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
