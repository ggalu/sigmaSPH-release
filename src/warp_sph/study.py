# -*- coding: utf-8 -*-
"""
Parameter study management layer for sigmaSPH.

Every simulation of this repository is started through this tool (CLAUDE.md; the rules and their
reasons are in CODE_DESCRIPTION §2.2), so that each run gets its own directory
runs/<investigation>_<date>/<stem>/ with the deck exactly as run, the commented source decks, a
README written before the start and its outcome written after the end.  The subcommands:

1. `keys`: the deck key registry (defaults, allowed values, meanings).
2. `check`: load a deck and check every key and the trap warnings, without a GPU.
3. `run`: run one deck in its own run directory (the viewer opens unless --no-gui), or continue
   a run from its restart file (`run --continue`).
4. `make` and `launch`: generate the run directories of a parameter study from a study.json and
   run them across GPU lanes in a detached tmux session.
5. `status` and `collect`: the state of the runs of a study, and a table of their results.
6. With `--host primeline` (`gpu` on the Windows laptop), `run`, `launch` and `status` act on the
   GPU host, whose clone must be at the local commit; `fetch` copies the output back.
"""
import argparse
import copy
import csv
import fnmatch
import itertools
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]


def find_python_interpreter() -> str:
    """Find the preferred Python interpreter with Warp and netCDF4."""
    # Check current interpreter
    try:
        import netCDF4  # noqa: F401
        import warp as wp  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    # Check default warpsph conda/mamba location
    candidates = [
        Path.home() / "miniforge3/envs/warpsph/bin/python",
        Path.home() / "miniforge3/envs/sigmasph/bin/python",
        Path.home() / "miniconda3/envs/warpsph/bin/python",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return sys.executable


# --------------------------------------------------------------------------- #
#  1. Subcommand: keys
# --------------------------------------------------------------------------- #

def cmd_keys(pattern: Optional[str] = None, as_json: bool = False) -> int:
    """Print key registry entries matching optional pattern."""
    from . import deck_keys

    rows = deck_keys.documented()
    if pattern:
        pat_lower = pattern.lower()
        rows = [r for r in rows if fnmatch.fnmatchcase(r[1].lower(), f"*{pat_lower}*") or pat_lower in r[0].lower()]

    if as_json:
        payload = [
            {
                "card": card,
                "pattern": pat,
                "paths": paths,
                "default": dflt,
                "meaning": meaning,
            }
            for card, pat, paths, dflt, meaning in rows
        ]
        print(json.dumps(payload, indent=2))
        return 0

    if not rows:
        print(f"No deck keys matching pattern {pattern!r}")
        return 0

    col_card = max(len("Card"), max(len(r[0]) for r in rows))
    col_pat = max(len("Key Pattern"), max(len(r[1]) for r in rows))
    col_def = max(len("Default"), min(30, max(len(str(r[3])) for r in rows)))

    header = f"{'Card':<{col_card}}  {'Key Pattern':<{col_pat}}  {'Paths':<5}  {'Default':<{col_def}}  Meaning"
    print(header)
    print("-" * len(header))
    for card, pat, paths, dflt, meaning in rows:
        dflt_str = str(dflt)[:col_def]
        # Wrap meaning if long
        meaning_str = (meaning[:75] + "...") if len(meaning) > 78 else meaning
        print(f"{card:<{col_card}}  {pat:<{col_pat}}  {paths:<5}  {dflt_str:<{col_def}}  {meaning_str}")
    print(f"\nTotal: {len(rows)} matching key(s).")
    return 0


# --------------------------------------------------------------------------- #
#  2. Subcommand: check
# --------------------------------------------------------------------------- #

def cmd_check(deck_file: Union[str, Path], strict: bool = False, as_json: bool = False) -> int:
    """Validate that a deck and all its Base/Override directives pass load-time checks."""
    from .scene_loader import load_raw_scene_dict
    from .deck_check import check_deck, warnings as deck_warnings, DeckKeyError

    path = Path(deck_file)
    if not path.exists():
        if as_json:
            print(json.dumps({"ok": False, "deck": str(path), "warnings": [], "errors": [f"Deck file not found: {path}"]}, indent=2))
        else:
            print(f"Error: Deck file not found: {path}", file=sys.stderr)
        return 2

    try:
        cfg = load_raw_scene_dict(path)
        check_deck(cfg, "solid", str(path))
        warns = deck_warnings(cfg, "solid")
        ok = (not warns) if strict else True
        if as_json:
            print(json.dumps({
                "ok": ok,
                "deck": str(path),
                "warnings": [{"code": c, "message": m} for c, m in warns],
                "errors": [],
            }, indent=2))
        else:
            for code, msg in warns:
                print(f"WARNING [{code}]: {msg}", file=sys.stderr)
            if ok:
                print(f"OK: {path} passes load-time checks (solid step)")
            else:
                print(f"REFUSED (--strict): {path} has {len(warns)} warning(s)", file=sys.stderr)
        return 0 if ok else 2
    except DeckKeyError as err:
        if as_json:
            print(json.dumps({"ok": False, "deck": str(path), "warnings": [], "errors": [str(err)]}, indent=2))
        else:
            print(f"REFUSED: {err}", file=sys.stderr)
        return 2
    except Exception as err:
        if as_json:
            print(json.dumps({"ok": False, "deck": str(path), "warnings": [], "errors": [f"{type(err).__name__}: {err}"]}, indent=2))
        else:
            print(f"ERROR: {type(err).__name__}: {err}", file=sys.stderr)
        return 1


# --------------------------------------------------------------------------- #
#  3. Subcommand: make
# --------------------------------------------------------------------------- #

def _sanitize_for_dirname(s: str) -> str:
    """Sanitize parameter name for directory naming."""
    s = re.sub(r"[\[\].]+", "_", s).strip("_")
    return s


def cmd_make(study_file: Union[str, Path]) -> int:
    """Generate run directories with derived decks and READMEs from study.json."""
    from .scene_loader import resolve_scene_file_path, load_raw_scene_dict
    from .deck_check import check_deck

    study_path = Path(study_file).resolve()
    if not study_path.exists():
        print(f"Error: Study specification not found: {study_path}", file=sys.stderr)
        return 1

    with open(study_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    study_name = spec.get("name", study_path.stem)
    question = spec.get("question", "Parameter study evaluation.")
    base_deck = spec.get("base")
    if not base_deck:
        print("Error: study.json must specify 'base' pointing to the base scene deck.", file=sys.stderr)
        return 1

    base_deck_path = resolve_scene_file_path(base_deck, study_path, "Base scene deck")
    deck_stem = Path(base_deck).stem

    # Target study directory runs/<study_name>_<date>/ (CODE_DESCRIPTION §2.2); a study.json that
    # already lies in its study directory keeps it
    if study_path.parent.name in (study_name, dated_name(study_name)) or \
            _DATE_SUFFIX.search(study_path.parent.name) and study_path.parent.name.startswith(study_name):
        study_dir = study_path.parent
    else:
        study_dir = _REPO_ROOT / "runs" / dated_name(study_name)
    study_dir.mkdir(parents=True, exist_ok=True)

    # Resolve parameter points
    raw_params = spec.get("parameters", {})
    raw_points = spec.get("points", None)

    points: List[Dict[str, Any]] = []
    if raw_points:
        points = list(raw_points)
    elif raw_params:
        keys = list(raw_params.keys())
        val_lists = [v if isinstance(v, list) else [v] for v in raw_params.values()]
        for combo in itertools.product(*val_lists):
            pt = dict(zip(keys, combo))
            points.append(pt)
    else:
        print("Error: study.json must specify either 'parameters' or 'points'.", file=sys.stderr)
        return 1

    dir_format = spec.get("directory_format", None)
    runs_manifest = []

    git_commit = git_describe()

    # The machine that writes the study is the machine that runs it (launch uses the same host), so
    # its host name and the GPUs named by the execution block go into every README.
    machine_name = socket.gethostname()
    exec_gpus = spec.get("execution", {}).get("gpus", [0, 1])
    gpu_names = ", ".join(f"cuda:{g}" for g in exec_gpus)

    for i, pt in enumerate(points):
        # Format directory name
        if dir_format:
            fmt_dict = dict(pt)
            # Add short aliases for convenience (e.g. leaf name 'hourglassAlpha' from 'Materials[copper].hourglassAlpha')
            for k, v in pt.items():
                leaf = k.split(".")[-1].split("]")[-1]
                fmt_dict[leaf] = v
                fmt_dict[_sanitize_for_dirname(k)] = v
            try:
                run_dirname = dir_format.format(**fmt_dict)
            except KeyError:
                run_dirname = f"run_{i:03d}_" + "_".join(f"{_sanitize_for_dirname(k)}_{v}" for k, v in pt.items())
        else:
            parts = []
            for k, v in pt.items():
                leaf = k.split(".")[-1].split("]")[-1]
                parts.append(f"{leaf}_{v}")
            run_dirname = "_".join(parts) if parts else f"run_{i:03d}"

        run_dir = study_dir / run_dirname
        deck_filename = f"{deck_stem}.json"
        if run_dir.exists() and _has_output(run_dir):
            print(f"Kept {run_dir.name}: it already holds the output of a run")
        else:
            try:
                prepare_run_dir(run_dir, base_deck_path, why=question, overrides=pt,
                                machine=machine_name, gpu=gpu_names, commit=git_commit,
                                title=f"{study_name}: run {run_dirname}")
            except Exception as err:
                print(f"Error: run {run_dirname}: {type(err).__name__}: {err}", file=sys.stderr)
                return 2

        runs_manifest.append({
            "name": run_dirname,
            "directory": str(run_dir),
            "deck_file": deck_filename,
            "parameters": pt,
        })

    # Save manifest.json in study directory
    manifest_data = {
        "name": study_name,
        "question": question,
        "base_deck": str(base_deck_path),
        "created_at": time.strftime("%F %T"),
        "commit": git_commit,
        "execution": spec.get("execution", {}),
        "runs": runs_manifest,
    }
    manifest_file = study_dir / "manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    # Also copy study.json if not already in study_dir
    dest_study_json = study_dir / "study.json"
    if study_path != dest_study_json:
        shutil.copyfile(study_path, dest_study_json)

    print(f"Successfully generated study '{study_name}' in {study_dir} with {len(runs_manifest)} run(s).")
    return 0


# --------------------------------------------------------------------------- #
#  3b. Run directories and the subcommand run (one deck)
# --------------------------------------------------------------------------- #
#
# Every simulation runs in a directory of its own (CODE_DESCRIPTION §2.2): the directory is
# runs/<investigation>_<date>/<stem>/, it holds the deck exactly as run and a README written before
# the start, and the runner writes all output into it.  prepare_run_dir makes such a directory
# for `run` and for each run of `make`, so that both follow the same rules.

_DATE_SUFFIX = re.compile(r"_\d{4}-\d{2}-\d{2}$")
_OUTPUT_GLOBS = ("*_warp.nc", "*_metrics.csv", "*_messages.log", "*_summary.json", "*_restart.nc")
# restartEvery when a deck turns restart files on without choosing it: one restart frame every
# five NetCDF frames, as the EFP studies use (a restart frame holds the full particle state)
DEFAULT_RESTART_EVERY = 5


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def dated_name(name: str) -> str:
    """`name` with today's date appended, unless it already ends in a date."""
    return name if _DATE_SUFFIX.search(name) else f"{name}_{_today()}"


def git_describe() -> str:
    """The commit, marked -dirty when tracked files have uncommitted changes."""
    try:
        res = subprocess.run(["git", "-C", str(_REPO_ROOT), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=10)
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def restart_blockers(cfg: Dict[str, Any]) -> List[str]:
    """The features of a deck for which restart files cannot be written (restart.py, solver.py)."""
    out = []
    moving = [str(mb.get("name", k)) for k, mb in enumerate(cfg.get("MeshBodies") or [])
              if isinstance(mb, dict) and any(t in str(mb.get("type", "static")).lower()
                                              for t in ("rigid", "6dof", "kinematic"))]
    if moving:
        out.append("rigid or kinematic mesh bodies (" + ", ".join(moving) + ")")
    if cfg.get("ShellBodies"):
        out.append("shell bodies")
    if cfg.get("Constraints"):
        out.append("displacement constraints")
    if (cfg.get("BlastSolver") or {}).get("enabled", False):
        out.append("the coupled blast solver")
    return out


def parse_set_options(items: Sequence[str]) -> Dict[str, Any]:
    """--set Key.path=value pairs; the value is read as JSON, else kept as a string."""
    out: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set {item!r}: expected Key.path=value")
        key, raw = item.split("=", 1)
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def _has_output(run_dir: Path) -> bool:
    return any(any(run_dir.glob(g)) for g in _OUTPUT_GLOBS)


def _base_chain(deck_path: Path) -> List[Path]:
    """The deck and every deck it inherits from through Base, the deck first."""
    from .scene_loader import resolve_scene_file_path, strip_json_comments
    chain = [deck_path.resolve()]
    while True:
        cfg = json.loads(strip_json_comments(chain[-1].read_text(encoding="utf-8")))
        if "Base" not in cfg:
            return chain
        chain.append(Path(resolve_scene_file_path(cfg["Base"], chain[-1], "Base scene deck")).resolve())


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(_REPO_ROOT))
    except ValueError:
        return str(p)


def prepare_run_dir(
    run_dir: Path,
    deck_path: Path,
    *,
    why: str,
    overrides: Optional[Dict[str, Any]] = None,
    machine: Optional[str] = None,
    gpu: str = "",
    title: Optional[str] = None,
    commit: Optional[str] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Make the run directory `run_dir` for `deck_path` and return (the deck as run, its info).

    The directory receives, before anything runs:
      <stem>.json  the deck exactly as run: a verbatim copy when it has no Base and nothing is
                   changed, else the fully resolved deck (Base chain and overrides applied);
      source/      verbatim copies, with their comments, of the deck and of each deck of its Base
                   chain, so that the record keeps the input after the decks in data/scenes change;
      README.md    why the run is made, what was changed against the source deck, the commit
                   (marked -dirty for uncommitted changes), the machine and the GPU.
    Output.restart is turned on (with restartEvery DEFAULT_RESTART_EVERY unless the deck sets it)
    except on a deck whose features cannot write restart files; the README then says so.
    Raises ValueError for an empty `why` or a directory that already holds output, and the deck
    check's errors for a deck that would be refused."""
    from .scene_loader import load_raw_scene_dict, apply_overrides, strip_json_comments
    from .deck_check import check_deck

    if not why or not why.strip():
        raise ValueError("a run needs a reason: give --why \"<the question the run answers>\"")
    run_dir = Path(run_dir)
    if run_dir.exists() and _has_output(run_dir):
        raise ValueError(f"{run_dir} already holds the output of a run; choose another directory "
                         "or continue that run with `run --continue`")
    deck_path = Path(deck_path).resolve()
    stem = deck_path.stem
    overrides = dict(overrides or {})

    cfg = load_raw_scene_dict(deck_path)
    has_base = "Base" in json.loads(strip_json_comments(deck_path.read_text(encoding="utf-8")))
    blockers = restart_blockers(cfg)
    auto = {}
    if not blockers and not bool((cfg.get("Output") or {}).get("restart", False)):
        auto["Output.restart"] = True
        if not (cfg.get("Output") or {}).get("netcdf", False):
            auto["Output.netcdf"] = True
        if "restartEvery" not in (cfg.get("Output") or {}):
            auto["Output.restartEvery"] = DEFAULT_RESTART_EVERY
    changes = {**auto, **overrides}

    run_dir.mkdir(parents=True, exist_ok=True)
    src_dir = run_dir / "source"
    src_dir.mkdir(exist_ok=True)
    chain = _base_chain(deck_path)
    for p in chain:
        shutil.copyfile(p, src_dir / p.name)

    run_deck = run_dir / f"{stem}.json"
    if not has_base and not changes:
        shutil.copyfile(deck_path, run_deck)
    else:
        apply_overrides(cfg, changes)
        header = [
            f"# {stem}: the deck as run, written by tools/study.py on {time.strftime('%F %T')}.",
            f"# Source deck: {_rel(deck_path)}; its commented text and that of its Base chain are in source/.",
            "# This file is the resolved deck: the Base chain and the changes below are applied.",
            f"# Changes: {json.dumps(changes, sort_keys=True)}",
            "",
        ]
        run_deck.write_text("\n".join(header) + json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    check_deck(load_raw_scene_dict(run_deck), "solid", str(run_deck))

    info = {
        "stem": stem,
        "source": _rel(deck_path),
        "base_chain": [_rel(p) for p in chain[1:]],
        "overrides": overrides,
        "automatic": auto,
        "restart_blockers": blockers,
        "commit": commit or git_describe(),
        "machine": machine or socket.gethostname(),
        "gpu": gpu,
    }
    lines = [
        f"# {title or run_dir.name}",
        "",
        "## Why this simulation is run",
        why.strip(),
        "",
        "## What was run",
        f"- Deck: `{stem}.json`, from `{info['source']}`"
        + (f" (Base chain: {', '.join(f'`{b}`' for b in info['base_chain'])})" if info["base_chain"] else ""),
    ]
    if overrides:
        lines.append("- Changed against the source deck:")
        lines += [f"  - `{k}`: `{json.dumps(v)}`" for k, v in overrides.items()]
    else:
        lines.append("- Changed against the source deck: nothing")
    if auto:
        lines.append("- Set by tools/study.py so that restart files are written: "
                     + ", ".join(f"`{k}` = `{json.dumps(v)}`" for k, v in auto.items()))
    if blockers:
        lines.append("- No restart files: they cannot be written for decks with " + "; ".join(blockers))
    lines += [
        f"- Commit: {info['commit']}",
        f"- Machine: {info['machine']}" + (f", GPU {gpu}" if gpu else ""),
        f"- Prepared: {time.strftime('%F %T')}",
        "",
        "## Outcome",
        "Pending execution.",
        "",
    ]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return run_deck, info


def outcome_lines(run_dir: Path, out_stem: str) -> List[str]:
    """The outcome of a finished run, from <out_stem>_summary.json, as README lines."""
    p = Path(run_dir) / f"{out_stem}_summary.json"
    if not p.exists():
        return [f"- No `{out_stem}_summary.json`: the run stopped before the solver was built, "
                "or is still running."]
    s = json.loads(p.read_text(encoding="utf-8"))
    eb = s.get("energy_balance") or {}
    lines = [f"- Status: {s.get('status')}, {s.get('steps')} steps to t = {s.get('sim_time'):.6g}"
             + (f" of {s['target_time']:.6g}" if s.get("target_time") is not None else "")
             + f", {s.get('wall_time_s', 0.0):.1f} s wall-clock, commit {s.get('commit')}."]
    if eb.get("closure_pct_E0") is not None:
        lines.append(f"- Energy: change {eb['closure_pct_E0']:+.4f}% of |E0|.")
    if s.get("min_dt_cfl_ratio") is not None:
        lines.append(f"- Smallest dt/dt_CFL: {s['min_dt_cfl_ratio']:.3f}.")
    if s.get("he_decrease_warnings"):
        lines.append(f"- The hourglass energy decreased {s['he_decrease_warnings']} time(s) (CODE_DESCRIPTION §9).")
    if s.get("error"):
        lines.append(f"- Error: {s['error']}")
    lines.append(f"- Inspect with `python3 tools/inspect_run.py {_rel(Path(run_dir))}`; "
                 "add the pointer to the report that evaluates the run here.")
    return lines


def record_outcome(run_dir: Path, out_stem: str) -> None:
    """Replace "Pending execution." in the README, or append a section for a continuation."""
    readme = Path(run_dir) / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    body = "\n".join(outcome_lines(run_dir, out_stem))
    marker = f"Pending execution of {out_stem}."
    if marker in text:
        text = text.replace(marker, body)
    elif "## Outcome\nPending execution." in text:
        text = text.replace("## Outcome\nPending execution.", "## Outcome\n" + body)
    else:
        text = text.rstrip("\n") + f"\n\n## Outcome of {out_stem}\n" + body + "\n"
    readme.write_text(text, encoding="utf-8")


def runner_command(deck_name: str, *, gui: bool, python_bin: Optional[str] = None,
                   max_steps: Optional[int] = None, duration: Optional[float] = None,
                   restart: Optional[str] = None, restart_frame: Optional[int] = None,
                   output_stem: Optional[str] = None) -> List[str]:
    """The run_warp.py command line, run from inside the run directory."""
    cmd = [python_bin or find_python_interpreter(), str(_REPO_ROOT / "src" / "run_warp.py"),
           "--scene_file", deck_name]
    if not gui:
        cmd.append("--no-gui")
    if max_steps is not None:
        cmd += ["--max-steps", str(int(max_steps))]
    if duration is not None:
        cmd += ["--duration", repr(float(duration))]
    if restart is not None:
        cmd += ["--restart", restart, "--restart-frame", str(-1 if restart_frame is None else int(restart_frame))]
    if output_stem is not None:
        cmd += ["--output-stem", output_stem]
    return cmd


def find_deck(name: str) -> Path:
    """A deck as given, else in data/scenes/ as the ./run shortcut finds it: the .json may be left
    out, and the GG-DD_ number may be left out or used alone; a match must be unique."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    scenes = _REPO_ROOT / "data" / "scenes"
    stem = name[:-5] if name.endswith(".json") else name
    exact = scenes / f"{stem}.json"
    if exact.is_file():
        return exact
    found = sorted(set(scenes.glob(f"??-??_{stem}.json")) | set(scenes.glob(f"{stem}_*.json")))
    if len(found) == 1:
        return found[0]
    if not found:
        raise ValueError(f"deck {name!r} not found as given or in data/scenes/")
    raise ValueError(f"deck {name!r} matches {len(found)} decks: " + ", ".join(f.name for f in found))


def _run_deck_of(run_dir: Path) -> Path:
    """The deck of a run directory made by prepare_run_dir: the one .json beside README.md."""
    decks = [p for p in sorted(Path(run_dir).glob("*.json")) if not p.name.endswith("_summary.json")]
    if len(decks) != 1:
        raise ValueError(f"{run_dir} holds {len(decks)} decks; expected the one deck of a run directory")
    return decks[0]


def cmd_run(
    deck: Optional[str],
    *,
    why: Optional[str],
    investigation: Optional[str],
    sets: Sequence[str] = (),
    dir_name: Optional[str] = None,
    gui: bool = True,
    gpu: Optional[int] = None,
    max_steps: Optional[int] = None,
    duration: Optional[float] = None,
    dry_run: bool = False,
    continue_dir: Optional[str] = None,
    frame: Optional[int] = None,
    host: Optional[str] = None,
) -> int:
    """Run one deck in its own run directory, or continue a run from its restart file; with
    `host`, study.py does the same on the GPU host, headless, inside tmux."""
    if host:
        try:
            _host(host)
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
        common = ["--no-gui"]
        common += [] if max_steps is None else ["--max-steps", str(int(max_steps))]
        common += [] if duration is None else ["--duration", repr(float(duration))]
        if continue_dir:
            rel = str(continue_dir).strip("/")
            if Path(rel).is_absolute():
                rel = _rel(Path(rel))
            args = ["run", "--continue", rel] + ([] if frame is None else ["--frame", str(int(frame))])
            args += ["--why", why] if why else []
        else:
            if not deck or not investigation or not (why or "").strip():
                print("Error: run needs a deck, --investigation and --why", file=sys.stderr)
                return 2
            try:
                deck_path = find_deck(deck)
            except ValueError as err:
                print(f"Error: {err}", file=sys.stderr)
                return 2
            inv = dated_name(investigation)
            rel = f"runs/{inv}/{dir_name or deck_path.stem}"
            args = ["run", _rel(deck_path), "--why", why, "--investigation", inv]
            args += ["--dir", dir_name] if dir_name else []
            for item in sets:
                args += ["--set", item]
        if not _parity_or_refuse(host):
            return 2
        return _remote_run(host, args + common, rel, gpu)

    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu))

    if continue_dir:
        run_dir = Path(continue_dir).resolve()
        try:
            run_deck = _run_deck_of(run_dir)
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
        stem = run_deck.stem
        restart_file = run_dir / f"{stem}_restart.nc"
        if not restart_file.exists():
            print(f"Error: {restart_file} not found; the run wrote no restart file", file=sys.stderr)
            return 2
        out_stem = f"{stem}_from{'last' if frame is None or frame < 0 else int(frame)}"
        if (run_dir / f"{out_stem}_summary.json").exists() or (run_dir / f"{out_stem}_warp.nc").exists():
            print(f"Error: {run_dir} already holds the continuation {out_stem}", file=sys.stderr)
            return 2
        readme = run_dir / "README.md"
        text = readme.read_text(encoding="utf-8") if readme.exists() else ""
        text = text.rstrip("\n") + "\n\n" + "\n".join([
            f"## Continuation {out_stem}",
            (why or "").strip() or "Continued from the restart file without a stated reason.",
            "",
            f"- From frame {frame if frame is not None else 'last'} of `{restart_file.name}`, "
            f"output stem `{out_stem}`, commit {git_describe()}, machine {socket.gethostname()}"
            + (f", GPU {gpu}" if gpu is not None else "") + f", {time.strftime('%F %T')}.",
            "",
            f"Pending execution of {out_stem}.",
            "",
        ])
        readme.write_text(text, encoding="utf-8")
        cmd = runner_command(run_deck.name, gui=gui, max_steps=max_steps, duration=duration,
                             restart=restart_file.name, restart_frame=frame, output_stem=out_stem)
    else:
        if not deck or not investigation:
            print("Error: run needs a deck and --investigation (or --continue <run_dir>)", file=sys.stderr)
            return 2
        try:
            deck_path = find_deck(deck)
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
        run_dir = _REPO_ROOT / "runs" / dated_name(investigation) / (dir_name or deck_path.stem)
        try:
            run_deck, _info = prepare_run_dir(run_dir, deck_path, why=why or "",
                                              overrides=parse_set_options(sets),
                                              gpu="" if gpu is None else f"cuda:{int(gpu)}")
        except Exception as err:
            print(f"Error: {type(err).__name__}: {err}", file=sys.stderr)
            return 2
        out_stem = run_deck.stem
        cmd_check(run_deck)
        cmd = runner_command(run_deck.name, gui=gui, max_steps=max_steps, duration=duration)

    print(f"Run directory: {_rel(run_dir)}")
    print("Command: (cd " + _rel(run_dir) + " && " + " ".join(cmd) + ")")
    if dry_run:
        return 0
    rc = subprocess.run(cmd, cwd=run_dir, env=env).returncode
    record_outcome(run_dir, out_stem)
    print(f"Run finished with exit code {rc}; outcome recorded in {_rel(run_dir / 'README.md')}")
    return rc


# --------------------------------------------------------------------------- #
#  4. Subcommand: launch
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
#  3c. The GPU host
# --------------------------------------------------------------------------- #
#
# A run on the GPU host is made by study.py on the host itself, from its clone of the warp branch,
# so that the run directory, the README and the outcome are written there by the same code.  The
# host is therefore required to be at the local commit, with neither side holding uncommitted
# changes to tracked files (check_parity); the output comes back with `fetch`.  Every remote run is
# headless: the viewer cannot be used over ssh.

HOSTS: Dict[str, Dict[str, str]] = {
    # the same machine: `gpu` is its alias on the Windows laptop, `primeline` its name elsewhere
    "primeline": {"repo": "/bigdata/gcg/sigmaSPH-dev", "python": "~/miniforge3/envs/warpsph/bin/python"},
    "gpu": {"repo": "/bigdata/gcg/sigmaSPH-dev", "python": "~/miniforge3/envs/warpsph/bin/python"},
}


def default_host() -> str:
    return "gpu" if sys.platform == "win32" else "primeline"


def _host(host: str) -> Dict[str, str]:
    if host not in HOSTS:
        raise ValueError(f"unknown host {host!r}; known: {', '.join(HOSTS)}")
    return HOSTS[host]


def _ssh(host: str, remote_cmd: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    """Run `remote_cmd` on `host`; BatchMode, so that a missing key fails instead of prompting."""
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, remote_cmd],
                          capture_output=True, text=True, timeout=timeout)


def _transfer(args: List[str], timeout: float = 3600.0) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def check_parity(host: str) -> Dict[str, Any]:
    """Whether `host` is at the local HEAD, with no uncommitted changes to tracked files on
    either side (untracked files, such as runs/, do not count)."""
    def local(*a):
        return subprocess.run(["git", "-C", str(_REPO_ROOT), *a], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    local_head = local("rev-parse", "HEAD")      # full hashes: the short forms differ in length
    local_dirty = bool(local("status", "--porcelain", "--untracked-files=no"))
    repo = _host(host)["repo"]
    res = _ssh(host, f"cd {shlex.quote(repo)} && git rev-parse HEAD && echo --- && "
                     "git status --porcelain --untracked-files=no")
    info: Dict[str, Any] = {"host": host, "local_head": local_head, "local_dirty": local_dirty}
    if res.returncode != 0:
        info.update(ok=False, error=res.stderr.strip() or f"ssh exited with {res.returncode}")
        return info
    head, _, dirty = res.stdout.partition("---\n")
    info.update(remote_head=head.strip(), remote_dirty=bool(dirty.strip()))
    info["ok"] = info["remote_head"] == local_head and not local_dirty and not info["remote_dirty"]
    return info


def _parity_or_refuse(host: str) -> bool:
    p = check_parity(host)
    if p.get("ok"):
        return True
    if "error" in p:
        print(f"Error: ssh to {host} failed: {p['error']}. If the key login fails, the key setup "
              "must be repaired; the session cannot answer a password prompt.", file=sys.stderr)
    else:
        print(f"Refused: {host} is at {p['remote_head'][:10]}{' with uncommitted changes' if p['remote_dirty'] else ''}, "
              f"the local tree at {p['local_head'][:10]}{' with uncommitted changes' if p['local_dirty'] else ''}. "
              f"Commit and push, then run `git pull` in {_host(host)['repo']} on {host}.", file=sys.stderr)
    return False


def session_name_for(rel_dir: str) -> str:
    """The tmux session of a remote run, from runs/<investigation>/<run dir>; tmux does not accept
    '.' or ':' in a session name, so every other character becomes '_'."""
    parts = Path(str(rel_dir).strip("/")).parts[-2:]
    return re.sub(r"[^A-Za-z0-9_-]", "_", "run_" + "_".join(parts))[:64]


def _remote_run(host: str, study_args: List[str], rel_dir: str, gpu: Optional[int]) -> int:
    """Start `study.py <study_args>` on `host` inside a detached tmux session."""
    h = _host(host)
    session = session_name_for(rel_dir)
    # --gpu goes to study.py on the host, which selects the device and records it in the README
    args = list(study_args) + ([] if gpu is None else ["--gpu", str(int(gpu))])
    inner = (f"cd {shlex.quote(h['repo'])} && {h['python']} tools/study.py "
             + " ".join(shlex.quote(a) for a in args))
    res = _ssh(host, f"tmux new-session -d -s {shlex.quote(session)} {shlex.quote(inner)}")
    if res.returncode != 0:
        print(f"Error: starting tmux on {host} failed: {res.stderr.strip()}", file=sys.stderr)
        return 2
    print(f"Started on {host} in tmux session {session!r}: {rel_dir}")
    print(f"Follow with: python3 tools/study.py status {rel_dir} --host {host}")
    return 0


def cmd_fetch(rel_dir: str, host: str, with_nc: bool = False) -> int:
    """Copy a run or study directory back from `host` to the same path under the local repository;
    the NetCDF files (trajectories and restarts, often gigabytes) only with `with_nc`."""
    rel = str(rel_dir).strip("/")
    if Path(rel).is_absolute() or rel.startswith(".."):
        print("Error: give the directory relative to the repository, e.g. runs/<inv>_<date>/<stem>", file=sys.stderr)
        return 2
    dest = _REPO_ROOT / rel
    dest.mkdir(parents=True, exist_ok=True)
    args = ["rsync", "-a", "-e", "ssh -o BatchMode=yes"]
    if not with_nc:
        args += ["--exclude", "*.nc"]
    args += [f"{host}:{_host(host)['repo']}/{rel}/", f"{dest}/"]
    res = _transfer(args)
    if res.returncode != 0:
        print(f"Error: rsync from {host} failed: {res.stderr.strip()}", file=sys.stderr)
        return 2
    print(f"Fetched {host}:{rel} to {_rel(dest)}" + ("" if with_nc else " (without the .nc files)"))
    return 0


def remote_status(rel_dir: str, host: str, as_json: bool = False) -> int:
    """The state of a remote run or study: a study through `study.py status` on the host, a single
    run from its summary file, else from its tmux session."""
    h = _host(host)
    rel = str(rel_dir).strip("/")
    absdir = f"{h['repo']}/{rel}"
    session = session_name_for(rel)
    cmd = (f"if [ -f {shlex.quote(absdir + '/manifest.json')} ]; then "
           f"cd {shlex.quote(h['repo'])} && {h['python']} tools/study.py status {shlex.quote(rel)}"
           + (" --json" if as_json else "") + "; "
           f"elif ls {shlex.quote(absdir)}/*_summary.json >/dev/null 2>&1; then "
           f"echo __SUMMARY__; cat $(ls -1 {shlex.quote(absdir)}/*_summary.json | tail -n 1); "
           f"elif tmux has-session -t {shlex.quote(session)} 2>/dev/null; then echo __RUNNING__; "
           f"else echo __STOPPED__; fi")
    res = _ssh(host, cmd)
    if res.returncode != 0:
        print(f"Error: ssh to {host} failed: {res.stderr.strip()}", file=sys.stderr)
        return 2
    out = res.stdout.strip()
    if out.startswith("__SUMMARY__"):
        s = json.loads(out[len("__SUMMARY__"):])
        if as_json:
            print(json.dumps({"run_dir": rel, "host": host, "state": "ended", "summary": s}, indent=2))
        else:
            print(f"{rel} on {host}: ended, status {s.get('status')}, {s.get('steps')} steps, "
                  f"t = {s.get('sim_time')}; fetch with: python3 tools/study.py fetch {rel} --host {host}")
    elif out in ("__RUNNING__", "__STOPPED__"):
        state = "running" if out == "__RUNNING__" else "stopped without a summary (crashed while loading?)"
        print(json.dumps({"run_dir": rel, "host": host, "state": state}) if as_json
              else f"{rel} on {host}: {state}")
    else:
        print(out)
    return 0


def find_study_dir(study_name: str) -> Optional[Path]:
    """The latest made directory of the study `study_name`: runs/<name>_<date>/ (or runs/<name>/)."""
    runs = _REPO_ROOT / "runs"
    found = [d for d in [runs / study_name] + sorted(runs.glob(f"{study_name}_????-??-??"))
             if (d / "manifest.json").exists()]
    return found[-1] if found else None


def _launch_on_host(study_file: Path, host: str) -> int:
    """Copy `study_file` to runs/<name>_<date>/study.json on `host` and run `launch` there."""
    spec = json.loads(Path(study_file).read_text(encoding="utf-8"))
    name = spec.get("name", Path(study_file).stem)
    base = Path(spec.get("base", ""))
    if base.is_absolute():
        spec["base"] = _rel(base)          # the host's clone has the same layout
    elif not (_REPO_ROOT / base).exists():
        spec["base"] = _rel(Path(study_file).resolve().parent / base)
    if Path(spec["base"]).is_absolute():
        print(f"Error: the base deck {spec['base']} is not inside the repository", file=sys.stderr)
        return 2
    rel = f"runs/{dated_name(name)}"
    if not _parity_or_refuse(host):
        return 2
    h = _host(host)
    tmp = Path(tempfile.mkdtemp()) / "study.json"
    tmp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    mk = _ssh(host, f"mkdir -p {shlex.quote(h['repo'] + '/' + rel)}")
    cp = _transfer(["scp", "-o", "BatchMode=yes", str(tmp), f"{host}:{h['repo']}/{rel}/study.json"], 120)
    if mk.returncode != 0 or cp.returncode != 0:
        print(f"Error: copying the study to {host} failed: {(mk.stderr or cp.stderr).strip()}", file=sys.stderr)
        return 2
    res = _ssh(host, f"cd {shlex.quote(h['repo'])} && {h['python']} tools/study.py launch {rel}/study.json",
               timeout=600)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip(), file=sys.stderr)
    return res.returncode


def cmd_launch(target: Union[str, Path], no_tmux: bool = False, host: Optional[str] = None) -> int:
    """Launch study runs across GPU lanes inside a detached tmux session; with `host`, on the GPU
    host (from a study.json, which is copied there)."""
    if host:
        if not (Path(target).is_file() and str(target).endswith(".json")):
            print("Error: launch --host needs the study.json", file=sys.stderr)
            return 2
        return _launch_on_host(Path(target), host)
    target_path = Path(target).resolve()
    if target_path.is_file() and target_path.name.endswith(".json"):
        if target_path.name == "manifest.json":
            study_dir = target_path.parent
        else:
            # Check if study has been made
            study_name = json.loads(target_path.read_text()).get("name", target_path.stem)
            study_dir = find_study_dir(study_name)
            if study_dir is None:
                print(f"Running make for {target_path} first...")
                ret = cmd_make(target_path)
                if ret != 0:
                    return ret
                study_dir = find_study_dir(study_name)
    else:
        study_dir = target_path

    manifest_file = study_dir / "manifest.json"
    if not manifest_file.exists():
        print(f"Error: Study manifest not found in {study_dir}. Run 'make' first.", file=sys.stderr)
        return 1

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    exec_cfg = manifest.get("execution", {})
    gpus = exec_cfg.get("gpus", [0, 1])
    lanes_per_gpu = int(exec_cfg.get("lanes_per_gpu", 2))
    python_bin = exec_cfg.get("python", find_python_interpreter())
    runner_py = _REPO_ROOT / "src" / "run_warp.py"

    runs = manifest.get("runs", [])
    num_lanes = len(gpus) * lanes_per_gpu
    if num_lanes < 1:
        num_lanes = 1

    # Group runs round-robin across lanes
    # Each lane gets: (gpu_id, list_of_runs)
    lane_assignments: List[Tuple[int, List[Dict[str, Any]]]] = []
    for lane_idx in range(num_lanes):
        gpu_id = gpus[lane_idx % len(gpus)]
        lane_assignments.append((gpu_id, []))

    for i, r in enumerate(runs):
        lane_assignments[i % num_lanes][1].append(r)

    # Write commit.txt
    commit_file = study_dir / "commit.txt"
    try:
        with open(commit_file, "w", encoding="utf-8") as f:
            subprocess.run(["git", "log", "--oneline", "-1"], cwd=_REPO_ROOT, stdout=f, check=True)
            subprocess.run(["git", "status", "--short"], cwd=_REPO_ROOT, stdout=f, check=True)
    except Exception as err:
        commit_file.write_text(f"Git status failed: {err}\n", encoding="utf-8")

    # Generate run_lanes.sh script in study directory
    script_file = study_dir / "run_lanes.sh"
    sh_lines = [
        "#!/bin/bash",
        f"# Parameter study execution script for {manifest['name']}",
        f"STUDY_DIR={study_dir}",
        f"PY={python_bin}",
        f"RUNNER={runner_py}",
        f"SRC={_REPO_ROOT / 'src'}",
        'PROGRESS="$STUDY_DIR/progress.txt"',
        "",
        'log() { echo "$(date \'+%F %T\')  $*" >> "$PROGRESS"; }',
        "",
        "run_task() {",
        "  local gpu=$1",
        "  local rdir=$2",
        "  local deck=$3",
        "  local rname=$4",
        '  local stem="${deck%.json}"',
        '  if [ -f "$rdir/${stem}_metrics.csv" ] && [ -f "$rdir/${stem}_warp.nc" ] && grep -q "end   $rname exit 0" "$PROGRESS" 2>/dev/null; then',
        '    echo "Skipping already finished $rname"',
        "    return 0",
        "  fi",
        '  log "start $rname on GPU $gpu"',
        '  (cd "$rdir" && CUDA_VISIBLE_DEVICES=$gpu $PY "$RUNNER" --scene_file "$deck" --no-gui > run_terminal.log 2>&1)',
        "  local rc=$?",
        '  log "end   $rname exit $rc"',
        '  "$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); from warp_sph.study import record_outcome; '
        'record_outcome(sys.argv[2], sys.argv[3])" "$SRC" "$rdir" "$stem" >> "$PROGRESS" 2>&1',
        "}",
        "",
    ]

    for lane_idx, (gpu_id, lane_runs) in enumerate(lane_assignments):
        if not lane_runs:
            continue
        sh_lines.append(f"# Lane {lane_idx} on GPU {gpu_id}")
        sh_lines.append("(")
        for r in lane_runs:
            rdir = r["directory"]
            deck = r["deck_file"]
            rname = r["name"]
            sh_lines.append(f'  run_task {gpu_id} "{rdir}" "{deck}" "{rname}"')
        sh_lines.append(f") &")
        sh_lines.append("")

    sh_lines.extend([
        "wait",
        'log "SERIES DONE"',
        "",
    ])

    script_text = "\n".join(sh_lines)
    script_file.write_text(script_text, encoding="utf-8")
    script_file.chmod(0o755)

    # Launch execution
    session_name = f"study_{manifest['name']}"
    if not no_tmux and shutil.which("tmux"):
        # Check if tmux session already exists
        has_session = subprocess.run(["tmux", "has-session", "-t", session_name],
                                     capture_output=True).returncode == 0
        if has_session:
            print(f"Warning: Tmux session '{session_name}' is already running.", file=sys.stderr)
            return 1

        cmd = ["tmux", "new-session", "-d", "-s", session_name, f"bash {script_file}"]
        subprocess.run(cmd, check=True)
        print(f"Study launched in detached tmux session '{session_name}'.")
        print(f"Monitor session with: tmux attach -t {session_name}")
        print(f"Check progress with:  python tools/study.py status {study_dir}")
        return 0
    else:
        print(f"Launching lanes directly via bash {script_file}...")
        proc = subprocess.Popen(["bash", str(script_file)], cwd=study_dir)
        print(f"Background process started with PID {proc.pid}.")
        return 0


# --------------------------------------------------------------------------- #
#  5. Subcommand: status
# --------------------------------------------------------------------------- #

def cmd_status(study_dir_path: Union[str, Path], as_json: bool = False) -> int:
    """Print the execution status of all runs in a study directory."""
    study_dir = Path(study_dir_path).resolve()
    if study_dir.is_file() and study_dir.name.endswith(".json"):
        study_dir = study_dir.parent

    manifest_file = study_dir / "manifest.json"
    if not manifest_file.exists():
        if as_json:
            print(json.dumps({"error": f"No manifest.json found in {study_dir}"}, indent=2))
        else:
            print(f"Error: No manifest.json found in {study_dir}", file=sys.stderr)
        return 1

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    progress_file = study_dir / "progress.txt"
    progress_lines = []
    if progress_file.exists():
        progress_lines = progress_file.read_text(encoding="utf-8").splitlines()

    # Parse starts and ends from progress.txt
    starts: Dict[str, str] = {}
    ends: Dict[str, Tuple[int, str]] = {}
    for line in progress_lines:
        parts = line.strip().split()
        if len(parts) >= 4 and parts[2] == "start":
            rname = parts[3]
            gpu_str = parts[6] if len(parts) >= 7 else (parts[5] if len(parts) >= 6 else "?")
            starts[rname] = gpu_str
        elif len(parts) >= 5 and parts[2] == "end":
            rname = parts[3]
            exit_code = int(parts[5]) if len(parts) >= 6 else -1
            ends[rname] = (exit_code, parts[0] + " " + parts[1])

    runs = manifest.get("runs", [])
    col_name = max(len("Run Name"), max((len(r["name"]) for r in runs), default=10))

    header = f"{'Run Name':<{col_name}}  {'Status':<10}  {'GPU':<4}  {'Steps':<7}  {'Sim Time':<11}  {'dt/dt_CFL':<9}  Outcome"
    if not as_json:
        print(f"Parameter Study: {manifest['name']} ({len(runs)} runs)")
        print(header)
        print("-" * len(header))

    finished_count = 0
    failed_count = 0
    json_runs = []

    for r in runs:
        rname = r["name"]
        rdir = Path(r["directory"])
        deck_stem = Path(r["deck_file"]).stem

        # Determine status
        gpu = starts.get(rname, "-")
        status_str = "PENDING"
        outcome_str = ""

        metrics_csv = rdir / f"{deck_stem}_metrics.csv"
        term_log = rdir / "run_terminal.log"

        steps_val = "-"
        sim_time_val = "-"
        dt_cfl_val = "-"
        steps_num = None
        sim_time_num = None
        dt_cfl_num = None
        de_rel_num = None

        if rname in ends:
            exit_code, end_time = ends[rname]
            if exit_code == 0:
                status_str = "FINISHED"
                finished_count += 1
            else:
                status_str = f"FAILED({exit_code})"
                failed_count += 1
        elif rname in starts:
            status_str = "RUNNING"

        # Read metrics if available
        if metrics_csv.exists() and metrics_csv.stat().st_size > 0:
            try:
                with open(metrics_csv, "r", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                    if len(rows) > 1:
                        last_row = rows[-1]
                        header_cols = rows[0]
                        c_step = header_cols.index("step") if "step" in header_cols else 0
                        c_t = header_cols.index("t") if "t" in header_cols else 1
                        c_de = header_cols.index("dE_rel") if "dE_rel" in header_cols else None

                        steps_val = last_row[c_step]
                        steps_num = int(steps_val)
                        t_num = float(last_row[c_t])
                        sim_time_num = t_num
                        sim_time_val = f"{t_num:.4g} s" if t_num >= 0.01 else f"{t_num * 1e3:.4g} ms"
                        if c_de is not None and last_row[c_de]:
                            de_rel_num = float(last_row[c_de])
                            outcome_str = f"dE = {de_rel_num * 100:+.2f}%"
            except Exception:
                pass

        # Check last status row from run_terminal.log
        if term_log.exists():
            try:
                t_lines = term_log.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in reversed(t_lines):
                    # Look for status line: Step Wall Time dt dt/dt_CFL ...
                    parts = line.strip().split()
                    if len(parts) >= 6 and parts[0].isdigit():
                        try:
                            dt_cfl_num = float(parts[4])
                            dt_cfl_val = f"{dt_cfl_num:.3f}"
                            break
                        except ValueError:
                            pass
            except Exception:
                pass

        json_runs.append({
            "name": rname,
            "state": status_str,
            "gpu": None if gpu == "-" else gpu,
            "step": steps_num,
            "sim_time": sim_time_num,
            "dt_ratio": dt_cfl_num,
            "dE_rel": de_rel_num,
        })
        if not as_json:
            print(f"{rname:<{col_name}}  {status_str:<10}  {gpu:<4}  {steps_val:<7}  {sim_time_val:<11}  {dt_cfl_val:<9}  {outcome_str}")

    if as_json:
        print(json.dumps({
            "name": manifest["name"],
            "study_dir": str(study_dir),
            "finished": finished_count,
            "failed": failed_count,
            "remaining": len(runs) - finished_count - failed_count,
            "runs": json_runs,
        }, indent=2))
    else:
        print("-" * len(header))
        print(f"Summary: {finished_count} finished, {failed_count} failed, {len(runs) - finished_count - failed_count} remaining.\n")
    return 0


# --------------------------------------------------------------------------- #
#  6. Subcommand: collect
# --------------------------------------------------------------------------- #

def cmd_collect(study_dir_path: Union[str, Path], output_csv: Optional[str] = None, as_json: bool = False) -> int:
    """Collect parameter study results into a summary CSV and terminal table."""
    study_dir = Path(study_dir_path).resolve()
    if study_dir.is_file() and study_dir.name.endswith(".json"):
        study_dir = study_dir.parent

    manifest_file = study_dir / "manifest.json"
    if not manifest_file.exists():
        print(f"Error: No manifest.json found in {study_dir}", file=sys.stderr)
        return 1

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    runs = manifest.get("runs", [])
    if not runs:
        print("No runs recorded in manifest.json")
        return 0

    param_keys = list(runs[0].get("parameters", {}).keys())

    collected_rows = []
    for r in runs:
        rname = r["name"]
        rdir = Path(r["directory"])
        deck_stem = Path(r["deck_file"]).stem
        params = r.get("parameters", {})

        metrics_csv = rdir / f"{deck_stem}_metrics.csv"
        term_log = rdir / "run_terminal.log"
        msg_log = rdir / f"{deck_stem}_messages.log"

        end_step = None
        end_time = None
        dE_total_rel = None
        mLW_end = None
        wall_time_s = None
        min_dt_ratio = 1.0

        if metrics_csv.exists() and metrics_csv.stat().st_size > 0:
            try:
                with open(metrics_csv, "r", encoding="utf-8") as f:
                    rdr = csv.reader(f)
                    header_cols = next(rdr)
                    rows = list(rdr)
                    if rows:
                        last = rows[-1]
                        c_step = header_cols.index("step") if "step" in header_cols else 0
                        c_t = header_cols.index("t") if "t" in header_cols else 1
                        c_de = header_cols.index("dE_rel") if "dE_rel" in header_cols else None
                        c_mlw = header_cols.index("mLW") if "mLW" in header_cols else None

                        end_step = int(last[c_step])
                        end_time = float(last[c_t])
                        if c_de is not None and last[c_de]:
                            dE_total_rel = float(last[c_de])
                        if c_mlw is not None and last[c_mlw]:
                            mLW_end = float(last[c_mlw])
            except Exception as err:
                print(f"Warning: error reading {metrics_csv}: {err}", file=sys.stderr)

        # Parse terminal log for wall time and minimum dt ratio
        log_to_read = term_log if term_log.exists() else (msg_log if msg_log.exists() else None)
        if log_to_read:
            try:
                text = log_to_read.read_text(encoding="utf-8", errors="replace")
                # Look for wall time summary: "in X steps, Y.Z s"
                m_wall = re.search(r"in\s+\d+\s+steps,\s+([\d.]+)\s*s", text)
                if m_wall:
                    wall_time_s = float(m_wall.group(1))

                # Scan dt/dt_CFL values
                for line in text.splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 6 and parts[0].isdigit():
                        try:
                            wall_time_s = float(parts[1])
                            ratio = float(parts[4])
                            if ratio < min_dt_ratio:
                                min_dt_ratio = ratio
                        except ValueError:
                            pass
            except Exception:
                pass

        row_dict = {
            "run": rname,
            **params,
            "steps": end_step if end_step is not None else "",
            "sim_time": end_time if end_time is not None else "",
            "wall_s": f"{wall_time_s:.1f}" if wall_time_s is not None else "",
            "dE_rel_pct": f"{dE_total_rel * 100:+.3f}%" if dE_total_rel is not None else "",
            "leftover_LW": f"{mLW_end:+.3e}" if mLW_end is not None else "",
            "min_dt_ratio": f"{min_dt_ratio:.3f}" if min_dt_ratio != 1.0 else "1.000",
        }
        collected_rows.append(row_dict)

        # Update run's README.md with outcome
        readme_file = rdir / "README.md"
        if readme_file.exists():
            readme_text = readme_file.read_text(encoding="utf-8")
            if "Pending execution." in readme_text:
                outcome_update = [
                    f"- Status: Completed {end_step} steps to simulated time {end_time:.4g} s." if end_step else "- Status: Interrupted.",
                    f"- Wall-clock time: {wall_time_s:.1f} s." if wall_time_s else "",
                    f"- Total energy balance change: {dE_total_rel * 100:+.3f}% of |E0|." if dE_total_rel is not None else "",
                    f"- Integrator leftover LW: {mLW_end:+.3e}." if mLW_end is not None else "",
                    f"- Min timestep ratio dt/dt_CFL: {min_dt_ratio:.3f}." if min_dt_ratio != 1.0 else "- Step stayed at acoustic CFL limit.",
                ]
                new_outcome = "## Outcome\n" + "\n".join(line for line in outcome_update if line)
                readme_text = readme_text.replace("## Outcome\nPending execution.", new_outcome)
                readme_file.write_text(readme_text, encoding="utf-8")

    # Save to CSV
    csv_dest = Path(output_csv) if output_csv else (study_dir / "results.csv")
    with open(csv_dest, "w", encoding="utf-8", newline="") as f:
        if collected_rows:
            writer = csv.DictWriter(f, fieldnames=list(collected_rows[0].keys()))
            writer.writeheader()
            writer.writerows(collected_rows)

    if as_json:
        print(json.dumps({
            "name": manifest["name"],
            "study_dir": str(study_dir),
            "results_csv": str(csv_dest),
            "rows": collected_rows,
        }, indent=2))
        return 0

    # Output to stdout
    print(f"\nParameter Study Results: {manifest['name']}")
    if collected_rows:
        headers = list(collected_rows[0].keys())
        col_widths = {h: max(len(h), max(len(str(r[h])) for r in collected_rows)) for h in headers}
        header_line = "  ".join(f"{h:<{col_widths[h]}}" for h in headers)
        print(header_line)
        print("-" * len(header_line))
        for r in collected_rows:
            print("  ".join(f"{str(r[h]):<{col_widths[h]}}" for h in headers))
        print()

    print(f"Summary written to {csv_dest}")
    return 0


# --------------------------------------------------------------------------- #
#  CLI Parser
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="study.py",
        description="sigmaSPH Parameter Study Tool: specification, execution, and result aggregation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # keys [pattern]
    p_keys = subparsers.add_parser("keys", help="Print registry keys, defaults, and meanings")
    p_keys.add_argument("pattern", nargs="?", default=None, help="Filter pattern (case-insensitive substring/glob)")
    p_keys.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")

    # check <deck>
    p_check = subparsers.add_parser("check", help="Load and validate a deck without GPU")
    p_check.add_argument("deck", help="Path to scene deck (JSON)")
    p_check.add_argument("--strict", action="store_true", help="Treat deck_check warnings as errors")
    p_check.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")

    # make <study.json>
    p_make = subparsers.add_parser("make", help="Create run directories with derived decks and READMEs")
    p_make.add_argument("study", help="Path to study.json")

    # run <deck> / run --continue <run_dir>
    p_run = subparsers.add_parser(
        "run", help="Run one deck in runs/<investigation>_<date>/<stem>/, or continue a run")
    p_run.add_argument("deck", nargs="?", default=None,
                       help="Deck path, or a stem or GG-DD_ name found in data/scenes/")
    p_run.add_argument("--why", default=None, help="The question the run answers (required, goes into README.md)")
    p_run.add_argument("--investigation", default=None,
                       help="Name of the investigation; the directory is runs/<name>_<date>/")
    p_run.add_argument("--set", action="append", default=[], dest="sets", metavar="KEY.PATH=VALUE",
                       help="Change a deck key for this run (value read as JSON); repeatable")
    p_run.add_argument("--dir", default=None, dest="dir_name",
                       help="Name of the run directory instead of the deck's stem")
    p_run.add_argument("--no-gui", action="store_true", help="Run headless instead of opening the viewer")
    p_run.add_argument("--gpu", type=int, default=None, help="CUDA device (sets CUDA_VISIBLE_DEVICES)")
    p_run.add_argument("--max-steps", type=int, default=None, help="Passed on to run_warp.py")
    p_run.add_argument("--duration", type=float, default=None, help="Passed on to run_warp.py")
    p_run.add_argument("--dry-run", action="store_true", help="Prepare the directory and print the command only")
    p_run.add_argument("--continue", default=None, dest="continue_dir", metavar="RUN_DIR",
                       help="Continue the run in RUN_DIR from its restart file")
    p_run.add_argument("--frame", type=int, default=None, help="Restart frame for --continue (default the last)")
    p_run.add_argument("--host", default=None, help="Run on the GPU host (primeline, or gpu from the laptop), headless")

    # launch <study.json or study_dir>
    p_launch = subparsers.add_parser("launch", help="Start study runs across GPU lanes")
    p_launch.add_argument("target", help="Path to study.json or study directory under runs/")
    p_launch.add_argument("--no-tmux", action="store_true", help="Run directly without detached tmux session")
    p_launch.add_argument("--host", default=None, help="Launch on the GPU host (needs the study.json)")

    # status <study_dir>
    p_status = subparsers.add_parser("status", help="Inspect status of runs in study directory")
    p_status.add_argument("study_dir", help="Path to study directory under runs/")
    p_status.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    p_status.add_argument("--host", default=None, help="Query a run or study directory on the GPU host")

    # fetch <dir> --host
    p_fetch = subparsers.add_parser("fetch", help="Copy a run or study directory back from the GPU host")
    p_fetch.add_argument("dir", help="Directory relative to the repository, e.g. runs/<inv>_<date>/<stem>")
    p_fetch.add_argument("--host", default=default_host(), help="GPU host (default: %(default)s)")
    p_fetch.add_argument("--with-nc", action="store_true", help="Also copy the NetCDF trajectory and restart files")

    # collect <study_dir>
    p_collect = subparsers.add_parser("collect", help="Aggregate metrics and energy balance across all runs")
    p_collect.add_argument("study_dir", help="Path to study directory under runs/")
    p_collect.add_argument("--output", "-o", default=None, help="Destination CSV file (default: results.csv)")
    p_collect.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "keys":
        return cmd_keys(args.pattern, as_json=args.as_json)
    elif args.command == "check":
        return cmd_check(args.deck, strict=args.strict, as_json=args.as_json)
    elif args.command == "make":
        return cmd_make(args.study)
    elif args.command == "run":
        return cmd_run(args.deck, why=args.why, investigation=args.investigation, sets=args.sets,
                       dir_name=args.dir_name, gui=not args.no_gui, gpu=args.gpu,
                       max_steps=args.max_steps, duration=args.duration, dry_run=args.dry_run,
                       continue_dir=args.continue_dir, frame=args.frame, host=args.host)
    elif args.command == "launch":
        return cmd_launch(args.target, no_tmux=args.no_tmux, host=args.host)
    elif args.command == "fetch":
        return cmd_fetch(args.dir, args.host, with_nc=args.with_nc)
    elif args.command == "status":
        if args.host:
            return remote_status(args.study_dir, args.host, as_json=args.as_json)
        return cmd_status(args.study_dir, as_json=args.as_json)
    elif args.command == "collect":
        return cmd_collect(args.study_dir, output_csv=args.output, as_json=args.as_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
