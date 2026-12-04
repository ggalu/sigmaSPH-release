# -*- coding: utf-8 -*-
"""
Record and compare fixed-step baselines of the Warp solver.

A change that should not alter what the solver computes is checked by running a fixed number of
steps on a set of decks before and after the change and demanding that `solver.dump()` be
bit-identical. Two runs of the same code on the same deck are
bit-identical, apart from the decks with moving rigid or shell bodies, so
any difference on the other decks is a change of what the solver computes. The same runs can
also time the phases of the step with `phase_timing`, which records CUDA events between the
phases of `SolidStep._advance` and so measures the device time of each phase without adding
synchronisation.

`record` runs every deck for `--steps` steps from its start and saves the dump, the step count,
the simulated time and the number of neighbour-list entries in `<out>/<deck>.npz`. With
`--time W T` it then runs W further warm-up steps and T timed steps, `--repeats` times, and
writes the mean time of each phase per step, the mean number of neighbours per particle, and
the spread of the step time over the repeats to `<out>/<deck>_timing.json`. The timed steps
continue from the dumped state, so the timing describes the deck after `--steps` steps and
not its very first steps.

`record` also writes `<out>/<deck>_memory.json`: the device memory that Warp's memory pool reports
in use (`wp.get_mempool_used_mem_current`) after the solver is built, after the first step (which
makes the first re-sort on a deck of 4096 particles or more) and after the dumped steps, and the
pool's high-water mark at the end. The high-water mark is that of the process, so it describes
the deck alone only when one deck is recorded per process. The file also takes the device
memory apart: every Warp array reachable from the solver, counted once by address, grouped into
the per-particle arrays (length N), the neighbour list, the re-sort keys and the rest, and the
hash grids of the levels, whose cell tables and point arrays Warp allocates natively
(`hashgrid.cpp`: 8 bytes per cell, and 2 x 2 x 1.5 n ints for the n points of a level). The
pool's figure minus these parts is the memory not accounted for (scan and sort scratch, the
grids of mesh bodies and boundary particles).

`compare` reads two such directories and reports, for every deck present in both, whether
every array of the dump is bit-identical, and otherwise the largest absolute difference of
each array that differs and the number of entries that differ.

    python3 tools/step_baseline.py record --out DIR [--steps 200] [--time 100 500]
        [--repeats 3] [--device cuda:0] [--resort-every K] DECK.json [DECK.json ...]
    python3 tools/step_baseline.py compare DIR_A DIR_B
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))


def _device_arrays(root):
    """Every Warp device array reachable from `root` through attributes, lists, tuples and
    dicts of objects of this package, as {address: (path, array)}; views of another array
    (no deleter) are left out, so that each allocation is counted once."""
    import warp as wp
    found, seen = {}, set()
    stack = [("s", root)]
    while stack:
        path, o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, wp.array):
            if o.deleter is not None and o.device.is_cuda and o.ptr not in found:
                found[o.ptr] = (path, o)
        elif isinstance(o, dict):
            stack.extend((f"{path}[{k!r}]", v) for k, v in o.items())
        elif isinstance(o, (list, tuple)):
            stack.extend((f"{path}[{i}]", v) for i, v in enumerate(o))
        elif type(o).__module__.startswith("warp_sph") and hasattr(o, "__dict__"):
            stack.extend((f"{path}.{k}", v) for k, v in vars(o).items())
    return found


def _memory(s):
    """The device memory of solver `s`, taken apart (see the module docstring)."""
    import warp as wp
    N = s.num_particles
    groups = {"particle": {}, "neighbour list": {}, "re-sort keys": {}, "other": {}}
    nbr_ptrs = {s.nbr.ptr, s.nstart.ptr, s.ncnt.ptr}
    sort_ptrs = set() if s._sort_keys is None else {s._sort_keys.ptr, s._sort_vals.ptr}
    for ptr, (path, a) in _device_arrays(s).items():
        b = int(a.capacity)
        if ptr in nbr_ptrs:
            g = "neighbour list"
        elif ptr in sort_ptrs:
            g = "re-sort keys"
        elif a.ndim == 1 and a.shape[0] == N:
            g = "particle"
        else:
            g = "other"
        groups[g][path] = b
    grids = 0
    for L, gr in enumerate(s.grids):
        n_l = int(s.lev_count[L]) if L < len(s.lev_count) else N
        grids += 8 * gr._dim_x * gr._dim_y * gr._dim_z
        if gr.reserved:
            # the point arrays exist from the first build on
            grids += 2 * 2 * 4 * int(1.5 * n_l)
    tot = {g: sum(v.values()) for g, v in groups.items()}
    used = int(wp.get_mempool_used_mem_current(s.device))
    return {"pool_used": used,
            "arrays": tot, "hash_grids": grids,
            "unaccounted": used - sum(tot.values()) - grids,
            "particle_arrays": dict(sorted(groups["particle"].items())),
            "other_arrays": dict(sorted(groups["other"].items()))}


def _record(args):
    import warp as wp
    wp.config.log_level = wp.LOG_WARNING
    from warp_sph import WarpSPHSolver

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for deck in args.decks:
        name = Path(deck).stem
        t0 = time.perf_counter()
        s = WarpSPHSolver(deck, device=args.device)
        if args.resort_every is not None:
            s.resort_every = args.resort_every
        t_init = time.perf_counter() - t0
        wp.synchronize()
        N = s.num_particles
        mem = {"particles": N, "after_build": _memory(s)}
        if args.steps > 0:
            s.step()
            wp.synchronize()
            mem["after_first_step"] = _memory(s)
        for _ in range(args.steps - 1):
            s.step()
        wp.synchronize()
        n_nbr = int(s.nstart[N:].numpy()[0])
        mem["after_steps"] = _memory(s)
        mem["pool_high"] = int(wp.get_mempool_used_mem_high(s.device))
        mem["release_threshold"] = int(wp.get_mempool_release_threshold(s.device))
        mem["nbr_entries"] = n_nbr
        mem["gpu"] = wp.get_device(args.device).name
        (out / f"{name}_memory.json").write_text(json.dumps(mem, indent=1))
        d = s.dump()
        np.savez(out / f"{name}.npz", step=s.step_count, time=s.time, n_nbr=n_nbr,
                 **{f"dump_{k}": v for k, v in d.items()})
        line = (f"{name}: N = {N}, {args.steps} steps to t = {s.time:.6g}, "
                f"{n_nbr / N:.2f} neighbours per particle, init {t_init:.1f} s, "
                f"{mem['after_steps']['pool_used'] / N:.0f} B per particle in use, "
                f"{mem['pool_high'] / N:.0f} B at the high-water mark")
        if args.time:
            warm, timed = args.time
            reps = []
            for _ in range(args.repeats):
                s.phase_timing = None
                for _ in range(warm):
                    s.step()
                s.phase_timing = {}
                s.phase_steps = 0
                wp.synchronize()
                t1 = time.perf_counter()
                nn = 0
                for _ in range(timed):
                    s.step()
                    nn += int(s.nstart[N:].numpy()[0])
                wp.synchronize()
                wall = (time.perf_counter() - t1) / timed
                ph = {k: v / s.phase_steps for k, v in s.phase_timing.items()}
                reps.append({"wall_ms": 1e3 * wall, "device_ms": sum(ph.values()),
                             "phases_ms": ph, "nbr_per_particle": nn / (timed * N)})
            s.phase_timing = None
            dev = np.array([r["device_ms"] for r in reps])
            # the neighbour phase: the grid build and the list's sub-phases (count, scan
            # with the read-back of the entry count, fill); "neighbour list" is the single
            # phase of the code before 2026-10-22, which also held the boundary lists
            nb = np.array([sum(v for k, v in r["phases_ms"].items()
                               if k == "hash grid build" or k.startswith("neighbour"))
                           for r in reps])
            info = {"deck": deck, "particles": N, "steps_before": args.steps,
                    "warmup": warm, "timed": timed, "device": str(s.device),
                    "gpu": wp.get_device(args.device).name, "repeats": reps,
                    "device_ms_mean": float(dev.mean()),
                    "device_ms_spread": float(dev.max() - dev.min()),
                    "neighbour_ms_mean": float(nb.mean()),
                    "neighbour_ms_spread": float(nb.max() - nb.min())}
            (out / f"{name}_timing.json").write_text(json.dumps(info, indent=1))
            line += (f"; step {dev.mean():.3f} ms (spread {dev.max() - dev.min():.3f}), "
                     f"grid + list {nb.mean():.3f} ms (spread {nb.max() - nb.min():.3f})")
        print(line, flush=True)
        del s


def _compare(args):
    a, b = Path(args.dir_a), Path(args.dir_b)
    names = sorted({p.stem for p in a.glob("*.npz")} & {p.stem for p in b.glob("*.npz")})
    if not names:
        print("no deck is present in both directories")
        return 1
    bad = 0
    for name in names:
        da, db = np.load(a / f"{name}.npz"), np.load(b / f"{name}.npz")
        keys = sorted(set(da.files) | set(db.files))
        diffs = []
        for k in keys:
            if k not in da.files or k not in db.files:
                diffs.append(f"{k} present in one only")
                continue
            x, y = da[k], db[k]
            if x.shape != y.shape:
                diffs.append(f"{k} shape {x.shape} vs {y.shape}")
            elif x.tobytes() != y.tobytes():
                ne = int(np.count_nonzero(x != y)) if x.dtype.kind in "fiub" else -1
                md = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) \
                    if x.dtype.kind in "fiu" else float("nan")
                diffs.append(f"{k}: {ne} entries differ, largest |diff| {md:.3g}")
        if diffs:
            bad += 1
            print(f"{name}: DIFFERS")
            for line in diffs:
                print("    " + line)
        else:
            print(f"{name}: bit-identical ({len(keys)} arrays)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--steps", type=int, default=200)
    r.add_argument("--time", type=int, nargs=2, metavar=("WARMUP", "TIMED"))
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--resort-every", type=int,
                   help="re-sort every this many steps (0: never) instead of the solver's 20; "
                        "this changes the particle order and hence the dumps")
    r.add_argument("decks", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("dir_a")
    c.add_argument("dir_b")
    args = ap.parse_args()
    if args.cmd == "record":
        _record(args)
        return 0
    return _compare(args)


if __name__ == "__main__":
    sys.exit(main())
