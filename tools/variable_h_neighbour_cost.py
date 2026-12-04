# -*- coding: utf-8 -*-
"""
The cost of the neighbour search with a smoothing length that differs between particles.

The question is which way of finding the pairs r < h_ij = (h_i + h_j)/2 costs least when h varies,
and how much more it costs than the search on a deck of one h with the same particle count.
Four variants are measured:

- "single grid": one hash grid of cell width h_max, every particle queried against it (the
  solver with level_ratio = 1e9, which puts all particles on one level whose largest h is
  h_max).
- "groups": one grid of cell width h_max, built with Warp's group ids (one group per octave
  level), and one grouped query per level, so that a query skips the candidates of the other
  levels without a distance test. It is measured with kernels of this script, which follow the
  solver's list kernels line for line apart from the grouped query.
- "octave levels": one grid per band of h of ratio 2.
- "sqrt2 levels": one grid per band of ratio sqrt(2) (the solver's default, `level_ratio` in
  solid_step.py).

Two kinds of 3D deck are used. The block deck is a cube of fine particles (spacing dx_f,
h = 3 dx_f) inside a larger cube of coarse particles (spacing r dx_f, h = 3 r dx_f), with about
half of the particles in each, for ratios r = 2, 4 and 16; it has two values of h, so that the
octave and sqrt(2) bands give the same two levels on it. The graded deck is a row of slabs whose
spacing grows by 2^(1/4) from slab to slab, up to the ratio 4 or 16, so that h takes many
values and the band width matters (make_graded).  The variant "octave, no cull" is the octave
levels without the skip of a level whose bounding box a query cannot reach. The control is a uniform lattice of the same total particle count and
h = 3 dx_f. No step is taken: the solver is built with neighbour_list_only=True, and only
`_build_neighbour_list` is timed (the grid builds, the count kernel, the scan with its read-back,
and the fill kernel), from CUDA events, over a fixed number of builds on the initial positions.
Each timing is repeated, and the record gives the mean and the range. The number of builds per
repeat is lowered for a slow variant, so that a repeat takes about 2 s, and a variant whose one
build takes more than 5 s is timed once, from the host clock.

For each variant the script also counts the candidates that the grids return per particle, the
entries of the list per particle (the true neighbours), the same two numbers for the fine
particles alone, and the memory of the grids' cell tables (two int32 per cell).

    python3 tools/variable_h_neighbour_cost.py [--particles 400000] [--builds 50] [--repeats 3]
        [--ratios 2 4 16] [--out FILE.json]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from warp_sph import WarpSPHSolver  # noqa: E402
from warp_sph.solid_step import SolidStep, NB_SHIFT, NB_ROW, level_reached, nbr_put  # noqa: E402
from warp_sph.materials import MaterialRecord, EOS_LINEAR, PLASTICITY_NONE  # noqa: E402
from warp_sph.scene_loader import SceneData  # noqa: E402


def _lattice(lo, n, dx):
    g = [lo[k] + dx * (np.arange(n[k]) + 0.5) for k in range(3)]
    return np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)


def make_points(n_total, ratio, dx_f=1.0):
    """Fine cube of about n_total/2 particles inside a coarse cube of about n_total/2; or, for
    ratio 1, one uniform cube of n_total particles."""
    if ratio == 1:
        m = int(round(n_total ** (1.0 / 3.0)))
        pts = _lattice((0.0, 0.0, 0.0), (m, m, m), dx_f)
        return pts, np.full(len(pts), 3.0 * dx_f)
    m_f = int(round((n_total / 2) ** (1.0 / 3.0)))
    L_f = m_f * dx_f
    dx_c = ratio * dx_f
    m_c = int(math.ceil(((L_f / dx_c) ** 3 + n_total / 2) ** (1.0 / 3.0)))
    m_c += (m_c - int(math.ceil(L_f / dx_c))) % 2          # a hole centred in the coarse cube
    L_c = m_c * dx_c
    c0 = 0.5 * (L_c - L_f)
    fine = _lattice((c0, c0, c0), (m_f, m_f, m_f), dx_f)
    coarse = _lattice((0.0, 0.0, 0.0), (m_c, m_c, m_c), dx_c)
    inside = np.all((coarse > c0 - 0.5 * dx_c) & (coarse < c0 + L_f + 0.5 * dx_c), axis=1)
    coarse = coarse[~inside]
    pts = np.concatenate([fine, coarse])
    h = np.concatenate([np.full(len(fine), 3.0 * dx_f), np.full(len(coarse), 3.0 * dx_c)])
    return pts, h


def make_graded(n_total, ratio, dx_f=1.0, per_octave=4):
    """Slabs along x of square cross-section L, slab k of spacing dx_f g^k with
    g = 2^(1/per_octave), up to the spacing ratio dx_f, each slab 12 of its own spacings wide,
    and L chosen so that the total is about n_total: h varies in steps of g, not in two values."""
    g = 2.0 ** (1.0 / per_octave)
    nk = int(round(math.log(ratio) / math.log(g))) + 1
    dxs = [dx_f * g ** k for k in range(nk)]
    # n_total = sum_k 12 (L/dx_k)^2
    L = math.sqrt(n_total / sum(12.0 / d ** 2 for d in dxs))
    pts, hs, x0 = [], [], 0.0
    for d in dxs:
        m = max(1, int(round(L / d)))
        q = _lattice((x0, 0.0, 0.0), (12, m, m), d)
        pts.append(q)
        hs.append(np.full(len(q), 3.0 * d))
        x0 += 12 * d
    return np.concatenate(pts), np.concatenate(hs)


def make_scene(pts, h):
    n = len(pts)
    dx0 = float(h.min()) / 3.0
    eos = np.zeros(20, dtype=np.float32)
    eos[0], eos[1], eos[3] = 100.0, 1000.0, 1.0e7
    rec = MaterialRecord(name="m", mat_id=0, density0=1000.0, c0=100.0, G=0.0, K=1.0e7,
                         is_solid=True, eos_type=EOS_LINEAR, eos_params=eos,
                         plasticity_type=PLASTICITY_NONE, plasticity_params=np.zeros(12, np.float32))
    vol = np.full(n, dx0 ** 3, dtype=np.float32)
    return SceneData(
        domain_start=pts.min(axis=0) - 2.0 * h.max(), domain_end=pts.max(axis=0) + 2.0 * h.max(),
        particle_radius=dx0 / 2.0, dx0=dx0, support_radius_factor=6.0, h=3.0 * dx0, dim_mode=0,
        boundary_type="open", axi_r_min=dx0 / 2.0, z_layer=dx0, cfl=0.3, duration=1.0,
        max_steps=10, solver_type="hypoElastic", density0=1000.0, c0=100.0, gamma_eos=7.0,
        materials=[rec], num_particles=n, positions=pts.astype(np.float32),
        velocities=np.zeros((n, 3), np.float32), masses=vol * 1000.0, volumes=vol,
        densities=np.full(n, 1000.0, np.float32), object_ids=np.zeros(n, np.int32),
        mat_ids=np.zeros(n, np.int32), colors=np.full((n, 3), 128.0, np.float32),
        h_particles=(h.astype(np.float32) if h.min() != h.max() else None))


@wp.kernel
def candidates_kernel(grids: wp.array(dtype=wp.uint64), nlev: int, lev_off: wp.array(dtype=int),
                      lev_h: wp.array(dtype=float), lev_lo: wp.array(dtype=wp.vec3),
                      lev_hi: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3),
                      h_p: wp.array(dtype=float), cand: wp.array(dtype=int)):
    """The candidates the per-level queries of the solver's list kernels return (no images),
    with the same skip of a level whose bounding box the query cannot reach."""
    i = wp.tid()
    hi = h_p[i]
    c = int(0)
    for lev in range(nlev):
        rq = 0.5 * (hi + lev_h[lev])
        if level_reached(x[i], 1.001 * rq, lev_lo[lev], lev_hi[lev]) != 0:
            q = wp.hash_grid_query(grids[lev], x[i], rq)
            k = int(0)
            while wp.hash_grid_query_next(q, k):
                c += 1
    cand[i] = c


@wp.kernel
def group_count_kernel(grid: wp.uint64, nlev: int, lev_h: wp.array(dtype=float),
                       x: wp.array(dtype=wp.vec3), h_p: wp.array(dtype=float),
                       cnt: wp.array(dtype=wp.int64), cand: wp.array(dtype=int)):
    """nbr_count_kernel with one grouped grid: level L is group L, queried with group L."""
    i = wp.tid()
    xi = x[i]
    hi = h_p[i]
    c = int(0)
    cc = int(0)
    for lev in range(nlev):
        q = wp.hash_grid_query(grid, xi, 0.5 * (hi + lev_h[lev]), lev)
        j = int(0)
        while wp.hash_grid_query_next(q, j):
            cc += 1
            if j != i:
                if wp.length(xi - x[j]) < 0.5 * (hi + h_p[j]):
                    c += 1
    cnt[i] = wp.int64(c)
    cand[i] = cc


@wp.kernel
def group_fill_kernel(grid: wp.uint64, nlev: int, lev_h: wp.array(dtype=float),
                      x: wp.array(dtype=wp.vec3), h_p: wp.array(dtype=float),
                      nstart: wp.array(dtype=wp.int64), nbr: wp.array2d(dtype=int)):
    i = wp.tid()
    xi = x[i]
    hi = h_p[i]
    c = nstart[i]
    for lev in range(nlev):
        q = wp.hash_grid_query(grid, xi, 0.5 * (hi + lev_h[lev]), lev)
        j = int(0)
        while wp.hash_grid_query_next(q, j):
            if j != i:
                if wp.length(xi - x[j]) < 0.5 * (hi + h_p[j]):
                    nbr_put(nbr, c, j | (0 << NB_SHIFT))
                    c += wp.int64(1)


def _time(fn, builds, repeats):
    """ms per call of fn: `repeats` timings of up to `builds` calls each, fewer when one call is
    slow, so that a repeat takes about 2 s; one timing of one call when that call takes > 5 s."""
    wp.synchronize()
    t0 = time.perf_counter()
    fn()
    wp.synchronize()
    t1 = time.perf_counter() - t0
    if t1 > 5.0:
        return [1e3 * t1]
    builds = max(2, min(builds, int(2.0 / max(t1, 1e-6))))
    out = []
    for _ in range(repeats):
        fn()
        wp.synchronize()
        e0 = wp.Event(enable_timing=True)
        e1 = wp.Event(enable_timing=True)
        wp.record_event(e0)
        for _ in range(builds):
            fn()
        wp.record_event(e1)
        wp.synchronize_event(e1)
        out.append(wp.get_event_elapsed_time(e0, e1) / builds)
    return out


def _grid_cells(grid):
    return int(grid._dim_x) * int(grid._dim_y) * int(grid._dim_z)


def measure(pts, h, builds, repeats, ratio):
    sd = make_scene(pts, h)
    fine = h == h.min()
    rows = []
    variants = [("single grid", 1.0e9, True), ("octave levels", 2.0, True),
                ("octave, no cull", 2.0, False), ("sqrt2 levels", 2.0 ** 0.5, True)]
    if ratio == 1:
        variants = [("uniform", 2.0, True)]
    for name, lr, cull in variants:
        old = SolidStep.level_ratio
        SolidStep.level_ratio = lr
        try:
            s = WarpSPHSolver(sd, neighbour_list_only=True)
        finally:
            SolidStep.level_ratio = old
        s.level_cull = cull
        s._build_neighbour_list()
        N = s.num_particles
        t = _time(s._build_neighbour_list, builds, repeats)
        cand = wp.zeros(N, dtype=int)
        wp.launch(candidates_kernel, dim=N, inputs=[s.levels.grid_ids, s.nlev, s.levels.off,
                                                    s.levels.h, s.levels.lo, s.levels.hi, s.x,
                                                    s.h_p, cand])
        cnt = np.diff(s.nstart.numpy()[:N + 1])
        cn = cand.numpy()
        f = (s.h_p.numpy() == s.h_p.numpy().min())
        rows.append(dict(variant=name, levels=s.nlev, ms=t, ms_mean=float(np.mean(t)),
                         ms_range=float(np.ptp(t)), cand=float(cn.mean()), nbr=float(cnt.mean()),
                         cand_fine=float(cn[f].mean()), nbr_fine=float(cnt[f].mean()),
                         cell_mib=sum(8 * _grid_cells(g) for g in s.grids) / 2 ** 20))
        if name == "octave levels":
            # the same levels as groups of one grid of cell width h_max
            g = wp.HashGrid(*[min(256, 1 << max(4, int(math.ceil(math.log2(2.0 * e / float(h.max()) + 4.0)))))
                              for e in np.ptp(pts, axis=0)], device=s.device)
            ncnt = wp.zeros(N + 1, dtype=wp.int64)
            nst = wp.zeros(N + 1, dtype=wp.int64)
            gc = wp.zeros(N, dtype=int)
            state = {"nbr": wp.empty((1, NB_ROW), dtype=int)}
            hmax = float(s.h_max)

            def grouped():
                g.build(points=s.x, radius=hmax, groups=s.lev_p)
                wp.launch(group_count_kernel, dim=N, inputs=[g.id, s.nlev, s.levels.h, s.x, s.h_p, ncnt, gc])
                wp.utils.array_scan(ncnt, nst, inclusive=False)
                n_nbr = int(nst[N:].numpy()[0])
                if n_nbr >= state["nbr"].shape[0] * NB_ROW:
                    state["nbr"] = wp.empty((int(1.25 * n_nbr) // NB_ROW + 1, NB_ROW), dtype=int)
                wp.launch(group_fill_kernel, dim=N, inputs=[g.id, s.nlev, s.levels.h, s.x, s.h_p, nst, state["nbr"]])

            grouped()
            tg = _time(grouped, builds, repeats)
            gcn = gc.numpy()
            gcnt = np.diff(nst.numpy()[:N + 1])
            assert int(gcnt.sum()) == int(cnt.sum()), "grouped list differs from the solver's"
            rows.append(dict(variant="groups", levels=s.nlev, ms=tg, ms_mean=float(np.mean(tg)),
                             ms_range=float(np.ptp(tg)), cand=float(gcn.mean()), nbr=float(gcnt.mean()),
                             cand_fine=float(gcn[f].mean()), nbr_fine=float(gcnt[f].mean()),
                             cell_mib=8 * _grid_cells(g) / 2 ** 20))
            del g
        del s
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--particles", type=int, default=400000)
    ap.add_argument("--builds", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0, 4.0, 16.0])
    ap.add_argument("--graded", type=float, nargs="*", default=[4.0, 16.0])
    ap.add_argument("--out")
    args = ap.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    result = {"gpu": wp.get_device().name, "particles": args.particles, "builds": args.builds,
              "repeats": args.repeats, "cases": []}
    cases = [("uniform", 1.0)] + [("block", r) for r in args.ratios] + \
        [("graded", r) for r in args.graded]
    for geom, ratio in cases:
        pts, h = (make_graded if geom == "graded" else make_points)(args.particles, ratio)
        t0 = time.perf_counter()
        rows = measure(pts, h, args.builds, args.repeats, ratio)
        result["cases"].append({"geometry": geom, "ratio": ratio, "N": len(pts),
                                "N_fine": int((h == h.min()).sum()), "rows": rows})
        print(f"{geom} ratio {ratio:g}: N = {len(pts)}, finest h {int((h == h.min()).sum())} "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
        for r in rows:
            print(f"  {r['variant']:14s} levels {r['levels']}  {r['ms_mean']:8.3f} ms "
                  f"(range {r['ms_range']:.3f})  candidates {r['cand']:8.1f} (fine {r['cand_fine']:8.1f})  "
                  f"neighbours {r['nbr']:6.1f} (fine {r['nbr_fine']:6.1f})  cells {r['cell_mib']:.1f} MiB",
                  flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
