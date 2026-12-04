#!/usr/bin/env python3
"""
Fragment mass distribution of a brittle target, from a sigmaSPH NetCDF trajectory.

The question this answers is the one the Grady-Kipp tension card (DAM003, CODE_DESCRIPTION
§6.7) was added for: does the concrete come apart into a realistic spread of fragments --
a few large pieces in the far field alongside fine debris near the crater -- or into one
intact disc, or into powder?  The instrument is connectivity of intact material.  Two
particles of the target are bonded when they are closer than `--bond` x dx0 (1.5 by
default, which takes the face and the in-plane diagonal neighbours of the lattice and
nothing across a one-particle gap) and both are still intact, meaning a combined damage
1 - (1 - D_c)(1 - D_t) below `--dmax` (0.99).  A fragment is a connected component of that
graph; a particle past `--dmax` is not a fragment of one particle but "rubble", reported
as a mass of its own, because a fully damaged particle is material whose fragment size is
below the resolution, not a fragment of the particle's size.

What it reports, per frame:
  * the number of fragments of at least `--min-particles` (10) particles, the resolution
    floor: below it a fragment's size is the lattice's, not the physics';
  * the largest fragment's share of the target mass, and the rubble share;
  * b of N(>m) ~ m^-b, fitted over the resolved range with the three largest fragments
    left out (they are the few large pieces whose number is not a power law);
  * the median fragment mass against the distance of its centroid from the impact axis,
    which should rise outward if the rate dependence is doing its work.

The quarter-symmetry decks mirror everything across y = 0 and z = 0.  With `--quarter`
each fragment is unfolded into the full body: one that touches neither plane stands for
four fragments of its mass, one that touches one plane for two of twice its mass, one
that touches both for one of four times its mass.  A fragment "touches" a plane when a
member lies within one dx0 of it.  The flag changes the counting, not the bonds, and a
fragment that meets a plane is flagged in the listing either way, since its shape there
is forced by the mirror rather than chosen by the flaws.

Masses are counts x rho0 dx0^3, which is exact for the lattice the target was built on
and ignores the small mass the ALE transport does not move.  In the mm/kg/ms units of the
concrete decks rho0 = 2.7e-6 kg/mm^3, and the tool prints grams.

It does NOT establish that a distribution is converged in time: fragments that are still
moving apart can be bonded by proximity at one frame and not at the next.  Evaluate
several frames (`--times`) and read the late ones; a distribution that stops changing is
the one to compare with experiment.

Usage:
    python3 tools/fragment_distribution.py run.nc --dx0 2 --quarter \
        --times 0.1 0.3 0.6 1.1 --png fragments.png
"""
import argparse
import sys

import numpy as np


def load_frame(ds, f, obj):
    oid = np.asarray(ds.variables["object_id"][f]).astype(int)
    sel = oid == obj
    c = np.asarray(ds.variables["coordinates"][f], dtype=np.float64)[sel]
    D = np.zeros(sel.sum())
    if "damage" in ds.variables:
        D = np.asarray(ds.variables["damage"][f], dtype=np.float64)[sel]
    Dt = np.zeros(sel.sum())
    if "damage_t" in ds.variables:
        Dt = np.asarray(ds.variables["damage_t"][f], dtype=np.float64)[sel]
    return c, D, Dt


def fragments(c, D, Dt, dx0, bond, dmax, tension_only=False):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    d_eff = Dt if tension_only else 1.0 - (1.0 - D) * (1.0 - Dt)
    intact = d_eff < dmax
    idx = np.nonzero(intact)[0]
    tree = cKDTree(c[idx])
    pairs = tree.query_pairs(bond * dx0, output_type="ndarray")
    n = idx.size
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    ncomp, lab = connected_components(g, directed=False)
    return idx, lab, ncomp, intact


def analyse(c, D, Dt, args):
    idx, lab, ncomp, intact = fragments(c, D, Dt, args.dx0, args.bond, args.dmax,
                                        args.tension_only)
    mp = args.rho0 * args.dx0 ** 3 * 1e3            # grams per particle
    total_n = c.shape[0]
    counts = np.bincount(lab, minlength=ncomp)
    cx = np.zeros((ncomp, 3))
    for k in range(3):
        cx[:, k] = np.bincount(lab, weights=c[idx, k], minlength=ncomp) / counts
    near = args.dx0
    touch_y = np.bincount(lab, weights=(c[idx, 1] < near), minlength=ncomp) > 0
    touch_z = np.bincount(lab, weights=(c[idx, 2] < near), minlength=ncomp) > 0
    mult = np.ones(ncomp)
    mfac = np.ones(ncomp)
    if args.quarter:
        both = touch_y & touch_z
        one = touch_y ^ touch_z
        none = ~(touch_y | touch_z)
        mult[none], mfac[none] = 4.0, 1.0
        mult[one], mfac[one] = 2.0, 2.0
        mult[both], mfac[both] = 1.0, 4.0
    body = 4.0 if args.quarter else 1.0
    mass = counts * mp * mfac
    r = np.hypot(cx[:, 1], cx[:, 2])
    res = {
        "target_mass_g": total_n * mp * body,
        "rubble_frac": (~intact).sum() / total_n,
        "n_particles": total_n,
    }
    big = counts >= args.min_particles
    res["n_frag"] = int(np.sum(mult[big]))
    res["n_frag_small"] = int(np.sum(mult[~big]))
    order = np.argsort(-mass)
    res["largest"] = [(mass[i], mass[i] / res["target_mass_g"], r[i], cx[i, 0],
                       bool(touch_y[i] or touch_z[i])) for i in order[:8]]
    # cumulative number N(>m) over the resolved fragments, full body
    mb = mass[big]
    wb = mult[big]
    o = np.argsort(-mb)
    mb, wb = mb[o], wb[o]
    N_gt = np.cumsum(wb)
    res["cum"] = (mb, N_gt)
    fit = slice(3, None)
    if mb[fit].size >= 5 and mb[fit].max() > 3.0 * mb[fit].min():
        p = np.polyfit(np.log(mb[fit]), np.log(N_gt[fit]), 1)
        res["b"] = -p[0]
        res["b_range"] = (mb[fit].min(), mb[fit].max(), int(mb[fit].size))
    else:
        res["b"] = float("nan")
        res["b_range"] = None
    # median fragment mass against centroid radius
    edges = np.array(args.radii)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = big & (r >= lo) & (r < hi)
        rows.append((lo, hi, int(s.sum()), float(np.median(mass[s])) if s.any() else float("nan"),
                     float(np.sum(counts[s] * mp * mfac[s]) / res["target_mass_g"])))
    res["by_radius"] = rows
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nc")
    ap.add_argument("--dx0", type=float, required=True, help="initial particle spacing")
    ap.add_argument("--object", type=int, default=None,
                    help="objectId of the target (default: the largest id)")
    ap.add_argument("--rho0", type=float, default=2.7e-6, help="target density, mass/length^3")
    ap.add_argument("--bond", type=float, default=1.5, help="bond length in dx0")
    ap.add_argument("--dmax", type=float, default=0.99, help="damage above which a particle is rubble")
    ap.add_argument("--tension-only", action="store_true",
                    help="judge intactness by D_t alone, not 1 - (1 - D_c)(1 - D_t)")
    ap.add_argument("--min-particles", type=int, default=10)
    ap.add_argument("--quarter", action="store_true", help="unfold a y = 0, z = 0 quarter model")
    ap.add_argument("--times", type=float, nargs="*", default=None,
                    help="output times to evaluate (nearest frame); default the last frame")
    ap.add_argument("--radii", type=float, nargs="*", default=[0, 30, 60, 100, 160])
    ap.add_argument("--png", default=None, help="write N(>m) for the evaluated frames")
    args = ap.parse_args(argv)

    import netCDF4
    ds = netCDF4.Dataset(args.nc)
    t = np.asarray(ds.variables["time"][:])
    if args.object is None:
        args.object = int(np.asarray(ds.variables["object_id"][0]).max())
    frames = [len(t) - 1] if not args.times else sorted({int(np.argmin(abs(t - x))) for x in args.times})
    if "damage_t" not in ds.variables:
        print("note: no damage_t in this file; intactness is judged by D_c alone")
    curves = []
    for f in frames:
        c, D, Dt = load_frame(ds, f, args.object)
        r = analyse(c, D, Dt, args)
        curves.append((t[f], r["cum"]))
        print("\n=== t = %.4f (frame %d), object %d, %d particles, target %.1f g%s"
              % (t[f], f, args.object, r["n_particles"], r["target_mass_g"],
                 " (full body, unfolded)" if args.quarter else ""))
        print("  rubble (D > %.2f): %.1f%% of the mass" % (args.dmax, 100 * r["rubble_frac"]))
        print("  fragments >= %d particles: %d;  smaller: %d"
              % (args.min_particles, r["n_frag"], r["n_frag_small"]))
        if r["b_range"]:
            print("  N(>m) ~ m^-b: b = %.2f over %.3g .. %.3g g (%d fragments, 3 largest excluded)"
                  % (r["b"], *r["b_range"]))
        else:
            print("  N(>m): too few resolved fragments for a fit")
        print("  largest fragments:   mass g   share   r_centroid  x_centroid  on a mirror plane")
        for m, sh, rr, xx, tp in r["largest"]:
            print("                    %9.2f  %6.1f%%  %9.1f  %10.1f   %s"
                  % (m, 100 * sh, rr, xx, "yes" if tp else ""))
        print("  by centroid radius:  r range     n   median mass g   mass share")
        for lo, hi, nn, med, sh in r["by_radius"]:
            print("                     %4.0f-%-4.0f %5d  %12.3g   %8.1f%%" % (lo, hi, nn, med, 100 * sh))
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for tt, (m, N) in curves:
            if m.size:
                ax.step(m, N, where="post", label="t = %.3f" % tt)
        mp = args.rho0 * args.dx0 ** 3 * 1e3
        ax.axvline(args.min_particles * mp, color="0.6", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("fragment mass m [g]")
        ax.set_ylabel("N(>m)")
        ax.legend(fontsize=8)
        ax.set_title("fragment distribution, %s" % args.nc.split("/")[-1], fontsize=8)
        fig.tight_layout()
        fig.savefig(args.png, dpi=130)
        print("\nwrote %s" % args.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
