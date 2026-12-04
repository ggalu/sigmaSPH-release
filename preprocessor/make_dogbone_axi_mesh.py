# -*- coding: utf-8 -*-
"""
A graded quadrilateral mesh of the axisymmetric dogbone of data/scenes/02-00_tensile_axi_dogbone.json.

The lattice deck carves its bar from a lattice of spacing dx0 = 0.2 mm, so that every particle
has the same size. The mesh deck data/scenes/02-03_tensile_axi_dogbone_graded_mesh.json runs the same
bar from a mesh whose element size follows the local radius of the bar, so that the particles of
the heads are larger than those of the gauge. This script writes that mesh in the ASCII format
of GiD (Quadrilateral, 4 nodes), which preprocessor/mesh_to_particles_2d.py
turns into the particle file: one particle at the centroid of each element, carrying the
element's area.

The bar is the region 0 <= r <= R(x) of the meridional half-plane, with R(x) the profile of
the lattice deck's shape card (warp_sph.geometry.DogBoneAxi with tab diameter 10 mm, tab
height 3.6 mm, gauge diameter 6 mm and fillet radius 20.36 mm), centred at x = -0.1 mm, where
the lattice deck's carve centres it (the centroid of its lattice from -20 to 19.8 mm). The mesh
is mapped: every column of nodes at an axial position x_i is divided into n_r equal intervals
from the axis to R(x_i), and the axial spacing is R(x)/n_r, so that every element is close to
a square of side R(x)/n_r. With n_r = 15 the side is 0.2 mm in the gauge, where R = 3 mm, which
is the lattice deck's spacing, and it grows smoothly to 1/3 mm in the heads, where R = 5 mm.
The nodes are placed symmetrically about the bar's centre, and the spacing along x is scaled
by a common factor on each side so that the last column lies on the end of the bar. The top
edge of an element is the chord of the profile between two columns, so that the mesh lies
inside the outline by at most the sagitta of the fillet over one element, about 1e-4 mm.

    python3 preprocessor/make_dogbone_axi_mesh.py [--rows 15] [--out data/meshes/mesh_dogbone_axi_graded.msh]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from warp_sph.geometry import dogbone_axi  # noqa: E402

# the shape card of data/scenes/02-00_tensile_axi_dogbone.json, and its centre
TAB_WIDTH, TAB_HEIGHT, GAUGE_WIDTH, RADIUS = 10.0, 3.6, 6.0, 20.36
CENTRE_X = -0.1


def axial_nodes(profile, rows):
    """Node positions along x, symmetric about the centre: spacing R(x)/rows, marched from
    the centre outwards and scaled so that the last column lies on the bar's end."""
    half = 0.5 * profile.total_height
    pos = [0.0]
    while pos[-1] < half:
        x = pos[-1]
        d = float(profile.half_width(CENTRE_X + x)) / rows
        d = float(profile.half_width(CENTRE_X + x + 0.5 * d)) / rows
        pos.append(x + d)
    # the last column at the end: drop the overshoot if the column before is closer
    if len(pos) > 2 and abs(pos[-2] - half) < abs(pos[-1] - half):
        pos.pop()
    side = np.asarray(pos) * (half / pos[-1])
    return CENTRE_X + np.concatenate([-side[:0:-1], side])


def build(rows):
    profile = dogbone_axi(TAB_WIDTH, TAB_HEIGHT, GAUGE_WIDTH, RADIUS, centre=(CENTRE_X, 0.0, 0.0))
    xs = axial_nodes(profile, rows)
    nx = len(xs)
    node = np.zeros((nx, rows + 1), dtype=np.int64)
    coords = []
    for i, x in enumerate(xs):
        r = float(profile.half_width(x))
        for j in range(rows + 1):
            coords.append((x, r * j / rows, 0.0))
            node[i, j] = len(coords)
    elems = []
    for i in range(nx - 1):
        for j in range(rows):
            # counter-clockwise in the (x, r) plane
            elems.append((node[i, j], node[i + 1, j], node[i + 1, j + 1], node[i, j + 1]))
    return profile, np.asarray(coords), elems


def write_gid(path, coords, elems):
    with open(path, "w", encoding="utf-8") as f:
        f.write("MESH dimension 3 ElemType Quadrilateral Nnode 4\n")
        f.write("Coordinates\n")
        for k, (x, y, z) in enumerate(coords, 1):
            f.write(f"{k:6d} {x:16.10f} {y:16.10f} {z:16.10f}\n")
        f.write("End Coordinates\n\nElements\n")
        for k, e in enumerate(elems, 1):
            f.write(f"{k:6d} {e[0]:6d} {e[1]:6d} {e[2]:6d} {e[3]:6d}\n")
        f.write("End Elements\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, default=15, help="elements across the radius")
    ap.add_argument("--out", default=str(_REPO / "data" / "meshes" / "mesh_dogbone_axi_graded.msh"))
    args = ap.parse_args()
    profile, coords, elems = build(args.rows)
    write_gid(args.out, coords, elems)
    q = coords[np.asarray(elems) - 1]                    # (n_elem, 4, 3)
    x, y = q[:, :, 0], q[:, :, 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))
    side = np.sqrt(area)
    print(f"{args.out}: {len(coords)} nodes, {len(elems)} elements; bar length "
          f"{profile.total_height:.4g} mm centred at x = {CENTRE_X}; sqrt(area) from "
          f"{side.min():.4g} to {side.max():.4g} mm (ratio {side.max() / side.min():.3g})")


if __name__ == "__main__":
    main()
