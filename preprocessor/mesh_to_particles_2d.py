#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mesh-based preprocessor to generate particle initial conditions from 2D quadrilateral meshes.

This script parses 2D quadrilateral finite-element meshes (e.g., in GiD ASCII .msh format),
derives particle positions at the centroid of each quadrilateral element, computes a
per-particle characteristic length scale (sqrt(area)) and element area, and exports the
resulting particle state into a standardized NetCDF-4 binary trajectory file.

The generated NetCDF file can be loaded directly by the sigmaSPH simulation solver via
the "ParticlesFile" directive in the scene JSON configuration deck.

Usage:
    # Interactive mode (displays visualization window):
    python3 preprocessor/mesh_to_particles_2d.py --mesh data/meshes/mesh.msh

    # Batch/headless mode (saves plot and NetCDF without opening GUI):
    python3 preprocessor/mesh_to_particles_2d.py --mesh data/meshes/mesh.msh --headless

    # Custom material parameters:
    python3 preprocessor/mesh_to_particles_2d.py --mesh data/meshes/mesh.msh --material stainless_steel \
        --density 7.9e-6 --object-id 0 --velocity 0.0 0.0 0.0 --headless
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
if "--headless" in sys.argv:
    # no window is opened, so no GUI backend is loaded (the Qt backend can crash without a display)
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

try:
    from netCDF4 import Dataset
    HAS_NETCDF = True
except ImportError:
    HAS_NETCDF = False
    print("Warning: netCDF4 not installed. Particles will be saved as NumPy binary files (.npz).")


def parse_gid_mesh(msh_path):
    """
    Parse a GiD ASCII .msh file containing 2D/3D coordinates and quadrilateral elements.

    Expected format:
        MESH dimension 3 ElemType Quadrilateral Nnode 4
        Coordinates
        <node_id> <x> <y> <z>
        ...
        End Coordinates

        Elements
        <elem_id> <n1> <n2> <n3> <n4> [<mat_id>]
        ...
        End Elements

    Args:
        msh_path: Path to the .msh file.

    Returns:
        coords_dict: Dictionary mapping int node_id to np.ndarray([x, y, z])
        elements_dict: Dictionary mapping int elem_id to list of node IDs [n1, n2, n3, n4]
    """
    msh_file = Path(msh_path)
    if not msh_file.exists():
        raise FileNotFoundError(f"Mesh file '{msh_path}' does not exist.")

    coords_dict = {}
    elements_dict = {}

    in_coordinates = False
    in_elements = False

    with open(msh_file, 'r', encoding='utf-8', errors='replace') as f:
        for line_num, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue

            if line_str.startswith("Coordinates"):
                in_coordinates = True
                continue
            elif line_str.startswith("End Coordinates"):
                in_coordinates = False
                continue
            elif line_str.startswith("Elements"):
                in_elements = True
                continue
            elif line_str.startswith("End Elements"):
                in_elements = False
                continue

            if in_coordinates:
                tokens = line_str.split()
                if len(tokens) >= 4:
                    node_id = int(tokens[0])
                    x = float(tokens[1])
                    y = float(tokens[2])
                    z = float(tokens[3])
                    coords_dict[node_id] = np.array([x, y, z], dtype=np.float64)
                else:
                    raise ValueError(f"Malformed coordinate line {line_num} in '{msh_path}': {line_str}")

            elif in_elements:
                tokens = line_str.split()
                if len(tokens) >= 5:
                    elem_id = int(tokens[0])
                    # 4 quadrilateral nodes
                    n1 = int(tokens[1])
                    n2 = int(tokens[2])
                    n3 = int(tokens[3])
                    n4 = int(tokens[4])
                    elements_dict[elem_id] = [n1, n2, n3, n4]
                else:
                    raise ValueError(f"Malformed element line {line_num} in '{msh_path}': {line_str}")

    if not coords_dict:
        raise ValueError(f"No coordinates found in mesh file '{msh_path}'.")
    if not elements_dict:
        raise ValueError(f"No elements found in mesh file '{msh_path}'.")

    # Validate that all element node references exist in coords_dict
    for elem_id, nids in elements_dict.items():
        for nid in nids:
            if nid not in coords_dict:
                raise ValueError(
                    f"Element {elem_id} references node {nid}, which is not defined in Coordinates block."
                )

    return coords_dict, elements_dict


def compute_quad_metrics(coords_dict, elements_dict):
    """
    Compute centroids, planar areas, and characteristic length scales for all quadrilateral elements.

    The centroid is evaluated as the arithmetic mean of the four vertices:
        x_c = 1/4 * sum_{i=1}^4 x_i

    The area is evaluated using the 2D Shoelace formula across the planar coordinates (x, y):
        A = 1/2 * |sum_{i=1}^4 (x_i y_{i+1} - y_i x_{i+1})|

    The characteristic length scale is defined as:
        L_c = sqrt(A)

    Args:
        coords_dict: Dictionary mapping node_id to np.ndarray([x, y, z])
        elements_dict: Dictionary mapping elem_id to [n1, n2, n3, n4]

    Returns:
        centroids: (N, 3) np.ndarray of float32 particle positions
        areas: (N,) np.ndarray of float32 element areas
        char_lengths: (N,) np.ndarray of float32 characteristic lengths sqrt(area)
        elem_ids: (N,) np.ndarray of int32 element IDs
    """
    sorted_elem_ids = sorted(elements_dict.keys())
    n_elements = len(sorted_elem_ids)

    centroids = np.zeros((n_elements, 3), dtype=np.float32)
    areas = np.zeros(n_elements, dtype=np.float32)
    char_lengths = np.zeros(n_elements, dtype=np.float32)
    elem_ids = np.zeros(n_elements, dtype=np.int32)

    for i, elem_id in enumerate(sorted_elem_ids):
        nids = elements_dict[elem_id]
        pts = np.array([coords_dict[nid] for nid in nids], dtype=np.float64)  # (4, 3)

        # Centroid: arithmetic mean of the 4 quadrilateral vertices
        c = np.mean(pts, axis=0)
        centroids[i, :] = c.astype(np.float32)

        # Planar 2D area (x, y) via Shoelace formula
        x = pts[:, 0]
        y = pts[:, 1]
        area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

        if area <= 1e-12:
            raise ValueError(f"Element {elem_id} has degenerate or zero area: {area:.6e} mm^2.")

        areas[i] = float(area)
        char_lengths[i] = float(np.sqrt(area))
        elem_ids[i] = elem_id

    return centroids, areas, char_lengths, elem_ids


def save_particles_netcdf(output_file, positions, velocities, densities, object_ids,
                          materials, char_lengths, areas, mesh_source=""):
    """
    Save particle initial conditions and element characteristic metrics to a NetCDF-4 file.

    Schema:
        Dimensions:
            particle: total number of particles (N)
            spatial_dim: 3 (x, y, z)
            material_name_len: 64
        Variables:
            position: float32 (particle, spatial_dim), units='mm'
            velocity: float32 (particle, spatial_dim), units='mm/ms'
            density: float32 (particle,), units='Mg/mm^3'
            object_id: int32 (particle,)
            material_name: S1 (particle, 64)
            characteristic_length: float32 (particle,), units='mm', sqrt(area)
            area: float32 (particle,), units='mm^2', element planar area
    """
    if not HAS_NETCDF:
        npz_file = str(output_file).replace('.nc', '.npz')
        print(f"netCDF4 not available. Saving to NumPy format instead: {npz_file}")
        save_particles_numpy(npz_file, positions, velocities, densities, object_ids,
                             materials, char_lengths, areas)
        return

    n_particles = len(positions)

    # Ensure parent output directory exists
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    with Dataset(output_file, 'w', format='NETCDF4') as ds:
        # Dimensions
        ds.createDimension('particle', n_particles)
        ds.createDimension('spatial_dim', 3)
        ds.createDimension('material_name_len', 64)

        # Standard solver variables (consumed by particle_system.py)
        pos_var = ds.createVariable('position', 'f4', ('particle', 'spatial_dim'))
        pos_var.units = 'mm'
        pos_var.description = 'Particle coordinates (x, y, z)'

        vel_var = ds.createVariable('velocity', 'f4', ('particle', 'spatial_dim'))
        vel_var.units = 'mm/ms'
        vel_var.description = 'Initial particle velocities (vx, vy, vz)'

        dens_var = ds.createVariable('density', 'f4', ('particle',))
        dens_var.units = 'Mg/mm^3'
        dens_var.description = 'Initial continuum mass density'

        objid_var = ds.createVariable('object_id', 'i4', ('particle',))
        objid_var.description = 'Object identifier for material/block assignment'

        matname_var = ds.createVariable('material_name', 'S1', ('particle', 'material_name_len'))
        matname_var.description = 'Material model name'

        # Characteristic mesh metric variables
        clen_var = ds.createVariable('characteristic_length', 'f4', ('particle',))
        clen_var.units = 'mm'
        clen_var.description = 'Characteristic length scale of quadrilateral element (sqrt(area))'

        area_var = ds.createVariable('area', 'f4', ('particle',))
        area_var.units = 'mm^2'
        area_var.description = 'Planar area of the quadrilateral element'

        # Populate variables
        pos_var[:] = positions
        vel_var[:] = velocities
        dens_var[:] = densities
        objid_var[:] = object_ids
        clen_var[:] = char_lengths
        area_var[:] = areas

        # Encode material strings into fixed 64-byte character slices
        for i, mat_name in enumerate(materials):
            mat_bytes = mat_name.encode('utf-8').ljust(64, b'\x00')[:64]
            matname_var[i, :] = np.frombuffer(mat_bytes, dtype='S1')

        # Global attributes
        ds.description = 'Particle initial conditions derived from 2D quadrilateral mesh centroids'
        ds.source = 'mesh_to_particles_2d.py'
        if mesh_source:
            ds.mesh_source = str(mesh_source)

    print(f"Successfully saved {n_particles} particles to NetCDF: {output_file}")


def save_particles_numpy(output_file, positions, velocities, densities, object_ids,
                         materials, char_lengths, areas):
    """Fallback export to compressed NumPy .npz archive."""
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        positions=positions,
        velocities=velocities,
        densities=densities,
        object_ids=object_ids,
        materials=np.array(materials),
        characteristic_length=char_lengths,
        area=areas
    )
    print(f"Successfully saved particles to NumPy: {output_file}")


def render_mesh_and_particles(coords_dict, elements_dict, centroids, char_lengths,
                              output_file=None, headless=False):
    """
    Render the quadrilateral mesh wireframe and overlay particle positions at centroids.

    Particles and mesh elements are color-coded by their characteristic length scale (sqrt(area))
    to visualize the element size variation across the domain.
    """
    fig, ax = plt.subplots(figsize=(13, 6))

    sorted_elem_ids = sorted(elements_dict.keys())
    patches = []

    for elem_id in sorted_elem_ids:
        nids = elements_dict[elem_id]
        pts_2d = [coords_dict[nid][:2] for nid in nids]
        polygon = MplPolygon(pts_2d, closed=True)
        patches.append(polygon)

    # Collection colored by characteristic length scale
    p_coll = PatchCollection(patches, cmap='viridis', alpha=0.55, edgecolor='black', linewidth=0.5)
    p_coll.set_array(char_lengths)
    ax.add_collection(p_coll)

    # Scatter particle centroids
    scatter = ax.scatter(
        centroids[:, 0], centroids[:, 1],
        c=char_lengths, cmap='viridis',
        s=12, edgecolor='darkred', linewidth=0.4,
        zorder=5, label=f'Particles at Centroids (N={len(centroids)})'
    )

    cbar = plt.colorbar(p_coll, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('Characteristic Length scale $\\sqrt{\\mathrm{area}}$ [mm]', fontsize=11)

    all_coords = np.array(list(coords_dict.values()))
    x_min, y_min = all_coords[:, 0].min(), all_coords[:, 1].min()
    x_max, y_max = all_coords[:, 0].max(), all_coords[:, 1].max()

    dx = x_max - x_min
    dy = y_max - y_min
    margin_x = 0.05 * dx if dx > 0 else 1.0
    margin_y = 0.05 * dy if dy > 0 else 1.0

    ax.set_xlim(x_min - margin_x, x_max + margin_x)
    ax.set_ylim(y_min - margin_y, y_max + margin_y)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_xlabel('X [mm]', fontsize=11)
    ax.set_ylabel('Y / Radius r [mm]', fontsize=11)
    ax.set_title('2D Quadrilateral Mesh & Derived Particle Initial Positions', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {output_file}")

    if not headless:
        print("Displaying visualization... (close window to finish)")
        plt.show()
    else:
        plt.close(fig)


def print_summary(coords_dict, elements_dict, centroids, areas, char_lengths,
                  material_name, density, velocity, object_id):
    """Print comprehensive summary metrics of the mesh and derived particles."""
    n_nodes = len(coords_dict)
    n_elems = len(elements_dict)

    print("\n" + "=" * 68)
    print("MESH TO PARTICLE PREPROCESSOR SUMMARY")
    print("=" * 68)
    print(f"  Input mesh elements (quads) : {n_elems}")
    print(f"  Input mesh nodes            : {n_nodes}")
    print(f"  Generated particles         : {len(centroids)}")
    print(f"  Assigned Material           : '{material_name}' (objectId: {object_id})")
    print(f"  Initial Velocity [mm/ms]    : {velocity}")
    print(f"  Reference Density [Mg/mm^3] : {density:.3e}")
    print("-" * 68)
    print(f"  Spatial Bounds [X]          : [{centroids[:, 0].min():.4f}, {centroids[:, 0].max():.4f}] mm")
    print(f"  Spatial Bounds [Y / r]      : [{centroids[:, 1].min():.4f}, {centroids[:, 1].max():.4f}] mm")
    print(f"  Spatial Bounds [Z]          : [{centroids[:, 2].min():.4f}, {centroids[:, 2].max():.4f}] mm")
    print("-" * 68)
    print("  Quadrilateral Element Areas [mm^2]:")
    print(f"    Min Area                  : {areas.min():.6f}")
    print(f"    Max Area                  : {areas.max():.6f}")
    print(f"    Mean Area                 : {areas.mean():.6f} (std: {areas.std():.6f})")
    print(f"    Total Area                : {areas.sum():.6f}")
    print("-" * 68)
    print("  Characteristic Length Scale (sqrt(area)) [mm]:")
    print(f"    Min Length                : {char_lengths.min():.6f}")
    print(f"    Max Length                : {char_lengths.max():.6f}")
    print(f"    Mean Length               : {char_lengths.mean():.6f} (std: {char_lengths.std():.6f})")
    print(f"    Length Ratio (Max/Min)    : {char_lengths.max() / char_lengths.min():.3f}x")
    print("-" * 68)
    # Effective equivalent spacing recommendations for scene JSON deck
    mean_dx = char_lengths.mean()
    suggested_rp = 0.5 * mean_dx
    print("  Recommendations for Scene JSON deck:")
    print(f"    Equivalent mean dx0       : ~{mean_dx:.4f} mm")
    print(f"    Suggested particleRadius  : ~{suggested_rp:.4f} mm (dx0 / 2)")
    print(f"    Smoothing length h (fluid, factor=4.0): [{4.0 * 0.5 * char_lengths.min():.4f} to {4.0 * 0.5 * char_lengths.max():.4f}] mm")
    print(f"    Smoothing length h (solid, factor=6.0): [{6.0 * 0.5 * char_lengths.min():.4f} to {6.0 * 0.5 * char_lengths.max():.4f}] mm")
    print("=" * 68 + "\n")


def main():
    repo_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Generate SPH particle initial conditions from a 2D quadrilateral mesh (.msh).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate particles from the default mesh data/meshes/mesh.msh in headless mode:
  python3 preprocessor/mesh_to_particles_2d.py --mesh data/meshes/mesh.msh --headless

  # Custom material properties and output path:
  python3 preprocessor/mesh_to_particles_2d.py --mesh data/meshes/mesh.msh \\
      --material specimen --density 7.9e-6 --object_id 0 \\
      --output data/particles/particles_from_mesh.nc --headless
        """
    )
    parser.add_argument(
        "--mesh",
        type=str,
        default="data/meshes/mesh.msh",
        help="Path to the input GiD ASCII mesh file (default: data/meshes/mesh.msh)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/particles/particles_from_mesh.nc",
        help="Path to the output NetCDF particle file (default: data/particles/particles_from_mesh.nc)"
    )
    parser.add_argument(
        "--material",
        type=str,
        default="specimen",
        help="Material model identifier (default: specimen)"
    )
    parser.add_argument(
        "--density",
        type=float,
        default=7.9e-6,
        help="Reference density in Mg/mm^3 (default: 7.9e-6 for steel)"
    )
    parser.add_argument(
        "--object_id",
        type=int,
        default=0,
        help="Integer objectId for particle group (default: 0)"
    )
    parser.add_argument(
        "--velocity",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Initial velocity vector [vx, vy, vz] in mm/ms (default: 0.0 0.0 0.0)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying interactive GUI plots"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to JSON configuration file overriding CLI parameters"
    )

    args = parser.parse_args()

    # Load from config JSON if provided
    mesh_path = args.mesh
    output_path = args.output
    material = args.material
    density = args.density
    object_id = args.object_id
    velocity = args.velocity

    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.exists():
            sys.exit(f"Configuration file '{args.config}' not found.")
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        mesh_path = cfg.get("mesh", mesh_path)
        output_path = cfg.get("output", output_path)
        material = cfg.get("material", material)
        density = cfg.get("density", density)
        object_id = cfg.get("objectId", cfg.get("object_id", object_id))
        velocity = cfg.get("velocity", velocity)

    # Resolve paths relative to working directory or repository root
    mesh_file = Path(mesh_path)
    if not mesh_file.exists() and (repo_dir / mesh_path).exists():
        mesh_file = repo_dir / mesh_path

    print(f"Loading mesh from: {mesh_file}")
    coords_dict, elements_dict = parse_gid_mesh(mesh_file)

    print("Computing quadrilateral element centroids, areas, and characteristic lengths...")
    centroids, areas, char_lengths, elem_ids = compute_quad_metrics(coords_dict, elements_dict)

    n_particles = len(centroids)
    velocities = np.tile(np.array(velocity, dtype=np.float32), (n_particles, 1))
    densities = np.full(n_particles, density, dtype=np.float32)
    object_ids = np.full(n_particles, object_id, dtype=np.int32)
    materials = [material] * n_particles

    print_summary(
        coords_dict, elements_dict, centroids, areas, char_lengths,
        material, density, velocity, object_id
    )

    # Visualization
    viz_path = Path(output_path).with_suffix(".png")
    print(f"Generating visual diagnostic plot: {viz_path}")
    render_mesh_and_particles(
        coords_dict, elements_dict, centroids, char_lengths,
        output_file=str(viz_path), headless=args.headless
    )

    # Save to NetCDF
    print(f"Exporting particle dataset to: {output_path}")
    save_particles_netcdf(
        output_file=output_path,
        positions=centroids,
        velocities=velocities,
        densities=densities,
        object_ids=object_ids,
        materials=materials,
        char_lengths=char_lengths,
        areas=areas,
        mesh_source=mesh_file.name
    )

    print("\nPreprocessor completed successfully.")


if __name__ == "__main__":
    main()
