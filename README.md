<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="documentation/figures/sigmasph_logo_dark.svg">
    <img alt="sigmaSPH" src="documentation/figures/sigmasph_logo.svg" width="360">
  </picture>
</h1>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23084820.svg)](https://doi.org/10.5281/zenodo.23084820)

![Debris cloud of a 6.7 km/s impact of an aluminium sphere on a thin aluminium disc](documentation/figures/HVI_4.png)

*The debris cloud of an Al 2017-T4 sphere that has perforated a 2 mm Al 2017-T4 disc at
6.7 km/s, computed with sigmaSPH as a 3D quarter model.*

sigmaSPH is a Smoothed Particle Hydrodynamics (SPH) code for solids at large deformation.
It is written in Python, and its GPU kernels are written in
[NVIDIA Warp](https://github.com/NVIDIA/warp), which compiles them to CUDA at run time; it
runs on one NVIDIA GPU. It solves hypoelastic–plastic solids in an updated-Lagrangian
formulation, in 3D, in 2D plane strain and in 2D axisymmetry. Cartesian symmetry planes and
the axis are handled by mirror images of the particles near them.

The code has:
- linear, Mie–Grüneisen and Holmquist–Johnson–Cook equations of state;
- linear and Johnson–Cook plasticity, and Holmquist–Johnson–Cook strength;
- Johnson–Cook, Cocks–Ashby, Holmquist–Johnson–Cook and Grady–Kipp damage;
- a smoothing length per particle, so that a body can be discretised by a graded mesh;
- particle shifting with ALE transport of the particle-carried state;
- an hourglass damper that does not oppose the shift, in two forms: derived from a Rayleigh
  dissipation function and integrated by one backward Euler step per time step, or its
  fixed-gradient rate form, integrated in explicit sub-steps;
- δ-SPH density diffusion and the Morris viscosity;
- a corrected velocity gradient for bodies that rotate;
- displacement-controlled grips with force recording, and reflecting walls;
- an energy balance, printed at the end of every run and written over time to a metrics
  file, that books every source and sink of energy for which the code has a counter as its
  own term.

The code also contains a weakly compressible fluid formulation (δ⁺-SPH), rigid and
kinematic mesh bodies with penalty contact and boundary particles, thin shell bodies, an
experimental Eulerian blast solver, the Jones–Wilkins–Lee equation of state with programmed
burn, and orthotropic materials. These parts are outside the scope of this release: the manual
does not describe them, and no scene under `data/scenes/` uses them, although some of the
small scenes of the tests do.

The theory and user manual is [`documentation/manual.pdf`](documentation/manual.pdf). It
covers the formulation, the stabilisation, the time integration, the energy balance and the
material models, describes the code, works through three use cases, and contains the
complete reference of the scene-file keys, which is generated from the solver's key
registry.

This repository is a release channel: each commit is the snapshot of one release. Its
history is the list of releases, not the development history.

## Installation

sigmaSPH needs an NVIDIA GPU with a CUDA driver, and Python with Warp, NumPy, SciPy and
netCDF4; the interactive viewer also needs pyglet, and the plotting scripts Matplotlib.
`environment.yml` lists the versions the code was last run with:

```bash
mamba env create -f environment.yml
mamba activate sigmasph
```

The viewer uses a class of Warp's render module that is not public API and was checked
against Warp 1.17, which is why the version is pinned.

## Running a scene

```bash
./run 07-01_hvi_axi_tantalum_qamar_spall.json              # with the viewer window
./run 07-01_hvi_axi_tantalum_qamar_spall.json --no-gui     # headless
python3 src/run_warp.py --scene_file data/scenes/07-01_hvi_axi_tantalum_qamar_spall.json --no-gui
```

`run` is a shortcut for `python3 src/run_warp.py --scene_file <scene>`; it finds the scene as
given or in `data/scenes/`, and passes the remaining options on (`./run --help` lists
them). Output files are written to the current directory: Warp's messages to
`<scene>_messages.log`, the energy balance and the momenta over time to `<scene>_metrics.csv`,
the particle trajectory in the AMBER NetCDF convention, which OVITO reads, to
`<scene>_warp.nc`, and the forces of the constraint regions to CSV files.
Scene files are JSON with `#` comments. Every key is checked against a key registry when
the file is loaded, and a configuration with an unrecognized key, or a feature it
does not implement, is refused with a diagnostic list of reasons rather than run without them.

The scenes of the graded tensile bar read a particle file that is not part of the repository.
It is made from the tracked mesh in two steps, which the header of each scene file states; for
the bar with 15 elements across the radius:

```bash
python3 preprocessor/make_dogbone_axi_mesh.py --rows 15 --out data/meshes/mesh_dogbone_axi_graded.msh
python3 preprocessor/mesh_to_particles_2d.py --mesh data/meshes/mesh_dogbone_axi_graded.msh \
    --output data/particles/particles_dogbone_axi_graded.nc --headless
```

From Python:

```python
import sys; sys.path.insert(0, "src")
from warp_sph import WarpSPHSolver
s = WarpSPHSolver("data/scenes/07-01_hvi_axi_tantalum_qamar_spall.json")
for _ in range(200):
    s.step()
state = s.dump()          # per-particle arrays in the scene's particle order
```

## Tests

```bash
python3 tests/run_tests.py
```

runs the short set of the test suite (57 modules), each module in its own process;
`--extended` adds three longer modules. It verifies the kernel
and gradient completeness, the constitutive models, the conservation of momentum and the energy
balance, and validates against closed-form and reference solutions. The small scene files the
tests read are in `tests/data/scenes/`. `run_tests.py` lists some modules of the development
version that this release does not ship; it skips them and prints their number.

## Included scenes

The scenes use the unit system mm, GPa, ms (density in kg/mm³, velocity in mm/ms = m/s),
except the four benchmarks of Zhang et al. and the benchmarks 28-01 to 28-05, which use SI units.

| scene | what it is |
|---|---|
| `data/scenes/02-03_tensile_axi_dogbone_graded_mesh.json` | a round tensile bar of stainless steel (Ø10 mm heads, Ø6 mm gauge) with Johnson–Cook strength and no damage, as an axisymmetric model whose particles are the centroids of a graded mesh with 15 elements across the radius (1,440 particles, spacing 0.2 mm in the gauge and 1/3 mm in the heads), pulled by displacement-controlled grips. The grip forces go to `<scene>_constraints.csv`. `tools/dogbone_convergence.py` compares the force curves with the LS-DYNA results in `data/lsdyna/results/`. |
| `data/scenes/02-04_tensile_axi_dogbone_graded_mesh_r8.json`, `02-05_tensile_axi_dogbone_graded_mesh_r30.json` | the same bar with 8 and 30 elements across the radius (416 and 5,760 particles). |
| `data/scenes/07-01_hvi_axi_tantalum_qamar_spall.json` | a 5 km/s impact of a blunt tantalum cylinder on a tantalum plate after Qamar et al. (2025), modelling dynamic spallation with Chu–Needleman nucleation and Cocks–Ashby void growth (axisymmetric, 80,800 particles). |
| `data/scenes/08-00_hvi_3d_quarter_al_concrete150_chocron_gk.json` | a 25.4 mm aluminium sphere into a 150 MPa concrete plate (Ø300 × 24 mm) at 2 km/s, after Chocron et al. (2019) and Kim et al. (2025): Holmquist–Johnson–Cook concrete with the Grady–Kipp dynamic tensile model, as a 3D quarter model at 1 mm spacing, 426,269 particles. This is a large run with large output; `tools/fragment_distribution.py` evaluates the fragments. |
| `data/scenes/27-00_hvi_3d_quarter_piekutowski_4-1291.json` to `27-03_hvi_3d_quarter_piekutowski_4-1291_spall_fine.json` | the debris cloud of shot 4-1291 of Piekutowski (1996), a 9.53 mm sphere of Al 2017-T4 at 6.71 km/s on a 1.55 mm sheet of Al 6061-T6, as a 3D quarter model at 8 and 16 particle layers through the sheet, without a failure model (27-00, 27-01) and with the spall threshold (27-02, 27-03). `preprocessor/make_piekutowski_deck.py` writes these decks at other numbers of layers. |
| `data/scenes/30-00_perforation_axi_apm2_core_weldox700e.json` | the hard core of an APM2 bullet (27.6 mm long, 6.1 mm diameter) at 800 m/s on two 6 mm plates of Weldox 700E steel in contact, after Børvik, Dey and Clausen (2009), axisymmetric, with modified Johnson–Cook strength and the Cockcroft–Latham fracture criterion in the plates (316,717 particles). |
| `data/scenes/Zhang_verification_01_oscillating_plate.json`, `Zhang_verification_02_bending_column.json`, `05-00_spinning_cube_zhang2026.json`, `Zhang_verification_04_round_taylor_bar.json` | four benchmarks of Zhang et al. (2025, 2026) in SI units: the oscillating cantilever plate in plane strain (its particle file is written by `python3 preprocessor/make_zhang2025_cases.py --case plate --plate-divisions 20`), the bending rubber column, the free elastic cube in rigid rotation, and the round aluminium Taylor bar against a rigid frictionless wall. |
| `data/scenes/28-00_hourglass_axi_dogbone_rayleigh.json` to `28-05_hourglass_taylor_bar_axi.json` | the cases of the hourglass article (see below), all with the Rayleigh form of the hourglass damper: the axisymmetric dogbone of the convergence study (mm, GPa, ms), and the oscillating plate, the spinning disc, the colliding rings of equal and of dissimilar materials, and the axisymmetric Taylor bar (SI units). The plate reads a particle file that `python3 preprocessor/make_zhang2025_cases.py --case plate --plate-divisions 40` writes. |
| `tests/data/scenes/` | small scenes that the test suite reads. |
| `paper/decks/` | the decks of every run whose results appear in the article on sigmaSPH in Computer Physics Communications, with the record of the runs in `paper/RUNS.md`; `paper/README.md` describes them. |

The comments at the top of each scene file explain its parameters. Some comments refer to
documents and analysis scripts that are not part of this release.

## Citing sigmaSPH

Every release is archived on Zenodo. To cite sigmaSPH in general, use the DOI
[10.5281/zenodo.23084820](https://doi.org/10.5281/zenodo.23084820), which always resolves to
the latest release. If your results depend on one particular release, cite that release's
own DOI instead; the Zenodo page lists the DOI of each version. `CITATION.cff` holds the
citation metadata, and GitHub's "Cite this repository" button formats it as APA or BibTeX.

The hourglass damper in both forms, and the stability and convergence of the scheme under
tensile loading, are described in G. C. Ganzenmüller, *Hourglass control for solid SPH-ALE:
Stability and convergence under tensile loading*, preprint,
[doi:10.2139/ssrn.7560377](https://doi.org/10.2139/ssrn.7560377).

## Licence

MIT. See `LICENSE` (also provided as `Licence.txt`).

## Author

Georg C. Ganzenmüller ([ORCID 0000-0001-5741-8844](https://orcid.org/0000-0001-5741-8844)),
georg.ganzenmueller@inatech.uni-freiburg.de

- Institute of Sustainable Systems Engineering (INATECH), University of Freiburg,
  Georges-Köhler-Allee 401A, 79110 Freiburg, Germany
- Fraunhofer Institute for High-Speed Dynamics, Ernst-Mach-Institut, EMI,
  Ernst-Zermelo-Str. 4, 79104 Freiburg, Germany
