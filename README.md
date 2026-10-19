# sigmaSPH

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23084820.svg)](https://doi.org/10.5281/zenodo.23084820)

![Debris cloud of a 6.7 km/s impact of an aluminium sphere on a thin aluminium disc](documentation/figures/HVI_4.png)

*The debris cloud of an Al 2017-T4 sphere that has perforated a 2 mm Al 2017-T4 disc at
6.7 km/s, the impact of the scene `data/scenes/hvi_3d_quarter_al2017.json` included below.*

sigmaSPH is a Smoothed Particle Hydrodynamics (SPH) code for solids at large deformation.
It is written in Python, and its GPU kernels are written in
[NVIDIA Warp](https://github.com/NVIDIA/warp), which compiles them to CUDA at run time; it
runs on one NVIDIA GPU. It solves hypoelastic–plastic solids in an updated-Lagrangian
formulation, and weakly compressible fluids with δ⁺-SPH on the same time step, in 3D, in 2D
plane strain and in 2D axisymmetry. Cartesian symmetry planes and the axis are handled by
mirror images of the particles near them.

On the solid side, the code has:
- linear, Tait, Mie–Grüneisen, JWL (with programmed burn) and Holmquist–Johnson–Cook
  equations of state;
- linear and Johnson–Cook plasticity, and Holmquist–Johnson–Cook strength;
- Johnson–Cook, Cocks–Ashby, Holmquist–Johnson–Cook and Grady–Kipp damage;
- particle shifting with ALE transport of the particle-carried state;
- a rate form of hourglass control, which does not oppose the shift, integrated in sub-steps;
- δ-SPH density diffusion;
- displacement-controlled grips with force recording, reflecting walls, rigid mesh bodies
  with contact, and thin shell bodies coupled to the particles;
- an energy balance, printed at the end of every run, that books every source and sink of
  energy for which the code has a counter as its own term.

The theory and user manual is [`documentation/manual.pdf`](documentation/manual.pdf). It
covers the formulation, the stabilisation, the time integration, the energy balance and the
material models, describes the code, works through four use cases, and contains the
complete reference of the scene-file keys, which is generated from the solver's key
registry.

This repository is a release channel: each commit is the snapshot of one release. Its
history is the list of releases, not the development history. The releases v0.1.x were the
earlier implementation of sigmaSPH in Taichi; from v1.0.0 on, sigmaSPH is the Warp code,
maintained on the `warp` branch as the default repository branch.

## Installation

sigmaSPH needs an NVIDIA GPU with a CUDA driver, and Python with Warp, NumPy, SciPy and
netCDF4; the interactive viewer also needs pyglet, and the plotting script Matplotlib.
`environment.yml` lists the versions the code was last run with:

```bash
mamba env create -f environment.yml
mamba activate sigmasph
```

The viewer uses a class of Warp's render module that is not public API and was checked
against Warp 1.17, which is why the version is pinned.

## Running a scene

```bash
./run hvi_3d_quarter_al2017.json              # with the viewer window
./run hvi_3d_quarter_al2017.json --no-gui     # headless
python3 src/run_warp.py --scene_file data/scenes/hvi_3d_quarter_al2017.json --no-gui
python3 src/run_warp_simulation.py --scene_file data/scenes/hvi_3d_quarter_al2017.json
```

`run` is a shortcut for `python3 src/run_warp.py --scene_file <scene>`; it finds the scene as
given or in `data/scenes/`, and passes the remaining options on (`./run --help` lists
them). Output files are written to the current directory: Warp's messages to
`<scene>_messages.log`, the particle trajectory in the AMBER NetCDF convention, which
OVITO reads, to `<scene>_warp.nc`, and the forces of the constraint regions to CSV files.
Scene files are JSON with `#` comments. Every key is checked against a key registry when
the file is loaded, and a configuration with an unrecognized key, or a feature it
does not implement, is refused with a diagnostic list of reasons rather than run without them.

From Python:

```python
import sys; sys.path.insert(0, "src")
from warp_sph import WarpSPHSolver
s = WarpSPHSolver("data/scenes/tensile_axi_dogbone.json")
for _ in range(200):
    s.step()
state = s.dump()          # per-particle arrays in the scene's particle order
```

## Tests

```bash
python3 tests/run_tests.py
```

runs the test suite (36 modules), each module in its own process. It verifies the kernel and gradient
completeness, the constitutive models, the conservation of momentum and the energy
balance, and validates against closed-form and reference solutions.

## Included scenes

The main benchmark configurations use the unit system mm, GPa, ms (density in kg/mm³, velocity in
mm/ms = m/s).

| scene | what it is |
|---|---|
| `data/scenes/tensile3d_round_bar.json` | a round tensile bar of stainless steel (Ø10 mm heads, Ø6 mm gauge) with Johnson–Cook strength and no damage, laid as a full 3D lattice at particle spacing 0.2 mm (165,896 particles) and pulled by displacement-controlled grips through necking to separation. The grip forces go to `<scene>_constraints.csv`, which `tools/plot_force_displacement.py` turns into a force–displacement curve. On one NVIDIA L40 the run took about 6 minutes. |
| `data/scenes/tensile_axi_dogbone.json` | the same bar as an axisymmetric model at particle spacing 0.2 mm (2,508 particles). |
| `data/scenes/hvi_3d_quarter_al2017.json` | a 6.35 mm Al 2017-T4 sphere into a 2 mm Al 2017-T4 disc at 6.7 km/s, on a Mie–Grüneisen shock EOS, as a 3D quarter model with mirror planes at y = 0 and z = 0 (1,524,803 particles). Two mirror planes admit only the azimuthal modes m = 0, 4, 8, …, so the fragmentation pattern is filtered by construction. On one NVIDIA L40 the run to 8 µs took about 3.5 minutes, including the NetCDF output. |
| `data/scenes/hvi_3d_quarter_al_concrete150_chocron_gk_mm_GPa_ms.json` | a 25.4 mm aluminium sphere into a 150 MPa concrete plate (Ø300 × 24 mm) at 2 km/s, after Chocron et al. (2019) and Kim et al. (2025): Holmquist–Johnson–Cook concrete with the Grady–Kipp dynamic tensile model, as a 3D quarter model at 1 mm spacing, 426,269 particles. This is a large run with large output. |
| `data/scenes/hvi_axi_tantalum_qamar_spall.json` | a 5 km/s impact of a blunt tantalum cylinder on a tantalum plate after Qamar et al. (2025), modeling dynamic spallation and curved scab detachment with Chu–Needleman nucleation and Cocks–Ashby void growth (80,800 particles). |
| `data/scenes/orthogonal_cutting_2d_stainless.json` | orthogonal cutting of stainless steel in plane strain by a kinematic rigid tool with penalty contact and mass scaling (data/models/cutting_tool_2d.obj). |
| `data/scenes/oscillation.json`, `rotating_patch_dsph.json`, `detonation2d_axi.json`, `verification_mesh_sloshing.json`, `verification_floating_cube.json`, `tensile2d_elastic.json` | benchmark configurations that the test suite reads. |

The comments at the top of each scene file explain its parameters. Some comments refer to
documents and analysis scripts that are not part of this release.

## Citing sigmaSPH

Every release is archived on Zenodo. To cite sigmaSPH in general, use the DOI
[10.5281/zenodo.23084820](https://doi.org/10.5281/zenodo.23084820), which always resolves to
the latest release. If your results depend on one particular release, cite that release's
own DOI instead; the Zenodo page lists the DOI of each version. `CITATION.cff` holds the
citation metadata, and GitHub's "Cite this repository" button formats it as APA or BibTeX.

The rate form of the hourglass control and the stability and convergence of the scheme under
tensile loading are described in G. C. Ganzenmüller, *Hourglass control for solid SPH-ALE:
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
