# Reproduction material of the CPC article

This directory holds what is needed to repeat every figure and table of the article on sigmaSPH
in Computer Physics Communications: the input files (decks) that are not shipped under
`data/scenes/`, the scripts that evaluate the runs and draw the figures, the reference data with
their sources, and the record of every run (`RUNS.md`).

## Layout

- `RUNS.md`: for every run of the article, the deck, its checksum, the development commit, the
  GPU, the start time, the wall time and the exit code, collected from the record that the run
  wrapper wrote into each run directory. It also gives the common software versions and the
  reference values that are not shipped as files.
- `decks/`: the variant decks. Each is a shipped deck of `data/scenes/` with one key or a few
  keys changed, or, for `E5_layers*.json`, the output of `preprocessor/make_piekutowski_deck.py`
  at a given number of layers. The first comment lines of each file name the base deck and list
  the keys that differ from it; the rest of the header is the deck's own.
- `scripts/`: the evaluation and figure scripts (Python 3 with NumPy, Matplotlib, netCDF4; the
  E5 figure also needs Pillow). Each script's docstring says what it measures, which runs it
  reads and the commit, GPU and date of the data it was run on for the article.
- `reference/`: the reference data. `qamar2025_fig3b/` is the rear free-surface velocity of
  Fig. 3b of Qamar et al. (2025), an ALE3D result, read from the vector path of the figure by
  `extract_fig3b.py`. `piekutowski1996_shot4-1291/` holds the measured quantities of shot 4-1291
  of Piekutowski (1996), NASA CR-4707, with the table each value comes from, and the radiograph of
  the report's Fig. 6. `tantalum_strength/` holds the flow-stress data of Buchheit et al. (2014)
  and the fit of the Johnson-Cook constants of tantalum used in E3 (`fit_jc_tantalum.py`).

The force-displacement curves of the LS-DYNA reference of E1 are shipped under
`data/lsdyna/results/` and are not copied here.

## Running a deck

Every run is started from the root of the release:

```
python src/run_warp.py --scene_file <deck> --no-gui
```

It writes the trajectory `<deck>_warp.nc`, the metrics file `<deck>_metrics.csv` and, where the
deck has constraints, `<deck>_constraints.csv` into the current directory. The graded decks of
E1 read particle files that are not tracked; the header of each deck gives the command that
makes its particle file from the tracked mesh. The cantilever of E2 is run through
`tools/cantilever_e2.py`, which sets the spacing, the hourglass damper amplitude and particle
shifting on the base deck `data/scenes/26-00_cantilever_3d_elastic.json` and writes the initial
velocity of the first bending mode (its options per run are in `RUNS.md`).

## Evaluating the runs

The scripts read the run directories from the directory named by the environment variable
`SIGMASPH_RUNS` (default: `runs` in the current directory), with the subdirectory names given in
`RUNS.md`, or take the run directories as arguments, as their usage lines say.

| item of the article | decks | scripts |
|---|---|---|
| E1, figure and table of the resolution study | `02-04` (8 elements across the radius), `02-03` (15), `02-05` (30), `02-06` (60) | `tools/dogbone_convergence.py`, `scripts/e1_figure.py` |
| E1, Courant series and ablation | `decks/N15_*.json`, `decks/N30_*.json` | `scripts/e1_ablation.py` |
| E1, energy terms | `02-05` | `scripts/e1_energy_terms.py` |
| E2, figure and table | `26-00` through `tools/cantilever_e2.py` | `scripts/e2_cantilever.py`, `tools/cantilever_reference.py` |
| E3, figure and table | `decks/E3_dx{0.5,0.25,0.125}_jcfit.json`, `decks/E3_dx0.5_planar_check.json` | `scripts/e3_spall.py` |
| E4, the plate | `decks/E4_dx1_a0.1.json`, `E4_dx2_a0.1.json`, `E4_dx1_a0.1_efmin0.05.json`, `E4_dx1_a2.json` | `scripts/e4_crater.py`, `tools/fragment_distribution.py`, `scripts/e4_figure.py` |
| E4, the momentum enhancement | `08-02`, `08-03` | `scripts/e4_beta.py` |
| E5, figures and table | `27-00`, `27-01`, `27-02`, `27-03` | `scripts/e5_debris.py`, `scripts/e5_figure.py` |
| Section 8, step time and memory | `02-06`, `26-00`, `decks/E3_dx0.125_mstrength.json`, `decks/E4_dx1_a0.1.json`, `27-01` | `tools/step_baseline.py record --steps 200 --time 100 500 --repeats 3` |
| Section 8, largest model | `decks/E5_layers*.json` | as above |
| Section 6, neighbour-search cost | none (the tool builds its decks) | `tools/variable_h_neighbour_cost.py` |
| Section 6, precision | the E5 run `fine` | `scripts/precision_check.py` |

Deck numbers without a directory are files of `data/scenes/`.
