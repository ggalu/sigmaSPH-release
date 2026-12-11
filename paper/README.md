# Input decks of the CPC article

This directory holds the input decks of every simulation whose results appear in a figure or a
table of the article on sigmaSPH in Computer Physics Communications (Appendix A, Table A.10), the
record of the runs (`RUNS.md`), and the measured data of the debris-cloud experiment.

## Layout

- `decks/`: one subdirectory per example of the article.
  - `Z1_plate/`, `Z2_column/`, `Z3_cube/`, `Z4_taylor_bar/`: the four benchmarks of Zhang et al.
    (Section 6).
  - `A1_tensile_bar/`, `A2_debris_cloud/`, `A3_perforation/`: the three applications (Section 7).
  - `performance/`: the debris-cloud model at 8 to 48 particle layers through the sheet
    (Section 8).

  Each deck is the deck of the reported run. Its first comment lines name the item of the article,
  the deck in `data/scenes/` from which it is derived, and the keys whose values differ from that
  deck. The names of the decks carry the resolution (H/dp for Z1, L/dp for Z2, R/dp for Z4, the
  initial particle spacing `dx` for Z3 in m and for A3 in mm, the number N of elements across the
  radius of the gauge for A1, and the number of particle layers through the sheet for A2), the CFL
  number (`cfl`) and the impact velocity in m/s (`v`). `nolim` means without the limiter of the
  Riemann solver, `noshift` without particle shifting, `nohourglass` without the hourglass damper,
  and `nofailure` without a failure model.
- `RUNS.md`: the development commit, GPU, date and checksum of the deck of every run.
- `reference/piekutowski1996_shot4-1291/`: the measured quantities of shot 4-1291 of Piekutowski
  (1996), with the table each value comes from, and the radiograph of the report's Fig. 6 (A2).

## Running a deck

Every run is started from the root of the release:

```
python src/run_warp.py --scene_file paper/decks/<directory>/<deck> --no-gui
```

It writes the trajectory `<deck>_warp.nc`, the metrics file `<deck>_metrics.csv` and, where the
deck has constraints, `<deck>_constraints.csv` into the current directory.

The decks of Z1 and A1 read particle files from `data/particles/`, which are not under version
control. The header of each of these decks gives the commands that write its particle file; run
them from the root of the release first.

The deck `performance/A2_layers48.json` needs about 64 GiB of device memory. On a GPU with 45 GiB,
such as the NVIDIA L40 of the article, it stops with an out-of-memory error at the allocation of
the neighbour list; this is the memory limit that Section 8 of the article reports.
