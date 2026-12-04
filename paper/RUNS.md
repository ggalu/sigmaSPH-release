# The runs of the article

Every number and figure of the article comes from one of the runs below. Each run directory held a
`RUN_RECORD.md` written by the run wrapper: the deck and its checksum, the development commit and
whether any file under `src/` differed from it, the GPU, the command, the start time, the wall time
and the exit code. This file collects those records. The run directories themselves (tens of GB of
NetCDF output) are not part of the release; the scripts in `scripts/` read them from the directory
named by the environment variable `SIGMASPH_RUNS`, with the subdirectory names given here.

Common to all runs unless a row says otherwise: development commit f3de091c (tag cpc-rc1), with no
file under `src/` changed; host primeline, an NVIDIA L40 with driver 580.178.04; Python 3.12.14,
Warp 1.17.0, NumPy 2.4.6; the command `python src/run_warp.py --scene_file <deck> --no-gui`.

The checksum is the first 16 hexadecimal digits of the SHA-256 of the deck as it was run. The
copies in `paper/decks/` carry three or more comment lines more at their head (the base deck
and the keys that differ from it) and lack the comment lines that cited internal records, so
their checksums differ; their keys and values are those of the run (checked when `paper/` was
assembled).

## E1, the graded tensile bar: resolution levels

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E1_convergence_2026-11-11/N08` | `data/scenes/02-04_tensile_axi_dogbone_graded_mesh_r8.json` | acb5b3e6552d2957 | 2026-11-11 23:31 | 35.0 | 0 |
| `E1_convergence_2026-11-11/N15` | `data/scenes/02-03_tensile_axi_dogbone_graded_mesh.json` | 61fdc40047e7ed1b | 2026-11-11 23:31 | 58.0 | 0 |
| `E1_convergence_2026-11-11/N30` | `data/scenes/02-05_tensile_axi_dogbone_graded_mesh_r30.json` | b6ae808dd3e8ff5f | 2026-11-11 23:32 | 179.0 | 0 |
| `E1_convergence_2026-11-11/N60` (record written by hand) | `data/scenes/02-06_tensile_axi_dogbone_graded_mesh_r60.json` | 40e1f7383360c23a | 2026-11-11 23:34 |  | completed (see the record) |

## E1: time-step series and ablation

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E1_variants_2026-11-11/N15_alpha0.1` | `paper/decks/N15_alpha0.1.json` | 396ef797b9114e64 | 2026-11-12 01:45 | 63.8 | 0 |
| `E1_variants_2026-11-11/N15_alpha1.0` | `paper/decks/N15_alpha1.0.json` | 4723bbe57dcf9894 | 2026-11-12 01:46 | 68.8 | 0 |
| `E1_variants_2026-11-11/N15_cfl0.1` | `paper/decks/N15_cfl0.1.json` | 7420d87da704dfcb | 2026-11-11 23:31 | 120.0 | 0 |
| `E1_variants_2026-11-11/N15_cfl0.2` | `paper/decks/N15_cfl0.2.json` | e486ee88ffe77053 | 2026-11-11 23:33 | 108.0 | 0 |
| `E1_variants_2026-11-11/N15_cfl0.4` | `paper/decks/N15_cfl0.4.json` | 37c8f5f22123e166 | 2026-11-11 23:35 | 105.0 | 0 |
| `E1_variants_2026-11-11/N15_nodiffusion` | `paper/decks/N15_nodiffusion.json` | 32810294dd3092ee | 2026-11-11 23:38 | 64.0 | 0 |
| `E1_variants_2026-11-11/N15_nohourglass` | `paper/decks/N15_nohourglass.json` | 219a0354577a0318 | 2026-11-11 23:37 | 26.0 | 0 |
| `E1_variants_2026-11-11/N15_norelax` | `paper/decks/N15_norelax.json` | f464493bdc5a3a37 | 2026-11-11 23:39 | 55.0 | 0 |
| `E1_variants_2026-11-11/N15_noshift` (record written by hand) | `paper/decks/N15_noshift.json` | 8079f6b909613655 |  |  | completed (see the record) |
| `E1_variants_2026-11-11/N30_nodiffusion` | `paper/decks/N30_nodiffusion.json` | 75e25c7bf8447d50 | 2026-11-11 23:43 | 198.9 | 0 |
| `E1_variants_2026-11-11/N30_nohourglass` | `paper/decks/N30_nohourglass.json` | b5d6630cc8b9a0d2 | 2026-11-11 23:42 | 52.6 | 0 |
| `E1_variants_2026-11-11/N30_norelax` | `paper/decks/N30_norelax.json` | 7c55d57e57168a03 | 2026-11-11 23:46 | 197.2 | 0 |
| `E1_variants_2026-11-11/N30_noshift` | `paper/decks/N30_noshift.json` | 3761dc0175cb85b8 | 2026-11-11 23:40 | 107.0 | 0 |

## E3, the tantalum spall: the article's runs (fitted Johnson-Cook constants)

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E3_spall_2026-11-12_jcfit/dx0.125` | `paper/decks/E3_dx0.125_jcfit.json` | 01eb90109db6fa9f | 2026-11-12 14:03 | 34.3 | 0 |
| `E3_spall_2026-11-12_jcfit/dx0.25` | `paper/decks/E3_dx0.25_jcfit.json` | b02b96db61f1dc32 | 2026-11-12 14:03 | 10.3 | 0 |
| `E3_spall_2026-11-12_jcfit/dx0.5` | `paper/decks/E3_dx0.5_jcfit.json` | ddb64fbfad043e98 | 2026-11-12 14:03 | 5.2 | 0 |

## E3: the planar check (Section 7.4), and the runs with the earlier strength card (used only for the timing of Section 8)

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E3_spall_2026-11-11/dx0.125` | `paper/decks/E3_dx0.125_mstrength.json` | 8b3bc03717bebb07 | 2026-11-11 23:43 | 53.0 | 0 |
| `E3_spall_2026-11-11/dx0.25` | `paper/decks/E3_dx0.25_mstrength.json` | 68bac2fb0962550d | 2026-11-11 23:43 | 16.7 | 0 |
| `E3_spall_2026-11-11/dx0.5` | `paper/decks/E3_dx0.5_mstrength.json` | f504021abf35ea0f | 2026-11-11 23:43 | 9.8 | 0 |
| `E3_spall_2026-11-11/dx0.5_planar_check` | `paper/decks/E3_dx0.5_planar_check.json` | 025db2a05d57eaa4 | 2026-11-12 09:15 | 6.6 | 0 |

## E4, the sphere on the concrete plate

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E4_chocron_2026-11-12/E4_dx1_a0.1` | `paper/decks/E4_dx1_a0.1.json` | ede3037bf60891b4 | 2026-11-12 01:50 | 1720.3 | 0 |
| `E4_chocron_2026-11-12/E4_dx1_a0.1_efmin0.05` | `paper/decks/E4_dx1_a0.1_efmin0.05.json` | c58569b9c701dba4 | 2026-11-12 02:19 | 1606.4 | 0 |
| `E4_chocron_2026-11-12/E4_dx1_a2` | `paper/decks/E4_dx1_a2.json` | a3fd835c70a790a1 | 2026-11-12 02:46 | 1983.9 | 0 |
| `E4_chocron_2026-11-12/E4_dx2_a0.1` | `paper/decks/E4_dx2_a0.1.json` | c79b25d6ef3aa246 | 2026-11-12 01:48 | 140.4 | 0 |

## E4, the cylinder of Chocron et al. (momentum enhancement)

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E4_chocron_cylinder_2026-11-12/150mpa` | `data/scenes/08-03_hvi_3d_full_al_chocron_cylinder_150mpa.json` | d45f0ce6d136febb | 2026-11-12 09:40 | 4021.3 | 0 |
| `E4_chocron_cylinder_2026-11-12/44mpa` | `data/scenes/08-02_hvi_3d_full_al_chocron_cylinder_44mpa.json` | 4f95b24dc75427eb | 2026-11-12 09:40 | 3986.7 | 0 |

## E5, Piekutowski shot 4-1291

| run directory | deck | sha256 (16) | started | wall [s] | exit |
|---|---|---|---|---|---|
| `E5_piekutowski_2026-11-11/coarse` | `data/scenes/27-00_hvi_3d_quarter_piekutowski_4-1291.json` | 0311a41d5125fcc6 | 2026-11-11 23:43 | 20.9 | 0 |
| `E5_piekutowski_2026-11-11/coarse_spall` | `data/scenes/27-02_hvi_3d_quarter_piekutowski_4-1291_spall.json` | 43eb380a704f885e | 2026-11-12 09:17 | 16.3 | 0 |
| `E5_piekutowski_2026-11-11/fine` | `data/scenes/27-01_hvi_3d_quarter_piekutowski_4-1291_fine.json` | 93c26b4d1eea1666 | 2026-11-11 23:43 | 321.2 | 0 |
| `E5_piekutowski_2026-11-11/fine_spall` | `data/scenes/27-03_hvi_3d_quarter_piekutowski_4-1291_spall_fine.json` | e628d03c9f6f92e2 | 2026-11-12 09:17 | 299.5 | 0 |

The E1 record of N60 and of N15 without particle shifting were written by hand after the record
step of the wrapper failed; the runs themselves completed, and the records say what is known of them.

## E2, the clamped elastic cantilever

Run by `tools/cantilever_e2.py` on the base deck `data/scenes/26-00_cantilever_3d_elastic.json`; each run
directory holds the tool's `tip_summary.json` (particle count, steps, wall time, options, commit, GPU, date).

| run directory | options of `tools/cantilever_e2.py` | particles | steps | wall [s] | finished |
|---|---|---|---|---|---|
| `E2_cantilever_2026-11-11/nd10_a0` | `--nd 10 --alpha 0 --periods 15` | 10300 | 120642 | 199.8 | 2026-11-12 00:02 |
| `E2_cantilever_2026-11-11/nd10_a0.1` | `--nd 10 --alpha 0.1 --periods 15` | 10300 | 120642 | 206.0 | 2026-11-11 23:58 |
| `E2_cantilever_2026-11-11/nd10_a0.1_noshift` | `--nd 10 --alpha 0.1 --no-shift --periods 15` | 10300 | 120642 | 173.9 | 2026-11-12 00:55 |
| `E2_cantilever_2026-11-11/nd10_a1` | `--nd 10 --alpha 1 --periods 15` | 10300 | 348638 | 599.7 | 2026-11-12 00:12 |
| `E2_cantilever_2026-11-11/nd10_a4` | `--nd 10 --alpha 4 --periods 15` | 10300 | 1394550 | 2389.7 | 2026-11-12 00:52 |
| `E2_cantilever_2026-11-11/nd20_a0` | `--nd 20 --alpha 0 --periods 15` | 81200 | 241283 | 857.8 | 2026-11-12 01:09 |
| `E2_cantilever_2026-11-11/nd20_a0.1` | `--nd 20 --alpha 0.1 --periods 15` | 81200 | 241283 | 916.2 | 2026-11-12 00:10 |
| `E2_cantilever_2026-11-11/nd20_a0.1_noshift` | `--nd 20 --alpha 0.1 --no-shift --periods 15` | 81200 | 241283 | 684.9 | 2026-11-12 03:15 |
| `E2_cantilever_2026-11-11/nd20_a1` | `--nd 20 --alpha 1 --periods 15` | 81200 | 697275 | 2941.5 | 2026-11-12 01:58 |
| `E2_cantilever_2026-11-11/nd20_a4` | `--nd 20 --alpha 4 --periods 15` | 81200 | 2789100 | 10388.9 | 2026-11-12 03:03 |
| `E2_cantilever_2026-11-11/nd40_a0.1` | `--nd 40 --alpha 0.1 --periods 4` | 644800 | 128685 | 3999.1 | 2026-11-12 04:22 |

## Section 8, performance

Measured with `tools/step_baseline.py record --steps 200 --time 100 500 --repeats 3 <deck>`, one deck
per process, on GPU 0 of primeline with no other process of ours on it:
`stage5_2026-11-12/examples` (decks 02-06, 26-00, `paper/decks/E3_dx0.125_mstrength.json`,
`paper/decks/E4_dx1_a0.1.json`, 27-01) and `stage5_2026-11-12/scaling` (`paper/decks/E5_layers*.json`; with
int64 offsets and 2D row arrays, decks up to 43 layers / 44.0 M particles ran, with 48 layers hitting the 45 GiB
VRAM physical capacity). The neighbour-search
cost of Section 6 is `tools/variable_h_neighbour_cost.py --out neighbour_cost.json`
(`stage5_2026-11-12/neighbour`). The same example decks were measured on an NVIDIA GeForce RTX 4060 Ti
(8 GB) of the host minilla, driver 595.99.02, Warp 1.17.0, Python 3.12.13, NumPy 2.4.6, with the same
commands. The precision checks of Section 6 are `scripts/precision_check.py` on the E5 run `fine`.

## Reference data not shipped as files

The momentum enhancement factors of Chocron et al. (2019), Table 1, against which E4 is compared:
2.14, 2.40 and 2.16 for the three shots on the axis of the cylinder, and 2.06 for the shot off the axis.
