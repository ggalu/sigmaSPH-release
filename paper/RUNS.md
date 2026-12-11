# The runs of the article

Every number and figure of the CPC article on sigmaSPH comes from one of the runs below. Each row
belongs to one deck of `decks/` and gives the record that the run left in its directory: the
development commit of sigmaSPH as recorded, the GPU and the device index, the start time (for runs
made with `tools/study.py`, the time the run was prepared, a few seconds before it started), the
wall time, the outcome, and the software versions as far as the record holds them.

All runs were made on one machine with two NVIDIA L40 GPUs. A recorded commit that ends in
`-dirty`, or that is given with changed files, is a working tree with uncommitted changes; the
note below the table names the commit under which those changes were later committed unchanged.

The checksum is the first 16 hexadecimal digits of the SHA-256 of the deck as it was run. The
copies in `decks/` carry a new header (the item of the article, the base deck and the keys that
differ from it) instead of the comment lines that named the run directories, so their checksums
differ; their keys and values are those of the run (checked when `paper/` was assembled).

## Z1, the oscillating plate (Section 6)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `Z1_plate/Z1_plate_H10_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:40:36 | 110.8 | completed, 72072 steps | Warp 1.17.0; Python and driver not recorded | fd72b532cdc59b89 |
| `Z1_plate/Z1_plate_H20_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:42:29 | 227.5 | completed, 144136 steps | Warp 1.17.0; Python and driver not recorded | 72111136d8e9a06d |
| `Z1_plate/Z1_plate_H40_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:0) | 2026-12-09 21:41:34 | 463.1 | completed, 288266 steps | Warp 1.17.0; Python and driver not recorded | c7ca61d1ff4d1c92 |

- release/v1.1.0-32-g24572c2-dirty: 7083f06 (the uncommitted change of the tree, the key `holdConstrained`, was committed unchanged as 7083f06).

## Z2, the bending column (Section 6)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `Z2_column/Z2_column_L6_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:40:14 | 19.4 | completed, 9707 steps | Warp 1.17.0; Python and driver not recorded | 1960c2d73f39ade7 |
| `Z2_column/Z2_column_L12_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:28:32 | 42.0 | completed, 19407 steps | Warp 1.17.0; Python and driver not recorded | 45697b0633ae4ba9 |
| `Z2_column/Z2_column_L24_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:25:18 | 191.7 | completed, 38814 steps | Warp 1.17.0; Python and driver not recorded | e6f446cd1f3ca819 |
| `Z2_column/Z2_column_L48_nolim.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:0) | 2026-12-09 21:49:20 | 3594.7 | completed, 77712 steps | Warp 1.17.0; Python and driver not recorded | 0f47fe65f6d6d94e |

- release/v1.1.0-32-g24572c2-dirty: 7083f06 (the uncommitted change of the tree, the key `holdConstrained`, was committed unchanged as 7083f06).

## Z3, the spinning cube (Section 6)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `Z3_cube/Z3_cube_dx0.05_nolim_cfl0.052.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:37:11 | 17.6 | completed, 8329 steps | Warp 1.17.0; Python and driver not recorded | 8a69fda34f8af54c |
| `Z3_cube/Z3_cube_dx0.05_nolim_cfl0.15.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:37:31 | 7.5 | completed, 2888 steps | Warp 1.17.0; Python and driver not recorded | b2032f2092de98f3 |
| `Z3_cube/Z3_cube_dx0.05_nolim_cfl0.3.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:37:41 | 5.1 | completed, 1445 steps | Warp 1.17.0; Python and driver not recorded | 607436bfac9cf62e |
| `Z3_cube/Z3_cube_dx0.025_nolim_cfl0.15.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:36:43 | 25.7 | completed, 5776 steps | Warp 1.17.0; Python and driver not recorded | 5bf60b2ba49de6e0 |
| `Z3_cube/Z3_cube_dx0.0125_nolim_cfl0.15.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:28:44 | 475.8 | completed, 11548 steps | Warp 1.17.0; Python and driver not recorded | f1b03eae4c4d7de2 |

- release/v1.1.0-31-g4ef72f1-dirty: 4ef72f1 with uncommitted changes, which the record does not name. The article reports these runs for 7083f06, because 7083f06 changes only code that `holdConstrained` switches on for a constrained particle; the cube has no constraint, and the Taylor bar decks do not set the key.

## Z4, the Taylor bar (Section 6)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `Z4_taylor_bar/Z4_taylor_R6.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:0) | 2026-12-09 20:43:56 | 3.0 | completed, 1297 steps | Warp 1.17.0; Python and driver not recorded | 43df090e8c0a675d |
| `Z4_taylor_bar/Z4_taylor_R12.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:0) | 2026-12-09 20:43:47 | 6.2 | completed, 2586 steps | Warp 1.17.0; Python and driver not recorded | da687fea3f26bf13 |
| `Z4_taylor_bar/Z4_taylor_R24.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:0) | 2026-12-09 20:42:31 | 73.2 | completed, 5152 steps | Warp 1.17.0; Python and driver not recorded | b8ab3ed00821c3a4 |
| `Z4_taylor_bar/Z4_taylor_R6_nolim.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:43:58 | 2.8 | completed, 1287 steps | Warp 1.17.0; Python and driver not recorded | 1fcca32e97dbb61a |
| `Z4_taylor_bar/Z4_taylor_R12_nolim.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:43:49 | 6.0 | completed, 2572 steps | Warp 1.17.0; Python and driver not recorded | 19957e06efa90d4c |
| `Z4_taylor_bar/Z4_taylor_R24_nolim.json` | release/v1.1.0-31-g4ef72f1-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 20:42:31 | 75.1 | completed, 5137 steps | Warp 1.17.0; Python and driver not recorded | eda38d5361ae088f |

- release/v1.1.0-31-g4ef72f1-dirty: 4ef72f1 with uncommitted changes, which the record does not name. The article reports these runs for 7083f06, because 7083f06 changes only code that `holdConstrained` switches on for a constrained particle; the cube has no constraint, and the Taylor bar decks do not set the key.

## A1, the graded tensile bar (Section 7)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `A1_tensile_bar/A1_N15.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:37:54 | 69.6 | completed, 15965 steps | Warp 1.17.0; Python and driver not recorded | 266a3b242c29ee1b |
| `A1_tensile_bar/A1_N30.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:35:35 | 136.3 | completed, 31934 steps | Warp 1.17.0; Python and driver not recorded | f0f75740f9df2af3 |
| `A1_tensile_bar/A1_N60.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:30:38 | 295.0 | completed, 63654 steps | Warp 1.17.0; Python and driver not recorded | c5460b0b44ef0783 |
| `A1_tensile_bar/A1_N120.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:0) | 2026-12-09 21:30:38 | 652.6 | completed, 127524 steps | Warp 1.17.0; Python and driver not recorded | 373a9eee9ee47f1c |
| `A1_tensile_bar/A1_N15_noshift.json` | release/v1.1.0-32-g24572c2-dirty | NVIDIA L40 (cuda:1) | 2026-12-09 21:39:06 | 64.7 | completed, 15965 steps | Warp 1.17.0; Python and driver not recorded | 3a75282aee61de46 |
| `A1_tensile_bar/A1_N15_nohourglass.json` | 3b976365 | NVIDIA L40 (cuda:0) | 2026-12-09 14:56 | 26.9 | exit code 0 | Python 3.12.3, Warp 1.17.0, NumPy 2.4.6; driver 580.196.07 | 9049236eff7e6850 |
| `A1_tensile_bar/A1_N15_noshift_nohourglass.json` | 3b976365 | NVIDIA L40 (cuda:0) | 2026-12-09 15:05 | 23.6 | exit code 0 | Python 3.12.3, Warp 1.17.0, NumPy 2.4.6; driver 580.196.07 | 243d06b0aee9cdf9 |

- release/v1.1.0-32-g24572c2-dirty: 7083f06 (the uncommitted change of the tree, the key `holdConstrained`, was committed unchanged as 7083f06).

## A2, the debris cloud (Section 7 and the precision measurement of Section 5)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `A2_debris_cloud/A2_layers8.json` | 62f0de70 with 7 changed files under src/ | NVIDIA L40 (cuda:0) | 2026-11-18 22:12 | 23 | exit code 0 | driver 580.178.04 | 6abaeaa82e2b8f88 |
| `A2_debris_cloud/A2_layers16.json` | 62f0de70 with 7 changed files under src/ | NVIDIA L40 (cuda:0) | 2026-11-18 22:17 | 357 | exit code 0 | driver 580.178.04 | 0d6480d061097036 |
| `A2_debris_cloud/A2_layers16_nofailure.json` | f3de091c | NVIDIA L40 (cuda:0) | 2026-11-11 23:43 | 321.2 | exit code 0 | Python 3.12.14, Warp 1.17.0, NumPy 2.4.6; driver 580.178.04 | 93c26b4d1eea1666 |

- 62f0de70 with 7 changed files under src/: b53af83e (the changes under src/ were committed unchanged as b53af83e).

## A3, the perforation of two steel plates (Section 7)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `A3_perforation/A3_v800_dx0.025.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:0) | 2026-12-10 16:29:05 | 816.1 | completed, 46152 steps | Warp 1.17.0; Python and driver not recorded | 92ea6ebb40ab18ff |
| `A3_perforation/A3_v800_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:0) | 2026-12-10 14:47:05 | 89.4 | completed, 19534 steps | Warp 1.17.0; Python and driver not recorded | 59206a885e3c9b19 |
| `A3_perforation/A3_v800_dx0.075.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:26:12 | 37.9 | completed, 12827 steps | Warp 1.17.0; Python and driver not recorded | a9849a62769aad5e |
| `A3_perforation/A3_v800_dx0.1.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:0) | 2026-12-10 14:46:30 | 25.9 | completed, 10619 steps | Warp 1.17.0; Python and driver not recorded | 28bb0f455c9cd45d |
| `A3_perforation/A3_v800_dx0.15.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:0) | 2026-12-10 16:26:02 | 16.1 | completed, 7177 steps | Warp 1.17.0; Python and driver not recorded | 49c327ed1f98c89f |
| `A3_perforation/A3_v800_dx0.2.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:0) | 2026-12-10 16:24:54 | 12.3 | completed, 6155 steps | Warp 1.17.0; Python and driver not recorded | aec8cc765ebc9a52 |
| `A3_perforation/A3_v625_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:31:47 | 228.9 | completed, 26277 steps | Warp 1.17.0; Python and driver not recorded | 5734ff6d6086eef5 |
| `A3_perforation/A3_v650_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:31:47 | 229.6 | completed, 26353 steps | Warp 1.17.0; Python and driver not recorded | 1795aae0c02c9436 |
| `A3_perforation/A3_v675_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:31:47 | 217.8 | completed, 24691 steps | Warp 1.17.0; Python and driver not recorded | 3e9ce2fe6e6405bc |
| `A3_perforation/A3_v725_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:31:47 | 200.1 | completed, 22550 steps | Warp 1.17.0; Python and driver not recorded | 44b9c92fae54c178 |
| `A3_perforation/A3_v850_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:31:47 | 161.0 | completed, 18726 steps | Warp 1.17.0; Python and driver not recorded | 1b5e376b5293391e |
| `A3_perforation/A3_v950_dx0.05.json` | release/v1.1.0-47-g14d2ea1-dirty | NVIDIA L40 (cuda:1) | 2026-12-10 16:31:47 | 172.4 | completed, 19595 steps | Warp 1.17.0; Python and driver not recorded | 5b9904e3caa1694e |

- release/v1.1.0-47-g14d2ea1-dirty: 0d1f493 (the uncommitted change of the tree was committed unchanged as 0d1f493).

## Performance (Section 8)

| deck | commit | GPU | started | wall [s] | outcome | versions | deck sha256 (16) |
|---|---|---|---|---|---|---|---|
| `performance/A2_layers8.json` | 3b97636 | NVIDIA L40 (cuda:0) | 2026-12-09 15:14 | 14 | exit code 0; benchmark `tools/step_baseline.py record --steps 200 --time 100 500 --repeats 3` | Python 3.12.3, Warp 1.17.0; driver 580.196.07 | c620e472829781e5 |
| `performance/A2_layers16.json` | 3b97636 | NVIDIA L40 (cuda:0) | 2026-12-09 15:14 | 27 | exit code 0; benchmark `tools/step_baseline.py record --steps 50 --time 20 180 --repeats 2` | Python 3.12.3, Warp 1.17.0; driver 580.196.07 | 06ec2d44026e2557 |
| `performance/A2_layers24.json` | 3b97636 | NVIDIA L40 (cuda:0) | 2026-12-09 15:14 | 101 | exit code 0; benchmark `tools/step_baseline.py record --steps 50 --time 20 180 --repeats 2` | Python 3.12.3, Warp 1.17.0; driver 580.196.07 | 67300c24dcd962a4 |
| `performance/A2_layers32.json` | 3b97636 | NVIDIA L40 (cuda:0) | 2026-12-09 15:16 | 262 | exit code 0; benchmark `tools/step_baseline.py record --steps 50 --time 20 180 --repeats 2` | Python 3.12.3, Warp 1.17.0; driver 580.196.07 | 48a9f6fbd0a0616c |
| `performance/A2_layers40.json` | 3b97636 | NVIDIA L40 (cuda:0) | 2026-12-09 15:20 | 559 | exit code 0; benchmark `tools/step_baseline.py record --steps 50 --time 20 180 --repeats 2` | Python 3.12.3, Warp 1.17.0; driver 580.196.07 | eb393c1c117f77f0 |
| `performance/A2_layers43.json` | 3b97636 | NVIDIA L40 (cuda:0) | 2026-12-09 15:30 | 713 | exit code 0; benchmark `tools/step_baseline.py record --steps 50 --time 20 180 --repeats 2` | Python 3.12.3, Warp 1.17.0; driver 580.196.07 | c5742423d018fc90 |
| `performance/A2_layers48.json` | 75bae2c | NVIDIA L40 (cuda:0) | 2026-11-12 16:13 | 20 | exit code 1: out of memory at the allocation of the neighbour list | driver 580.178.04 | efdba83dcca14b88 |

## Section 8.2, the consumer GPU

One benchmark run of the 16-layer debris-cloud deck, whose keys and values are those of
`performance/A2_layers16.json`, on an NVIDIA GeForce RTX 4060 Ti (8 GiB) of a second machine on
2026-11-12: development commit f3de091c, driver 595.99.02, Python 3.12.13, Warp 1.17.0, NumPy
2.4.6, command `tools/step_baseline.py record --steps 200 --time 100 500 --repeats 3`, with no
other process on the GPU. The L40 step time quoted with it in the text (62.8 ms) was measured
with the same commit and settings on 2026-11-12.
