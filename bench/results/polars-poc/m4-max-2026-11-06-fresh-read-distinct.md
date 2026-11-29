# Fused counts on disjoint IPC key pages

Apple M4 Max, 16,777,216 nullable Int64 rows, four IPC files per comparison. Each process handles one predicate count, with two warmups and 15 measured trials. Every trial allocates and opens fresh immutable files, then shuffles strict zero-copy Metal, snapshot Metal and one Polars query over the same frame. File creation and decoding happen before timing. Metal's timer covers validation, import, its first read in one fused dispatch, readback and release.

All 17 fixtures stay alive through each process block, and the harness checks that key pages never overlap across them. Each block verifies 68 distinct chunk page ranges and retains 6.51 GiB of fresh IPC bytes in addition to the template. Pages may recur across process boundaries.

## Candidate versus Polars

Pooled median milliseconds over three independently seeded processes (45 trials per count). Paired wins compare both routes on the same frame. Block wins compare process medians.

| Predicates | Strict Metal ms | Import ms | GPU ms | Snapshot ms | Polars ms | Paired wins / 45 | Block wins / 3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.311 | 0.237 | 0.595 | 4.977 | 3.781 | 25 | 3 |
| 3 | 3.570 | 0.237 | 0.649 | 5.152 | 3.609 | 20 | 2 |
| 4 | 3.209 | 0.246 | 0.455 | 5.000 | 4.091 | 28 | 3 |
| 5 | 3.504 | 0.241 | 0.694 | 5.138 | 4.075 | 27 | 3 |
| 6 | 3.300 | 0.250 | 0.566 | 5.168 | 4.251 | 27 | 3 |
| 7 | 3.596 | 0.255 | 0.702 | 5.117 | 4.342 | 26 | 3 |
| 8 | 3.414 | 0.247 | 0.622 | 5.201 | 4.434 | 27 | 3 |

## First route on the frame

This control compares only trials where the named route ran first on the new frame. Route order is reconstructed from the recorded benchmark seed. The samples for the two medians come from separate fixtures.

| Predicates | Strict Metal first ms | Trials | Polars first ms | Trials |
|---:|---:|---:|---:|---:|
| 2 | 2.984 | 17 | 4.258 | 11 |
| 3 | 3.338 | 17 | 4.145 | 11 |
| 4 | 3.108 | 17 | 4.426 | 11 |
| 5 | 3.663 | 17 | 4.495 | 11 |
| 6 | 2.882 | 17 | 4.469 | 11 |
| 7 | 3.596 | 17 | 4.606 | 11 |
| 8 | 3.369 | 17 | 4.771 | 11 |

## Historical build control

The previous and candidate libraries use the same Python adapter. Each paired process uses the same seed, predicate count, fixture shape and route ordering. Build order alternates across pairs. All times are medians in milliseconds.

| Predicates | Seed | Before Metal | After Metal | Before Polars | After Polars |
|---:|---:|---:|---:|---:|---:|
| 2 | 20261106 | 3.022 | 3.577 | 4.204 | 4.014 |
| 2 | 20261107 | 3.253 | 3.010 | 3.648 | 3.691 |
| 2 | 20261108 | 3.652 | 3.198 | 3.320 | 3.623 |
| 4 | 20261106 | 3.193 | 3.148 | 4.252 | 4.367 |
| 4 | 20261107 | 3.077 | 3.254 | 3.930 | 3.809 |
| 4 | 20261108 | 3.245 | 3.208 | 4.024 | 3.843 |
| 8 | 20261106 | 3.402 | 3.260 | 4.634 | 4.666 |
| 8 | 20261107 | 3.037 | 3.604 | 4.112 | 4.238 |
| 8 | 20261108 | 3.372 | 3.390 | 4.080 | 4.434 |

Across the 45 trials per build, preparation got faster while more time was spent waiting for the completed command. The pooled end-to-end median increased slightly at all three matched widths.

| Predicates | Before total ms | After total ms | Before import ms | After import ms | Before host wait ms | After host wait ms |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.280 | 3.311 | 0.881 | 0.237 | 2.363 | 2.939 |
| 4 | 3.159 | 3.209 | 0.857 | 0.246 | 2.214 | 2.878 |
| 8 | 3.346 | 3.414 | 0.925 | 0.247 | 2.350 | 3.057 |

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. All results matched PyArrow. The benchmark checked one GPU dispatch and the import byte counts for both Metal routes. [Raw samples, source hashes and runner](m4-max-2026-11-06-fresh-read-distinct.json.gz).
