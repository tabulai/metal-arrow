# Intermediate fused join run, superseded

This interrupted run measured candidate `daaf77a` against baseline `985f8f0` and the original peer adapters. Eight cases completed all 36 output checks each. The 100M J4 baseline warm-up also passed, but the candidate warm-up stopped at the fresh-import contract: 13 imports were observed where 12 were expected. No timed J4 round or J5 100M case ran. The partial receipt, failure log and original run manifest are preserved.

Investigation found that pandas 3 `Series.cat.codes` creates a copied Series on every access. The candidate used that accessor both to obtain payload dtypes and to read values. It also defeated intended buffer sharing for an int32 categorical join key. The corrected implementation uses the read-only `Series.array.codes` view before the existing fresh native snapshot. The same accessor fix was applied to the peer adapters. The complete ten-case comparison is rerun independently on that corrected configuration; these intermediate samples are excluded from the final tables.

The 100M J2 regression below prompted investigation; it has not been removed or relabeled as a final result. Shared-host variation remains part of each recorded sample.

| Case | Previous Metal, ms | Intermediate Metal, ms | DuckDB, ms | PyArrow, ms |
|---|---:|---:|---:|---:|
| [J1 · 100M](j1-100m.json) | 1,868.87 | 921.01 | 2,359.92 | 1,738.18 |
| [J1 · 10M](j1-10m.json) | 173.50 | 76.88 | 238.03 | 124.65 |
| [J2 · 100M](j2-100m.json) | 3,081.60 | 3,623.42 | 3,703.06 | 4,505.06 |
| [J2 · 10M](j2-10m.json) | 225.12 | 64.80 | 288.65 | 140.67 |
| [J3 · 100M](j3-100m.json) | 818.22 | 778.20 | 5,304.86 | 3,192.80 |
| [J3 · 10M](j3-10m.json) | 72.76 | 72.90 | 481.58 | 170.79 |
| [J4 · 10M](j4-10m.json) | 300.79 | 70.85 | 302.44 | 146.14 |
| [J5 · 10M](j5-10m.json) | 657.57 | 109.13 | 398.38 | 504.29 |

[Corrected full comparison](../h2o-fused-joins-pandas-m1-ultra-2026-11-07/README.md) · [Interrupted run manifest](run.json) · [J4 guard failure](j4-100m-failure.log)
