# Interleaved packed-filter comparison — Apple M4 Max

Two warmed processes load the before and after libraries. Their calls are shuffled and run one at a time on the same device, using separate copies of the same seeded inputs. The Metal results are compared with Polars and GPU dispatch is checked before timing. The table gives median wall time over 15 calls, at 16,777,216 rows.

| Workload | Before Metal ms | After Metal ms | Polars ms |
|---|---:|---:|---:|
| Series filter | 7.28 | 5.47 | 7.03 |
| Four-column DataFrame filter | 15.06 | 13.00 | 8.28 |
| Four-column DataFrame take (control) | 18.11 | 17.62 | — |

Foreign-input snapshots and conversion are included. Input generation and result destruction are excluded. The filter mask is approximately half true with 2% nulls; values are 5% null. The control uses random take indices equal to half the input length. GPU pipelines and native buffer caches are warm, with no input residency. The JSON companion records individual wall, GPU and host-wait samples, library hashes, and environment details.

Source hashes in the interleaved JSON describe the workspace at run time; the before library was saved before the kernel change. Its source and binary hashes are recorded in the earlier [before run](m4-max-2026-11-05-filter-before/selection.json). The separate [sequential comparison](m4-max-2026-11-05-filter-comparison.md) shows different absolute timings, so treat these as measurements of the stated workloads and conditions.
