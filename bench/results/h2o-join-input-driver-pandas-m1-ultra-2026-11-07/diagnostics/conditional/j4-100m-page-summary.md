PASS: 27 complete outputs, 9 native calls, 27 command buffers (J4, 100m).

All timed samples are retained; the initial warmup is separate. Qualification exercised synthetic trigger predicates and actual resident/unknown skip paths. Real PAGED_OUT observations and triggered resets below come only from this benchmark receipt.

Timed evidence: 480 page queries; 0 known PAGED_OUT observations; 0 completed conditional resets; 480 present, 0 unknown, and 0 failed observations.

| Phase | Mode | n | Whole ms: median [min, max] | Queries | PAGED_OUT | Resets | Skipped | Query ms | Reset ms |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | off | 2 | 1513.969 [585.691, 2442.246] | 0 | 0 | 0 | 0 | 0.000 | 0.000 |
| 2 | conditional | 2 | 533.485 [529.309, 537.662] | 120 | 0 | 0 | 15 | 0.260 | 0.000 |
| 3 | off | 2 | 477.604 [419.410, 535.798] | 0 | 0 | 0 | 0 | 0.000 | 0.000 |
| 4 | conditional | 2 | 506.923 [468.658, 545.187] | 120 | 0 | 0 | 15 | 0.264 | 0.000 |

Count/cost columns above are per-call medians within each phase.

| Mode | n | Whole ms: median [min, max] | Import ms | Native ms | Scheduling ms | GPU ms | Query ms | Reset ms |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 4 | 560.745 [419.410, 2442.246] | 127.050 | 229.724 | 191.903 | 35.587 | 0.000 | 0.000 |
| conditional | 4 | 533.485 [468.658, 545.187] | 112.934 | 226.674 | 188.402 | 36.128 | 0.264 | 0.000 |

| Call | Mode | Eligible | PAGED_OUT | Resets | Skipped | Unknown / failed | Query ms | Reset ms | Reset GiB |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| warmup/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase1/cycle1/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase1/cycle2/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase2/cycle1/metal | 2 | 15 | 0 | 0 | 15 | 0 / 0 | 0.235 | 0.000 | 0.000 |
| phase2/cycle2/metal | 2 | 15 | 0 | 0 | 15 | 0 / 0 | 0.286 | 0.000 | 0.000 |
| phase3/cycle1/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase3/cycle2/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase4/cycle1/metal | 2 | 15 | 0 | 0 | 15 | 0 / 0 | 0.264 | 0.000 | 0.000 |
| phase4/cycle2/metal | 2 | 15 | 0 | 0 | 15 | 0 / 0 | 0.264 | 0.000 | 0.000 |

No actual known PAGED_OUT observation or conditional reset occurred; this run exercises skip paths only.

Every reset requires a capacity of at least 256 MiB and at least 2 of 8 known PAGED_OUT samples, with no failed or ambiguous query. Reset capacity sums checkouts, not unique resident memory. Query/reset cost is included in complete-call timing. Results remain an instrumented screening experiment.
