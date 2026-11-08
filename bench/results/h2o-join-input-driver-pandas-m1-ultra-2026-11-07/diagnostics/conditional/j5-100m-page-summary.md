PASS: 27 complete outputs, 9 native calls, 27 command buffers (J5, 100m).

All timed samples are retained; the initial warmup is separate. Qualification exercised synthetic trigger predicates and actual resident/unknown skip paths. Real PAGED_OUT observations and triggered resets below come only from this benchmark receipt.

Timed evidence: 800 page queries; 798 known PAGED_OUT observations; 100 completed conditional resets; 2 present, 0 unknown, and 0 failed observations.

| Phase | Mode | n | Whole ms: median [min, max] | Queries | PAGED_OUT | Resets | Skipped | Query ms | Reset ms |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | off | 2 | 5780.440 [5753.117, 5807.764] | 0 | 0 | 0 | 0 | 0.000 | 0.000 |
| 2 | conditional | 2 | 3195.789 [3099.866, 3291.713] | 200 | 199 | 25 | 0 | 0.717 | 1298.381 |
| 3 | off | 2 | 5737.383 [5619.253, 5855.512] | 0 | 0 | 0 | 0 | 0.000 | 0.000 |
| 4 | conditional | 2 | 3157.541 [2972.528, 3342.555] | 200 | 200 | 25 | 0 | 0.568 | 1218.929 |

Count/cost columns above are per-call medians within each phase.

| Mode | n | Whole ms: median [min, max] | Import ms | Native ms | Scheduling ms | GPU ms | Query ms | Reset ms |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 4 | 5780.440 [5619.253, 5855.512] | 2629.051 | 2963.231 | 2244.132 | 580.353 | 0.000 | 0.000 |
| conditional | 4 | 3195.789 [2972.528, 3342.555] | 1150.062 | 1832.118 | 499.432 | 580.036 | 0.598 | 1254.301 |

| Call | Mode | Eligible | PAGED_OUT | Resets | Skipped | Unknown / failed | Query ms | Reset ms | Reset GiB |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| warmup/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase1/cycle1/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase1/cycle2/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase2/cycle1/metal | 2 | 25 | 200 | 25 | 0 | 0 / 0 | 0.600 | 1267.498 | 13.300 |
| phase2/cycle2/metal | 2 | 25 | 198 | 25 | 0 | 0 / 0 | 0.834 | 1329.265 | 13.300 |
| phase3/cycle1/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase3/cycle2/metal | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| phase4/cycle1/metal | 2 | 25 | 200 | 25 | 0 | 0 / 0 | 0.539 | 1196.754 | 13.300 |
| phase4/cycle2/metal | 2 | 25 | 200 | 25 | 0 | 0 / 0 | 0.597 | 1241.104 | 13.300 |

Actual qualifying metadata observations and completed conditional resets were observed in this run.

Every reset requires a capacity of at least 256 MiB and at least 2 of 8 known PAGED_OUT samples, with no failed or ambiguous query. Reset capacity sums checkouts, not unique resident memory. Query/reset cost is included in complete-call timing. Results remain an instrumented screening experiment.
