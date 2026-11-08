PASS: 27 complete outputs, 9 native calls, 27 command buffers (J5, 100m).

All values below use every timed sample; the initial Metal warmup is separate. Intervals show minimum and maximum around the median.

| Phase | Discard | n | Whole call ms [min, max] | Import ms | Native ms | Discard ms |
|---:|:---:|---:|---:|---:|---:|---:|
| 1 | off | 2 | 5620.59 [5436.23, 5804.96] | 2571.55 | 2881.94 | 0.000 |
| 2 | on | 2 | 3022.92 [3003.94, 3041.89] | 1106.79 | 1748.39 | 1231.695 |
| 3 | off | 2 | 5645.64 [5633.51, 5657.77] | 2574.16 | 2906.48 | 0.000 |
| 4 | on | 2 | 2999.61 [2850.27, 3148.95] | 1091.96 | 1743.70 | 1217.606 |

| Mode | n | Whole call ms [min, max] | Driver ms | GPU ms | System CPU ms | Minor faults |
|:---:|---:|---:|---:|---:|---:|---:|
| off | 4 | 5645.64 [5436.23, 5804.96] | 2200.38 | 580.08 | 11082.30 | 621854 |
| on | 4 | 3022.92 [2850.27, 3148.95] | 442.49 | 577.52 | 3436.01 | 555494 |

| Sample | Discard | Reset buffers | Reset capacity GiB | Actual reset ms | Native allocations | Cached reuses |
|:---|:---:|---:|---:|---:|---:|---:|
| warmup/metal | off | 0 | 0.000 | 0.000 | 49 | 2 |
| phase1/cycle1/metal | off | 0 | 0.000 | 0.000 | 0 | 51 |
| phase1/cycle2/metal | off | 0 | 0.000 | 0.000 | 0 | 51 |
| phase2/cycle1/metal | on | 51 | 13.712 | 1277.139 | 0 | 51 |
| phase2/cycle2/metal | on | 51 | 13.712 | 1186.251 | 0 | 51 |
| phase3/cycle1/metal | off | 0 | 0.000 | 0.000 | 0 | 51 |
| phase3/cycle2/metal | off | 0 | 0.000 | 0.000 | 0 | 51 |
| phase4/cycle1/metal | on | 51 | 13.712 | 1213.294 | 0 | 51 |
| phase4/cycle2/metal | on | 51 | 13.712 | 1221.919 | 0 | 51 |

Every enabled cached checkout completed all five checked state observations without failure. Discard capacity sums checkouts and is not unique resident memory. The state API does not establish physical residency or identify an operating-system cause. This instrumented screening experiment is separate from official benchmark medians.
