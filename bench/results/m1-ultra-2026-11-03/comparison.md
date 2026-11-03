# Metal Arrow benchmark comparison

Generated 2026-11-03T18:29:29.877033+00:00. All planned benchmark cases have output records.

Ratios are reference median / candidate median: **above 1× favors Metal Arrow**. Times are milliseconds. Counts indicate observed median wins, not statistical significance.

Largest verified column-suite PyArrow/GPU ratio: **40.63×** for `table_sort_2key` at 1M rows (GPU 3.793 ms; PyArrow 154.101 ms).

Smallest verified column-suite PyArrow/GPU ratio: **0.20×** for `chunked_combine_dictionary` at 1M rows (GPU 0.720 ms; PyArrow 0.140 ms).

**Commands with failures:** `s0-python`, `s0-smoke`, `s0-medium`, `s0-large`, `s0-profile-medium`, `s0-profile-large`. See the preserved logs and status table below; these failures are not treated as passes.

**Compatibility replay passed:** all 9 commands in the separate pandas 3.0.5 environment passed, including the previously failing S0 tests, workloads and profiles. Original failures remain preserved above. PyArrow stayed at 23.0.0; the main S1/pandas benchmark environment and its timings were unchanged. See [run summary](README.md) for the dtype diagnosis.

![Verified column-suite PyArrow/GPU ratios](comparison-speedup.png)

## Coverage and run status

| Suite | Expected cases/size runs | Observed | Missing |
| --- | --- | --- | --- |
| primitives | 18 | 18 | 0 |
| columns | 39 | 39 | 0 |
| csr | 12 | 12 | 0 |
| pandas | 12 | 12 | 0 |
| s0 | 3 | 3 | 0 |
| s0-profile | 2 | 2 | 0 |


Command/run status and complete commands: [pandas3-replay/run-status.json](pandas3-replay/run-status.json).

Command/run status and complete commands: [run-status.json](run-status.json).

| Job | Status | Exit | Elapsed seconds | Log |
| --- | --- | --- | --- | --- |
| pandas3/s0-python | pass | 0 | 11.2 | [log](pandas3-replay/logs/s0-python.log) |
| pandas3/s0-pandas-smoke | pass | 0 | 1.2 | [log](pandas3-replay/logs/s0-pandas-smoke.log) |
| pandas3/s0-pandas-medium | pass | 0 | 2.9 | [log](pandas3-replay/logs/s0-pandas-medium.log) |
| pandas3/s0-pandas-large | pass | 0 | 18.1 | [log](pandas3-replay/logs/s0-pandas-large.log) |
| pandas3/s0-applications | pass | 0 | 1.9 | [log](pandas3-replay/logs/s0-applications.log) |
| pandas3/s0-profile-pandas-medium | pass | 0 | 4.8 | [log](pandas3-replay/logs/s0-profile-pandas-medium.log) |
| pandas3/s0-profile-pandas-large | pass | 0 | 26.8 | [log](pandas3-replay/logs/s0-profile-pandas-large.log) |
| pandas3/s0-profile-applications-medium | pass | 0 | 4.4 | [log](pandas3-replay/logs/s0-profile-applications-medium.log) |
| pandas3/s0-profile-applications-large | pass | 0 | 4.4 | [log](pandas3-replay/logs/s0-profile-applications-large.log) |
| s0-ctest | pass | 0 | 3.9 | [log](logs/s0-ctest.log) |
| s1-python | pass | 0 | 10.4 | [log](logs/s1-python.log) |
| s1-python-metal | pass | 0 | 0.8 | [log](logs/s1-python-metal.log) |
| s0-python | fail | 1 | 7.9 | [log](logs/s0-python.log) |
| s1-primitives | pass | 0 | 3614.2 | [log](logs/s1-primitives.log) |
| s1-columns | pass | 0 | 3169.9 | [log](logs/s1-columns.log) |
| s1-csr | pass | 0 | 1435.4 | [log](logs/s1-csr.log) |
| pandas-arrow-1000000 | pass | 0 | 27.3 | [log](logs/pandas-arrow-1000000.log) |
| pandas-nullable-1000000 | pass | 0 | 18.0 | [log](logs/pandas-nullable-1000000.log) |
| pandas-arrow-1024 | pass | 0 | 1.8 | [log](logs/pandas-arrow-1024.log) |
| pandas-nullable-1024 | pass | 0 | 1.8 | [log](logs/pandas-nullable-1024.log) |
| s0-smoke | fail | 1 | 5.0 | [log](logs/s0-smoke.log) |
| s0-medium | fail | 1 | 5.5 | [log](logs/s0-medium.log) |
| s0-large | fail | 1 | 14.6 | [log](logs/s0-large.log) |
| s0-profile-medium | fail | 1 | 12.9 | [log](logs/s0-profile-medium.log) |
| s0-profile-large | fail | 1 | 38.2 | [log](logs/s0-profile-large.log) |
| s0-graph-cpu-large | pass | 0 | 2.5 | [log](logs/s0-graph-cpu-large.log) |
| s0-profile-graph-cpu-medium | pass | 0 | 3.5 | [log](logs/s0-profile-graph-cpu-medium.log) |


Explicit source/equality check issues: **0**. Missing PyArrow baselines are listed separately in the comparison tables.

## Wins by size

| Source | Suite | Size | Eligible | GPU wins | PyArrow wins | CPU wins | No baseline | Scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1-columns/gpu-columns.json | columns | 16M | 12 | 12 | 0 | 11 | 1 | verified logical comparisons |
| s1-columns/gpu-columns.json | columns | 1M | 12 | 10 | 2 | 9 | 1 | verified logical comparisons |
| s1-columns/gpu-columns.json | columns | 64M | 12 | 12 | 0 | 11 | 1 | verified logical comparisons |
| s1-primitives/gpu-primitives.json | primitives | 16M | 6 | 6 | 0 | 3 | 0 | timing only; differing semantics |
| s1-primitives/gpu-primitives.json | primitives | 1M | 6 | 6 | 0 | 2 | 0 | timing only; differing semantics |
| s1-primitives/gpu-primitives.json | primitives | 64M | 6 | 6 | 0 | 3 | 0 | timing only; differing semantics |


## Column, chunk and table comparisons

| Case | Size | GPU ms (p95) | CPU ms | CPU/Metal storage ms | PyArrow ms | PyArrow/GPU | PyArrow/CPU | Equality / scope | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| column_take_i64 | 1M | 0.891 (1.113) | 3.037 | 3.193 | 4.678 | 5.25× | 1.54× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_take_i64 | 16M | 15.793 (16.656) | 90.301 | 90.125 | 170.281 | 10.78× | 1.89× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_take_i64 | 64M | 77.168 (78.833) | 496.243 | 492.880 | 780.790 | 10.12× | 1.57× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_take_f64 | 1M | 1.194 (1.478) | 4.415 | 4.398 | 4.773 | 4.00× | 1.08× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_take_f64 | 16M | 16.062 (16.772) | 94.521 | 95.962 | 185.617 | 11.56× | 1.96× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_take_f64 | 64M | 77.950 (79.078) | 572.089 | 575.580 | 852.033 | 10.93× | 1.49× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_filter_i64 | 1M | 1.204 (1.304) | 1.652 | 1.605 | 5.736 | 4.76× | 3.47× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_filter_i64 | 16M | 4.561 (5.838) | 26.139 | 26.251 | 98.164 | 21.52× | 3.76× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_filter_i64 | 64M | 17.793 (20.704) | 104.753 | 104.843 | 393.652 | 22.12× | 3.76× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_filter_bool | 1M | 1.828 (2.651) | 2.335 | 2.366 | 5.884 | 3.22× | 2.52× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_filter_bool | 16M | 5.261 (6.437) | 37.293 | 37.292 | 94.521 | 17.97× | 2.53× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_filter_bool | 64M | 17.471 (18.919) | 148.477 | 148.809 | 378.486 | 21.66× | 2.55× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_combine_dictionary | 1M | 0.720 (0.781) | 0.270 | 0.271 | 0.140 | 0.20× | 0.52× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_combine_dictionary | 16M | 1.442 (2.296) | 4.866 | 4.845 | 6.633 | 4.60× | 1.36× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_combine_dictionary | 64M | 3.828 (6.211) | 19.058 | 19.206 | 26.431 | 6.90× | 1.39× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_take | 1M | 3.415 (4.736) | 15.654 | 15.628 | 15.973 | 4.68× | 1.02× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_take | 16M | 70.457 (71.164) | 305.735 | 303.667 | 578.049 | 8.20× | 1.89× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_take | 64M | 341.030 (342.431) | 2052.341 | 1986.133 | 3061.577 | 8.98× | 1.49× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_filter | 1M | 2.658 (3.989) | 6.609 | 6.545 | 10.049 | 3.78× | 1.52× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_filter | 16M | 8.657 (8.867) | 103.483 | 103.372 | 153.797 | 17.77× | 1.49× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_filter | 64M | 31.134 (32.310) | 414.440 | 413.783 | 614.260 | 19.73× | 1.48× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_combine | 1M | 1.048 (1.632) | 1.334 | 1.353 | 0.691 | 0.66× | 0.52× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_combine | 16M | 4.146 (4.670) | 20.415 | 20.400 | 35.881 | 8.65× | 1.76× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_combine | 64M | 13.687 (14.386) | 81.634 | 81.764 | 144.711 | 10.57× | 1.77× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_sort_i64 | 1M | 2.596 (4.369) | 61.868 | 61.739 | 86.601 | 33.37× | 1.40× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_sort_i64 | 16M | 140.443 (141.787) | 990.572 | 990.620 | 2009.990 | 14.31× | 2.03× | pass | [JSON](s1-columns/gpu-columns.json) |
| column_sort_i64 | 64M | 656.605 (677.812) | 3981.616 | 3982.109 | 9595.010 | 14.61× | 2.41× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_sort_f64_desc | 1M | 2.741 (3.420) | 65.983 | 66.235 | 107.378 | 39.17× | 1.63× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_sort_f64_desc | 16M | 119.198 (120.923) | 1068.160 | 1063.160 | 2515.140 | 21.10× | 2.35× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_sort_f64_desc | 64M | 585.717 (591.389) | 4247.033 | 4248.959 | 12930.726 | 22.08× | 3.04× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_sort_dictionary | 1M | 2.361 (3.601) | 39.345 | 39.007 | n/a | n/a | n/a | missing baseline | [JSON](s1-columns/gpu-columns.json) |
| chunked_sort_dictionary | 16M | 23.617 (25.935) | 629.100 | 619.621 | n/a | n/a | n/a | missing baseline | [JSON](s1-columns/gpu-columns.json) |
| chunked_sort_dictionary | 64M | 97.106 (100.041) | 2449.610 | 2440.449 | n/a | n/a | n/a | missing baseline | [JSON](s1-columns/gpu-columns.json) |
| table_sort_2key | 1M | 3.793 (5.075) | 110.324 | 111.383 | 154.101 | 40.63× | 1.40× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_sort_2key | 16M | 162.279 (163.313) | 2142.407 | 2106.318 | 5190.462 | 31.98× | 2.42× | pass | [JSON](s1-columns/gpu-columns.json) |
| table_sort_2key | 64M | 784.392 (792.818) | 9211.995 | 9191.702 | 24819.931 | 31.64× | 2.69× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_invert_i64 | 1M | 0.822 (1.094) | 18.660 | 18.663 | 3.274 | 3.98× | 0.18× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_invert_i64 | 16M | 18.447 (18.834) | 367.518 | 369.593 | 135.414 | 7.34× | 0.37× | pass | [JSON](s1-columns/gpu-columns.json) |
| chunked_invert_i64 | 64M | 83.433 (84.406) | 1950.240 | 1954.647 | 635.707 | 7.62× | 0.33× | pass | [JSON](s1-columns/gpu-columns.json) |


## Raw primitive comparisons

| Case | Size | GPU ms (p95) | CPU ms | CPU/Metal storage ms | PyArrow ms | PyArrow/GPU | PyArrow/CPU | Equality / scope | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scan_u64 | 1M | 0.662 (1.004) | 4.542 | 4.537 | 2.487 | 3.75× | 0.55× | not checked; different work: exclusive+total vs inclusive scan | [JSON](s1-primitives/gpu-primitives.json) |
| scan_u64 | 16M | 1.671 (2.151) | 71.295 | 71.346 | 49.647 | 29.71× | 0.70× | not checked; different work: exclusive+total vs inclusive scan | [JSON](s1-primitives/gpu-primitives.json) |
| scan_u64 | 64M | 3.576 (4.546) | 284.572 | 285.626 | 197.917 | 55.35× | 0.70× | not checked; different work: exclusive+total vs inclusive scan | [JSON](s1-primitives/gpu-primitives.json) |
| take_i64 | 1M | 0.631 (0.802) | 8.125 | 7.431 | 1.573 | 2.50× | 0.19× | not checked; same logical take; PyArrow equality not checked by this benchmark | [JSON](s1-primitives/gpu-primitives.json) |
| take_i64 | 16M | 16.577 (17.284) | 277.595 | 278.386 | 83.161 | 5.02× | 0.30× | not checked; same logical take; PyArrow equality not checked by this benchmark | [JSON](s1-primitives/gpu-primitives.json) |
| take_i64 | 64M | 75.596 (76.920) | 1216.620 | 1208.812 | 395.371 | 5.23× | 0.32× | not checked; same logical take; PyArrow equality not checked by this benchmark | [JSON](s1-primitives/gpu-primitives.json) |
| take_i64_nulls | 1M | 0.779 (1.303) | 12.213 | 12.238 | 7.384 | 9.48× | 0.60× | not checked; same logical take; PyArrow equality not checked by this benchmark | [JSON](s1-primitives/gpu-primitives.json) |
| take_i64_nulls | 16M | 13.870 (14.717) | 352.527 | 353.275 | 229.089 | 16.52× | 0.65× | not checked; same logical take; PyArrow equality not checked by this benchmark | [JSON](s1-primitives/gpu-primitives.json) |
| take_i64_nulls | 64M | 68.363 (69.819) | 1643.967 | 1651.866 | 997.553 | 14.59× | 0.61× | not checked; same logical take; PyArrow equality not checked by this benchmark | [JSON](s1-primitives/gpu-primitives.json) |
| sort_k32_positions | 1M | 1.238 (2.082) | 29.828 | 29.884 | 87.564 | 70.74× | 2.94× | not checked; different outputs: sorted keys+positions vs positions | [JSON](s1-primitives/gpu-primitives.json) |
| sort_k32_positions | 16M | 83.108 (85.624) | 480.011 | 479.526 | 2029.498 | 24.42× | 4.23× | not checked; different outputs: sorted keys+positions vs positions | [JSON](s1-primitives/gpu-primitives.json) |
| sort_k32_positions | 64M | 383.460 (385.178) | 1916.858 | 1916.040 | 9819.653 | 25.61× | 5.12× | not checked; different outputs: sorted keys+positions vs positions | [JSON](s1-primitives/gpu-primitives.json) |
| sort_k64_positions | 1M | 1.771 (2.312) | 39.767 | 39.660 | 92.923 | 52.46× | 2.34× | not checked; different outputs: sorted keys+positions vs positions | [JSON](s1-primitives/gpu-primitives.json) |
| sort_k64_positions | 16M | 199.219 (205.278) | 720.402 | 698.268 | 2183.058 | 10.96× | 3.03× | not checked; different outputs: sorted keys+positions vs positions | [JSON](s1-primitives/gpu-primitives.json) |
| sort_k64_positions | 64M | 850.265 (861.269) | 3930.441 | 3857.088 | 10382.167 | 12.21× | 2.64× | not checked; different outputs: sorted keys+positions vs positions | [JSON](s1-primitives/gpu-primitives.json) |
| invert_u64 | 1M | 0.761 (0.852) | 3.414 | 3.445 | 3.294 | 4.33× | 0.96× | not checked; logical inversion; uint64 native vs int64 PyArrow | [JSON](s1-primitives/gpu-primitives.json) |
| invert_u64 | 16M | 17.550 (18.087) | 88.523 | 86.316 | 134.506 | 7.66× | 1.52× | not checked; logical inversion; uint64 native vs int64 PyArrow | [JSON](s1-primitives/gpu-primitives.json) |
| invert_u64 | 64M | 82.120 (83.391) | 505.395 | 500.594 | 631.756 | 7.69× | 1.25× | not checked; logical inversion; uint64 native vs int64 PyArrow | [JSON](s1-primitives/gpu-primitives.json) |


## Pandas end-to-end controls

These compare pandas on Arrow or nullable dtypes; the reference is not a direct PyArrow API call.

| Backend | Case | Rows | Pandas ms | Resident CPU ms | Resident GPU ms | Full GPU ms | Pandas/resident GPU | Pandas/full GPU | Equal | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arrow | take | 1000000 | 8.089 | 6.409 | 1.963 | 47.775 | 4.12× | 0.17× | True | [JSON](pandas-arrow-1000000.json) |
| arrow | filter | 1000000 | 6.548 | 5.473 | 1.332 | 60.544 | 4.92× | 0.11× | True | [JSON](pandas-arrow-1000000.json) |
| arrow | sort | 1000000 | 137.837 | 112.354 | 6.176 | 54.978 | 22.32× | 2.51× | True | [JSON](pandas-arrow-1000000.json) |
| arrow | take | 1024 | 0.079 | 0.013 | 0.766 | 3.701 | 0.10× | 0.02× | True | [JSON](pandas-arrow-1024.json) |
| arrow | filter | 1024 | 0.181 | 0.013 | 0.902 | 4.064 | 0.20× | 0.04× | True | [JSON](pandas-arrow-1024.json) |
| arrow | sort | 1024 | 0.423 | 0.135 | 4.187 | 7.764 | 0.10× | 0.05× | True | [JSON](pandas-arrow-1024.json) |
| nullable | take | 1000000 | 8.044 | 6.460 | 1.694 | 50.948 | 4.75× | 0.16× | True | [JSON](pandas-nullable-1000000.json) |
| nullable | filter | 1000000 | 5.604 | 5.508 | 1.358 | 65.477 | 4.13× | 0.09× | True | [JSON](pandas-nullable-1000000.json) |
| nullable | sort | 1000000 | 129.627 | 112.050 | 6.237 | 60.976 | 20.78× | 2.13× | True | [JSON](pandas-nullable-1000000.json) |
| nullable | take | 1024 | 0.093 | 0.013 | 0.784 | 3.779 | 0.12× | 0.02× | True | [JSON](pandas-nullable-1024.json) |
| nullable | filter | 1024 | 0.179 | 0.013 | 0.969 | 4.039 | 0.18× | 0.04× | True | [JSON](pandas-nullable-1024.json) |
| nullable | sort | 1024 | 0.365 | 0.133 | 3.970 | 8.504 | 0.09× | 0.04× | True | [JSON](pandas-nullable-1024.json) |


## CSR composition against metal-graph

| Graph | Size | Directed | Graph build+IN ms | CPU ms | GPU ms | GPU cache off ms | Graph/GPU | Graph/GPU cache off | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | 1M | True | 21.011 | 18.460 | 7.267 | 11.788 | 2.89× | 1.78× | [JSON](s1-csr/csr-build.json) |
| uniform | 1M | False | 27.072 | 30.797 | 7.937 | 15.101 | 3.41× | 1.79× | [JSON](s1-csr/csr-build.json) |
| skewed | 1M | True | 16.517 | 17.487 | 7.640 | 12.301 | 2.16× | 1.34× | [JSON](s1-csr/csr-build.json) |
| skewed | 1M | False | 23.763 | 27.917 | 9.086 | 15.476 | 2.62× | 1.54× | [JSON](s1-csr/csr-build.json) |
| uniform | 16M | True | 898.814 | 646.613 | 135.371 | 190.071 | 6.64× | 4.73× | [JSON](s1-csr/csr-build.json) |
| uniform | 16M | False | 1047.272 | 1056.501 | 200.903 | 287.907 | 5.21× | 3.64× | [JSON](s1-csr/csr-build.json) |
| skewed | 16M | True | 2126.646 | 482.075 | 106.227 | 158.115 | 20.02× | 13.45× | [JSON](s1-csr/csr-build.json) |
| skewed | 16M | False | 1060.916 | 901.555 | 151.145 | 237.942 | 7.02× | 4.46× | [JSON](s1-csr/csr-build.json) |
| uniform | 64M | True | 4041.726 | 3785.818 | 862.798 | 1059.297 | 4.68× | 3.82× | [JSON](s1-csr/csr-build.json) |
| uniform | 64M | False | 4859.686 | 5691.608 | 1000.250 | 1376.944 | 4.86× | 3.53× | [JSON](s1-csr/csr-build.json) |
| skewed | 64M | True | 8775.136 | 2727.706 | 628.142 | 827.374 | 13.97× | 10.61× | [JSON](s1-csr/csr-build.json) |
| skewed | 64M | False | 4911.346 | 4821.405 | 666.661 | 1025.409 | 7.37× | 4.79× | [JSON](s1-csr/csr-build.json) |


## Cold, idle and allocation controls

| Suite | Case | First GPU ms | Second GPU ms | Source |
| --- | --- | --- | --- | --- |
| columns | column_take_i64 | 14.946 | 1.958 | [JSON](s1-columns/gpu-columns.json) |
| columns | chunked_take_f64 | 12.625 | 1.371 | [JSON](s1-columns/gpu-columns.json) |
| columns | column_filter_i64 | 18.682 | 1.334 | [JSON](s1-columns/gpu-columns.json) |
| columns | chunked_filter_bool | 22.799 | 2.628 | [JSON](s1-columns/gpu-columns.json) |
| columns | chunked_combine_dictionary | 11.687 | 0.766 | [JSON](s1-columns/gpu-columns.json) |
| columns | table_take | 19.078 | 5.090 | [JSON](s1-columns/gpu-columns.json) |
| columns | table_filter | 27.433 | 3.893 | [JSON](s1-columns/gpu-columns.json) |
| columns | table_combine | 12.979 | 1.397 | [JSON](s1-columns/gpu-columns.json) |
| columns | column_sort_i64 | 20.006 | 3.725 | [JSON](s1-columns/gpu-columns.json) |
| columns | chunked_sort_f64_desc | 21.724 | 3.602 | [JSON](s1-columns/gpu-columns.json) |
| columns | chunked_sort_dictionary | 71.423 | 2.594 | [JSON](s1-columns/gpu-columns.json) |
| columns | table_sort_2key | 21.095 | 4.983 | [JSON](s1-columns/gpu-columns.json) |
| columns | chunked_invert_i64 | 12.764 | 0.855 | [JSON](s1-columns/gpu-columns.json) |
| primitives | scan_u64 | 11.364 | 0.733 | [JSON](s1-primitives/gpu-primitives.json) |
| primitives | take_i64 | 11.405 | 0.715 | [JSON](s1-primitives/gpu-primitives.json) |
| primitives | take_i64_nulls | 12.250 | 0.945 | [JSON](s1-primitives/gpu-primitives.json) |
| primitives | sort_k32_positions | 16.307 | 1.444 | [JSON](s1-primitives/gpu-primitives.json) |
| primitives | sort_k64_positions | 15.434 | 2.514 | [JSON](s1-primitives/gpu-primitives.json) |
| primitives | invert_u64 | 8.340 | 0.901 | [JSON](s1-primitives/gpu-primitives.json) |


| Primitive | Size | GPU after idle ms | Warm GPU ms |
| --- | --- | --- | --- |
| scan_u64 | 16M | 14.218, 8.971, 7.615 | 1.671 |
| take_i64 | 16M | 35.688, 32.924, 37.785 | 16.577 |
| take_i64_nulls | 16M | 29.101, 27.213, 28.193 | 13.870 |
| sort_k32_positions | 16M | 110.633, 102.884, 104.835 | 83.108 |
| sort_k64_positions | 16M | 224.253, 229.347, 228.184 | 199.219 |
| invert_u64 | 16M | 37.194, 30.514, 33.846 | 17.550 |


| Storage | MiB | Median ms | GB/s | Source |
| --- | --- | --- | --- | --- |
| metal, fresh | 128 | 9.010 | 14.9 | [JSON](s1-primitives/gpu-primitives.json) |
| metal, fresh | 512 | 37.930 | 14.2 | [JSON](s1-primitives/gpu-primitives.json) |
| metal, fresh | 1024 | 74.339 | 14.4 | [JSON](s1-primitives/gpu-primitives.json) |
| metal, reused | 128 | 1.474 | 91.0 | [JSON](s1-primitives/gpu-primitives.json) |
| metal, reused | 512 | 5.870 | 91.5 | [JSON](s1-primitives/gpu-primitives.json) |
| metal, reused | 1024 | 11.753 | 91.4 | [JSON](s1-primitives/gpu-primitives.json) |
| cpu | 128 | 1.456 | 92.2 | [JSON](s1-primitives/gpu-primitives.json) |
| cpu | 512 | 5.890 | 91.1 | [JSON](s1-primitives/gpu-primitives.json) |
| cpu | 1024 | 11.851 | 90.6 | [JSON](s1-primitives/gpu-primitives.json) |


## S0 incumbent workloads and profiles

[pandas3-replay/s0-applications.json](pandas3-replay/s0-applications.json): **pass**, contract counts `{'pass': 5}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1_REAL | 871 | pass | 6.002 | 7.163 |
| G1_REAL | 6554 | pass | 0.550 | 43.335 |
| GEO1_REAL | 871 | pass | 8.584 | 26.554 |


[pandas3-replay/s0-pandas-large.json](pandas3-replay/s0-pandas-large.json): **pass**, contract counts `{'pass': 6}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1 | 1000000 | pass | 371.269 | 376.721 |


[pandas3-replay/s0-pandas-medium.json](pandas3-replay/s0-pandas-medium.json): **pass**, contract counts `{'pass': 6}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1 | 100000 | pass | 45.025 | 47.704 |


[pandas3-replay/s0-pandas-smoke.json](pandas3-replay/s0-pandas-smoke.json): **pass**, contract counts `{'pass': 6}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1 | 257 | pass | 4.156 | 4.168 |


[s0-graph-cpu-large.json](s0-graph-cpu-large.json): **pass**, contract counts `{'pass': 9}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| G1 | 4194304 | pass | 87.378 | 98.123 |


[s0-large.json](s0-large.json): **fail**, contract counts `{'pass': 30, 'fail': 2}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1 | 1000000 | fail | n/a | n/a |
| G1 | 4194304 | pass | 92.219 | 102.388 |
| GEO1 | 1048576 | pass | 207.608 | 218.160 |
| P1_REAL | 871 | fail | n/a | n/a |
| G1_REAL | 6554 | pass | 0.637 | 0.703 |
| GEO1_REAL | 871 | pass | 7.957 | 9.616 |

- pandas/pandas.dtype_variants: **fail**; {"exception": "AssertionError", "message": "Attributes of DataFrame.iloc[:, 0] (column name=\"url\") are different\n\nAttribute \"dtype\" are different\n[left]:  StringDtype(storage=pyarrow, na_value=<NA>)\n[right]: StringDtype(storage=python, na_value=<NA>)"}
- pandas/pandas.metadata_roundtrip: **fail**; {"exception": "AssertionError", "message": "Attributes of DataFrame.iloc[:, 3] (column name=\"text\") are different\n\nAttribute \"dtype\" are different\n[left]:  StringDtype(storage=pyarrow, na_value=<NA>)\n[right]: StringDtype(storage=python, na_value=<NA>)"}

[s0-medium.json](s0-medium.json): **fail**, contract counts `{'pass': 30, 'fail': 2}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1 | 100000 | fail | n/a | n/a |
| G1 | 262144 | pass | 4.952 | 5.473 |
| GEO1 | 65536 | pass | 21.079 | 29.203 |
| P1_REAL | 871 | fail | n/a | n/a |
| G1_REAL | 6554 | pass | 0.405 | 0.641 |
| GEO1_REAL | 871 | pass | 8.264 | 8.461 |

- pandas/pandas.dtype_variants: **fail**; {"exception": "AssertionError", "message": "Attributes of DataFrame.iloc[:, 0] (column name=\"url\") are different\n\nAttribute \"dtype\" are different\n[left]:  StringDtype(storage=pyarrow, na_value=<NA>)\n[right]: StringDtype(storage=python, na_value=<NA>)"}
- pandas/pandas.metadata_roundtrip: **fail**; {"exception": "AssertionError", "message": "Attributes of DataFrame.iloc[:, 3] (column name=\"text\") are different\n\nAttribute \"dtype\" are different\n[left]:  StringDtype(storage=pyarrow, na_value=<NA>)\n[right]: StringDtype(storage=python, na_value=<NA>)"}

[s0-smoke.json](s0-smoke.json): **fail**, contract counts `{'pass': 30, 'fail': 2}`.

| Workload | Rows | Status | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| P1 | 257 | fail | n/a | n/a |
| G1 | 4096 | pass | 0.404 | 0.430 |
| GEO1 | 512 | pass | 4.594 | 16.903 |
| P1_REAL | 871 | fail | n/a | n/a |
| G1_REAL | 6554 | pass | 0.624 | 0.675 |
| GEO1_REAL | 871 | pass | 9.075 | 10.611 |

- pandas/pandas.dtype_variants: **fail**; {"exception": "AssertionError", "message": "Attributes of DataFrame.iloc[:, 0] (column name=\"url\") are different\n\nAttribute \"dtype\" are different\n[left]:  StringDtype(storage=pyarrow, na_value=<NA>)\n[right]: StringDtype(storage=python, na_value=<NA>)"}
- pandas/pandas.metadata_roundtrip: **fail**; {"exception": "AssertionError", "message": "Attributes of DataFrame.iloc[:, 3] (column name=\"text\") are different\n\nAttribute \"dtype\" are different\n[left]:  StringDtype(storage=pyarrow, na_value=<NA>)\n[right]: StringDtype(storage=python, na_value=<NA>)"}

| Profile source | Size | Suite | Status | Processes | Process median ms | Peak RSS GiB | Checksums consistent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [JSON](pandas3-replay/s0-profile-applications-large.json) | large | applications | pass | 3 | 1194.530 | 0.158 | True |
| [JSON](pandas3-replay/s0-profile-applications-medium.json) | medium | applications | pass | 3 | 1192.567 | 0.159 | True |
| [JSON](pandas3-replay/s0-profile-pandas-large.json) | large | pandas | pass | 3 | 8667.083 | 0.687 | True |
| [JSON](pandas3-replay/s0-profile-pandas-medium.json) | medium | pandas | pass | 3 | 1303.059 | 0.172 | True |
| [JSON](s0-profile-graph-cpu-medium.json) | medium | graph | pass | 3 | 899.787 | 0.128 | True |
| [JSON](s0-profile-large.json) | large | pandas | fail | 3 | 9090.907 | 0.859 | False |
| [JSON](s0-profile-large.json) | large | graph | pass | 3 | 1005.197 | 0.511 | True |
| [JSON](s0-profile-large.json) | large | geo | pass | 3 | 1228.977 | 0.547 | True |
| [JSON](s0-profile-large.json) | large | applications | fail | 3 | 1112.707 | 0.158 | False |
| [JSON](s0-profile-medium.json) | medium | pandas | fail | 3 | 1333.586 | 0.184 | False |
| [JSON](s0-profile-medium.json) | medium | graph | pass | 3 | 896.024 | 0.136 | True |
| [JSON](s0-profile-medium.json) | medium | geo | pass | 3 | 673.964 | 0.170 | True |
| [JSON](s0-profile-medium.json) | medium | applications | fail | 3 | 1127.328 | 0.157 | False |

- Profile `s0-profile-large.json`: **fail**; source identity unchanged: True; harness errors: [].
- Profile `s0-profile-medium.json`: **fail**; source identity unchanged: True; harness errors: [].

## Provenance

The companion comparison.json includes full environment/source records and every route's original samples. Original evidence files are linked below; their SHA-256 hashes are in comparison.json.

| Source | Hardware | OS / platform | Python | Packages | Reps | Warmups | Library SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [pandas-arrow-1000000.json](pandas-arrow-1000000.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5, pyarrow 23.0.0, pandas 2.3.3 | 20 | 2 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |
| [pandas-arrow-1024.json](pandas-arrow-1024.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5, pyarrow 23.0.0, pandas 2.3.3 | 20 | 2 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |
| [pandas-nullable-1000000.json](pandas-nullable-1000000.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5, pyarrow 23.0.0, pandas 2.3.3 | 20 | 2 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |
| [pandas-nullable-1024.json](pandas-nullable-1024.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5, pyarrow 23.0.0, pandas 2.3.3 | 20 | 2 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |
| [pandas3-replay/s0-applications.json](pandas3-replay/s0-applications.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [pandas3-replay/s0-pandas-large.json](pandas3-replay/s0-pandas-large.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [pandas3-replay/s0-pandas-medium.json](pandas3-replay/s0-pandas-medium.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [pandas3-replay/s0-pandas-smoke.json](pandas3-replay/s0-pandas-smoke.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [pandas3-replay/s0-profile-applications-large.json](pandas3-replay/s0-profile-applications-large.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [pandas3-replay/s0-profile-applications-medium.json](pandas3-replay/s0-profile-applications-medium.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [pandas3-replay/s0-profile-pandas-large.json](pandas3-replay/s0-profile-pandas-large.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [pandas3-replay/s0-profile-pandas-medium.json](pandas3-replay/s0-profile-pandas-medium.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 3.0.5, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [s0-graph-cpu-large.json](s0-graph-cpu-large.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [s0-large.json](s0-large.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [s0-medium.json](s0-medium.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [s0-profile-graph-cpu-medium.json](s0-profile-graph-cpu-medium.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [s0-profile-large.json](s0-profile-large.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [s0-profile-medium.json](s0-profile-medium.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | None | None | — |
| [s0-smoke.json](s0-smoke.json) | arm64 | ProductName:		macOS ProductVersion:		26.5.1 BuildVersion:		25F80 | 3.14.2 (main, Dec  5 2025, 16:49:16) [Clang 17.0.0 (clang-1700.4.4.1)] | numpy 2.3.5, pandas 2.3.3, pyarrow 23.0.0, mlx 0.32.4, geopandas 1.2.0, shapely 2.2.0, nanobind 3.1.0 | 3 | None | — |
| [s1-columns/gpu-columns.json](s1-columns/gpu-columns.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5, pyarrow 23.0.0 | 20 | 3 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |
| [s1-csr/csr-build.json](s1-csr/csr-build.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5 | 20 | 3 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |
| [s1-primitives/gpu-primitives.json](s1-primitives/gpu-primitives.json) | Apple M1 Ultra | 26.5.1 | 3.14.2 | numpy 2.3.5, pyarrow 23.0.0 | 20 | 3 | a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390 |


## Methodology and limits

- S1 ratios use warm resident wall-clock medians, including native output creation; input generation, imports/uploads and exports are excluded. They are not end-to-end PyArrow speedups.
- S1 native routes use the configured buffer cache; AUTO remains CPU. Native CPU routes are single-threaded reference implementations. PyArrow uses the recorded installed package and ambient settings.
- The standard S1 scripts use three native warmups and one PyArrow warmup, a fixed seed and fixed route order. Individual samples remain in source JSON. Counts of wins are descriptive, not significance tests.
- S1 p95 uses nearest-rank quantiles; pandas-example p95 uses NumPy linear interpolation. The comparison ratios consistently use medians.
- This is a measurement on the user's working machine. Background CPU activity may add contention/noise; consult the phase logs and aggregate process-load summary. Full process snapshots are retained locally. No isolation or idle-machine condition is assumed.
- S1 PyArrow/NumPy temporary result destruction occurs inside the timer; native result release occurs outside it.
- Raw scan is exclusive with an appended total; PyArrow cumulative_sum_checked is inclusive. Raw sorts return sorted keys plus positions; PyArrow returns positions only. Raw inversion uses unsigned native output versus a signed PyArrow baseline. These timings are labeled separately.
- Primitive scripts check native routes byte for byte but do not verify the PyArrow output in that benchmark. Column scripts check native equality and record pyarrow_agrees without asserting it; this summary audits that flag.
- Chunked dictionary sort has no baseline in the existing harness, which was written for PyArrow 20. An absent timing alone does not establish that the installed PyArrow version lacks the operation.
- Pandas examples compare pandas on the specified dtype backend, not direct PyArrow. Full GPU round trips include conversion/import/export and context lifecycle in a warmed process. Resident filtering excludes CPU predicate construction; pandas/full round trips include it.
- CSR compares a composition against metal-graph, not PyArrow. metal-graph also creates dangling lists, degree-bin worklists and huge-row tiles absent from the composition. CSR build-plus-IN numbers below are sums of separate medians, matching the existing report, not medians of paired sums.
- S0 workloads are incumbent pandas/graph/geospatial pipelines and interoperability contracts, not S1 Metal Arrow versus PyArrow comparisons. Fresh-process profile times include import/setup/checking. RSS observations and native allocation accounting have different scopes.
- Successful output files imply the producer's pre-timing native equality checks completed; this summary does not rerun those computations. Missing reports or failed commands remain explicit. Historical results outside the selected directory are never included.
