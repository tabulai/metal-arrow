# Dense membership batching: the 1M restoration target remains unmet

The direct-stream plus native-batch prototype improves most complete semi/anti calls, but it **does not qualify as a fix for the current-Polars 1M unique-key regression**. None of the four prespecified restoration cells passes both requirements. All 16 duplicate-preservation guards pass. The prototype and its evidence are retained for reproduction; the delivered default runtime is restored to the prior PR28-equivalent implementation in `82e0b8b729214266a33cf3c1491784e3ed7006d2`, rather than promoting this failed qualification.

On Polars 1.44.2, unique-1M repeats remain about **3.000–3.080 ms**, versus exact PR27’s **2.090–2.454 ms**. Only confirmation anti achieves the required 10% gain over PR28, and none meets the PR27 restoration allowance. This conclusion uses the unchanged full-precision gate, not a retrospective throughput criterion.

Across the 32 primary/confirmation cells, the candidate improves **27 first-use, 31 repeat and 29 first-plus-repeat medians** against PR28. Repeats win 123/144 matched pairs. All 16 main 1M first-use calls still lose to stock Polars, including startup/imports; all 16 main 16M first-use medians beat stock. Main repeat medians beat stock in all 32 cells, with 141/144 matched wins. These positive comparisons do not erase the failed original-restoration requirement.

Regressions remain visible: current-Polars primary 16M duplicate semi repeats increase **18.401→18.906 ms** versus PR28, although this is within the frozen preservation allowance. Five of the 16 main 16M first-use medians and three corresponding first-plus-repeat medians regress. Sparse controls lose three of four repeat medians to PR28; current-Polars sparse semi/anti are **7.207/7.278 ms** versus **6.829/6.992 ms**. Complete paired results and all controls appear below.

The separate quiet steady diagnostic shows useful but differently scoped gains: all eight 1M medians improve **1.062–1.266×** with 24/24 matched wins; seven of eight 16M medians improve, with 14/16 wins and a total range of **0.958–1.085×**. Current-Polars 16M duplicate semi loses in that sequence. Neither PR28 nor the candidate experiences a collection inside those timed batches; the six observed collections are all in current-Polars PR27 anchors. This is evidence about the measured warm sequence, not proof of full GC amortization or a substitute for the failed first/repeat target.

The intended dense path is verified: **one command buffer and two GPU dispatches**, versus PR28’s two command buffers and two dispatches, with identical logical key-copy bytes. Host Polars filtering still materializes the result. Sparse speculation adds a discarded probe dispatch. No automatic routing policy, startup-algorithm change or global GC modification is introduced by the prototype.

## Prespecified restoration checks

All times are repeat medians in milliseconds. The PR28 limit requires at least 10% improvement; the PR27 limit permits at most the larger of 10% or 0.15 ms regression. Both conditions must hold in each current-Polars unique 1M cell.

| Fixture | Mode | PR28 ms | PR27 ms | Candidate ms | PR28 limit ms | PR27 limit ms | Both checks | Wins PR28 | Wins PR27 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | semi | 3.258 | 2.333 | 3.080 | 2.932 | 2.567 | FAIL | 3/6 | 0/6 |
| primary-1m-unique | anti | 3.252 | 2.454 | 3.040 | 2.927 | 2.700 | FAIL | 6/6 | 0/6 |
| confirmation-1m-unique | semi | 3.289 | 2.090 | 3.067 | 2.960 | 2.299 | FAIL | 3/3 | 0/3 |
| confirmation-1m-unique | anti | 3.561 | 2.405 | 3.000 | 3.204 | 2.646 | FAIL | 3/3 | 0/3 |

The 16 duplicate guards use the same complete repeat medians shown below and allow at most `max(5%, 0.20 ms)` above PR28. The linked evaluation preserves each full-precision limit and pass/fail result.

## Complete ordered first/repeat comparisons

First use includes public startup, imports and complete materialization. Repeats import keys and rebuild membership on the same ordinary frames. Ratios above 1 favor the candidate. Wins pair matching blocks; differences are candidate minus comparator, so negative values favor the candidate. Rounding is for display only.

### Primary (6 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR28 ms | Candidate ms | × stock | × PR28 | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | first | 6.169 | 16.818 | 16.147 | 0.38 | 1.04 | 0/6 | 5/6 | 9.831 | -0.735 |
| primary-1m-unique | 1.3.0 | semi | repeat | 5.367 | 1.912 | 1.727 | 3.11 | 1.11 | 6/6 | 5/6 | -3.609 | -0.171 |
| primary-1m-unique | 1.3.0 | anti | first | 6.186 | 16.639 | 16.213 | 0.38 | 1.03 | 0/6 | 6/6 | 10.053 | -0.481 |
| primary-1m-unique | 1.3.0 | anti | repeat | 5.290 | 1.948 | 1.726 | 3.07 | 1.13 | 6/6 | 6/6 | -3.703 | -0.361 |
| primary-1m-unique | 1.44.2 | semi | first | 4.798 | 17.159 | 16.490 | 0.29 | 1.04 | 0/6 | 4/6 | 11.772 | -0.410 |
| primary-1m-unique | 1.44.2 | semi | repeat | 3.483 | 3.258 | 3.080 | 1.13 | 1.06 | 5/6 | 3/6 | -0.379 | -0.138 |
| primary-1m-unique | 1.44.2 | anti | first | 4.836 | 17.334 | 16.699 | 0.29 | 1.04 | 0/6 | 5/6 | 11.905 | -0.589 |
| primary-1m-unique | 1.44.2 | anti | repeat | 3.368 | 3.252 | 3.040 | 1.11 | 1.07 | 6/6 | 6/6 | -0.362 | -0.246 |
| primary-16m-unique | 1.3.0 | semi | first | 96.382 | 39.304 | 38.274 | 2.52 | 1.03 | 6/6 | 4/6 | -58.141 | -1.850 |
| primary-16m-unique | 1.3.0 | semi | repeat | 87.550 | 19.331 | 17.200 | 5.09 | 1.12 | 6/6 | 6/6 | -70.275 | -2.264 |
| primary-16m-unique | 1.3.0 | anti | first | 91.146 | 38.583 | 37.816 | 2.41 | 1.02 | 6/6 | 5/6 | -53.331 | -1.364 |
| primary-16m-unique | 1.3.0 | anti | repeat | 88.627 | 19.056 | 17.669 | 5.02 | 1.08 | 6/6 | 4/6 | -70.697 | -1.595 |
| primary-16m-unique | 1.44.2 | semi | first | 67.924 | 39.564 | 38.288 | 1.77 | 1.03 | 6/6 | 4/6 | -28.875 | -0.394 |
| primary-16m-unique | 1.44.2 | semi | repeat | 60.918 | 20.604 | 18.675 | 3.26 | 1.10 | 6/6 | 4/6 | -41.818 | -2.130 |
| primary-16m-unique | 1.44.2 | anti | first | 66.725 | 40.373 | 36.769 | 1.81 | 1.10 | 6/6 | 6/6 | -28.237 | -2.342 |
| primary-16m-unique | 1.44.2 | anti | repeat | 61.776 | 20.874 | 17.340 | 3.56 | 1.20 | 6/6 | 5/6 | -42.779 | -3.276 |
| primary-1m-d4 | 1.3.0 | semi | first | 5.809 | 16.941 | 16.084 | 0.36 | 1.05 | 0/6 | 5/6 | 10.275 | -0.841 |
| primary-1m-d4 | 1.3.0 | semi | repeat | 5.259 | 1.888 | 1.736 | 3.03 | 1.09 | 6/6 | 4/6 | -3.526 | -0.148 |
| primary-1m-d4 | 1.3.0 | anti | first | 5.961 | 16.607 | 16.173 | 0.37 | 1.03 | 0/6 | 6/6 | 10.212 | -0.473 |
| primary-1m-d4 | 1.3.0 | anti | repeat | 5.164 | 1.892 | 1.682 | 3.07 | 1.13 | 6/6 | 6/6 | -3.414 | -0.240 |
| primary-1m-d4 | 1.44.2 | semi | first | 4.544 | 17.258 | 16.174 | 0.28 | 1.07 | 0/6 | 6/6 | 11.678 | -0.992 |
| primary-1m-d4 | 1.44.2 | semi | repeat | 3.259 | 3.172 | 3.033 | 1.07 | 1.05 | 4/6 | 4/6 | -0.163 | -0.120 |
| primary-1m-d4 | 1.44.2 | anti | first | 4.632 | 17.198 | 16.465 | 0.28 | 1.04 | 0/6 | 6/6 | 11.754 | -0.793 |
| primary-1m-d4 | 1.44.2 | anti | repeat | 3.200 | 3.478 | 3.041 | 1.05 | 1.14 | 6/6 | 5/6 | -0.200 | -0.422 |
| primary-16m-d4 | 1.3.0 | semi | first | 84.757 | 42.173 | 41.825 | 2.03 | 1.01 | 6/6 | 4/6 | -44.109 | -0.963 |
| primary-16m-d4 | 1.3.0 | semi | repeat | 76.357 | 19.248 | 17.456 | 4.37 | 1.10 | 6/6 | 5/6 | -58.498 | -1.876 |
| primary-16m-d4 | 1.3.0 | anti | first | 84.696 | 40.481 | 40.011 | 2.12 | 1.01 | 6/6 | 4/6 | -44.111 | -1.783 |
| primary-16m-d4 | 1.3.0 | anti | repeat | 76.362 | 20.236 | 17.349 | 4.40 | 1.17 | 6/6 | 6/6 | -58.322 | -2.887 |
| primary-16m-d4 | 1.44.2 | semi | first | 54.870 | 39.526 | 38.550 | 1.42 | 1.03 | 6/6 | 3/6 | -15.736 | 0.074 |
| primary-16m-d4 | 1.44.2 | semi | repeat | 45.221 | 18.401 | 18.906 | 2.39 | 0.97 | 6/6 | 3/6 | -27.019 | -0.157 |
| primary-16m-d4 | 1.44.2 | anti | first | 53.299 | 38.453 | 42.891 | 1.24 | 0.90 | 6/6 | 2/6 | -12.798 | 0.775 |
| primary-16m-d4 | 1.44.2 | anti | repeat | 48.003 | 21.804 | 18.935 | 2.54 | 1.15 | 6/6 | 6/6 | -28.793 | -3.193 |

### Confirmation (3 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR28 ms | Candidate ms | × stock | × PR28 | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation-1m-unique | 1.3.0 | semi | first | 6.012 | 17.079 | 15.984 | 0.38 | 1.07 | 0/3 | 3/3 | 9.745 | -0.927 |
| confirmation-1m-unique | 1.3.0 | semi | repeat | 5.473 | 1.924 | 1.760 | 3.11 | 1.09 | 3/3 | 3/3 | -3.713 | -0.148 |
| confirmation-1m-unique | 1.3.0 | anti | first | 6.472 | 16.614 | 16.394 | 0.39 | 1.01 | 0/3 | 2/3 | 9.996 | -0.146 |
| confirmation-1m-unique | 1.3.0 | anti | repeat | 5.618 | 2.005 | 1.796 | 3.13 | 1.12 | 3/3 | 3/3 | -3.786 | -0.209 |
| confirmation-1m-unique | 1.44.2 | semi | first | 4.694 | 16.971 | 16.503 | 0.28 | 1.03 | 0/3 | 3/3 | 11.668 | -0.467 |
| confirmation-1m-unique | 1.44.2 | semi | repeat | 3.462 | 3.289 | 3.067 | 1.13 | 1.07 | 3/3 | 3/3 | -0.387 | -0.297 |
| confirmation-1m-unique | 1.44.2 | anti | first | 4.836 | 16.806 | 16.552 | 0.29 | 1.02 | 0/3 | 2/3 | 11.720 | -0.254 |
| confirmation-1m-unique | 1.44.2 | anti | repeat | 3.529 | 3.561 | 3.000 | 1.18 | 1.19 | 3/3 | 3/3 | -0.589 | -0.462 |
| confirmation-16m-unique | 1.3.0 | semi | first | 100.607 | 37.727 | 38.449 | 2.62 | 0.98 | 3/3 | 1/3 | -60.844 | 0.244 |
| confirmation-16m-unique | 1.3.0 | semi | repeat | 90.339 | 17.277 | 16.399 | 5.51 | 1.05 | 3/3 | 2/3 | -73.941 | -0.879 |
| confirmation-16m-unique | 1.3.0 | anti | first | 91.889 | 38.525 | 40.373 | 2.28 | 0.95 | 3/3 | 1/3 | -53.975 | 1.492 |
| confirmation-16m-unique | 1.3.0 | anti | repeat | 85.529 | 18.983 | 17.451 | 4.90 | 1.09 | 3/3 | 3/3 | -66.571 | -1.347 |
| confirmation-16m-unique | 1.44.2 | semi | first | 66.737 | 40.303 | 36.461 | 1.83 | 1.11 | 3/3 | 2/3 | -28.913 | -3.318 |
| confirmation-16m-unique | 1.44.2 | semi | repeat | 59.026 | 19.705 | 17.833 | 3.31 | 1.10 | 3/3 | 3/3 | -41.572 | -1.872 |
| confirmation-16m-unique | 1.44.2 | anti | first | 70.609 | 39.220 | 40.039 | 1.76 | 0.98 | 3/3 | 1/3 | -33.234 | 2.672 |
| confirmation-16m-unique | 1.44.2 | anti | repeat | 61.493 | 21.828 | 20.223 | 3.04 | 1.08 | 3/3 | 2/3 | -43.310 | -1.605 |
| confirmation-1m-d4 | 1.3.0 | semi | first | 5.885 | 16.748 | 15.868 | 0.37 | 1.06 | 0/3 | 3/3 | 10.029 | -0.880 |
| confirmation-1m-d4 | 1.3.0 | semi | repeat | 5.197 | 1.960 | 1.710 | 3.04 | 1.15 | 3/3 | 2/3 | -3.487 | -0.230 |
| confirmation-1m-d4 | 1.3.0 | anti | first | 5.800 | 16.497 | 16.164 | 0.36 | 1.02 | 0/3 | 3/3 | 10.418 | -0.406 |
| confirmation-1m-d4 | 1.3.0 | anti | repeat | 4.970 | 1.900 | 1.655 | 3.00 | 1.15 | 3/3 | 3/3 | -3.479 | -0.245 |
| confirmation-1m-d4 | 1.44.2 | semi | first | 4.365 | 16.887 | 16.470 | 0.27 | 1.03 | 0/3 | 3/3 | 12.104 | -0.419 |
| confirmation-1m-d4 | 1.44.2 | semi | repeat | 3.194 | 3.179 | 3.083 | 1.04 | 1.03 | 3/3 | 3/3 | -0.201 | -0.096 |
| confirmation-1m-d4 | 1.44.2 | anti | first | 4.609 | 17.144 | 16.084 | 0.29 | 1.07 | 0/3 | 3/3 | 11.570 | -0.996 |
| confirmation-1m-d4 | 1.44.2 | anti | repeat | 3.383 | 3.621 | 3.107 | 1.09 | 1.17 | 3/3 | 3/3 | -0.276 | -0.535 |
| confirmation-16m-d4 | 1.3.0 | semi | first | 82.042 | 37.914 | 37.758 | 2.17 | 1.00 | 3/3 | 2/3 | -45.841 | -1.713 |
| confirmation-16m-d4 | 1.3.0 | semi | repeat | 74.549 | 20.771 | 16.309 | 4.57 | 1.27 | 3/3 | 3/3 | -57.503 | -2.166 |
| confirmation-16m-d4 | 1.3.0 | anti | first | 77.840 | 41.242 | 41.011 | 1.90 | 1.01 | 3/3 | 1/3 | -37.129 | 1.037 |
| confirmation-16m-d4 | 1.3.0 | anti | repeat | 76.667 | 19.471 | 18.033 | 4.25 | 1.08 | 3/3 | 3/3 | -59.421 | -1.422 |
| confirmation-16m-d4 | 1.44.2 | semi | first | 54.785 | 38.927 | 42.474 | 1.29 | 0.92 | 3/3 | 0/3 | -11.798 | 4.813 |
| confirmation-16m-d4 | 1.44.2 | semi | repeat | 47.340 | 20.929 | 18.938 | 2.50 | 1.11 | 3/3 | 3/3 | -28.270 | -3.207 |
| confirmation-16m-d4 | 1.44.2 | anti | first | 54.507 | 44.158 | 40.255 | 1.35 | 1.10 | 3/3 | 2/3 | -13.796 | -3.903 |
| confirmation-16m-d4 | 1.44.2 | anti | repeat | 47.102 | 21.210 | 19.420 | 2.43 | 1.09 | 3/3 | 3/3 | -26.456 | -2.642 |

### Control (3 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR28 ms | Candidate ms | × stock | × PR28 | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| null-equal-1m-d4 | 1.3.0 | semi | first | 6.111 | 17.380 | 15.882 | 0.38 | 1.09 | 0/3 | 3/3 | 9.977 | -1.630 |
| null-equal-1m-d4 | 1.3.0 | semi | repeat | 5.277 | 2.052 | 1.736 | 3.04 | 1.18 | 3/3 | 3/3 | -3.541 | -0.285 |
| null-equal-1m-d4 | 1.3.0 | anti | first | 5.800 | 16.217 | 16.173 | 0.36 | 1.00 | 0/3 | 2/3 | 10.258 | -0.015 |
| null-equal-1m-d4 | 1.3.0 | anti | repeat | 4.956 | 2.048 | 1.677 | 2.96 | 1.22 | 3/3 | 3/3 | -3.265 | -0.698 |
| null-equal-1m-d4 | 1.44.2 | semi | first | 4.607 | 16.967 | 16.345 | 0.28 | 1.04 | 0/3 | 2/3 | 11.738 | -0.376 |
| null-equal-1m-d4 | 1.44.2 | semi | repeat | 3.159 | 3.245 | 3.123 | 1.01 | 1.04 | 2/3 | 2/3 | -0.017 | -0.123 |
| null-equal-1m-d4 | 1.44.2 | anti | first | 4.590 | 17.267 | 16.631 | 0.28 | 1.04 | 0/3 | 3/3 | 12.016 | -0.504 |
| null-equal-1m-d4 | 1.44.2 | anti | repeat | 3.386 | 3.199 | 3.045 | 1.11 | 1.05 | 2/3 | 2/3 | -0.286 | -0.297 |
| null-equal-16m-d4 | 1.3.0 | semi | first | 79.699 | 39.719 | 39.070 | 2.04 | 1.02 | 3/3 | 2/3 | -40.876 | -0.649 |
| null-equal-16m-d4 | 1.3.0 | semi | repeat | 74.350 | 19.385 | 17.445 | 4.26 | 1.11 | 3/3 | 3/3 | -56.904 | -2.082 |
| null-equal-16m-d4 | 1.3.0 | anti | first | 80.234 | 43.283 | 42.871 | 1.87 | 1.01 | 3/3 | 2/3 | -38.301 | -0.412 |
| null-equal-16m-d4 | 1.3.0 | anti | repeat | 75.800 | 19.440 | 16.239 | 4.67 | 1.20 | 3/3 | 3/3 | -60.736 | -3.794 |
| null-equal-16m-d4 | 1.44.2 | semi | first | 51.990 | 40.979 | 41.721 | 1.25 | 0.98 | 3/3 | 2/3 | -14.285 | -0.329 |
| null-equal-16m-d4 | 1.44.2 | semi | repeat | 47.891 | 21.164 | 18.363 | 2.61 | 1.15 | 3/3 | 2/3 | -29.367 | -2.800 |
| null-equal-16m-d4 | 1.44.2 | anti | first | 52.861 | 42.310 | 36.869 | 1.43 | 1.15 | 3/3 | 3/3 | -17.740 | -6.366 |
| null-equal-16m-d4 | 1.44.2 | anti | repeat | 45.604 | 21.228 | 18.971 | 2.40 | 1.12 | 3/3 | 3/3 | -29.102 | -2.643 |
| dense-d16 | 1.3.0 | semi | first | 5.819 | 16.911 | 16.488 | 0.35 | 1.03 | 0/3 | 2/3 | 10.692 | -0.558 |
| dense-d16 | 1.3.0 | semi | repeat | 5.024 | 1.965 | 1.759 | 2.86 | 1.12 | 3/3 | 2/3 | -3.204 | -0.310 |
| dense-d16 | 1.3.0 | anti | first | 5.953 | 16.930 | 16.595 | 0.36 | 1.02 | 0/3 | 2/3 | 10.848 | -0.086 |
| dense-d16 | 1.3.0 | anti | repeat | 4.988 | 2.272 | 1.909 | 2.61 | 1.19 | 3/3 | 3/3 | -3.175 | -0.505 |
| dense-d16 | 1.44.2 | semi | first | 4.352 | 17.181 | 16.514 | 0.26 | 1.04 | 0/3 | 2/3 | 12.153 | -0.514 |
| dense-d16 | 1.44.2 | semi | repeat | 3.209 | 3.317 | 2.932 | 1.09 | 1.13 | 3/3 | 3/3 | -0.237 | -0.185 |
| dense-d16 | 1.44.2 | anti | first | 4.416 | 17.554 | 16.584 | 0.27 | 1.06 | 0/3 | 2/3 | 12.059 | -0.956 |
| dense-d16 | 1.44.2 | anti | repeat | 3.279 | 3.227 | 2.908 | 1.13 | 1.11 | 3/3 | 3/3 | -0.413 | -0.319 |
| sparse-d4 | 1.3.0 | semi | first | 6.020 | 29.327 | 28.263 | 0.21 | 1.04 | 0/3 | 2/3 | 22.243 | -0.618 |
| sparse-d4 | 1.3.0 | semi | repeat | 5.337 | 5.946 | 5.723 | 0.93 | 1.04 | 0/3 | 2/3 | 0.386 | -0.345 |
| sparse-d4 | 1.3.0 | anti | first | 6.224 | 29.313 | 29.313 | 0.21 | 1.00 | 0/3 | 1/3 | 22.976 | 0.281 |
| sparse-d4 | 1.3.0 | anti | repeat | 5.342 | 5.556 | 5.621 | 0.95 | 0.99 | 0/3 | 1/3 | 0.194 | 0.283 |
| sparse-d4 | 1.44.2 | semi | first | 4.512 | 28.880 | 28.903 | 0.16 | 1.00 | 0/3 | 1/3 | 24.561 | 0.584 |
| sparse-d4 | 1.44.2 | semi | repeat | 3.332 | 6.829 | 7.207 | 0.46 | 0.95 | 0/3 | 1/3 | 3.875 | 0.043 |
| sparse-d4 | 1.44.2 | anti | first | 4.396 | 29.064 | 29.498 | 0.15 | 0.99 | 0/3 | 1/3 | 24.590 | 0.230 |
| sparse-d4 | 1.44.2 | anti | repeat | 3.476 | 6.992 | 7.278 | 0.48 | 0.96 | 0/3 | 1/3 | 3.802 | 0.348 |

## Exact PR27 unique 1M restoration anchor

This secondary comparison uses exact PR27 source and its separate native build. Its successful unique-right lookup is charged in full; there is no duplicate fallback in these rows. The principal user comparisons remain PR28 and stock.

| Fixture | Polars | Mode | Call | PR27 ms | Candidate ms | × PR27 | Wins PR27 | Δ PR27 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | first | 25.485 | 16.147 | 1.58 | 6/6 | -9.398 |
| primary-1m-unique | 1.3.0 | semi | repeat | 2.311 | 1.727 | 1.34 | 6/6 | -0.584 |
| primary-1m-unique | 1.3.0 | anti | first | 25.170 | 16.213 | 1.55 | 6/6 | -8.698 |
| primary-1m-unique | 1.3.0 | anti | repeat | 2.283 | 1.726 | 1.32 | 5/6 | -0.475 |
| primary-1m-unique | 1.44.2 | semi | first | 24.940 | 16.490 | 1.51 | 6/6 | -8.332 |
| primary-1m-unique | 1.44.2 | semi | repeat | 2.333 | 3.080 | 0.76 | 0/6 | 0.688 |
| primary-1m-unique | 1.44.2 | anti | first | 24.901 | 16.699 | 1.49 | 6/6 | -8.039 |
| primary-1m-unique | 1.44.2 | anti | repeat | 2.454 | 3.040 | 0.81 | 0/6 | 0.575 |
| confirmation-1m-unique | 1.3.0 | semi | first | 25.084 | 15.984 | 1.57 | 3/3 | -8.876 |
| confirmation-1m-unique | 1.3.0 | semi | repeat | 2.445 | 1.760 | 1.39 | 3/3 | -0.685 |
| confirmation-1m-unique | 1.3.0 | anti | first | 25.035 | 16.394 | 1.53 | 3/3 | -8.982 |
| confirmation-1m-unique | 1.3.0 | anti | repeat | 2.338 | 1.796 | 1.30 | 3/3 | -0.542 |
| confirmation-1m-unique | 1.44.2 | semi | first | 25.332 | 16.503 | 1.53 | 3/3 | -8.829 |
| confirmation-1m-unique | 1.44.2 | semi | repeat | 2.090 | 3.067 | 0.68 | 0/3 | 0.825 |
| confirmation-1m-unique | 1.44.2 | anti | first | 25.023 | 16.552 | 1.51 | 3/3 | -8.467 |
| confirmation-1m-unique | 1.44.2 | anti | repeat | 2.405 | 3.000 | 0.80 | 0/3 | 0.526 |

## First-plus-repeat timed-call totals

Each number is the median of each process’s first call plus its repeat. It excludes the intervening counters, memory inspection, validation and result-release gap; it is not a whole-process or GC-amortized total. This descriptive check reveals shifts between the two call clocks and does not alter qualification.

| Fixture | Polars | Mode | Stock sum ms | PR28 sum ms | Candidate sum ms | PR27 anchor sum ms | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | 11.674 | 18.776 | 17.883 | 27.713 | 0/6 | 6/6 | 6.259 | -0.921 |
| primary-1m-unique | 1.3.0 | anti | 11.637 | 18.767 | 17.860 | 27.294 | 0/6 | 6/6 | 6.178 | -0.884 |
| primary-1m-unique | 1.44.2 | semi | 8.310 | 20.367 | 19.542 | 27.372 | 0/6 | 4/6 | 11.433 | -0.790 |
| primary-1m-unique | 1.44.2 | anti | 8.257 | 20.680 | 19.628 | 27.363 | 0/6 | 5/6 | 11.541 | -0.860 |
| primary-16m-unique | 1.3.0 | semi | 182.089 | 58.279 | 56.446 | — | 6/6 | 5/6 | -126.337 | -5.143 |
| primary-16m-unique | 1.3.0 | anti | 177.291 | 57.459 | 55.485 | — | 6/6 | 5/6 | -119.298 | -2.515 |
| primary-16m-unique | 1.44.2 | semi | 130.226 | 61.208 | 57.170 | — | 6/6 | 5/6 | -72.379 | -3.914 |
| primary-16m-unique | 1.44.2 | anti | 130.503 | 61.559 | 53.950 | — | 6/6 | 6/6 | -73.209 | -4.865 |
| primary-1m-d4 | 1.3.0 | semi | 10.960 | 18.768 | 17.878 | — | 0/6 | 5/6 | 6.744 | -0.980 |
| primary-1m-d4 | 1.3.0 | anti | 11.085 | 18.495 | 17.879 | — | 0/6 | 6/6 | 6.732 | -0.630 |
| primary-1m-d4 | 1.44.2 | semi | 7.768 | 20.450 | 19.170 | — | 0/6 | 6/6 | 11.430 | -0.958 |
| primary-1m-d4 | 1.44.2 | anti | 7.830 | 20.613 | 19.400 | — | 0/6 | 6/6 | 11.543 | -0.942 |
| primary-16m-d4 | 1.3.0 | semi | 160.303 | 61.874 | 59.393 | — | 6/6 | 4/6 | -102.102 | -3.034 |
| primary-16m-d4 | 1.3.0 | anti | 163.385 | 61.414 | 57.604 | — | 6/6 | 4/6 | -106.749 | -3.810 |
| primary-16m-d4 | 1.44.2 | semi | 101.335 | 58.269 | 57.456 | — | 6/6 | 3/6 | -44.594 | -0.173 |
| primary-16m-d4 | 1.44.2 | anti | 101.846 | 60.955 | 61.826 | — | 6/6 | 4/6 | -40.330 | -1.947 |
| confirmation-1m-unique | 1.3.0 | semi | 11.458 | 18.879 | 17.744 | 27.061 | 0/3 | 3/3 | 6.271 | -1.091 |
| confirmation-1m-unique | 1.3.0 | anti | 12.027 | 19.015 | 18.237 | 27.372 | 0/3 | 3/3 | 6.210 | -0.743 |
| confirmation-1m-unique | 1.44.2 | semi | 8.156 | 20.111 | 19.224 | 27.582 | 0/3 | 3/3 | 11.290 | -1.063 |
| confirmation-1m-unique | 1.44.2 | anti | 8.365 | 20.366 | 19.487 | 27.429 | 0/3 | 3/3 | 11.122 | -0.815 |
| confirmation-16m-unique | 1.3.0 | semi | 187.605 | 55.004 | 54.794 | — | 3/3 | 2/3 | -130.921 | -0.635 |
| confirmation-16m-unique | 1.3.0 | anti | 177.827 | 57.323 | 57.431 | — | 3/3 | 1/3 | -120.397 | 0.593 |
| confirmation-16m-unique | 1.44.2 | semi | 127.033 | 59.669 | 54.294 | — | 3/3 | 2/3 | -70.485 | -5.190 |
| confirmation-16m-unique | 1.44.2 | anti | 132.102 | 61.048 | 60.925 | — | 3/3 | 1/3 | -74.587 | 1.067 |
| confirmation-1m-d4 | 1.3.0 | semi | 11.037 | 18.777 | 17.578 | — | 0/3 | 3/3 | 6.542 | -0.727 |
| confirmation-1m-d4 | 1.3.0 | anti | 10.786 | 18.525 | 17.648 | — | 0/3 | 3/3 | 6.898 | -1.091 |
| confirmation-1m-d4 | 1.44.2 | semi | 7.587 | 20.063 | 19.465 | — | 0/3 | 3/3 | 11.874 | -0.602 |
| confirmation-1m-d4 | 1.44.2 | anti | 8.059 | 20.774 | 19.200 | — | 0/3 | 3/3 | 11.206 | -1.509 |
| confirmation-16m-d4 | 1.3.0 | semi | 156.993 | 59.520 | 54.949 | — | 3/3 | 2/3 | -103.344 | -7.010 |
| confirmation-16m-d4 | 1.3.0 | anti | 155.441 | 60.712 | 59.044 | — | 3/3 | 2/3 | -96.550 | -1.838 |
| confirmation-16m-d4 | 1.44.2 | semi | 102.204 | 60.510 | 61.459 | — | 3/3 | 0/3 | -40.745 | 0.949 |
| confirmation-16m-d4 | 1.44.2 | anti | 101.609 | 66.220 | 59.675 | — | 3/3 | 2/3 | -40.068 | -6.545 |
| null-equal-1m-d4 | 1.3.0 | semi | 11.099 | 19.558 | 17.704 | — | 0/3 | 3/3 | 6.498 | -2.072 |
| null-equal-1m-d4 | 1.3.0 | anti | 10.857 | 18.563 | 17.822 | — | 0/3 | 3/3 | 6.993 | -0.713 |
| null-equal-1m-d4 | 1.44.2 | semi | 7.810 | 20.212 | 19.888 | — | 0/3 | 2/3 | 12.078 | -0.058 |
| null-equal-1m-d4 | 1.44.2 | anti | 8.019 | 20.620 | 19.808 | — | 0/3 | 2/3 | 11.789 | -1.141 |
| null-equal-16m-d4 | 1.3.0 | semi | 152.168 | 60.160 | 56.515 | — | 3/3 | 2/3 | -95.653 | -3.645 |
| null-equal-16m-d4 | 1.3.0 | anti | 156.035 | 63.004 | 58.962 | — | 3/3 | 2/3 | -97.073 | -4.042 |
| null-equal-16m-d4 | 1.44.2 | semi | 104.936 | 62.143 | 60.085 | — | 3/3 | 2/3 | -50.203 | -2.058 |
| null-equal-16m-d4 | 1.44.2 | anti | 98.258 | 63.923 | 55.997 | — | 3/3 | 3/3 | -46.842 | -10.303 |
| dense-d16 | 1.3.0 | semi | 10.820 | 18.980 | 18.113 | — | 0/3 | 2/3 | 7.330 | -0.868 |
| dense-d16 | 1.3.0 | anti | 11.150 | 18.963 | 18.312 | — | 0/3 | 2/3 | 7.577 | -0.641 |
| dense-d16 | 1.44.2 | semi | 7.561 | 20.499 | 19.437 | — | 0/3 | 3/3 | 11.876 | -0.698 |
| dense-d16 | 1.44.2 | anti | 7.695 | 20.780 | 19.492 | — | 0/3 | 2/3 | 11.646 | -1.439 |
| sparse-d4 | 1.3.0 | semi | 11.357 | 34.984 | 34.128 | — | 0/3 | 3/3 | 22.886 | -0.855 |
| sparse-d4 | 1.3.0 | anti | 11.486 | 34.806 | 35.245 | — | 0/3 | 1/3 | 23.759 | 0.564 |
| sparse-d4 | 1.44.2 | semi | 7.869 | 35.132 | 36.110 | — | 0/3 | 2/3 | 28.436 | -1.030 |
| sparse-d4 | 1.44.2 | anti | 7.813 | 36.244 | 36.663 | — | 0/3 | 0/3 | 28.343 | 0.419 |

## Separate naturally GC-enabled steady batches

Per-call times divide each complete batch wall by its call count, then take medians across matched batches. One verified warmup precedes the timer. Intermediate results are materialized and released inside the timer; only the warm and final outputs are independently verified. No per-call observer runs inside the timer. Collection callbacks record actual events and add their own event-time overhead. These separate diagnostics do not change qualification.

### Quiet repeat: primary steady diagnostic

| Fixture | Polars | Mode | Calls/batch | PR28 ms/call | Candidate ms/call | PR27 ms/call | × PR28 | Wins PR28 | Δ PR28 ms/call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | 32 | 1.334 | 1.256 | 1.584 | 1.062 | 3/3 | -0.077 |
| primary-1m-unique | 1.3.0 | anti | 32 | 1.408 | 1.250 | 1.542 | 1.127 | 3/3 | -0.136 |
| primary-16m-unique | 1.3.0 | semi | 8 | 16.403 | 15.113 | — | 1.085 | 2/2 | -1.290 |
| primary-16m-unique | 1.3.0 | anti | 8 | 16.951 | 16.478 | — | 1.029 | 1/2 | -0.473 |
| primary-1m-d4 | 1.3.0 | semi | 32 | 1.357 | 1.149 | — | 1.182 | 3/3 | -0.209 |
| primary-1m-d4 | 1.3.0 | anti | 32 | 1.362 | 1.238 | — | 1.101 | 3/3 | -0.104 |
| primary-16m-d4 | 1.3.0 | semi | 8 | 16.375 | 15.720 | — | 1.042 | 2/2 | -0.655 |
| primary-16m-d4 | 1.3.0 | anti | 8 | 16.644 | 15.551 | — | 1.070 | 2/2 | -1.093 |
| primary-1m-unique | 1.44.2 | semi | 32 | 1.315 | 1.170 | 1.496 | 1.124 | 3/3 | -0.150 |
| primary-1m-unique | 1.44.2 | anti | 32 | 1.350 | 1.242 | 1.745 | 1.086 | 3/3 | -0.121 |
| primary-16m-unique | 1.44.2 | semi | 8 | 16.366 | 15.715 | — | 1.041 | 2/2 | -0.651 |
| primary-16m-unique | 1.44.2 | anti | 8 | 16.727 | 15.927 | — | 1.050 | 2/2 | -0.800 |
| primary-1m-d4 | 1.44.2 | semi | 32 | 1.366 | 1.254 | — | 1.089 | 3/3 | -0.112 |
| primary-1m-d4 | 1.44.2 | anti | 32 | 1.442 | 1.139 | — | 1.266 | 3/3 | -0.308 |
| primary-16m-d4 | 1.44.2 | semi | 8 | 15.164 | 15.830 | — | 0.958 | 1/2 | 0.666 |
| primary-16m-d4 | 1.44.2 | anti | 8 | 16.409 | 15.647 | — | 1.049 | 2/2 | -0.762 |

This run contains 92 batches, 2,176 timed calls and 184 verified warm/final outputs. 6 observed collections intersect the outer clocks. All are generation-1 collections in current-Polars PR27 unique-1M anchors; neither PR28 nor the candidate collects inside the timed batches. Collection events outside the bounds are excluded from this count.

### Initial complete run: read-only audit contention

| Fixture | Polars | Mode | Calls/batch | PR28 ms/call | Candidate ms/call | PR27 ms/call | × PR28 | Wins PR28 | Δ PR28 ms/call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | 32 | 1.443 | 1.144 | 1.682 | 1.262 | 3/3 | -0.262 |
| primary-1m-unique | 1.3.0 | anti | 32 | 1.362 | 1.270 | 1.576 | 1.073 | 2/3 | -0.109 |
| primary-16m-unique | 1.3.0 | semi | 8 | 16.298 | 15.892 | — | 1.026 | 2/2 | -0.407 |
| primary-16m-unique | 1.3.0 | anti | 8 | 15.970 | 16.554 | — | 0.965 | 1/2 | 0.585 |
| primary-1m-d4 | 1.3.0 | semi | 32 | 1.356 | 1.157 | — | 1.172 | 3/3 | -0.225 |
| primary-1m-d4 | 1.3.0 | anti | 32 | 1.305 | 1.244 | — | 1.049 | 2/3 | -0.061 |
| primary-16m-d4 | 1.3.0 | semi | 8 | 16.663 | 16.431 | — | 1.014 | 2/2 | -0.233 |
| primary-16m-d4 | 1.3.0 | anti | 8 | 16.585 | 17.147 | — | 0.967 | 0/2 | 0.561 |
| primary-1m-unique | 1.44.2 | semi | 32 | 1.342 | 1.154 | 1.679 | 1.163 | 3/3 | -0.220 |
| primary-1m-unique | 1.44.2 | anti | 32 | 1.355 | 1.215 | 1.696 | 1.115 | 3/3 | -0.133 |
| primary-16m-unique | 1.44.2 | semi | 8 | 15.609 | 15.543 | — | 1.004 | 1/2 | -0.065 |
| primary-16m-unique | 1.44.2 | anti | 8 | 16.414 | 15.852 | — | 1.035 | 1/2 | -0.561 |
| primary-1m-d4 | 1.44.2 | semi | 32 | 1.390 | 1.155 | — | 1.203 | 3/3 | -0.240 |
| primary-1m-d4 | 1.44.2 | anti | 32 | 1.307 | 1.169 | — | 1.118 | 3/3 | -0.138 |
| primary-16m-d4 | 1.44.2 | semi | 8 | 16.531 | 16.190 | — | 1.021 | 2/2 | -0.341 |
| primary-16m-d4 | 1.44.2 | anti | 8 | 16.442 | 15.834 | — | 1.038 | 2/2 | -0.608 |

This run contains 92 batches, 2,176 timed calls and 184 verified warm/final outputs. 6 observed collections intersect the outer clocks. All are generation-1 collections in current-Polars PR27 unique-1M anchors; neither PR28 nor the candidate collects inside the timed batches. Collection events outside the bounds are excluded from this count.

## Separate warm path replay

One instrumented replay follows a verified warmup for each row. Host wall spans include imports and waits, not isolated GPU device durations. Both PR28 and the candidate call membership once and host filter once, with zero stock fallback. Replay timing is qualitative path evidence; it is not substituted for formal repeats or used for causal timing subtraction.

| Fixture | Polars | Mode | Arm | Total ms | Native/import ms | Host filter ms | Fallback calls | Commands | GPU dispatches | Counted streams | Legacy acquires | Copied MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | pr28 | 1.520 | 0.891 | 0.612 | 0 | 2 | 2 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.3.0 | semi | candidate | 1.621 | 1.023 | 0.569 | 0 | 1 | 2 | 2 | 0 | 9.572 |
| primary-1m-unique | 1.3.0 | anti | pr28 | 2.169 | 1.517 | 0.621 | 0 | 2 | 2 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.3.0 | anti | candidate | 1.835 | 1.157 | 0.649 | 0 | 1 | 2 | 2 | 0 | 9.572 |
| primary-1m-unique | 1.44.2 | semi | pr28 | 2.027 | 1.317 | 0.695 | 0 | 2 | 2 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.44.2 | semi | candidate | 1.701 | 1.017 | 0.668 | 0 | 1 | 2 | 2 | 0 | 9.572 |
| primary-1m-unique | 1.44.2 | anti | pr28 | 1.663 | 0.940 | 0.675 | 0 | 2 | 2 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.44.2 | anti | candidate | 1.718 | 1.068 | 0.609 | 0 | 1 | 2 | 2 | 0 | 9.572 |
| primary-16m-unique | 1.3.0 | semi | pr28 | 22.705 | 11.951 | 10.728 | 0 | 2 | 2 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.3.0 | semi | candidate | 18.943 | 10.460 | 8.451 | 0 | 1 | 2 | 2 | 0 | 153.171 |
| primary-16m-unique | 1.3.0 | anti | pr28 | 20.008 | 11.593 | 8.255 | 0 | 2 | 2 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.3.0 | anti | candidate | 16.908 | 8.492 | 8.232 | 0 | 1 | 2 | 2 | 0 | 153.171 |
| primary-16m-unique | 1.44.2 | semi | pr28 | 20.393 | 12.235 | 8.131 | 0 | 2 | 2 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.44.2 | semi | candidate | 17.615 | 9.595 | 7.987 | 0 | 1 | 2 | 2 | 0 | 153.171 |
| primary-16m-unique | 1.44.2 | anti | pr28 | 15.156 | 6.975 | 8.053 | 0 | 2 | 2 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.44.2 | anti | candidate | 15.203 | 6.996 | 8.068 | 0 | 1 | 2 | 2 | 0 | 153.171 |
| primary-1m-d4 | 1.3.0 | semi | pr28 | 2.031 | 1.391 | 0.624 | 0 | 2 | 2 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.3.0 | semi | candidate | 1.714 | 1.003 | 0.687 | 0 | 1 | 2 | 2 | 0 | 9.580 |
| primary-1m-d4 | 1.3.0 | anti | pr28 | 2.037 | 1.322 | 0.675 | 0 | 2 | 2 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.3.0 | anti | candidate | 1.798 | 1.146 | 0.623 | 0 | 1 | 2 | 2 | 0 | 9.580 |
| primary-1m-d4 | 1.44.2 | semi | pr28 | 1.683 | 0.990 | 0.678 | 0 | 2 | 2 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | semi | candidate | 1.869 | 1.180 | 0.673 | 0 | 1 | 2 | 2 | 0 | 9.580 |
| primary-1m-d4 | 1.44.2 | anti | pr28 | 2.401 | 1.770 | 0.588 | 0 | 2 | 2 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | anti | candidate | 1.707 | 1.104 | 0.560 | 0 | 1 | 2 | 2 | 0 | 9.580 |
| primary-16m-d4 | 1.3.0 | semi | pr28 | 17.866 | 9.530 | 8.306 | 0 | 2 | 2 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.3.0 | semi | candidate | 17.800 | 9.653 | 8.117 | 0 | 1 | 2 | 2 | 0 | 153.354 |
| primary-16m-d4 | 1.3.0 | anti | pr28 | 19.834 | 11.554 | 8.110 | 0 | 2 | 2 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.3.0 | anti | candidate | 18.266 | 9.754 | 8.287 | 0 | 1 | 2 | 2 | 0 | 153.354 |
| primary-16m-d4 | 1.44.2 | semi | pr28 | 18.159 | 10.176 | 7.957 | 0 | 2 | 2 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | semi | candidate | 14.595 | 6.577 | 7.992 | 0 | 1 | 2 | 2 | 0 | 153.354 |
| primary-16m-d4 | 1.44.2 | anti | pr28 | 19.353 | 10.914 | 8.113 | 0 | 2 | 2 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | anti | candidate | 18.733 | 10.334 | 8.155 | 0 | 1 | 2 | 2 | 0 | 153.354 |

## Bounded development evidence

The first direct-stream screen used 64 fresh processes and verified all 128 first/repeat outputs. On current Polars unique 1M, semi repeats moved from about 3.568 to 3.238 ms, while anti moved from 2.928 to 3.116 ms. Only three of eight 16M repeat medians improved. This mixed result did not establish the required restoration, and no confirmation matrix was run for that implementation alone.

A separate 80-process, 160-output attribution diagnostic used profiling seed `20270319`. The unchanged original worker was paired with an instrumented bootstrap covering key acquisition, native membership, Arrow export, Polars conversion, host filtering and GC events. The profiling process prelude was different and materially changed the timing regime: current-Polars unique-1M candidate repeats around 3.046/3.104 ms in the original controls became 1.941/1.886 ms under instrumentation. There were no GC events intersecting the instrumented repeat clocks, but that does not identify the cause of the original-worker regime. At 16M, import and host filtering remained substantial. Aggregate wait counters span the whole query; they are not a forecast of savings from removing one submission wait. Raw paired controls, nested spans, collection events and source guards are preserved.

The subsequent batch screen used the same frozen Python stream path and a freshly built native batching implementation. All 128 outputs passed. Fifteen of sixteen first-use medians, fourteen repeat medians, and all sixteen first-plus-repeat medians improved against PR28. Current-Polars unique-1M anti still regressed in that small screen. The candidate therefore proceeded to the complete requested stock/PR28 comparison without claiming restoration or changing the original gates. The first fresh confirmation remained reserved for that formal matrix.

The initial complete steady diagnostic overlapped a separately authorized read-only formal audit, including source/git hashing, approximately 14:08:18.019–14:08:27.751 UTC. It is retained as contention-affected evidence rather than described as exclusive. The entire same 92-batch schedule was repeated once with all other agents idle; no cells were selected or parameters changed. Both runs are linked, and the quiet repeat is the primary steady diagnostic. Neither diagnostic modifies the failed or passed status of the original first/repeat gate.

## Actual fixture cardinalities

Nominal duplication is distinguished from actual valid build keys; the oracle uses actual surviving keys and right-null presence. The equal-null pairs reuse exactly the primary input frames.

| Fixture | Domain | Nulls equal | Left rows | Build rows | Valid distinct | Build nulls | Valid multiplicity | Semi rows | Anti rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | dense | False | 1048576 | 131072 | 131071 | 1 | 1–1 | 522229 | 526347 |
| primary-16m-unique | dense | False | 16777216 | 2097152 | 2097151 | 1 | 1–1 | 8359569 | 8417647 |
| primary-1m-d4 | dense | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522247 | 526329 |
| primary-16m-d4 | dense | False | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8359707 | 8417509 |
| confirmation-1m-unique | dense | False | 1048576 | 131072 | 131071 | 1 | 1–1 | 522023 | 526553 |
| confirmation-16m-unique | dense | False | 16777216 | 2097152 | 2097151 | 1 | 1–1 | 8356430 | 8420786 |
| confirmation-1m-d4 | dense | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 521961 | 526615 |
| confirmation-16m-d4 | dense | False | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8355975 | 8421241 |
| null-equal-1m-d4 | dense | True | 1048576 | 131072 | 32764 | 16 | 4–4 | 526328 | 522248 |
| null-equal-16m-d4 | dense | True | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8424988 | 8352228 |
| dense-d16 | dense | False | 1048576 | 131072 | 8191 | 16 | 16–16 | 522247 | 526329 |
| sparse-d4 | sparse | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522247 | 526329 |

## What changed and what is measured

The measured candidate combines two changes. Integer join keys enter the existing native importer directly through Polars’ public Arrow C-stream protocol. A new counted import entry point publishes the imported handle and its exact logical copied-byte total together. Python records that total through the existing residency accounting. If the protocol or counted export is unavailable, the adapter keeps the established PyArrow acquisition path. This is an interoperability change, not zero-copy importing or a new CPU/GPU routing policy.

Dense membership then submits presence construction and the packed Boolean probe in one native command batch. The probe reads the range and null state produced on the GPU, removing the host wait between these two kernels. Nonempty dense queries still execute two kernels; they use one command buffer instead of two. Sparse inputs discard the speculative dense probe and retain the established GPU sort/search fallback, adding one dispatch to that path. Polars still materializes the final left-ordered semi/anti result on the host. Both key columns are imported anew on every call, and no prepared membership index is reused.

The candidate is pinned to `a86ad86a90840af9e2b0f0538ecfef5ed3551c26`. Its runtime and kernels match the preceding `65a58f0543166bde124e0cf5dfe50bb867ecc6e2`; the final commit corrects only a budget-test fixture so it actually reaches the intended sparse retry allocation failure. The initial assertion log is preserved. The direct-stream development implementation and its separate evidence remain pinned to `f78367ab268d9afd4348861dcff0dea03ad2d31a` (native origin `2e794169732be9d61f1704e1cac6a0db3b4a5cd2`). No performance result from that earlier implementation substitutes for the final candidate’s results.

## Methods and scope

The completed formal matrix contains 612 fresh timing processes and 1,224 independently verified first/repeat outputs, plus 32 separate warm instrumentation replays. Primary and confirmation each cover unique-right and factor-four duplicate builds at 1M and 16M probe rows, both Polars versions, and semi/anti. Primary has six matched blocks; confirmation has three. Three-block controls cover equal-null matching at both sizes, factor-16 duplication at 1M, and widely spaced positive sparse keys at 1M. Exact PR27 adds a secondary unique-1M restoration anchor in all primary and confirmation blocks; the main comparators are exact PR28 and stock Polars.

The NumPy oracle derives membership from the actual surviving non-null right keys and right-null presence, rather than the nominal dense range or duplicate factor. It verifies every output column, schema, null position, row count, order and full digest. Both stock Polars versions independently agree with the frozen banks. Each fixture has three left and two right columns, with four independently bounded chunks per column. Timed payloads are numeric; mixed payloads, negative keys and signed extremes have semantic-test coverage rather than broad performance coverage. Nominal multiplicity and actual distinct/null counts are shown separately. Null-policy controls reuse the corresponding primary frame bytes.

Primary seed `20270220` is deliberately development-exposed. The new `20270320` confirmation seed was reserved for the final comparison. Formal scheduling uses `20270321`; a separate host-attribution diagnostic uses `20270319`. Both exploratory screens use the same original worker module, job construction, candidate benchmark working directory, adapter-only import path, symmetric bytecode preparation and preflights as their corresponding formal launcher. The earlier MR29 evidence and failed qualification remain unchanged. The initial MR30 policy and the pre-batch scope record preserve the same four unique restoration targets and 16 duplicate-preservation guards; no thresholds were retuned after seeing results.

Authoritative children execute the unchanged `bench.polars_relational.duplicate_membership --worker` module. They do not import the new coordinator. Common dependencies and ordinary source frames exist before the first timer equally in every arm. Each native first-call clock begins before importing the shipped `prepare_polars` API and includes its startup, lazy join resolution, both key imports, membership execution and waits, Arrow/Polars result conversion, host filtering and complete output materialization. Stock uses one fully collected lazy semi/anti join with equivalent left ordering. These are first-use measurements within fresh processes, not cold-machine measurements: symmetric preflights and operating-system/driver caches exist.

The repeat uses the same ordinary frames after the original worker’s counters, memory inspection, output validation and result deletion. It imports and rebuilds membership again. Those intervening observers are outside both call clocks and may affect allocation or garbage-collection phase. First-plus-repeat totals sum only the two timed calls in each process before taking the median; they exclude that gap and are not whole-process totals. Qualification uses the prespecified complete repeat medians, while the separate steady diagnostic describes a different call sequence.

Exact PR28 source uses its unchanged membership implementation and original native build. Exact PR27’s unique-1M anchor uses successful native lookup, not duplicate fallback. Candidate and PR28 do not share a native binary in this round. Candidate Metal/CPU libraries and archives were freshly built and validated; the immutable PR28 and PR27 core receipts retain their actual origins. Each candidate build’s generated archive is the selected archive, including its genuine byte differences. No archive substitution or native-origin relabeling is used. Source, commit, build receipt, binary, archive, fixture bank, validation manifest and policy identities are checked before and after each run.

### Interpretation limits

Matched block win counts accompany marginal medians; small-cell controls are descriptive, not universal guarantees. Dense fixtures dominate the main comparison. The sparse fallback and host materialization remain important limits. Host profiling spans include waits and cannot be treated as isolated GPU durations or subtracted to predict savings. A smaller command-buffer count proves the intended submission path, not that all end-to-end improvement comes from removing a wait. Stream importing, native batching, allocation phase and host work can interact.

The post-formal steady diagnostic uses a verified warmup and one outer timer around repeated fully materialized calls, releasing every intermediate output inside that timer. Only the warm and final outputs are independently hashed. Natural GC stays enabled; small callbacks record actual collection events and add their own event-time overhead. There are no per-call observers or forced collections. Its custom bootstrap, warmup and outside-clock counters can alter allocation phase, so it does not replace the authoritative first/repeat comparison or establish full GC amortization when no collection occurs.

## Correctness and packaging

The measured native candidate passed 45 Metal CTests and 24 CPU CTests. The full poisoned Arrow/S1 suites ran 220 tests each, with two expected Metal skips and 42 CPU skips. A focused budget fixture was enlarged to exercise the intended sparse retry allocation failure; its initial assertion and corrected passing run are both preserved. This was a test-fixture correction, with runtime and kernel bytes unchanged between the two commits.

The Polars validation ran 25 focused tests in each backend/version combination. Full Metal suites passed 122/122 on both versions; CPU suites ran 107 tests per version with 17 expected skips. Tests cover direct-stream ownership and exact copied-byte accounting, protocol/export absence fallback, null behavior, dense/sparse membership and the established join semantics. Twenty actual-PR28-core compatibility checks per version are explicitly reused from the preceding stream implementation because the relevant Python and test files are byte-identical; they are not described as a fresh batch rerun.

A new complete wheel was built with the candidate native library and its generated pipeline archive, checked against the frozen package source, and exercised on both Polars versions. The separate final-wheel archive placement checks passed five tests per version. The functional manifest distinguishes the earlier archive fixture used during broad suites from these new-wheel checks and retains exact wheel, core, archive, source and log hashes.

Before formal measurement, the coordinator correctness smoke verified 184 first/repeat outputs from 92 tiny fresh processes plus 16 separate warm replays. The complete formal and steady output checks are reported separately from functional test counts. No unrelated new pandas suite or startup-performance claim is inferred from these membership measurements.

The separate delivery restoration `82e0b8b729214266a33cf3c1491784e3ed7006d2` restores production Python, native/build inputs and tests byte-for-byte to `6aa1bbedd7d0397a022da1d1854e2a23e76b51bf`, whose runtime is equivalent to PR28. It reuses the verified baseline wheel and prior baseline validation: 19 focused tests in all four cells, 116 Metal tests on each version, and 101 CPU tests per version with 17 skips. This restoration receipt records no new runtime-test, native-build or CTest execution; subsequent main-workspace integration checks after handoff are separate. The restoration receipt preserves those prior logs and hashes separately from the freshly validated rejected prototype. Both measured worktrees, libraries and original manifests remain unchanged.

## Environment and identities

| Item | Value |
| --- | --- |
| Machine | Apple M4 Max, macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Python / NumPy / PyArrow | 3.13.3 / 2.5.2 / 20.0.0 |
| Polars | 1.3.0 and 1.44.2; UInt32 index; 16 threads |
| Candidate commit | a86ad86a90840af9e2b0f0538ecfef5ed3551c26 |
| Exact PR28 commit | 8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683 |
| Exact PR27 anchor | a8f5f543f05b390e569e8a317d31e1b1f9b7664e |
| PR28 core build origin | 5980e9046dcfe0d63c3b29ce7de0c56d5f3f8b4c |
| Candidate native build origin | a86ad86a90840af9e2b0f0538ecfef5ed3551c26 |
| Formal UTC | 2026-11-08T14:00:25.077391+00:00 to 2026-11-08T14:07:15.026372+00:00 |
| candidate library SHA-256 | 9b9e63c17997ca3f60ed9e2ae8ad2c9b3597fb865048a8595523cac64bdc68e3 |
| candidate archive SHA-256 | 0487876c459f209c2a3245d571310a2beff10062cc443567861426b143128d7b |
| pr28 library SHA-256 | 44c239a3c35c67a9272d3e03bd0ec436078c2ce1bbf94a878ea07365b3a9c076 |
| pr28 archive SHA-256 | 67f4eba178fa0d2af11aa16ca14588c0ba3fecf3321c2ffc10a0c267c68cff78 |
| pr27 library SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| pr27 archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |

## Reproduction

Pin the measured candidate and both exact references in separate worktrees. Build three distinct Metal cores and preserve each generated archive with its own build receipt. These commands reproduce the measured source and protocol; new toolchains or driver versions may produce different binary/archive bytes, which must be recorded as new artifacts. The archived PR28 and PR27 measurements used their already validated immutable builds, while the candidate was freshly built.

Run from the revision containing this report, using Python 3.13.3 and unused output paths. The receipt writer is included in the evidence bundle. Regenerating the original bank first verifies dependency fingerprints and proves that established primary/control frames remain identical. The measured checkout is explicitly pinned even if a later default revision changes its runtime.

```sh
repo_root="$(git rev-parse --show-toplevel)"
git worktree add --detach "$repo_root/.build/mr30-reproduce" a86ad86a90840af9e2b0f0538ecfef5ed3551c26
git worktree add --detach "$repo_root/.build/mr30-reproduce-pr28" 8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683
git worktree add --detach "$repo_root/.build/mr30-reproduce-pr27" a8f5f543f05b390e569e8a317d31e1b1f9b7664e
python3 - "$repo_root" <<'PY'
import gzip, json, sys
from pathlib import Path
root = Path(sys.argv[1])
bundle = json.loads(gzip.decompress((root / "bench/results/polars-relational/m4-max-2026-11-08-membership-batch-audit-evidence.json.gz").read_bytes()))
(root / ".build/mr30-reproduce-receipt.py").write_text(bundle["files"]["mr30-batch-build-receipt.py"]["text"])
PY
cmake -S "$repo_root/.build/mr30-reproduce" -B "$repo_root/.build/mr30-reproduce-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/mr30-reproduce-metal" -j 6
ctest --test-dir "$repo_root/.build/mr30-reproduce-metal" --output-on-failure > "$repo_root/.build/mr30-reproduce-ctest.log"
python3 "$repo_root/.build/mr30-reproduce-receipt.py" --source "$repo_root/.build/mr30-reproduce" --build "$repo_root/.build/mr30-reproduce-metal" --commit a86ad86a90840af9e2b0f0538ecfef5ed3551c26 --ctest-log "$repo_root/.build/mr30-reproduce-ctest.log" --tests 45 --metal
cmake -S "$repo_root/.build/mr30-reproduce-pr28" -B "$repo_root/.build/mr30-reproduce-pr28-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/mr30-reproduce-pr28-metal" -j 6
ctest --test-dir "$repo_root/.build/mr30-reproduce-pr28-metal" --output-on-failure > "$repo_root/.build/mr30-reproduce-pr28-ctest.log"
python3 "$repo_root/.build/mr30-reproduce-receipt.py" --source "$repo_root/.build/mr30-reproduce-pr28" --build "$repo_root/.build/mr30-reproduce-pr28-metal" --commit 8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683 --ctest-log "$repo_root/.build/mr30-reproduce-pr28-ctest.log" --tests 45 --metal
cmake -S "$repo_root/.build/mr30-reproduce-pr27" -B "$repo_root/.build/mr30-reproduce-pr27-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/mr30-reproduce-pr27-metal" -j 6
ctest --test-dir "$repo_root/.build/mr30-reproduce-pr27-metal" --output-on-failure > "$repo_root/.build/mr30-reproduce-pr27-ctest.log"
python3 "$repo_root/.build/mr30-reproduce-receipt.py" --source "$repo_root/.build/mr30-reproduce-pr27" --build "$repo_root/.build/mr30-reproduce-pr27-metal" --commit a8f5f543f05b390e569e8a317d31e1b1f9b7664e --ctest-log "$repo_root/.build/mr30-reproduce-pr27-ctest.log" --tests 45 --metal
python3 -m venv "$repo_root/.build/mr30-reproduce-min"
python3 -m venv "$repo_root/.build/mr30-reproduce-current"
"$repo_root/.build/mr30-reproduce-min/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.3.0
"$repo_root/.build/mr30-reproduce-current/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.44.2
cd "$repo_root/.build/mr30-reproduce-pr28"
"$repo_root/.build/mr30-reproduce-current/bin/python" -B -m bench.polars_relational.duplicate_membership \
  --python "$repo_root/.build/mr30-reproduce-min/bin/python" --python "$repo_root/.build/mr30-reproduce-current/bin/python" \
  --freeze-oracles "$repo_root/.build/mr30-reproduce-pr28-oracles.json.gz" --threads 16
cd "$repo_root/.build/mr30-reproduce"
"$repo_root/.build/mr30-reproduce-current/bin/python" -B -m bench.polars_relational.membership_stream \
  --python "$repo_root/.build/mr30-reproduce-min/bin/python" --python "$repo_root/.build/mr30-reproduce-current/bin/python" \
  --pr28-oracles "$repo_root/.build/mr30-reproduce-pr28-oracles.json.gz" \
  --freeze-oracles "$repo_root/.build/mr30-reproduce-oracles.json.gz" --threads 16
"$repo_root/.build/mr30-reproduce-current/bin/python" -B -m bench.polars_relational.membership_stream \
  --python "$repo_root/.build/mr30-reproduce-min/bin/python" --python "$repo_root/.build/mr30-reproduce-current/bin/python" \
  --reference-tree "$repo_root/.build/mr30-reproduce-pr28" \
  --reference-library "$repo_root/.build/mr30-reproduce-pr28-metal/libmetalarrow.dylib" \
  --anchor-tree "$repo_root/.build/mr30-reproduce-pr27" \
  --anchor-library "$repo_root/.build/mr30-reproduce-pr27-metal/libmetalarrow.dylib" \
  --library "$repo_root/.build/mr30-reproduce-metal/libmetalarrow.dylib" \
  --oracle-bank "$repo_root/.build/mr30-reproduce-oracles.json.gz" \
  --primary-blocks 6 --confirmation-blocks 3 --control-blocks 3 --seed 20270321 --threads 16 \
  --out "$repo_root/.build/mr30-reproduced.json.gz"
```

The coordinator clears inherited native/Polars overrides, selects each exact adapter/core, precompiles package bytecode, and performs symmetric fresh-process preflights. It refuses existing bank/result paths. All authoritative timed children use the original PR28 module entrypoint; `--screen` changes only the selected exposed-primary job subset and block count. The archived outer driver additionally checks exact commits, sources, binaries, generated/selected archives, build and validation receipts, banks and policy before and after. Adapt local paths and record rebuilt-artifact provenance honestly when reproducing those guards. Explicit library selection charges loading but does not benchmark package discovery.

## Inspectable evidence

- [Complete formal samples, counters and source maps](m4-max-2026-11-08-membership-batch.json.gz)
- [Independent oracle bank](m4-max-2026-11-08-membership-batch-oracles.json.gz)
- [Independent raw audit](m4-max-2026-11-08-membership-batch-audit-summary.json)
- [Original predeclared policy](m4-max-2026-11-08-membership-batch-policy.json)
- [Pre-batch scope record](m4-max-2026-11-08-membership-batch-scope.json)
- [Full-precision qualification result](m4-max-2026-11-08-membership-batch-performance-result.json)
- [Before/after source and artifact guards](m4-max-2026-11-08-membership-batch-identities.json)
- [Candidate functional and wheel validation](m4-max-2026-11-08-membership-batch-validation.json)
- [Fresh candidate Metal build](m4-max-2026-11-08-membership-batch-candidate-build.json)
- [Immutable PR28-origin build](m4-max-2026-11-08-membership-batch-reference-build.json)
- [Separate exact PR27 build](m4-max-2026-11-08-membership-batch-anchor-build.json)
- [Direct-stream development screen](m4-max-2026-11-08-membership-batch-stream-screen.json.gz)
- [Selected batch development screen](m4-max-2026-11-08-membership-batch-screen.json.gz)
- [Separate host attribution](m4-max-2026-11-08-membership-batch-attribution.json.gz)
- [Quiet naturally GC-enabled steady batches](m4-max-2026-11-08-membership-batch-steady-quiet.json.gz)
- [Quiet steady audit and observed collections](m4-max-2026-11-08-membership-batch-steady-quiet-audit.json)
- [Initial contention-affected steady batches](m4-max-2026-11-08-membership-batch-steady.json.gz)
- [Initial steady audit](m4-max-2026-11-08-membership-batch-steady-audit.json)
- [Documented audit overlap and repeat rationale](m4-max-2026-11-08-membership-batch-steady-contention.json)
- [First-plus-repeat derived totals](m4-max-2026-11-08-membership-batch-combined-call-summary.json)
- [Executed diagnostic/orchestration/audit sources](m4-max-2026-11-08-membership-batch-audit-evidence.json.gz)
- [Independent raw recomputation](m4-max-2026-11-08-membership-batch-independent-audit.json)
- [Restored default runtime validation](m4-max-2026-11-08-membership-batch-restoration-validation.json)
