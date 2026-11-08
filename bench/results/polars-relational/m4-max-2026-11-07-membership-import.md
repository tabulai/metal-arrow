# Membership import V2: 1M qualification fails; 16M benefits

The execution-aware per-chunk import prototype **fails the predeclared retention policy**. None of the four current-Polars unique 1M repeat targets passes, and only 14 of 16 duplicate-preservation guards pass. The requested 1M regression is not fixed. The measured implementation is commit `26ee4626087de2753824dc0cb324fc1bf5783756`; its complete positive and negative evidence is preserved here. Neither V2 nor the subsequent per-Series V3 screen qualifies for adoption. Restoration commit `4fcafec0a5019244d4e75be3b9cd76bb97d1cb07` returns the final runtime to exact PR28 behavior, including native duplicate support; the 1M regression remains unresolved. The V2 wheel is validation evidence for that rejected prototype, not the final runtime artifact.

Current-Polars unique 1M repeats remain 3.180–3.785 ms, versus 2.294–2.486 ms for the matched exact PR27 anchor. Only the primary semi median improves against PR28, from 3.403 to 3.180 ms, a smaller gain than the required 10%. Primary anti and both fresh-confirmation modes regress. Candidate wins zero of 18 matched target repeats against PR27. Two duplicate guards also fail: confirmation 1M semi increases from 1.833 to 2.392 ms on Polars 1.3.0 and from 3.140 to 3.393 ms on 1.44.2, exceeding the allowed 0.20 ms margins.

There is a repeatable larger-input benefit: all 16 main 16M repeat medians improve against PR28 by **1.156–1.258×**, with 72/72 matched wins. The separate naturally GC-enabled steady diagnostic also improves all eight 16M medians by **1.043–1.128×**, with 15/16 matched wins. This positive result does not override the frozen 1M-restoration and duplicate-preservation policy. The native library and kernels are unchanged; this is an input-import experiment.

The contrast with the bounded screen is material. That screen appeared to restore current-Polars unique 1M repeats, but the complete formal run did not. The worker source and call sequence match, while working directory, import-path and bytecode-preparation details differ; their individual timing effects are unproven. Exact original-worker reproduction and observer-sensitive GC probes show why a single-repeat result must not be presented as a general throughput improvement. In the separate 1M steady batches, only three of eight medians and nine of 24 pairs improve against PR28; no consistent gain is established. GC remained enabled, but no PR28/candidate batch actually collected inside its timed interval, so the diagnostic is not proof of fully amortized GC cost.

All 1,224 formal outputs and 32 separate warm replay outputs match the independent oracle. Across the 32 primary/confirmation case/version/mode cells, candidate first calls improve 18 medians against PR28 and regress 14; repeats improve 21 and regress 11. First-plus-repeat timed-call sums improve 23 and regress nine. At 1M, only eight of 16 summed medians improve; for unique 1M specifically, just three of eight improve, with 17/36 paired wins. This sum excludes the validation/observer gap and is not a whole-process time.

Against stock, all 1M main first calls lose and all 16M main first medians win. Main repeats win 28/32 median cells and 130/144 matched pairs. Remaining current-Polars losses include confirmation unique 1M anti, both duplicate 1M anti schedules, and duplicate confirmation semi. Controls are not universally faster: sparse repeats lose to stock on both versions/modes; sparse old semi and current anti also regress against PR28. The complete tables below preserve every cell and paired result.

## Prespecified restoration checks

All times are repeat medians in milliseconds. The PR28 limit requires at least 10% improvement; the PR27 limit permits at most the larger of 10% or 0.15 ms regression. Both conditions must hold in each current-Polars unique 1M cell.

| Fixture | Mode | PR28 ms | PR27 ms | Candidate ms | PR28 limit ms | PR27 limit ms | Both checks | Wins PR28 | Wins PR27 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | semi | 3.403 | 2.446 | 3.180 | 3.063 | 2.691 | FAIL | 4/6 | 0/6 |
| primary-1m-unique | anti | 3.226 | 2.486 | 3.288 | 2.904 | 2.734 | FAIL | 2/6 | 0/6 |
| confirmation-1m-unique | semi | 3.164 | 2.294 | 3.287 | 2.847 | 2.523 | FAIL | 1/3 | 0/3 |
| confirmation-1m-unique | anti | 3.296 | 2.403 | 3.785 | 2.967 | 2.643 | FAIL | 1/3 | 0/3 |

The 16 duplicate guards use the same complete repeat medians shown below and allow at most `max(5%, 0.20 ms)` above PR28. The linked evaluation preserves each full-precision limit and pass/fail result.

## Complete ordered first/repeat comparisons

First use includes public startup, imports and complete materialization. Repeats import keys and rebuild membership on the same ordinary frames. Ratios above 1 favor the candidate. Wins pair matching blocks; differences are candidate minus comparator, so negative values favor the candidate. Rounding is for display only.

### Primary (6 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR28 ms | Candidate ms | × stock | × PR28 | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | first | 5.925 | 16.845 | 16.809 | 0.35 | 1.00 | 0/6 | 3/6 | 10.949 | 0.027 |
| primary-1m-unique | 1.3.0 | semi | repeat | 5.551 | 1.873 | 1.890 | 2.94 | 0.99 | 6/6 | 3/6 | -3.632 | 0.001 |
| primary-1m-unique | 1.3.0 | anti | first | 6.195 | 16.654 | 16.918 | 0.37 | 0.98 | 0/6 | 2/6 | 10.632 | 0.199 |
| primary-1m-unique | 1.3.0 | anti | repeat | 5.547 | 1.970 | 1.876 | 2.96 | 1.05 | 6/6 | 5/6 | -3.747 | -0.148 |
| primary-1m-unique | 1.44.2 | semi | first | 4.697 | 16.865 | 16.946 | 0.28 | 1.00 | 0/6 | 2/6 | 12.106 | 0.235 |
| primary-1m-unique | 1.44.2 | semi | repeat | 3.447 | 3.403 | 3.180 | 1.08 | 1.07 | 5/6 | 4/6 | -0.274 | -0.312 |
| primary-1m-unique | 1.44.2 | anti | first | 4.893 | 17.277 | 16.704 | 0.29 | 1.03 | 0/6 | 6/6 | 11.934 | -0.448 |
| primary-1m-unique | 1.44.2 | anti | repeat | 3.484 | 3.226 | 3.288 | 1.06 | 0.98 | 4/6 | 2/6 | -0.204 | 0.069 |
| primary-16m-unique | 1.3.0 | semi | first | 93.153 | 39.764 | 40.051 | 2.33 | 0.99 | 6/6 | 3/6 | -53.265 | -0.013 |
| primary-16m-unique | 1.3.0 | semi | repeat | 88.087 | 19.498 | 16.078 | 5.48 | 1.21 | 6/6 | 6/6 | -73.154 | -3.308 |
| primary-16m-unique | 1.3.0 | anti | first | 93.730 | 40.349 | 40.819 | 2.30 | 0.99 | 6/6 | 2/6 | -51.461 | 1.136 |
| primary-16m-unique | 1.3.0 | anti | repeat | 87.437 | 20.161 | 16.233 | 5.39 | 1.24 | 6/6 | 6/6 | -71.806 | -4.473 |
| primary-16m-unique | 1.44.2 | semi | first | 70.721 | 40.711 | 41.003 | 1.72 | 0.99 | 6/6 | 3/6 | -29.706 | -0.016 |
| primary-16m-unique | 1.44.2 | semi | repeat | 62.078 | 21.314 | 17.826 | 3.48 | 1.20 | 6/6 | 6/6 | -44.370 | -3.651 |
| primary-16m-unique | 1.44.2 | anti | first | 65.870 | 40.677 | 41.359 | 1.59 | 0.98 | 6/6 | 4/6 | -24.507 | -0.435 |
| primary-16m-unique | 1.44.2 | anti | repeat | 60.799 | 21.378 | 17.921 | 3.39 | 1.19 | 6/6 | 6/6 | -43.629 | -3.519 |
| primary-1m-d4 | 1.3.0 | semi | first | 5.924 | 16.893 | 16.727 | 0.35 | 1.01 | 0/6 | 4/6 | 10.674 | -0.437 |
| primary-1m-d4 | 1.3.0 | semi | repeat | 5.287 | 1.902 | 1.906 | 2.77 | 1.00 | 6/6 | 3/6 | -3.329 | 0.001 |
| primary-1m-d4 | 1.3.0 | anti | first | 5.973 | 16.653 | 16.375 | 0.36 | 1.02 | 0/6 | 3/6 | 10.770 | -0.125 |
| primary-1m-d4 | 1.3.0 | anti | repeat | 5.100 | 1.919 | 2.006 | 2.54 | 0.96 | 6/6 | 1/6 | -3.088 | 0.109 |
| primary-1m-d4 | 1.44.2 | semi | first | 4.709 | 16.676 | 17.114 | 0.28 | 0.97 | 0/6 | 1/6 | 12.563 | 0.285 |
| primary-1m-d4 | 1.44.2 | semi | repeat | 3.323 | 3.184 | 3.129 | 1.06 | 1.02 | 5/6 | 4/6 | -0.194 | -0.167 |
| primary-1m-d4 | 1.44.2 | anti | first | 4.569 | 17.031 | 17.051 | 0.27 | 1.00 | 0/6 | 4/6 | 12.453 | -0.101 |
| primary-1m-d4 | 1.44.2 | anti | repeat | 3.218 | 3.274 | 3.242 | 0.99 | 1.01 | 2/6 | 2/6 | 0.039 | 0.014 |
| primary-16m-d4 | 1.3.0 | semi | first | 83.229 | 41.760 | 40.646 | 2.05 | 1.03 | 6/6 | 3/6 | -42.253 | 0.253 |
| primary-16m-d4 | 1.3.0 | semi | repeat | 76.515 | 19.599 | 16.019 | 4.78 | 1.22 | 6/6 | 6/6 | -61.008 | -3.567 |
| primary-16m-d4 | 1.3.0 | anti | first | 84.157 | 40.326 | 43.467 | 1.94 | 0.93 | 6/6 | 0/6 | -41.517 | 2.515 |
| primary-16m-d4 | 1.3.0 | anti | repeat | 76.269 | 19.268 | 16.311 | 4.68 | 1.18 | 6/6 | 6/6 | -59.872 | -2.863 |
| primary-16m-d4 | 1.44.2 | semi | first | 55.556 | 40.620 | 40.116 | 1.38 | 1.01 | 6/6 | 5/6 | -15.440 | -0.732 |
| primary-16m-d4 | 1.44.2 | semi | repeat | 48.631 | 21.624 | 17.698 | 2.75 | 1.22 | 6/6 | 6/6 | -30.897 | -3.854 |
| primary-16m-d4 | 1.44.2 | anti | first | 54.186 | 41.741 | 41.221 | 1.31 | 1.01 | 6/6 | 4/6 | -12.959 | -1.331 |
| primary-16m-d4 | 1.44.2 | anti | repeat | 48.372 | 21.323 | 17.914 | 2.70 | 1.19 | 6/6 | 6/6 | -31.137 | -3.409 |

### Confirmation (3 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR28 ms | Candidate ms | × stock | × PR28 | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation-1m-unique | 1.3.0 | semi | first | 6.201 | 16.714 | 17.253 | 0.36 | 0.97 | 0/3 | 1/3 | 10.763 | 0.539 |
| confirmation-1m-unique | 1.3.0 | semi | repeat | 5.313 | 1.876 | 2.168 | 2.45 | 0.87 | 3/3 | 1/3 | -3.145 | 0.008 |
| confirmation-1m-unique | 1.3.0 | anti | first | 6.035 | 16.676 | 16.674 | 0.36 | 1.00 | 0/3 | 2/3 | 10.474 | -0.052 |
| confirmation-1m-unique | 1.3.0 | anti | repeat | 5.489 | 1.849 | 2.037 | 2.69 | 0.91 | 3/3 | 0/3 | -3.622 | 0.316 |
| confirmation-1m-unique | 1.44.2 | semi | first | 4.553 | 16.868 | 16.950 | 0.27 | 1.00 | 0/3 | 1/3 | 12.422 | 0.032 |
| confirmation-1m-unique | 1.44.2 | semi | repeat | 3.361 | 3.164 | 3.287 | 1.02 | 0.96 | 3/3 | 1/3 | -0.140 | 0.123 |
| confirmation-1m-unique | 1.44.2 | anti | first | 4.607 | 17.180 | 16.974 | 0.27 | 1.01 | 0/3 | 2/3 | 12.367 | -0.206 |
| confirmation-1m-unique | 1.44.2 | anti | repeat | 3.220 | 3.296 | 3.785 | 0.85 | 0.87 | 0/3 | 1/3 | 0.471 | 0.538 |
| confirmation-16m-unique | 1.3.0 | semi | first | 97.266 | 43.672 | 40.763 | 2.39 | 1.07 | 3/3 | 2/3 | -56.549 | -1.355 |
| confirmation-16m-unique | 1.3.0 | semi | repeat | 87.166 | 18.884 | 16.332 | 5.34 | 1.16 | 3/3 | 3/3 | -70.966 | -2.748 |
| confirmation-16m-unique | 1.3.0 | anti | first | 95.073 | 42.812 | 42.691 | 2.23 | 1.00 | 3/3 | 2/3 | -54.198 | -0.209 |
| confirmation-16m-unique | 1.3.0 | anti | repeat | 84.890 | 20.276 | 16.425 | 5.17 | 1.23 | 3/3 | 3/3 | -68.768 | -2.775 |
| confirmation-16m-unique | 1.44.2 | semi | first | 66.175 | 42.970 | 39.098 | 1.69 | 1.10 | 3/3 | 3/3 | -27.483 | -4.992 |
| confirmation-16m-unique | 1.44.2 | semi | repeat | 57.519 | 21.074 | 17.344 | 3.32 | 1.22 | 3/3 | 3/3 | -40.094 | -3.730 |
| confirmation-16m-unique | 1.44.2 | anti | first | 68.898 | 42.614 | 40.450 | 1.70 | 1.05 | 3/3 | 3/3 | -28.448 | -1.344 |
| confirmation-16m-unique | 1.44.2 | anti | repeat | 62.139 | 21.025 | 17.799 | 3.49 | 1.18 | 3/3 | 3/3 | -43.866 | -3.217 |
| confirmation-1m-d4 | 1.3.0 | semi | first | 5.755 | 16.974 | 16.633 | 0.35 | 1.02 | 0/3 | 1/3 | 11.106 | 0.288 |
| confirmation-1m-d4 | 1.3.0 | semi | repeat | 5.057 | 1.833 | 2.392 | 2.11 | 0.77 | 3/3 | 0/3 | -2.532 | 0.559 |
| confirmation-1m-d4 | 1.3.0 | anti | first | 6.082 | 16.806 | 16.705 | 0.36 | 1.01 | 0/3 | 2/3 | 10.470 | -0.101 |
| confirmation-1m-d4 | 1.3.0 | anti | repeat | 5.729 | 1.923 | 1.950 | 2.94 | 0.99 | 3/3 | 2/3 | -3.448 | -0.255 |
| confirmation-1m-d4 | 1.44.2 | semi | first | 4.418 | 16.488 | 16.759 | 0.26 | 0.98 | 0/3 | 0/3 | 12.386 | 0.271 |
| confirmation-1m-d4 | 1.44.2 | semi | repeat | 3.236 | 3.140 | 3.393 | 0.95 | 0.93 | 1/3 | 0/3 | 0.092 | 0.157 |
| confirmation-1m-d4 | 1.44.2 | anti | first | 4.424 | 17.104 | 16.734 | 0.26 | 1.02 | 0/3 | 2/3 | 12.239 | -0.369 |
| confirmation-1m-d4 | 1.44.2 | anti | repeat | 3.240 | 3.318 | 3.257 | 0.99 | 1.02 | 2/3 | 2/3 | -0.106 | -0.061 |
| confirmation-16m-d4 | 1.3.0 | semi | first | 81.876 | 39.163 | 42.480 | 1.93 | 0.92 | 3/3 | 0/3 | -41.645 | 3.317 |
| confirmation-16m-d4 | 1.3.0 | semi | repeat | 78.333 | 19.863 | 15.922 | 4.92 | 1.25 | 3/3 | 3/3 | -62.385 | -4.393 |
| confirmation-16m-d4 | 1.3.0 | anti | first | 80.812 | 41.009 | 43.306 | 1.87 | 0.95 | 3/3 | 0/3 | -36.734 | 1.857 |
| confirmation-16m-d4 | 1.3.0 | anti | repeat | 74.171 | 20.213 | 16.072 | 4.61 | 1.26 | 3/3 | 3/3 | -58.192 | -3.913 |
| confirmation-16m-d4 | 1.44.2 | semi | first | 55.919 | 41.432 | 40.715 | 1.37 | 1.02 | 3/3 | 1/3 | -12.400 | 2.450 |
| confirmation-16m-d4 | 1.44.2 | semi | repeat | 47.270 | 20.800 | 17.439 | 2.71 | 1.19 | 3/3 | 3/3 | -29.423 | -2.966 |
| confirmation-16m-d4 | 1.44.2 | anti | first | 54.152 | 44.217 | 42.887 | 1.26 | 1.03 | 3/3 | 2/3 | -9.882 | -1.781 |
| confirmation-16m-d4 | 1.44.2 | anti | repeat | 48.197 | 21.790 | 17.972 | 2.68 | 1.21 | 3/3 | 3/3 | -30.458 | -3.412 |

### Control (3 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR28 ms | Candidate ms | × stock | × PR28 | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| null-equal-1m-d4 | 1.3.0 | semi | first | 6.054 | 17.022 | 16.179 | 0.37 | 1.05 | 0/3 | 2/3 | 10.057 | -0.911 |
| null-equal-1m-d4 | 1.3.0 | semi | repeat | 5.279 | 2.406 | 1.875 | 2.82 | 1.28 | 3/3 | 3/3 | -3.339 | -0.103 |
| null-equal-1m-d4 | 1.3.0 | anti | first | 6.042 | 17.137 | 17.199 | 0.35 | 1.00 | 0/3 | 2/3 | 11.010 | -0.317 |
| null-equal-1m-d4 | 1.3.0 | anti | repeat | 5.302 | 1.899 | 1.998 | 2.65 | 0.95 | 3/3 | 0/3 | -3.304 | 0.236 |
| null-equal-1m-d4 | 1.44.2 | semi | first | 4.612 | 17.000 | 16.953 | 0.27 | 1.00 | 0/3 | 1/3 | 12.402 | 0.023 |
| null-equal-1m-d4 | 1.44.2 | semi | repeat | 3.189 | 3.737 | 3.455 | 0.92 | 1.08 | 1/3 | 2/3 | 0.323 | -0.282 |
| null-equal-1m-d4 | 1.44.2 | anti | first | 4.402 | 16.685 | 16.645 | 0.26 | 1.00 | 0/3 | 1/3 | 12.068 | 0.008 |
| null-equal-1m-d4 | 1.44.2 | anti | repeat | 3.166 | 3.241 | 3.110 | 1.02 | 1.04 | 2/3 | 2/3 | -0.041 | -0.131 |
| null-equal-16m-d4 | 1.3.0 | semi | first | 80.251 | 39.933 | 39.966 | 2.01 | 1.00 | 3/3 | 1/3 | -40.800 | 0.033 |
| null-equal-16m-d4 | 1.3.0 | semi | repeat | 74.239 | 20.211 | 16.049 | 4.63 | 1.26 | 3/3 | 3/3 | -58.190 | -4.081 |
| null-equal-16m-d4 | 1.3.0 | anti | first | 85.439 | 41.731 | 42.815 | 2.00 | 0.97 | 3/3 | 1/3 | -44.395 | 0.909 |
| null-equal-16m-d4 | 1.3.0 | anti | repeat | 77.060 | 19.445 | 15.951 | 4.83 | 1.22 | 3/3 | 3/3 | -61.168 | -3.596 |
| null-equal-16m-d4 | 1.44.2 | semi | first | 55.754 | 41.845 | 41.305 | 1.35 | 1.01 | 3/3 | 2/3 | -13.379 | -0.540 |
| null-equal-16m-d4 | 1.44.2 | semi | repeat | 48.908 | 20.677 | 17.696 | 2.76 | 1.17 | 3/3 | 3/3 | -31.167 | -2.937 |
| null-equal-16m-d4 | 1.44.2 | anti | first | 56.728 | 40.792 | 41.045 | 1.38 | 0.99 | 3/3 | 0/3 | -16.364 | 1.658 |
| null-equal-16m-d4 | 1.44.2 | anti | repeat | 47.712 | 21.127 | 18.501 | 2.58 | 1.14 | 3/3 | 3/3 | -29.210 | -2.673 |
| dense-d16 | 1.3.0 | semi | first | 5.591 | 16.913 | 16.827 | 0.33 | 1.01 | 0/3 | 2/3 | 10.962 | -0.094 |
| dense-d16 | 1.3.0 | semi | repeat | 5.048 | 2.319 | 2.216 | 2.28 | 1.05 | 3/3 | 2/3 | -2.886 | -0.063 |
| dense-d16 | 1.3.0 | anti | first | 6.221 | 16.260 | 16.725 | 0.37 | 0.97 | 0/3 | 1/3 | 10.504 | 0.031 |
| dense-d16 | 1.3.0 | anti | repeat | 5.343 | 2.351 | 1.850 | 2.89 | 1.27 | 3/3 | 3/3 | -3.395 | -0.405 |
| dense-d16 | 1.44.2 | semi | first | 4.405 | 16.796 | 17.343 | 0.25 | 0.97 | 0/3 | 0/3 | 12.876 | 0.255 |
| dense-d16 | 1.44.2 | semi | repeat | 2.996 | 3.158 | 3.145 | 0.95 | 1.00 | 1/3 | 2/3 | 0.149 | -0.013 |
| dense-d16 | 1.44.2 | anti | first | 4.389 | 17.190 | 17.190 | 0.26 | 1.00 | 0/3 | 2/3 | 12.670 | -0.000 |
| dense-d16 | 1.44.2 | anti | repeat | 3.092 | 3.354 | 3.015 | 1.03 | 1.11 | 1/3 | 2/3 | 0.004 | -0.309 |
| sparse-d4 | 1.3.0 | semi | first | 6.172 | 28.094 | 28.671 | 0.22 | 0.98 | 0/3 | 1/3 | 22.498 | 1.060 |
| sparse-d4 | 1.3.0 | semi | repeat | 5.103 | 5.292 | 5.603 | 0.91 | 0.94 | 1/3 | 1/3 | 0.500 | 0.311 |
| sparse-d4 | 1.3.0 | anti | first | 6.124 | 29.330 | 29.032 | 0.21 | 1.01 | 0/3 | 2/3 | 22.666 | -0.507 |
| sparse-d4 | 1.3.0 | anti | repeat | 5.323 | 5.655 | 5.429 | 0.98 | 1.04 | 1/3 | 2/3 | 0.002 | -0.688 |
| sparse-d4 | 1.44.2 | semi | first | 4.762 | 29.753 | 29.835 | 0.16 | 1.00 | 0/3 | 1/3 | 24.697 | 0.063 |
| sparse-d4 | 1.44.2 | semi | repeat | 3.475 | 6.904 | 6.567 | 0.53 | 1.05 | 0/3 | 2/3 | 3.342 | -0.337 |
| sparse-d4 | 1.44.2 | anti | first | 4.496 | 29.272 | 29.731 | 0.15 | 0.98 | 0/3 | 2/3 | 25.235 | -0.222 |
| sparse-d4 | 1.44.2 | anti | repeat | 3.260 | 6.815 | 7.253 | 0.45 | 0.94 | 0/3 | 2/3 | 3.559 | -0.034 |

## Exact PR27 unique 1M restoration anchor

This secondary comparison uses exact PR27 source and its separate native build. Its successful unique-right lookup is charged in full; there is no duplicate fallback in these rows. The principal user comparisons remain PR28 and stock.

| Fixture | Polars | Mode | Call | PR27 ms | Candidate ms | × PR27 | Wins PR27 | Δ PR27 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | first | 24.925 | 16.809 | 1.48 | 6/6 | -8.285 |
| primary-1m-unique | 1.3.0 | semi | repeat | 2.301 | 1.890 | 1.22 | 6/6 | -0.425 |
| primary-1m-unique | 1.3.0 | anti | first | 24.991 | 16.918 | 1.48 | 6/6 | -8.106 |
| primary-1m-unique | 1.3.0 | anti | repeat | 2.473 | 1.876 | 1.32 | 5/6 | -0.560 |
| primary-1m-unique | 1.44.2 | semi | first | 25.339 | 16.946 | 1.50 | 6/6 | -8.503 |
| primary-1m-unique | 1.44.2 | semi | repeat | 2.446 | 3.180 | 0.77 | 0/6 | 0.636 |
| primary-1m-unique | 1.44.2 | anti | first | 25.429 | 16.704 | 1.52 | 6/6 | -8.659 |
| primary-1m-unique | 1.44.2 | anti | repeat | 2.486 | 3.288 | 0.76 | 0/6 | 0.784 |
| confirmation-1m-unique | 1.3.0 | semi | first | 24.787 | 17.253 | 1.44 | 3/3 | -7.674 |
| confirmation-1m-unique | 1.3.0 | semi | repeat | 2.062 | 2.168 | 0.95 | 1/3 | 0.105 |
| confirmation-1m-unique | 1.3.0 | anti | first | 24.604 | 16.674 | 1.48 | 3/3 | -7.813 |
| confirmation-1m-unique | 1.3.0 | anti | repeat | 2.222 | 2.037 | 1.09 | 2/3 | -0.355 |
| confirmation-1m-unique | 1.44.2 | semi | first | 25.430 | 16.950 | 1.50 | 3/3 | -8.423 |
| confirmation-1m-unique | 1.44.2 | semi | repeat | 2.294 | 3.287 | 0.70 | 0/3 | 1.010 |
| confirmation-1m-unique | 1.44.2 | anti | first | 25.289 | 16.974 | 1.49 | 3/3 | -8.306 |
| confirmation-1m-unique | 1.44.2 | anti | repeat | 2.403 | 3.785 | 0.63 | 0/3 | 1.236 |

## First-plus-repeat timed-call totals

Each number is the median of each process’s first call plus its repeat. It excludes the intervening counters, memory inspection, validation and result-release gap; it is not a whole-process or GC-amortized total. This descriptive check reveals shifts between the two call clocks and does not alter qualification.

| Fixture | Polars | Mode | Stock sum ms | PR28 sum ms | Candidate sum ms | PR27 anchor sum ms | Wins stock | Wins PR28 | Δ stock ms | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | 11.375 | 18.683 | 18.826 | 27.142 | 0/6 | 2/6 | 7.366 | 0.074 |
| primary-1m-unique | 1.3.0 | anti | 11.690 | 18.666 | 18.656 | 27.252 | 0/6 | 3/6 | 6.952 | 0.141 |
| primary-1m-unique | 1.44.2 | semi | 8.166 | 20.269 | 20.079 | 27.537 | 0/6 | 4/6 | 11.854 | -0.159 |
| primary-1m-unique | 1.44.2 | anti | 8.398 | 20.478 | 20.028 | 27.626 | 0/6 | 6/6 | 11.740 | -0.484 |
| primary-16m-unique | 1.3.0 | semi | 180.642 | 59.262 | 56.420 | — | 6/6 | 6/6 | -125.670 | -3.398 |
| primary-16m-unique | 1.3.0 | anti | 180.734 | 60.454 | 57.001 | — | 6/6 | 6/6 | -122.591 | -2.710 |
| primary-16m-unique | 1.44.2 | semi | 131.238 | 62.167 | 58.711 | — | 6/6 | 5/6 | -73.570 | -3.124 |
| primary-16m-unique | 1.44.2 | anti | 126.450 | 61.935 | 58.977 | — | 6/6 | 6/6 | -67.136 | -3.842 |
| primary-1m-d4 | 1.3.0 | semi | 11.164 | 18.942 | 18.641 | — | 0/6 | 4/6 | 7.453 | -0.283 |
| primary-1m-d4 | 1.3.0 | anti | 11.446 | 18.467 | 18.408 | — | 0/6 | 2/6 | 7.328 | 0.089 |
| primary-1m-d4 | 1.44.2 | semi | 7.934 | 19.708 | 20.311 | — | 0/6 | 1/6 | 12.478 | 0.305 |
| primary-1m-d4 | 1.44.2 | anti | 7.806 | 20.409 | 20.264 | — | 0/6 | 5/6 | 12.436 | -0.144 |
| primary-16m-d4 | 1.3.0 | semi | 159.538 | 61.597 | 56.629 | — | 6/6 | 5/6 | -103.434 | -3.305 |
| primary-16m-d4 | 1.3.0 | anti | 159.826 | 59.359 | 59.814 | — | 6/6 | 4/6 | -100.991 | -1.257 |
| primary-16m-d4 | 1.44.2 | semi | 104.398 | 62.375 | 57.976 | — | 6/6 | 5/6 | -46.512 | -4.685 |
| primary-16m-d4 | 1.44.2 | anti | 102.183 | 63.215 | 59.389 | — | 6/6 | 6/6 | -44.437 | -4.540 |
| confirmation-1m-unique | 1.3.0 | semi | 11.806 | 18.728 | 19.424 | 27.100 | 0/3 | 1/3 | 7.618 | 0.697 |
| confirmation-1m-unique | 1.3.0 | anti | 11.523 | 18.448 | 18.715 | 26.959 | 0/3 | 0/3 | 7.397 | 0.264 |
| confirmation-1m-unique | 1.44.2 | semi | 7.888 | 19.936 | 20.192 | 27.672 | 0/3 | 0/3 | 12.353 | 0.256 |
| confirmation-1m-unique | 1.44.2 | anti | 7.969 | 20.477 | 20.750 | 27.454 | 0/3 | 1/3 | 12.838 | 0.398 |
| confirmation-16m-unique | 1.3.0 | semi | 184.563 | 62.224 | 57.047 | — | 3/3 | 3/3 | -124.804 | -2.856 |
| confirmation-16m-unique | 1.3.0 | anti | 179.723 | 62.011 | 58.846 | — | 3/3 | 3/3 | -120.877 | -2.676 |
| confirmation-16m-unique | 1.44.2 | semi | 125.922 | 64.566 | 57.035 | — | 3/3 | 3/3 | -68.965 | -8.560 |
| confirmation-16m-unique | 1.44.2 | anti | 133.675 | 63.946 | 58.249 | — | 3/3 | 3/3 | -75.426 | -4.882 |
| confirmation-1m-d4 | 1.3.0 | semi | 10.584 | 18.806 | 19.158 | — | 0/3 | 0/3 | 8.314 | 0.847 |
| confirmation-1m-d4 | 1.3.0 | anti | 11.320 | 18.693 | 18.491 | — | 0/3 | 2/3 | 7.022 | -0.356 |
| confirmation-1m-d4 | 1.44.2 | semi | 7.673 | 19.724 | 20.151 | — | 0/3 | 0/3 | 12.478 | 0.427 |
| confirmation-1m-d4 | 1.44.2 | anti | 7.735 | 20.216 | 20.077 | — | 0/3 | 2/3 | 12.341 | -0.139 |
| confirmation-16m-d4 | 1.3.0 | semi | 158.929 | 59.026 | 56.153 | — | 3/3 | 2/3 | -100.972 | -3.281 |
| confirmation-16m-d4 | 1.3.0 | anti | 154.983 | 61.454 | 59.606 | — | 3/3 | 3/3 | -94.926 | -2.056 |
| confirmation-16m-d4 | 1.44.2 | semi | 103.189 | 62.233 | 58.098 | — | 3/3 | 2/3 | -41.823 | -0.516 |
| confirmation-16m-d4 | 1.44.2 | anti | 102.904 | 65.763 | 60.859 | — | 3/3 | 3/3 | -40.221 | -4.904 |
| null-equal-1m-d4 | 1.3.0 | semi | 11.333 | 19.428 | 18.353 | — | 0/3 | 2/3 | 7.082 | -1.013 |
| null-equal-1m-d4 | 1.3.0 | anti | 10.989 | 19.036 | 19.217 | — | 0/3 | 2/3 | 7.542 | -0.265 |
| null-equal-1m-d4 | 1.44.2 | semi | 7.794 | 20.741 | 20.188 | — | 0/3 | 2/3 | 12.394 | -0.554 |
| null-equal-1m-d4 | 1.44.2 | anti | 7.604 | 19.892 | 19.754 | — | 0/3 | 2/3 | 12.010 | -0.123 |
| null-equal-16m-d4 | 1.3.0 | semi | 157.973 | 60.183 | 56.169 | — | 3/3 | 3/3 | -101.732 | -4.014 |
| null-equal-16m-d4 | 1.3.0 | anti | 162.500 | 61.465 | 58.665 | — | 3/3 | 2/3 | -107.267 | -2.189 |
| null-equal-16m-d4 | 1.44.2 | semi | 104.871 | 62.506 | 59.057 | — | 3/3 | 3/3 | -45.814 | -3.477 |
| null-equal-16m-d4 | 1.44.2 | anti | 105.427 | 61.712 | 59.546 | — | 3/3 | 3/3 | -46.602 | -1.400 |
| dense-d16 | 1.3.0 | semi | 10.597 | 18.988 | 19.083 | — | 0/3 | 2/3 | 8.063 | -0.157 |
| dense-d16 | 1.3.0 | anti | 11.671 | 18.364 | 18.493 | — | 0/3 | 2/3 | 6.934 | -0.374 |
| dense-d16 | 1.44.2 | semi | 7.462 | 19.917 | 20.513 | — | 0/3 | 0/3 | 12.931 | 0.243 |
| dense-d16 | 1.44.2 | anti | 7.609 | 20.495 | 20.205 | — | 0/3 | 3/3 | 12.674 | -0.448 |
| sparse-d4 | 1.3.0 | semi | 11.275 | 33.411 | 34.274 | — | 0/3 | 1/3 | 22.998 | 1.306 |
| sparse-d4 | 1.3.0 | anti | 11.551 | 35.248 | 34.604 | — | 0/3 | 2/3 | 23.035 | -1.063 |
| sparse-d4 | 1.44.2 | semi | 8.013 | 36.657 | 36.492 | — | 0/3 | 2/3 | 28.176 | -0.582 |
| sparse-d4 | 1.44.2 | anti | 7.935 | 36.087 | 36.984 | — | 0/3 | 2/3 | 28.795 | -0.309 |

## Separate naturally GC-enabled steady batches

Per-call times divide each complete batch wall by its call count, then take medians across matched batches. One verified warmup precedes the timer. Intermediate results are released inside the timer; only the warm and final outputs are independently verified. No per-call observer runs inside the timer. These development data are separate from qualification.

| Fixture | Polars | Mode | Calls/batch | PR28 ms/call | Candidate ms/call | PR27 ms/call | × PR28 | Wins PR28 | Δ PR28 ms/call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unique-1m | 1.3.0 | semi | 32 | 1.374 | 1.362 | 1.579 | 1.009 | 2/3 | -0.003 |
| unique-1m | 1.3.0 | anti | 32 | 1.355 | 1.400 | 1.642 | 0.968 | 0/3 | 0.015 |
| primary-1m-d4 | 1.3.0 | semi | 32 | 1.289 | 1.318 | — | 0.978 | 1/3 | 0.029 |
| primary-1m-d4 | 1.3.0 | anti | 32 | 1.374 | 1.375 | — | 0.999 | 1/3 | 0.040 |
| unique-16m | 1.3.0 | semi | 8 | 15.977 | 14.904 | — | 1.072 | 2/2 | -1.073 |
| unique-16m | 1.3.0 | anti | 8 | 16.478 | 15.470 | — | 1.065 | 2/2 | -1.009 |
| primary-16m-d4 | 1.3.0 | semi | 8 | 16.263 | 15.129 | — | 1.075 | 2/2 | -1.135 |
| primary-16m-d4 | 1.3.0 | anti | 8 | 16.212 | 14.985 | — | 1.082 | 2/2 | -1.227 |
| unique-1m | 1.44.2 | semi | 32 | 1.334 | 1.413 | 1.686 | 0.944 | 1/3 | 0.079 |
| unique-1m | 1.44.2 | anti | 32 | 1.417 | 1.352 | 1.703 | 1.048 | 2/3 | -0.010 |
| primary-1m-d4 | 1.44.2 | semi | 32 | 1.416 | 1.330 | — | 1.064 | 2/3 | -0.085 |
| primary-1m-d4 | 1.44.2 | anti | 32 | 1.366 | 1.398 | — | 0.977 | 0/3 | 0.032 |
| unique-16m | 1.44.2 | semi | 8 | 15.699 | 15.055 | — | 1.043 | 1/2 | -0.643 |
| unique-16m | 1.44.2 | anti | 8 | 16.444 | 14.579 | — | 1.128 | 2/2 | -1.865 |
| primary-16m-d4 | 1.44.2 | semi | 8 | 15.557 | 14.602 | — | 1.065 | 2/2 | -0.955 |
| primary-16m-d4 | 1.44.2 | anti | 8 | 16.565 | 15.063 | — | 1.100 | 2/2 | -1.502 |

## Separate warm path replay

One instrumented replay follows a verified warmup for each row. Host wall spans include imports and waits, not isolated GPU device durations. Both PR28 and the candidate call membership once and host filter once, with zero stock fallback. Replay timing is qualitative path evidence; it is not substituted for formal repeats or used for causal timing subtraction.

| Fixture | Polars | Mode | Arm | Total ms | Native/import ms | Host filter ms | Fallback calls | GPU dispatches | Copied MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | 1.3.0 | semi | pr28 | 1.895 | 1.297 | 0.585 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.3.0 | semi | candidate | 2.553 | 1.941 | 0.597 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.3.0 | anti | pr28 | 1.953 | 1.302 | 0.604 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.3.0 | anti | candidate | 2.000 | 1.310 | 0.657 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.44.2 | semi | pr28 | 2.406 | 1.691 | 0.700 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.44.2 | semi | candidate | 1.825 | 1.193 | 0.617 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.44.2 | anti | pr28 | 1.940 | 1.205 | 0.695 | 0 | 2 | 9.572 |
| primary-1m-unique | 1.44.2 | anti | candidate | 2.272 | 1.644 | 0.585 | 0 | 2 | 9.572 |
| primary-16m-unique | 1.3.0 | semi | pr28 | 20.093 | 11.689 | 8.374 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.3.0 | semi | candidate | 15.947 | 7.791 | 8.127 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.3.0 | anti | pr28 | 20.266 | 11.876 | 8.226 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.3.0 | anti | candidate | 16.522 | 7.906 | 8.219 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.44.2 | semi | pr28 | 18.283 | 10.266 | 7.988 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.44.2 | semi | candidate | 15.697 | 7.541 | 8.128 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.44.2 | anti | pr28 | 19.284 | 11.122 | 8.032 | 0 | 2 | 153.171 |
| primary-16m-unique | 1.44.2 | anti | candidate | 16.280 | 7.884 | 8.259 | 0 | 2 | 153.171 |
| primary-1m-d4 | 1.3.0 | semi | pr28 | 1.899 | 1.236 | 0.647 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.3.0 | semi | candidate | 1.884 | 1.310 | 0.559 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.3.0 | anti | pr28 | 1.665 | 0.973 | 0.653 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.3.0 | anti | candidate | 1.963 | 1.285 | 0.633 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | semi | pr28 | 1.670 | 0.977 | 0.676 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | semi | candidate | 1.997 | 1.336 | 0.644 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | anti | pr28 | 2.421 | 1.752 | 0.628 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | anti | candidate | 2.040 | 1.311 | 0.682 | 0 | 2 | 9.580 |
| primary-16m-d4 | 1.3.0 | semi | pr28 | 19.198 | 11.168 | 8.006 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.3.0 | semi | candidate | 15.642 | 7.042 | 8.572 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.3.0 | anti | pr28 | 19.080 | 10.586 | 8.329 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.3.0 | anti | candidate | 15.980 | 7.359 | 8.225 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | semi | pr28 | 18.785 | 10.683 | 8.074 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | semi | candidate | 15.454 | 7.428 | 8.001 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | anti | pr28 | 18.753 | 10.412 | 8.209 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | anti | candidate | 16.068 | 7.692 | 8.158 | 0 | 2 | 153.354 |

## Subsequent exploratory checks: both alternatives rejected

After V2 failed qualification, one bounded V3 screen combined the execution hint with public per-Series filtering. It used the formal coordinator’s job construction, working directory, import path, precompilation and preflight behavior on exposed primary inputs. This is a separate development screen, not a new confirmation or a revision of the V2 gate. All 128 first/repeat outputs matched the oracle. Every 16M first and repeat median lost against PR28, with zero of two matched wins in each cell. Wider-payload and additional steady expansion were stopped after this broad regression. V3 was rejected.

| V3 fixture | Polars | Mode | Call | PR28 ms | V3 ms | × PR28 | Wins PR28 | Δ PR28 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-16m-d4 | 1.3.0 | anti | first | 42.725 | 53.935 | 0.792 | 0/2 | 11.209 |
| primary-16m-d4 | 1.3.0 | anti | repeat | 19.768 | 26.703 | 0.740 | 0/2 | 6.934 |
| primary-16m-d4 | 1.3.0 | semi | first | 39.918 | 52.493 | 0.760 | 0/2 | 12.575 |
| primary-16m-d4 | 1.3.0 | semi | repeat | 18.988 | 27.282 | 0.696 | 0/2 | 8.295 |
| primary-16m-d4 | 1.44.2 | anti | first | 42.868 | 55.248 | 0.776 | 0/2 | 12.380 |
| primary-16m-d4 | 1.44.2 | anti | repeat | 21.136 | 29.162 | 0.725 | 0/2 | 8.027 |
| primary-16m-d4 | 1.44.2 | semi | first | 40.072 | 55.301 | 0.725 | 0/2 | 15.229 |
| primary-16m-d4 | 1.44.2 | semi | repeat | 21.459 | 28.610 | 0.750 | 0/2 | 7.151 |
| primary-16m-unique | 1.3.0 | anti | first | 39.953 | 53.035 | 0.753 | 0/2 | 13.082 |
| primary-16m-unique | 1.3.0 | anti | repeat | 19.314 | 27.913 | 0.692 | 0/2 | 8.599 |
| primary-16m-unique | 1.3.0 | semi | first | 42.774 | 53.115 | 0.805 | 0/2 | 10.341 |
| primary-16m-unique | 1.3.0 | semi | repeat | 18.474 | 27.287 | 0.677 | 0/2 | 8.813 |
| primary-16m-unique | 1.44.2 | anti | first | 40.420 | 51.963 | 0.778 | 0/2 | 11.543 |
| primary-16m-unique | 1.44.2 | anti | repeat | 21.394 | 31.725 | 0.674 | 0/2 | 10.332 |
| primary-16m-unique | 1.44.2 | semi | first | 40.056 | 57.674 | 0.695 | 0/2 | 17.618 |
| primary-16m-unique | 1.44.2 | semi | repeat | 19.070 | 28.790 | 0.662 | 0/2 | 9.721 |
| primary-1m-d4 | 1.3.0 | anti | first | 16.712 | 16.933 | 0.987 | 0/2 | 0.221 |
| primary-1m-d4 | 1.3.0 | anti | repeat | 2.207 | 2.036 | 1.084 | 2/2 | -0.171 |
| primary-1m-d4 | 1.3.0 | semi | first | 16.558 | 16.969 | 0.976 | 0/2 | 0.411 |
| primary-1m-d4 | 1.3.0 | semi | repeat | 2.092 | 2.277 | 0.919 | 0/2 | 0.185 |
| primary-1m-d4 | 1.44.2 | anti | first | 17.002 | 16.399 | 1.037 | 2/2 | -0.603 |
| primary-1m-d4 | 1.44.2 | anti | repeat | 3.302 | 3.475 | 0.950 | 0/2 | 0.173 |
| primary-1m-d4 | 1.44.2 | semi | first | 17.061 | 16.801 | 1.015 | 2/2 | -0.260 |
| primary-1m-d4 | 1.44.2 | semi | repeat | 3.567 | 3.216 | 1.109 | 2/2 | -0.351 |
| primary-1m-unique | 1.3.0 | anti | first | 16.250 | 16.981 | 0.957 | 0/2 | 0.731 |
| primary-1m-unique | 1.3.0 | anti | repeat | 1.905 | 1.950 | 0.977 | 1/2 | 0.045 |
| primary-1m-unique | 1.3.0 | semi | first | 16.280 | 16.811 | 0.968 | 0/2 | 0.531 |
| primary-1m-unique | 1.3.0 | semi | repeat | 1.887 | 1.965 | 0.960 | 1/2 | 0.078 |
| primary-1m-unique | 1.44.2 | anti | first | 16.786 | 16.646 | 1.008 | 2/2 | -0.140 |
| primary-1m-unique | 1.44.2 | anti | repeat | 3.091 | 3.039 | 1.017 | 2/2 | -0.052 |
| primary-1m-unique | 1.44.2 | semi | first | 16.781 | 16.620 | 1.010 | 1/2 | -0.161 |
| primary-1m-unique | 1.44.2 | semi | repeat | 3.460 | 3.038 | 1.139 | 1/2 | -0.422 |

A separate 16-process/32-output path control tested only the additional PR28-root import-path entry on current-Polars unique 1M. It held formal jobs, benchmark working directory and symmetric bytecode preparation fixed. The V2 adapter came from an exact-source overlay at a different path, which is an additional limitation. Adding the path did not reproduce the earlier roughly 2 ms V2 repeats: medians remained 3.157–3.424 ms without it and 3.197–3.293 ms with it. The historical screen/formal discrepancy remains unexplained; this control does not establish a causal contribution for working directory, bytecode state or GC.

| Path-control arm | Mode | Call | No extra path ms | Extra path ms | Extra-path wins | Δ extra−none ms |
| --- | --- | --- | --- | --- | --- | --- |
| pr28 | semi | first | 17.464 | 16.214 | 2/2 | -1.250 |
| pr28 | semi | repeat | 3.678 | 3.434 | 1/2 | -0.244 |
| pr28 | anti | first | 17.041 | 16.545 | 2/2 | -0.496 |
| pr28 | anti | repeat | 3.089 | 3.478 | 0/2 | 0.388 |
| v2 | semi | first | 16.925 | 16.672 | 1/2 | -0.253 |
| v2 | semi | repeat | 3.157 | 3.197 | 1/2 | 0.040 |
| v2 | anti | first | 16.585 | 16.914 | 0/2 | 0.330 |
| v2 | anti | repeat | 3.424 | 3.293 | 1/2 | -0.132 |

## Actual fixture cardinalities

Nominal duplication is distinguished from actual valid build keys; the oracle uses actual surviving keys and right-null presence. The equal-null pairs reuse exactly the primary input frames.

| Fixture | Domain | Nulls equal | Left rows | Build rows | Valid distinct | Build nulls | Valid multiplicity | Semi rows | Anti rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-unique | dense | False | 1048576 | 131072 | 131071 | 1 | 1–1 | 522229 | 526347 |
| primary-16m-unique | dense | False | 16777216 | 2097152 | 2097151 | 1 | 1–1 | 8359569 | 8417647 |
| primary-1m-d4 | dense | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522247 | 526329 |
| primary-16m-d4 | dense | False | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8359707 | 8417509 |
| confirmation-1m-unique | dense | False | 1048576 | 131072 | 131071 | 1 | 1–1 | 521759 | 526817 |
| confirmation-16m-unique | dense | False | 16777216 | 2097152 | 2097151 | 1 | 1–1 | 8358312 | 8418904 |
| confirmation-1m-d4 | dense | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 521736 | 526840 |
| confirmation-16m-d4 | dense | False | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8358275 | 8418941 |
| null-equal-1m-d4 | dense | True | 1048576 | 131072 | 32764 | 16 | 4–4 | 526328 | 522248 |
| null-equal-16m-d4 | dense | True | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8424988 | 8352228 |
| dense-d16 | dense | False | 1048576 | 131072 | 8191 | 16 | 16–16 | 522247 | 526329 |
| sparse-d4 | sparse | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522247 | 526329 |

## Implementation and interpretation

The measured Python change passes the selected execution route into the existing per-chunk Arrow importer used by membership. GPU queries pass the GPU execution hint to the existing snapshot importer; CPU and AUTO retain their previous import behavior. It does not pack chunks, add a prepared membership index, change the membership kernels, alter the allocator threshold, change global garbage-collection policy, or tune startup. The native membership still produces a packed Boolean mask and Polars performs the final host filter. Both keys are imported again for each call, and right payloads remain irrelevant to semi/anti output.

The shared native copy implementation parallelizes a qualifying cached allocation only at 8 MiB or larger, evaluated per buffer. The four chunks of the 1M fixture are below that threshold; the 16M chunks can qualify. Consequently, any improvement in the 1M first-repeat measurement is not evidence of faster GPU kernels or native parallel copying. Its historical regression is sensitive to Python garbage-collection phase and to process imports outside the timed call. The separate naturally GC-enabled batch diagnostic is needed to distinguish that result from sustained throughput.

### Original worker and independent oracle

Every formal timed child runs the unchanged `bench.polars_relational.duplicate_membership` module entrypoint and first/repeat sequence. The new coordinator is not imported by that child. Source hashes prove worker-file byte identity with PR28; they do not establish identical interpreter or GC state across differently launched experiments. This matters because an earlier instrumented launcher imported additional Python helpers even for its nominally unwrapped arm and did not reproduce the slowdown. That diagnostic is retained with its limitation; it is not used to qualify the fix. Direct runs of the original module reproduced the historical slowdown. GC callback/count probes changed collection timing into the inter-call gap, so they support sensitivity to observation and GC phase without directly locating a collection inside the unmodified slow repeat.

The main matrix promotes both unique-right and dense factor-four duplicate builds to primary and confirmation workloads at 1,048,576 and 16,777,216 probe rows. Build size is one eighth of probe size. Both frames are ordinary mutable Polars inputs with four independently bounded chunks per column, nullable keys and nullable numeric payload. Main tests use `nulls_equal=False`; separate controls cover equal nulls at both sizes, factor-16 duplication at 1M, and positive widely spaced sparse keys at 1M. Negative and signed-extreme keys remain semantic-test coverage, not a timed distribution.

The independent NumPy oracle derives membership from actual surviving, valid right keys and right-null presence. It does not assume the requested duplicate factor guarantees any particular dense domain. Before formal timing, both stock Polars versions matched complete ordered output hashes, schema and null counts for every fixture. Eight primary/control fixtures are byte-identical to the previously frozen PR28 bank. Four confirmation fixtures use the new seed 20270301. Actual cardinalities and both output hashes remain inspectable in the bank.

### Fixed scope, exposure and qualification

The policy was recorded before candidate timing. It specifies six primary blocks, three confirmation blocks and three control blocks, both versions and both semi/anti modes. The main arms are stock, exact PR28 and the candidate. Exact PR27 is an additional restoration anchor only for unique 1M inputs, in every primary and confirmation block. This gives 612 fresh timing processes and 1,224 verified first/repeat outputs, plus 32 separate warm path replays. The source/reference/library identities and randomized schedule are pinned; no sample is silently discarded.

The established regression inputs use seed 20270220. Development deliberately reused those inputs in the two bounded screens. A retained clarification records this intentional reuse while the first screen was running, before the primary review of its results. Primary results are development-exposed. Confirmation seed 20270301 was untouched by the screens. The initial phase probe used seed 20270221; direct original-worker and GC reproduction probes used seed 20270220. All screen, attribution and steady samples are excluded from formal qualification; the original gate thresholds remain unchanged.

For Polars 1.44.2 unique 1M repeats, both modes in both schedules must have a candidate median at least 10% below PR28 and no more than `max(10%, 0.15 ms)` above the matched exact PR27 median. All four target cells must pass both checks. All 16 main duplicate repeat cells must stay within `max(5%, 0.20 ms)` of PR28. Functional and ownership checks are also required. First calls, stock comparisons, other unique cells and controls are reported without adding a hidden retention threshold or routing promise. All calculations use full-precision medians; rounding is only for display.

### Cost boundaries and controls

Common dependencies and ordinary source frames exist before the first clock for every arm. Native first use starts before importing the public `prepare_polars()` API, includes startup, lazy join resolution, key conversion/import, native work and waiting, Boolean export, and the fully materialized host result. Stock runs a single lazy semi/anti query with the same left ordering requirement and full collection inside its clock. All native arms use their public default route. Exact PR27's unique anchor succeeds natively; it does not use duplicate fallback. PR28 and the candidate both use duplicate-tolerant membership without stock fallback.

Counters, memory inspection, full result validation and result release occur outside the call clocks, in the original first-to-repeat sequence. The second call reuses ordinary input frames but reimports keys and rebuilds membership state. It is one repeat, not a throughput estimate or a prepared-index query. The additional first-plus-repeat metric is the sum of these two timed call intervals; it excludes their observer/verification gap and is descriptive only. This exposes shifts between first and repeat without pretending to include all Python or garbage-collection work.

The separate warm replays instrument native/import/export and host-filter intervals. They verify route, dispatch, copy and materialization behavior, but their times are not subtracted from formal results or treated as measured GPU-device durations. There is no dedicated CPU performance arm this round; CPU semantics and route preservation are tested separately.

### Development alternatives and steady diagnostic

The first packed-snapshot candidate improved some repeats but regressed older-Polars unique 1M and added first-call cost. It was rejected. The V2 candidate selected for formal qualification only changes the execution-aware per-chunk import route. Both 64-worker screens and their source snapshots are preserved; no screen sample enters the formal statistics. Although they use the same original worker source and call sequence, their launcher preludes differ from the formal run: screens use the PR28 working directory and an additional PR28-root `PYTHONPATH` entry, while formal workers use the candidate benchmark directory and only the selected adapter path. Formal orchestration explicitly precompiles package bytecode; the screens did not. Job labels and JSON key order also differ. The contribution of each difference to GC phase or timing is unproven. This prevents treating screen-to-formal differences as a controlled one-variable experiment. The formal comparison itself applies one benchmark working directory and symmetric bytecode preparation across all arms, and its failed gate remains valid.

The steady diagnostic uses 92 fresh batches: 60 one-million-row batches of 32 calls and 32 sixteen-million-row batches of eight calls, totaling 2,176 timed calls. One warm result per batch is verified before timing. The outer batch clock includes calls and releases all intermediate results; the final result is verified after timing. Thus there are 184 verified warm/final outputs, not 2,176 individually hashed outputs. There are no per-call counters or forced collections inside the batch; pre/post observers can still shift GC phase. GC remains naturally enabled. Only six collections occurred inside these batches, all generation-one collections for the current-Polars PR27 unique anchor; neither PR28 nor the candidate collected inside their timed batches. This is not proof of fully amortized GC costs for both candidate arms.

The steady evidence shows no consistent 1M throughput improvement over PR28: three of eight median cells and nine of 24 matched pairs favor the candidate, with ratios 0.944–1.064×. All eight 16M median cells improve, by 1.043–1.128×, with 15 of 16 matched wins. Both PR28 and the candidate outperform the PR27 unique 1M steady anchor. These findings limit the interpretation of the deliberately reproduced first-repeat regression.

### Native provenance

Candidate and PR28 use the very same `dm28-metal` library and archive, with their original build receipt pinned to implementation commit `5980e9046dcfe0d63c3b29ce7de0c56d5f3f8b4c`. The feature reference is final PR28 commit `8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683`. A separate proof matches all 242 native/test inputs across that original build, exact PR28, and the candidate, and verifies the retained CPU artifact. Reused prior native checks are identified as such; the benchmark core is not relabeled as a new candidate build. Exact PR27 uses its separate fresh PR27-origin build and receipt. A newly built complete candidate wheel is validated separately from the retained benchmark core.

## Validation scope

For measured V2, the complete Polars suites pass on both versions: 118 tests with the Metal core, and 103 tests run with the CPU core including 17 expected skips. The focused 21-test join suites pass in all four version/backend combinations. They cover semantic output, execution routing, independent ownership, fallback behavior of unaffected paths, null policies and duplicate membership.

A newly built V2 wheel matches the measured source and passes package/behavior smoke checks on both versions. Its archive-placement tests pass five cases on each version. The new wheel is a separate artifact from the reused benchmark core. Prior PR28 native CTests (45 Metal, 24 CPU) and Arrow/S1 suites (219 tests each, with two Metal and 42 CPU skips) are explicitly reused after source/artifact equality proof; no fresh native CTest or S1 run is claimed here.

The new coordinator also passes a one-block tiny-fixture smoke: 92 original worker processes, 184 complete first/repeat outputs and 16 independent warm replays. Those clocks are correctness evidence only. The final formal matrix verifies every complete ordered output against the frozen independent oracle and checks schedule, source, timer, copy and dispatch invariants. No global GC disable or runtime tuning is introduced by this change.

After rejecting V2 and V3, the adapter, tests and native/build inputs were restored byte-for-byte to PR28. The restored 19-test focused suite passes in all four version/backend combinations; full restored suites pass 116 Metal tests per version and run 101 CPU tests per version with 17 expected skips. The retained PR28 wheel matches the restored Python runtime. This final validation is a separate receipt from measured V2 and does not relabel its rejected wheel or native-origin evidence.

## Environment and identities

| Item | Value |
| --- | --- |
| Machine | Apple M4 Max, macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Python / NumPy / PyArrow | 3.13.3 / 2.5.2 / 20.0.0 |
| Polars | 1.3.0 and 1.44.2; UInt32 index; 16 threads |
| Candidate commit | 26ee4626087de2753824dc0cb324fc1bf5783756 |
| Exact PR28 commit | 8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683 |
| Exact PR27 anchor | a8f5f543f05b390e569e8a317d31e1b1f9b7664e |
| Common-core build origin | 5980e9046dcfe0d63c3b29ce7de0c56d5f3f8b4c |
| Formal UTC | 2026-11-08T02:33:53.585008+00:00 to 2026-11-08T02:40:43.800530+00:00 |
| pr28 library SHA-256 | 44c239a3c35c67a9272d3e03bd0ec436078c2ce1bbf94a878ea07365b3a9c076 |
| pr28 archive SHA-256 | 67f4eba178fa0d2af11aa16ca14588c0ba3fecf3321c2ffc10a0c267c68cff78 |
| pr27 library SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| pr27 archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |

## Reproduction

Pin the measured candidate, exact PR28 and the secondary PR27 anchor in separate worktrees. Use one shared core for the candidate and PR28 because their native sources are identical, and a separate PR27 core. The following rebuilds a new PR28-equivalent common core and records that new build honestly; the archived measurements instead reused the original PR28 implementation build identified above. Toolchain changes can change binary or archive bytes and must not be relabeled as the measured artifacts.

Run from the repository revision containing this report, with Python 3.13.3 and unused output paths. The receipt writer is extracted from the evidence bundle. Regenerating the old bank first allows dependency fingerprints to be checked in the current reproduction environment while still proving the established primary/control inputs are identical.

```sh
repo_root="$(git rev-parse --show-toplevel)"
git worktree add --detach "$repo_root/.build/mr29-reproduce" 26ee4626087de2753824dc0cb324fc1bf5783756
git worktree add --detach "$repo_root/.build/mr29-reproduce-pr28" 8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683
git worktree add --detach "$repo_root/.build/mr29-reproduce-pr27" a8f5f543f05b390e569e8a317d31e1b1f9b7664e
python3 - "$repo_root" <<'PY'
import gzip, json, sys
from pathlib import Path
root = Path(sys.argv[1])
bundle = json.loads(gzip.decompress((root / "bench/results/polars-relational/m4-max-2026-11-07-membership-import-audit-evidence.json.gz").read_bytes()))
(root / ".build/mr29-reproduce-receipt.py").write_text(bundle["files"]["dm28-build-receipt.py"]["text"])
PY
cmake -S "$repo_root/.build/mr29-reproduce-pr28" -B "$repo_root/.build/mr29-reproduce-common-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/mr29-reproduce-common-metal" -j 6
ctest --test-dir "$repo_root/.build/mr29-reproduce-common-metal" --output-on-failure > "$repo_root/.build/mr29-reproduce-common-ctest.log"
python3 "$repo_root/.build/mr29-reproduce-receipt.py" --source "$repo_root/.build/mr29-reproduce-pr28" --build "$repo_root/.build/mr29-reproduce-common-metal" --commit 8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683 --ctest-log "$repo_root/.build/mr29-reproduce-common-ctest.log" --tests 45 --metal
cmake -S "$repo_root/.build/mr29-reproduce-pr27" -B "$repo_root/.build/mr29-reproduce-anchor-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/mr29-reproduce-anchor-metal" -j 6
ctest --test-dir "$repo_root/.build/mr29-reproduce-anchor-metal" --output-on-failure > "$repo_root/.build/mr29-reproduce-anchor-ctest.log"
python3 "$repo_root/.build/mr29-reproduce-receipt.py" --source "$repo_root/.build/mr29-reproduce-pr27" --build "$repo_root/.build/mr29-reproduce-anchor-metal" --commit a8f5f543f05b390e569e8a317d31e1b1f9b7664e --ctest-log "$repo_root/.build/mr29-reproduce-anchor-ctest.log" --tests 45 --metal
python3 -m venv "$repo_root/.build/mr29-reproduce-min"
python3 -m venv "$repo_root/.build/mr29-reproduce-current"
"$repo_root/.build/mr29-reproduce-min/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.3.0
"$repo_root/.build/mr29-reproduce-current/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.44.2
cd "$repo_root/.build/mr29-reproduce-pr28"
"$repo_root/.build/mr29-reproduce-current/bin/python" -B -m bench.polars_relational.duplicate_membership \
  --python "$repo_root/.build/mr29-reproduce-min/bin/python" --python "$repo_root/.build/mr29-reproduce-current/bin/python" \
  --freeze-oracles "$repo_root/.build/mr29-reproduce-pr28-oracles.json.gz" --threads 16
cd "$repo_root/.build/mr29-reproduce"
"$repo_root/.build/mr29-reproduce-current/bin/python" -B -m bench.polars_relational.membership_regression \
  --python "$repo_root/.build/mr29-reproduce-min/bin/python" --python "$repo_root/.build/mr29-reproduce-current/bin/python" \
  --pr28-oracles "$repo_root/.build/mr29-reproduce-pr28-oracles.json.gz" \
  --freeze-oracles "$repo_root/.build/mr29-reproduce-oracles.json.gz" --threads 16
"$repo_root/.build/mr29-reproduce-current/bin/python" -B -m bench.polars_relational.membership_regression \
  --python "$repo_root/.build/mr29-reproduce-min/bin/python" --python "$repo_root/.build/mr29-reproduce-current/bin/python" \
  --reference-tree "$repo_root/.build/mr29-reproduce-pr28" \
  --reference-library "$repo_root/.build/mr29-reproduce-common-metal/libmetalarrow.dylib" \
  --anchor-tree "$repo_root/.build/mr29-reproduce-pr27" \
  --anchor-library "$repo_root/.build/mr29-reproduce-anchor-metal/libmetalarrow.dylib" \
  --library "$repo_root/.build/mr29-reproduce-common-metal/libmetalarrow.dylib" \
  --oracle-bank "$repo_root/.build/mr29-reproduce-oracles.json.gz" \
  --primary-blocks 6 --confirmation-blocks 3 --control-blocks 3 --seed 20270302 --threads 16 \
  --out "$repo_root/.build/mr29-reproduced.json.gz"
```

The coordinator clears inherited native/Polars settings, selects the exact adapter tree and core for every arm, compiles package bytecode, and performs symmetric fresh-process preflights before measurement. It refuses existing result/bank paths. Timed children use the unchanged original PR28 module entrypoint. The archived outer driver additionally guards exact HEADs, sources, core/build/archive receipts, functional manifest, banks and policy before and after the complete run. Adapt only local paths and honestly recorded rebuilt-core provenance when reproducing those guards. Explicit library selection includes core loading cost but does not benchmark package discovery.

## Inspectable evidence

- [Complete formal samples, counters and source maps](m4-max-2026-11-07-membership-import.json.gz)
- [Independent oracle bank](m4-max-2026-11-07-membership-import-oracles.json.gz)
- [Independent raw audit](m4-max-2026-11-07-membership-import-audit-summary.json)
- [Original predeclared policy](m4-max-2026-11-07-membership-import-policy.json)
- [Primary-screen exposure amendment](m4-max-2026-11-07-membership-import-screen-scope.json)
- [Full-precision qualification result](m4-max-2026-11-07-membership-import-performance-result.json)
- [Before/after source and artifact guards](m4-max-2026-11-07-membership-import-identities.json)
- [Rejected V2 functional and wheel validation](m4-max-2026-11-07-membership-import-validation.json)
- [Restored PR28 runtime validation](m4-max-2026-11-07-membership-import-restoration-validation.json)
- [Native source-equivalence proof](m4-max-2026-11-07-membership-import-native-equivalence.json)
- [Immutable shared PR28-origin build](m4-max-2026-11-07-membership-import-shared-core-build.json)
- [Separate exact PR27 build](m4-max-2026-11-07-membership-import-anchor-build.json)
- [Rejected packed-import screen](m4-max-2026-11-07-membership-import-screen-v1.json.gz)
- [Selected per-chunk-import screen](m4-max-2026-11-07-membership-import-screen-v2.json.gz)
- [Rejected per-Series V3 screen](m4-max-2026-11-07-membership-import-screen-v3.json.gz)
- [Launcher-difference reconstruction](m4-max-2026-11-07-membership-import-prelude-comparison.json)
- [Bounded import-path control](m4-max-2026-11-07-membership-import-prelude-control.json.gz)
- [Naturally GC-enabled steady batches](m4-max-2026-11-07-membership-import-steady.json.gz)
- [Independent screen/steady audit](m4-max-2026-11-07-membership-import-diagnostic-audit.json)
- [First-plus-repeat derived totals](m4-max-2026-11-07-membership-import-combined-call-summary.json)
- [Executed diagnostic/orchestration/audit sources](m4-max-2026-11-07-membership-import-audit-evidence.json.gz)
- [Independent raw recomputation](m4-max-2026-11-07-membership-import-independent-audit.json)
