# Native duplicate-tolerant Polars semi/anti membership

Semi and anti joins now handle duplicate right keys natively. The new operation produces a packed, non-null Boolean membership mask; Polars still filters and materializes the left frame in source order. This replaces PR #27's attempted unique lookup followed by stock fallback for duplicate builds. The scope remains one same-named `Int64` key; duplicate-expanding inner/left joins and a general lazy engine are not added.

On the main factor-four duplicate fixtures, **all 32 first/repeat medians improve over exact PR #27**, with **192/192 matched-call wins**, across primary and confirmation, both sizes and both Polars versions. Repeat speedups over PR #27 span **1.37×–4.56×**. At **16M**, both first use and repeat also beat a single equivalent stock query on both versions: primary repeat speedups are **2.16×–3.91×**, and confirmation **2.29×–4.18×**. Startup, imports, failed lookup/fallback where applicable, waiting and full materialization remain inside the corresponding clocks.

The smaller workloads still have limits. **Every 1M first call loses to stock**, including all controls. On current Polars, main 1M repeats are near a tie with stock: semi loses both primary and confirmation medians, and anti loses confirmation. The confirmation results are **3.255 versus 3.227 ms** for semi and **3.373 versus 3.295 ms** for anti, each with only **1/4** paired stock wins. Main repeats win 13/16 marginal-median cells and 80/96 matched trials against stock, so they do not establish a universal advantage over stock.

There is a material regression on already unique builds. In the three-block **1M/Polars 1.44.2 unique-right** controls, repeats increase from **2.078 to 3.416 ms for semi** and **2.087 to 3.289 ms for anti** versus PR #27, with **0/3** paired wins for each. PR #27 uses successful native lookup on these controls, not fallback. Other unique-right controls also have mixed small-sample pairings: old-version 1M anti wins only 1/3 pairs despite its slightly lower marginal median. The new default path therefore does not establish performance non-regression for already supported unique-key workloads.

Sparse keys expose another limit. All four sparse repeat medians lose to stock, and the current-version sparse semi repeat also loses its marginal-median comparison to PR #27: **7.081 versus 6.811 ms**, despite **2/3** paired wins and a favorable median paired difference. Current sparse stock medians are **3.232 ms semi / 3.372 ms anti**, versus **7.081 / 6.552 ms** for the candidate. Equal-null and factor-16 controls also retain current-version 1M stock losses in the complete tables below. These descriptive controls preclude a blanket speedup or optimal-routing claim.

All **1,056 timed outputs and 16 separate replay outputs** match the independently frozen full-column oracle, including null semantics, multiplicity, schema and left order. The separate warm replays prove exactly one stock fallback in the old duplicate path and none in the candidate, with actual native GPU dispatch and fresh key copies in both. Some 1M replay timings are faster than the formal repeats; they serve as qualitative path evidence and are not subtracted from, or used to explain quantitatively, the formal timing differences. The feature is retained for its verified native duplicate-membership capability, with all slower cells disclosed under the prespecified functional policy.

## Complete ordered first/repeat comparisons

Times are milliseconds. First use includes public startup, imports and complete materialization; repeats import/rebuild state on the same ordinary source frames. `× stock` and `× PR27` are matched marginal-median ratios, with values above 1 favoring the candidate. Wins retain matched block pairing. Paired differences below are candidate minus comparator; negative values favor the candidate. Rounding is for display only.

### Primary (8 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR27 ms | Candidate ms | × stock | × PR27 | Wins stock | Wins PR27 | Δ stock ms | Δ PR27 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-d4 | 1.3.0 | semi | first | 6.123 | 21.818 | 16.979 | 0.36 | 1.29 | 0/8 | 8/8 | 10.742 | -5.119 |
| primary-1m-d4 | 1.3.0 | semi | repeat | 5.362 | 6.560 | 1.958 | 2.74 | 3.35 | 8/8 | 8/8 | -3.290 | -4.659 |
| primary-1m-d4 | 1.3.0 | anti | first | 6.196 | 21.294 | 17.145 | 0.36 | 1.24 | 0/8 | 8/8 | 11.144 | -4.336 |
| primary-1m-d4 | 1.3.0 | anti | repeat | 5.317 | 6.824 | 2.059 | 2.58 | 3.31 | 8/8 | 8/8 | -3.477 | -4.517 |
| primary-1m-d4 | 1.44.2 | semi | first | 4.639 | 20.094 | 17.511 | 0.26 | 1.15 | 0/8 | 8/8 | 12.766 | -2.778 |
| primary-1m-d4 | 1.44.2 | semi | repeat | 3.156 | 4.642 | 3.274 | 0.96 | 1.42 | 1/8 | 8/8 | 0.082 | -1.274 |
| primary-1m-d4 | 1.44.2 | anti | first | 4.479 | 19.814 | 17.354 | 0.26 | 1.14 | 0/8 | 8/8 | 12.770 | -2.345 |
| primary-1m-d4 | 1.44.2 | anti | repeat | 3.352 | 4.538 | 3.241 | 1.03 | 1.40 | 5/8 | 8/8 | -0.106 | -0.931 |
| primary-16m-d4 | 1.3.0 | semi | first | 83.735 | 108.522 | 41.705 | 2.01 | 2.60 | 8/8 | 8/8 | -41.995 | -66.236 |
| primary-16m-d4 | 1.3.0 | semi | repeat | 77.482 | 84.770 | 19.833 | 3.91 | 4.27 | 8/8 | 8/8 | -57.562 | -65.085 |
| primary-16m-d4 | 1.3.0 | anti | first | 82.936 | 110.873 | 41.380 | 2.00 | 2.68 | 8/8 | 8/8 | -42.488 | -71.064 |
| primary-16m-d4 | 1.3.0 | anti | repeat | 76.554 | 86.023 | 20.629 | 3.71 | 4.17 | 8/8 | 8/8 | -55.978 | -65.775 |
| primary-16m-d4 | 1.44.2 | semi | first | 55.584 | 81.762 | 41.311 | 1.35 | 1.98 | 8/8 | 8/8 | -14.977 | -40.053 |
| primary-16m-d4 | 1.44.2 | semi | repeat | 46.912 | 57.173 | 20.986 | 2.24 | 2.72 | 8/8 | 8/8 | -26.617 | -35.947 |
| primary-16m-d4 | 1.44.2 | anti | first | 57.008 | 80.484 | 41.347 | 1.38 | 1.95 | 8/8 | 8/8 | -15.800 | -39.110 |
| primary-16m-d4 | 1.44.2 | anti | repeat | 46.943 | 55.386 | 21.714 | 2.16 | 2.55 | 8/8 | 8/8 | -24.852 | -33.296 |

### Confirmation (4 matched blocks)

| Fixture | Polars | Mode | Call | Stock ms | PR27 ms | Candidate ms | × stock | × PR27 | Wins stock | Wins PR27 | Δ stock ms | Δ PR27 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation-1m-d4 | 1.3.0 | semi | first | 6.153 | 21.387 | 16.971 | 0.36 | 1.26 | 0/4 | 4/4 | 11.011 | -4.139 |
| confirmation-1m-d4 | 1.3.0 | semi | repeat | 5.357 | 6.517 | 1.994 | 2.69 | 3.27 | 4/4 | 4/4 | -3.385 | -4.560 |
| confirmation-1m-d4 | 1.3.0 | anti | first | 6.121 | 21.496 | 17.061 | 0.36 | 1.26 | 0/4 | 4/4 | 10.680 | -4.609 |
| confirmation-1m-d4 | 1.3.0 | anti | repeat | 5.547 | 6.307 | 1.894 | 2.93 | 3.33 | 4/4 | 4/4 | -3.612 | -4.517 |
| confirmation-1m-d4 | 1.44.2 | semi | first | 4.610 | 19.780 | 17.204 | 0.27 | 1.15 | 0/4 | 4/4 | 12.607 | -2.667 |
| confirmation-1m-d4 | 1.44.2 | semi | repeat | 3.227 | 4.530 | 3.255 | 0.99 | 1.39 | 1/4 | 4/4 | 0.087 | -1.276 |
| confirmation-1m-d4 | 1.44.2 | anti | first | 4.641 | 20.131 | 17.354 | 0.27 | 1.16 | 0/4 | 4/4 | 12.588 | -2.665 |
| confirmation-1m-d4 | 1.44.2 | anti | repeat | 3.295 | 4.634 | 3.373 | 0.98 | 1.37 | 1/4 | 4/4 | 0.061 | -1.259 |
| confirmation-16m-d4 | 1.3.0 | semi | first | 86.771 | 113.235 | 39.352 | 2.21 | 2.88 | 4/4 | 4/4 | -47.854 | -74.023 |
| confirmation-16m-d4 | 1.3.0 | semi | repeat | 80.683 | 88.003 | 19.299 | 4.18 | 4.56 | 4/4 | 4/4 | -61.451 | -68.771 |
| confirmation-16m-d4 | 1.3.0 | anti | first | 82.817 | 108.464 | 42.542 | 1.95 | 2.55 | 4/4 | 4/4 | -41.319 | -65.953 |
| confirmation-16m-d4 | 1.3.0 | anti | repeat | 76.094 | 85.316 | 19.805 | 3.84 | 4.31 | 4/4 | 4/4 | -55.936 | -65.123 |
| confirmation-16m-d4 | 1.44.2 | semi | first | 54.641 | 81.996 | 41.435 | 1.32 | 1.98 | 4/4 | 4/4 | -13.206 | -40.463 |
| confirmation-16m-d4 | 1.44.2 | semi | repeat | 48.923 | 58.051 | 20.733 | 2.36 | 2.80 | 4/4 | 4/4 | -27.981 | -36.687 |
| confirmation-16m-d4 | 1.44.2 | anti | first | 55.636 | 81.337 | 41.776 | 1.33 | 1.95 | 4/4 | 4/4 | -12.348 | -38.400 |
| confirmation-16m-d4 | 1.44.2 | anti | repeat | 48.896 | 58.094 | 21.373 | 2.29 | 2.72 | 4/4 | 4/4 | -27.506 | -36.873 |

### Null, duplication, sparse and unique-right controls (three blocks)

The unique controls use successful native Int64 lookup in PR27; every other control contains duplicate matchable keys and charges its failed lookup plus stock fallback. Equal-null fixtures are identical to the corresponding primary frames. Sparse keys are positive and widely spaced. These small controls are descriptive, not exhaustive distribution qualification.

| Fixture | Polars | Mode | Call | Stock ms | PR27 ms | Candidate ms | × stock | × PR27 | Wins stock | Wins PR27 | Δ stock ms | Δ PR27 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| null-equal-1m-d4 | 1.3.0 | semi | first | 5.809 | 21.888 | 17.045 | 0.34 | 1.28 | 0/3 | 3/3 | 11.237 | -4.843 |
| null-equal-1m-d4 | 1.3.0 | semi | repeat | 5.193 | 6.373 | 2.008 | 2.59 | 3.17 | 3/3 | 3/3 | -3.126 | -4.416 |
| null-equal-1m-d4 | 1.3.0 | anti | first | 5.923 | 21.414 | 17.107 | 0.35 | 1.25 | 0/3 | 3/3 | 11.209 | -4.235 |
| null-equal-1m-d4 | 1.3.0 | anti | repeat | 4.924 | 6.558 | 2.181 | 2.26 | 3.01 | 3/3 | 3/3 | -2.671 | -4.214 |
| null-equal-1m-d4 | 1.44.2 | semi | first | 4.597 | 19.979 | 17.395 | 0.26 | 1.15 | 0/3 | 3/3 | 12.901 | -2.584 |
| null-equal-1m-d4 | 1.44.2 | semi | repeat | 3.317 | 4.542 | 3.426 | 0.97 | 1.33 | 2/3 | 3/3 | -0.157 | -1.072 |
| null-equal-1m-d4 | 1.44.2 | anti | first | 4.540 | 19.927 | 17.530 | 0.26 | 1.14 | 0/3 | 3/3 | 13.041 | -2.083 |
| null-equal-1m-d4 | 1.44.2 | anti | repeat | 3.263 | 4.564 | 3.293 | 0.99 | 1.39 | 2/3 | 3/3 | -0.006 | -1.271 |
| null-equal-16m-d4 | 1.3.0 | semi | first | 84.751 | 105.603 | 40.063 | 2.12 | 2.64 | 3/3 | 3/3 | -43.871 | -65.540 |
| null-equal-16m-d4 | 1.3.0 | semi | repeat | 81.275 | 83.224 | 19.279 | 4.22 | 4.32 | 3/3 | 3/3 | -62.081 | -63.757 |
| null-equal-16m-d4 | 1.3.0 | anti | first | 82.763 | 108.146 | 39.191 | 2.11 | 2.76 | 3/3 | 3/3 | -43.781 | -68.955 |
| null-equal-16m-d4 | 1.3.0 | anti | repeat | 75.192 | 93.525 | 19.157 | 3.93 | 4.88 | 3/3 | 3/3 | -55.962 | -74.368 |
| null-equal-16m-d4 | 1.44.2 | semi | first | 54.270 | 81.202 | 40.198 | 1.35 | 2.02 | 3/3 | 3/3 | -13.803 | -38.800 |
| null-equal-16m-d4 | 1.44.2 | semi | repeat | 48.090 | 55.786 | 20.783 | 2.31 | 2.68 | 3/3 | 3/3 | -26.409 | -34.105 |
| null-equal-16m-d4 | 1.44.2 | anti | first | 55.429 | 80.879 | 42.185 | 1.31 | 1.92 | 3/3 | 3/3 | -14.635 | -39.397 |
| null-equal-16m-d4 | 1.44.2 | anti | repeat | 47.852 | 56.394 | 21.904 | 2.18 | 2.57 | 3/3 | 3/3 | -27.648 | -36.140 |
| unique-1m | 1.3.0 | semi | first | 6.376 | 25.452 | 17.457 | 0.37 | 1.46 | 0/3 | 3/3 | 11.081 | -7.657 |
| unique-1m | 1.3.0 | semi | repeat | 5.510 | 2.462 | 1.849 | 2.98 | 1.33 | 3/3 | 2/3 | -3.660 | -0.064 |
| unique-1m | 1.3.0 | anti | first | 5.956 | 25.561 | 16.801 | 0.35 | 1.52 | 0/3 | 3/3 | 10.616 | -8.760 |
| unique-1m | 1.3.0 | anti | repeat | 5.445 | 2.021 | 1.922 | 2.83 | 1.05 | 3/3 | 1/3 | -3.527 | 0.181 |
| unique-1m | 1.44.2 | semi | first | 4.887 | 25.332 | 16.866 | 0.29 | 1.50 | 0/3 | 3/3 | 12.020 | -8.491 |
| unique-1m | 1.44.2 | semi | repeat | 3.403 | 2.078 | 3.416 | 1.00 | 0.61 | 2/3 | 0/3 | -0.106 | 1.338 |
| unique-1m | 1.44.2 | anti | first | 4.891 | 26.276 | 17.017 | 0.29 | 1.54 | 0/3 | 3/3 | 12.082 | -9.308 |
| unique-1m | 1.44.2 | anti | repeat | 3.450 | 2.087 | 3.289 | 1.05 | 0.63 | 2/3 | 0/3 | -0.223 | 1.202 |
| unique-16m | 1.3.0 | semi | first | 93.490 | 57.536 | 39.600 | 2.36 | 1.45 | 3/3 | 3/3 | -54.174 | -17.413 |
| unique-16m | 1.3.0 | semi | repeat | 97.196 | 21.100 | 20.182 | 4.82 | 1.05 | 3/3 | 2/3 | -76.539 | -1.266 |
| unique-16m | 1.3.0 | anti | first | 93.299 | 55.371 | 39.401 | 2.37 | 1.41 | 3/3 | 3/3 | -53.898 | -15.970 |
| unique-16m | 1.3.0 | anti | repeat | 88.467 | 23.840 | 20.052 | 4.41 | 1.19 | 3/3 | 3/3 | -68.157 | -3.530 |
| unique-16m | 1.44.2 | semi | first | 67.748 | 52.010 | 41.089 | 1.65 | 1.27 | 3/3 | 3/3 | -29.630 | -13.065 |
| unique-16m | 1.44.2 | semi | repeat | 58.780 | 21.329 | 21.228 | 2.77 | 1.00 | 3/3 | 2/3 | -37.552 | -0.101 |
| unique-16m | 1.44.2 | anti | first | 69.456 | 52.785 | 40.421 | 1.72 | 1.31 | 3/3 | 3/3 | -27.353 | -12.090 |
| unique-16m | 1.44.2 | anti | repeat | 62.740 | 22.350 | 21.406 | 2.93 | 1.04 | 3/3 | 2/3 | -42.058 | -1.284 |
| dense-d16 | 1.3.0 | semi | first | 6.825 | 21.010 | 17.325 | 0.39 | 1.21 | 0/3 | 3/3 | 10.499 | -3.664 |
| dense-d16 | 1.3.0 | semi | repeat | 5.231 | 6.207 | 2.082 | 2.51 | 2.98 | 3/3 | 3/3 | -2.829 | -3.823 |
| dense-d16 | 1.3.0 | anti | first | 5.546 | 21.769 | 17.258 | 0.32 | 1.26 | 0/3 | 3/3 | 11.830 | -4.170 |
| dense-d16 | 1.3.0 | anti | repeat | 5.108 | 6.638 | 1.665 | 3.07 | 3.99 | 3/3 | 3/3 | -3.443 | -4.702 |
| dense-d16 | 1.44.2 | semi | first | 4.290 | 20.581 | 17.345 | 0.25 | 1.19 | 0/3 | 3/3 | 13.207 | -3.236 |
| dense-d16 | 1.44.2 | semi | repeat | 3.338 | 4.469 | 3.230 | 1.03 | 1.38 | 3/3 | 3/3 | -0.108 | -1.439 |
| dense-d16 | 1.44.2 | anti | first | 4.402 | 19.473 | 17.516 | 0.25 | 1.11 | 0/3 | 3/3 | 13.269 | -1.965 |
| dense-d16 | 1.44.2 | anti | repeat | 3.137 | 4.344 | 3.823 | 0.82 | 1.14 | 1/3 | 3/3 | 0.759 | -0.585 |
| sparse-d4 | 1.3.0 | semi | first | 6.060 | 32.588 | 29.192 | 0.21 | 1.12 | 0/3 | 3/3 | 23.132 | -4.033 |
| sparse-d4 | 1.3.0 | semi | repeat | 5.073 | 8.735 | 5.090 | 1.00 | 1.72 | 0/3 | 3/3 | 0.038 | -3.644 |
| sparse-d4 | 1.3.0 | anti | first | 5.891 | 33.033 | 30.025 | 0.20 | 1.10 | 0/3 | 3/3 | 24.133 | -3.008 |
| sparse-d4 | 1.3.0 | anti | repeat | 5.249 | 8.917 | 5.371 | 0.98 | 1.66 | 0/3 | 3/3 | 0.199 | -3.469 |
| sparse-d4 | 1.44.2 | semi | first | 4.402 | 31.641 | 29.609 | 0.15 | 1.07 | 0/3 | 3/3 | 25.292 | -2.165 |
| sparse-d4 | 1.44.2 | semi | repeat | 3.232 | 6.811 | 7.081 | 0.46 | 0.96 | 0/3 | 2/3 | 3.834 | -0.457 |
| sparse-d4 | 1.44.2 | anti | first | 4.380 | 31.835 | 29.624 | 0.15 | 1.07 | 0/3 | 3/3 | 24.953 | -2.701 |
| sparse-d4 | 1.44.2 | anti | repeat | 3.372 | 7.334 | 6.552 | 0.51 | 1.12 | 0/3 | 3/3 | 3.393 | -0.781 |

## Candidate CPU diagnostic (three primary blocks)

All four arms below use matching first-three primary blocks. The CPU arm uses candidate Metal-capable startup and forces only query execution to CPU. Its smaller sample is not a CPU-only startup comparison.

| Fixture | Polars | Mode | Call | Stock ms | PR27 ms | Candidate GPU ms | CPU ms | CPU wins stock | CPU wins PR27 | CPU wins GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-d4 | 1.3.0 | semi | first | 6.088 | 21.938 | 17.299 | 13.630 | 0/3 | 3/3 | 3/3 |
| primary-1m-d4 | 1.3.0 | semi | repeat | 5.306 | 6.599 | 2.269 | 4.038 | 3/3 | 3/3 | 0/3 |
| primary-1m-d4 | 1.3.0 | anti | first | 6.197 | 21.565 | 17.027 | 13.532 | 0/3 | 3/3 | 3/3 |
| primary-1m-d4 | 1.3.0 | anti | repeat | 5.689 | 6.488 | 2.116 | 4.008 | 3/3 | 3/3 | 0/3 |
| primary-1m-d4 | 1.44.2 | semi | first | 4.328 | 20.258 | 17.585 | 14.014 | 0/3 | 3/3 | 3/3 |
| primary-1m-d4 | 1.44.2 | semi | repeat | 3.155 | 4.666 | 3.252 | 5.440 | 0/3 | 0/3 | 0/3 |
| primary-1m-d4 | 1.44.2 | anti | first | 4.438 | 19.897 | 17.655 | 14.083 | 0/3 | 3/3 | 3/3 |
| primary-1m-d4 | 1.44.2 | anti | repeat | 3.499 | 4.494 | 3.236 | 5.333 | 0/3 | 0/3 | 0/3 |
| primary-16m-d4 | 1.3.0 | semi | first | 83.924 | 106.253 | 41.067 | 83.453 | 2/3 | 3/3 | 0/3 |
| primary-16m-d4 | 1.3.0 | semi | repeat | 76.425 | 83.588 | 18.935 | 65.432 | 3/3 | 3/3 | 0/3 |
| primary-16m-d4 | 1.3.0 | anti | first | 83.271 | 118.995 | 41.464 | 82.743 | 2/3 | 3/3 | 0/3 |
| primary-16m-d4 | 1.3.0 | anti | repeat | 75.453 | 85.377 | 20.720 | 63.571 | 3/3 | 3/3 | 0/3 |
| primary-16m-d4 | 1.44.2 | semi | first | 55.784 | 80.047 | 42.092 | 80.315 | 0/3 | 1/3 | 0/3 |
| primary-16m-d4 | 1.44.2 | semi | repeat | 46.437 | 57.268 | 20.823 | 65.991 | 0/3 | 0/3 | 0/3 |
| primary-16m-d4 | 1.44.2 | anti | first | 59.216 | 80.284 | 42.510 | 81.835 | 0/3 | 0/3 | 0/3 |
| primary-16m-d4 | 1.44.2 | anti | repeat | 48.231 | 54.430 | 22.269 | 68.977 | 0/3 | 0/3 | 0/3 |

## Separate warm path replay

Each row is one instrumented replay after a verified warmup, outside the main timing matrix. Native spans include import, execution/wait and export; reference fallback spans include the complete stock join. Wrapper overhead is retained. These are host wall intervals, not native GPU-device measurements. Call counts prove the old duplicate fallback versus the new membership/filter path.

| Fixture | Polars | Mode | Arm | Total ms | Native/import ms | Stock fallback ms | Host filter ms | Fallback calls | GPU dispatches | Copied MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-d4 | 1.3.0 | semi | pr27 | 6.104 | 1.001 | 5.085 | 0.000 | 1 | 1 | 9.580 |
| primary-1m-d4 | 1.3.0 | semi | candidate | 1.823 | 1.144 | 0.000 | 0.664 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.3.0 | anti | pr27 | 6.164 | 0.620 | 5.527 | 0.000 | 1 | 1 | 9.580 |
| primary-1m-d4 | 1.3.0 | anti | candidate | 1.852 | 1.136 | 0.000 | 0.667 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | semi | pr27 | 4.604 | 1.042 | 3.538 | 0.000 | 1 | 1 | 9.580 |
| primary-1m-d4 | 1.44.2 | semi | candidate | 2.337 | 1.721 | 0.000 | 0.596 | 0 | 2 | 9.580 |
| primary-1m-d4 | 1.44.2 | anti | pr27 | 4.526 | 0.971 | 3.538 | 0.000 | 1 | 1 | 9.580 |
| primary-1m-d4 | 1.44.2 | anti | candidate | 1.950 | 1.265 | 0.000 | 0.645 | 0 | 2 | 9.580 |
| primary-16m-d4 | 1.3.0 | semi | pr27 | 84.325 | 6.227 | 78.065 | 0.000 | 1 | 1 | 153.354 |
| primary-16m-d4 | 1.3.0 | semi | candidate | 19.419 | 11.040 | 0.000 | 8.350 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.3.0 | anti | pr27 | 83.830 | 6.242 | 77.555 | 0.000 | 1 | 1 | 153.354 |
| primary-16m-d4 | 1.3.0 | anti | candidate | 20.026 | 11.561 | 0.000 | 8.211 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | semi | pr27 | 55.950 | 7.335 | 48.589 | 0.000 | 1 | 1 | 153.354 |
| primary-16m-d4 | 1.44.2 | semi | candidate | 19.961 | 11.687 | 0.000 | 8.249 | 0 | 2 | 153.354 |
| primary-16m-d4 | 1.44.2 | anti | pr27 | 52.050 | 6.648 | 45.370 | 0.000 | 1 | 1 | 153.354 |
| primary-16m-d4 | 1.44.2 | anti | candidate | 20.126 | 11.813 | 0.000 | 8.182 | 0 | 2 | 153.354 |

## Actual fixture cardinalities

Requested duplication is distinguished from the actual valid build. Every row count and full ordered hash is frozen before candidate timing. The independent oracle uses actual surviving right keys, including null membership when requested.

| Fixture | Domain | Nulls equal | Left rows | Build rows | Valid distinct | Build nulls | Valid multiplicity | Semi rows | Anti rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-1m-d4 | dense | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522247 | 526329 |
| primary-16m-d4 | dense | False | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8359707 | 8417509 |
| confirmation-1m-d4 | dense | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522522 | 526054 |
| confirmation-16m-d4 | dense | False | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8355481 | 8421735 |
| null-equal-1m-d4 | dense | True | 1048576 | 131072 | 32764 | 16 | 4–4 | 526328 | 522248 |
| null-equal-16m-d4 | dense | True | 16777216 | 2097152 | 524284 | 16 | 4–4 | 8424988 | 8352228 |
| unique-1m | dense | False | 1048576 | 131072 | 131071 | 1 | 1–1 | 522229 | 526347 |
| unique-16m | dense | False | 16777216 | 2097152 | 2097151 | 1 | 1–1 | 8359569 | 8417647 |
| dense-d16 | dense | False | 1048576 | 131072 | 8191 | 16 | 16–16 | 522247 | 526329 |
| sparse-d4 | sparse | False | 1048576 | 131072 | 32764 | 16 | 4–4 | 522247 | 526329 |

## Implemented path and comparison

The new semi/anti path imports only the two same-named `Int64` key columns and calls native duplicate-tolerant membership. It returns a non-null Boolean membership mask; semi joins filter by that mask and anti joins filter by its complement. Polars materializes the selected left columns in source order. Right payload columns are ignored. The dense GPU path builds a presence bitmap and probes it into packed output bits; sparse keys use GPU sorting/search. Native CPU execution remains available. This does not add expanding inner/left joins, independent key names, composite keys, a reusable prepared membership index or a lazy query engine.

The exact PR #27 reference is commit `a8f5f543f05b390e569e8a317d31e1b1f9b7664e`. Its public default route first attempts the native unique-key lookup. Duplicate matchable keys then trigger the existing stock semi/anti fallback, all inside the timer. Forced GPU rejects those duplicate builds and is intentionally not used as the reference timing arm. The unique-right controls take PR #27's successful native Int64 lookup path instead of fallback. The candidate always uses its new native membership operation for these supported keys. The new membership export is required for this semi/anti path. If it is absent, the adapter reports unsupported rather than silently emulating the old path. The exact old adapter and its own freshly built library remain the comparison arm.

## Prespecified matrix and complete clocks

The matrix has 528 fresh timing processes and 1,056 first/repeat outputs. Main duplicate-factor-four dense fixtures at 1M and 16M use eight primary and four confirmation matched blocks for both semi/anti modes, both Polars versions and all three arms: stock, PR #27 default and candidate default. Three-block controls exercise equal-null semantics at both sizes, unique-right builds at both sizes, factor-16 dense builds at 1M, and factor-four sparse builds at 1M. Candidate CPU diagnostics add three blocks on the primary fixtures, with execution forced to CPU after the same Metal-capable `prepare_polars()` startup. They are not CPU-only startup measurements. Sixteen separate warm replays check the reference/candidate fallback paths and host materialization after the main matrix.

Both arms start with equal ordinary source frames and common dependencies. Every first native timer begins before importing the public `prepare_polars` API and includes context setup, adapter import, lazy join-module resolution, key conversion/copies, native build/probe/wait, stock fallback where applicable, and complete left-ordered output materialization. The worker asserts that no `metal_arrow` import exists beforehand. Stock runs one lazy query and `.collect()` inside its clock; current Polars requests `maintain_order="left"`, and old semi/anti stock order is verified against the source-order oracle. Output counters are read only after the timer. Each process verifies and releases its first result before one repeat; repeat calls reuse the ordinary frames but import the keys and build membership/lookup state again. There is no retained prepared index.

Source-frame scans, oracle verification and output hashing happen outside clocks. Memory fields are process-lifetime observations including fixture setup, not isolated operator allocation costs. Diagnostic wrappers are used only in separate replays, never in authoritative timings. Their native-operation/import/export, stock-fallback and Polars-filter intervals are host wall durations including waits and instrumentation; they do not establish native device durations. In particular, the 1M replay times can be faster than the formal repeats, so these single warm observations establish the path rather than a causal timing breakdown. No replay interval is subtracted from a formal result. Source inspection and direct native tests establish packed non-null Boolean output and tail-bit handling. Dispatch/copy counters and replay call counts independently establish the measured execution paths.

Facts use fixed PCG64 seeds `20270220` (primary/controls) and `20270221` (confirmation); paired process ordering uses seed `20270222`. The matrix and semantic-only retention policy were declared before any candidate timing. No new speed threshold or automatic route selection is tuned from these results. All first, repeat, confirmation and control regressions against both PR #27 and stock are reported. Ratios are matched marginal-median ratios, while win counts and median paired differences use the original matched blocks. Three-block sensitivity/CPU controls are descriptive.

## Fixture and independent oracle

Left frames contain 1,048,576 or 16,777,216 rows, with nullable `Int64` keys/amounts and a source `row_id`. Right frames have one-eighth as many rows and an ignored nullable numeric payload. Columns have independent chunk boundaries, and mutable NumPy owners remain alive. Builds are shuffled. Duplicate fixtures reserve 16 right null rows; unique-right controls contain one right null row. Nominal factor-four/factor-16 generation is distinguished from recorded actual non-null count, distinct count and multiplicity range. The main unequal-null cases and equal-null controls use byte-identical frames, so their expected matching cardinalities differ by exactly the left null count.

The oracle uses `numpy.unique` on the actual surviving non-null right keys and searches those keys directly. It never assumes that a dense interval, requested duplicate factor or nominal domain implies membership. It applies the explicit null-equality policy and emits full left-ordered per-column hashes, schemas, row counts and null counts. Both installed stock versions match every frozen fixture before measurement. Every timed result and replay is then compared with that bank, and complete input digests must match as well. All values lie outside the canonical hash's `INT64_MIN` null sentinel.

The timed sparse control uses positive, widely spaced Int64 values. Full signed extremes, mixed/nested payloads, empty/all-null inputs, aliases, validation errors and ownership/failure behavior are correctness coverage; these are not broad performance sweeps. The measured payloads remain narrow numeric frames, and no claim covers arbitrary Polars relational queries or duplicate-expanding joins.

## Native and validation provenance

The reference core was freshly built from exact PR #27 in `dm28-reference-metal`, with its own source/compiler/build/archive receipt and 45/45 native CTests. Its identical bytes to an earlier library do not change its fresh PR #27 provenance. The candidate was separately built from the frozen implementation in `dm28-metal` and `dm28-cpu`. Its generated and selected archive includes the new membership functions through the normal build/package process. The benchmark does not pair new Python code with the old ABI or substitute an old archive.

The final validation manifest records fresh candidate native CTests (45 Metal and 24 CPU), full Arrow/S1 Python suites (219 each, with two expected Metal skips and 42 CPU skips), full Polars suites (116/116 Metal on each version, and 101 CPU tests with 17 expected skips on each), and focused join/compatibility tests. Exact PR #27 Polars reference suites run 111 tests on each version. The complete new wheel is separately built and tested with matching packaged Python/native/archive assets; its packaging receipt is distinct from the benchmark build. Correctness-only harness smokes verify 176 worker outputs and 16 separate replay outputs before the formal matrix, without using their times for performance conclusions.

Before/after guards pin both adapter HEADs and sources, all native receipt inputs and artifacts, generated/selected archives, test logs, dependency identities, policy, oracle bank and benchmark harness. Every worker checks its actual adapter and native-library paths after measured work. Formal results retain those separate identities and the full ordered process schedule.

## Environment and identities

| Item | Value |
| --- | --- |
| Machine | Apple M4 Max, macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Python / NumPy / PyArrow | 3.13.3 / 2.5.2 / 20.0.0 |
| Polars | 1.3.0 and 1.44.2; UInt32 index; 16 threads |
| Candidate commit | 5980e9046dcfe0d63c3b29ce7de0c56d5f3f8b4c |
| Exact PR27 commit | a8f5f543f05b390e569e8a317d31e1b1f9b7664e |
| Formal UTC | 2026-11-08T00:22:53.112391+00:00 to 2026-11-08T00:29:02.299434+00:00 |
| pr27 library SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| pr27 archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |
| candidate library SHA-256 | 44c239a3c35c67a9272d3e03bd0ec436078c2ce1bbf94a878ea07365b3a9c076 |
| candidate archive SHA-256 | 67f4eba178fa0d2af11aa16ca14588c0ba3fecf3321c2ffc10a0c267c68cff78 |

## Reproduction

Pin the measured candidate and exact PR #27 source separately. Build both native libraries with the same Release/Metal/archive settings, preserving each source identity and its own generated archive. The archived receipts identify the binaries actually measured; a rebuild under another toolchain may have different bytes and must receive a new receipt rather than being relabeled as the original build.

The following uses unused output directories and extracts the receipt writer from the archived audit-source bundle. It regenerates the independent stock-verified fixture bank and full prespecified matrix. Run it on the repository revision containing this report.

```sh
repo_root="$(git rev-parse --show-toplevel)"
git worktree add --detach "$repo_root/.build/dm28-reproduce" 5980e9046dcfe0d63c3b29ce7de0c56d5f3f8b4c
git worktree add --detach "$repo_root/.build/dm28-reproduce-pr27" a8f5f543f05b390e569e8a317d31e1b1f9b7664e
python3 - "$repo_root" <<'PY'
import gzip, json, sys
from pathlib import Path
root = Path(sys.argv[1])
path = root / "bench/results/polars-relational/m4-max-2026-11-07-duplicate-membership-audit-evidence.json.gz"
bundle = json.loads(gzip.decompress(path.read_bytes()))
(root / ".build/dm28-reproduce-build-receipt.py").write_text(bundle["files"]["dm28-build-receipt.py"]["text"])
PY
cmake -S "$repo_root/.build/dm28-reproduce-pr27" -B "$repo_root/.build/dm28-reproduce-reference-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/dm28-reproduce-reference-metal" -j 6
ctest --test-dir "$repo_root/.build/dm28-reproduce-reference-metal" --output-on-failure > "$repo_root/.build/dm28-reproduce-reference-ctest.log"
python3 "$repo_root/.build/dm28-reproduce-build-receipt.py" --source "$repo_root/.build/dm28-reproduce-pr27" --build "$repo_root/.build/dm28-reproduce-reference-metal" --commit a8f5f543f05b390e569e8a317d31e1b1f9b7664e --ctest-log "$repo_root/.build/dm28-reproduce-reference-ctest.log" --tests 45 --metal
cmake -S "$repo_root/.build/dm28-reproduce" -B "$repo_root/.build/dm28-reproduce-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/dm28-reproduce-metal" -j 6
ctest --test-dir "$repo_root/.build/dm28-reproduce-metal" --output-on-failure > "$repo_root/.build/dm28-reproduce-ctest.log"
python3 "$repo_root/.build/dm28-reproduce-build-receipt.py" --source "$repo_root/.build/dm28-reproduce" --build "$repo_root/.build/dm28-reproduce-metal" --commit 5980e9046dcfe0d63c3b29ce7de0c56d5f3f8b4c --ctest-log "$repo_root/.build/dm28-reproduce-ctest.log" --tests 45 --metal
python3 -m venv "$repo_root/.build/dm28-reproduce-min"
python3 -m venv "$repo_root/.build/dm28-reproduce-current"
"$repo_root/.build/dm28-reproduce-min/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.3.0
"$repo_root/.build/dm28-reproduce-current/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.44.2
cd "$repo_root/.build/dm28-reproduce"
"$repo_root/.build/dm28-reproduce-current/bin/python" -B -m bench.polars_relational.duplicate_membership \
  --python "$repo_root/.build/dm28-reproduce-min/bin/python" \
  --python "$repo_root/.build/dm28-reproduce-current/bin/python" \
  --freeze-oracles "$repo_root/.build/dm28-reproduce-oracles.json.gz" --threads 16
"$repo_root/.build/dm28-reproduce-current/bin/python" -B -m bench.polars_relational.duplicate_membership \
  --python "$repo_root/.build/dm28-reproduce-min/bin/python" \
  --python "$repo_root/.build/dm28-reproduce-current/bin/python" \
  --reference-tree "$repo_root/.build/dm28-reproduce-pr27" \
  --reference-library "$repo_root/.build/dm28-reproduce-reference-metal/libmetalarrow.dylib" \
  --library "$repo_root/.build/dm28-reproduce-metal/libmetalarrow.dylib" \
  --oracle-bank "$repo_root/.build/dm28-reproduce-oracles.json.gz" \
  --primary-blocks 8 --confirmation-blocks 4 --diagnostic-blocks 3 \
  --seed 20270222 --threads 16 --out "$repo_root/.build/dm28-reproduced.json.gz"
```

The coordinator clears inherited native/Polars settings, assigns the correct adapter source and core per arm, compiles package bytecode and runs symmetric fresh-process preflights before timing. It refuses existing oracle/result output files. The archived outer driver additionally guards both exact source trees, native test/build receipts, libraries/archives, validation manifest and bank before/after the complete matrix; adapt only its local paths when repeating that guard. The explicit `MA_LIBRARY` selection includes each chosen core's loading cost, but is not a package-discovery benchmark.

## Inspectable evidence

- [All timing samples, counters, source maps and environments](m4-max-2026-11-07-duplicate-membership.json.gz)
- [Independent oracle bank and optimized stock plans](m4-max-2026-11-07-duplicate-membership-oracles.json.gz)
- [Independent raw audit summary](m4-max-2026-11-07-duplicate-membership-audit-summary.json)
- [Prespecified matrix and policy](m4-max-2026-11-07-duplicate-membership-policy.json)
- [Complete before/after identities](m4-max-2026-11-07-duplicate-membership-identities.json)
- [Validation and wheel manifest](m4-max-2026-11-07-duplicate-membership-validation.json)
- [Fresh exact PR27 native build](m4-max-2026-11-07-duplicate-membership-reference-build.json)
- [Fresh candidate Metal build](m4-max-2026-11-07-duplicate-membership-candidate-metal-build.json)
- [Fresh candidate CPU build](m4-max-2026-11-07-duplicate-membership-candidate-cpu-build.json)
- [Native/S1 source and ownership validation](m4-max-2026-11-07-duplicate-membership-native-validation.json)
- [Executed orchestration/audit/source bundle](m4-max-2026-11-07-duplicate-membership-audit-evidence.json.gz)
- [Independent raw recomputation](m4-max-2026-11-07-duplicate-membership-independent-audit.json)
