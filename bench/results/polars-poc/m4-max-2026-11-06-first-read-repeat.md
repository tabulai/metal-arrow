# End-to-end Metal first-read comparison on Apple M4 Max

Four pairs of processes, 21 recorded repetitions after 3 warmups per case in each process. Within a pair, the original and optimized builds receive the same data, predicates and shuffled route order. Each build runs first in two pairs. The tables pool all recorded samples per build. Times are medians in milliseconds.

Each Metal measurement starts from the Polars frame and includes a fresh key import, one GPU dispatch, scalar readback and release. Polars evaluates every sum in one select and returns the same tuple. PyArrow checks all results. GPU counters and logical bytes copied or shared are checked outside the timer.

Each comparison opens fresh immutable IPC owners outside the timer. The first Metal registration and GPU read are inside the timer for each new owner.

| Rows | Predicates | Zero-copy before | Zero-copy after | Copying before | Copying after | Polars before | Polars after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.310 | 0.292 | 0.318 | 0.317 | 0.289 | 0.290 |
| 1,048,576 | 3 | 0.309 | 0.304 | 0.323 | 0.322 | 0.300 | 0.300 |
| 1,048,576 | 4 | 0.313 | 0.300 | 0.323 | 0.326 | 0.313 | 0.312 |
| 1,048,576 | 5 | 0.330 | 0.315 | 0.338 | 0.343 | 0.311 | 0.311 |
| 1,048,576 | 6 | 0.335 | 0.319 | 0.344 | 0.343 | 0.311 | 0.310 |
| 1,048,576 | 7 | 0.332 | 0.317 | 0.354 | 0.346 | 0.299 | 0.290 |
| 1,048,576 | 8 | 0.333 | 0.315 | 0.350 | 0.349 | 0.290 | 0.286 |
| 4,194,304 | 2 | 0.839 | 0.639 | 0.820 | 0.780 | 0.700 | 0.694 |
| 4,194,304 | 3 | 0.852 | 0.661 | 0.800 | 0.794 | 0.648 | 0.631 |
| 4,194,304 | 4 | 0.834 | 0.668 | 0.843 | 0.809 | 0.696 | 0.670 |
| 4,194,304 | 5 | 0.910 | 0.700 | 0.951 | 1.106 | 0.692 | 0.667 |
| 4,194,304 | 6 | 0.915 | 0.710 | 0.904 | 0.904 | 0.706 | 0.698 |
| 4,194,304 | 7 | 0.879 | 0.688 | 0.874 | 0.883 | 0.725 | 0.718 |
| 4,194,304 | 8 | 0.889 | 0.700 | 0.887 | 0.922 | 0.734 | 0.724 |
| 16,777,216 | 2 | 2.340 | 1.773 | 3.165 | 3.233 | 2.276 | 2.280 |
| 16,777,216 | 3 | 2.347 | 1.838 | 3.151 | 3.263 | 2.112 | 2.072 |
| 16,777,216 | 4 | 2.293 | 1.771 | 3.108 | 3.301 | 2.261 | 2.247 |
| 16,777,216 | 5 | 2.421 | 1.915 | 3.255 | 3.304 | 2.212 | 2.185 |
| 16,777,216 | 6 | 2.365 | 1.916 | 3.295 | 3.299 | 2.245 | 2.253 |
| 16,777,216 | 7 | 2.389 | 1.838 | 3.304 | 3.336 | 2.326 | 2.303 |
| 16,777,216 | 8 | 2.421 | 1.870 | 3.261 | 3.336 | 2.388 | 2.384 |

The zero-copy phases below give each median independently. The wait column subtracts GPU duration from submission-through-completion time within each sample.

| Rows | Predicates | Import before | Import after | Wait before | Wait after | GPU before | GPU after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.084 | 0.055 | 0.149 | 0.161 | 0.045 | 0.046 |
| 1,048,576 | 3 | 0.085 | 0.055 | 0.144 | 0.159 | 0.049 | 0.050 |
| 1,048,576 | 4 | 0.085 | 0.056 | 0.142 | 0.163 | 0.049 | 0.050 |
| 1,048,576 | 5 | 0.085 | 0.055 | 0.143 | 0.156 | 0.065 | 0.068 |
| 1,048,576 | 6 | 0.087 | 0.055 | 0.143 | 0.158 | 0.064 | 0.066 |
| 1,048,576 | 7 | 0.088 | 0.056 | 0.139 | 0.154 | 0.065 | 0.068 |
| 1,048,576 | 8 | 0.087 | 0.056 | 0.140 | 0.155 | 0.065 | 0.065 |
| 4,194,304 | 2 | 0.261 | 0.078 | 0.393 | 0.421 | 0.092 | 0.090 |
| 4,194,304 | 3 | 0.270 | 0.078 | 0.405 | 0.442 | 0.094 | 0.092 |
| 4,194,304 | 4 | 0.252 | 0.077 | 0.375 | 0.431 | 0.094 | 0.093 |
| 4,194,304 | 5 | 0.304 | 0.095 | 0.380 | 0.424 | 0.111 | 0.105 |
| 4,194,304 | 6 | 0.299 | 0.096 | 0.392 | 0.433 | 0.113 | 0.106 |
| 4,194,304 | 7 | 0.303 | 0.102 | 0.376 | 0.428 | 0.113 | 0.104 |
| 4,194,304 | 8 | 0.303 | 0.099 | 0.384 | 0.432 | 0.128 | 0.110 |
| 16,777,216 | 2 | 1.208 | 0.215 | 0.540 | 0.946 | 0.534 | 0.499 |
| 16,777,216 | 3 | 1.213 | 0.209 | 0.535 | 0.962 | 0.495 | 0.512 |
| 16,777,216 | 4 | 1.194 | 0.205 | 0.528 | 0.933 | 0.489 | 0.527 |
| 16,777,216 | 5 | 1.224 | 0.220 | 0.538 | 0.981 | 0.613 | 0.623 |
| 16,777,216 | 6 | 1.213 | 0.218 | 0.538 | 0.954 | 0.612 | 0.632 |
| 16,777,216 | 7 | 1.243 | 0.218 | 0.502 | 0.933 | 0.611 | 0.629 |
| 16,777,216 | 8 | 1.203 | 0.206 | 0.523 | 0.948 | 0.611 | 0.627 |

Number of optimized-build processes in which the zero-copy median was faster than the median of the single Polars query (out of 4).

| Rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 3 | 1 | 1 | 0 | 0 |
| 4,194,304 | 4 | 0 | 2 | 0 | 0 | 4 | 3 |
| 16,777,216 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |

Polars 1.44.2 (16 threads), macOS 26.6.2. [Individual samples and build provenance](m4-max-2026-11-06-first-read-repeat.json.gz)
