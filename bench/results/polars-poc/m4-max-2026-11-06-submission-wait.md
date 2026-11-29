# End-to-end Metal submission comparison on Apple M4 Max

Four pairs of processes, 15 recorded repetitions after 3 warmups per case in each process. Within a pair, the original and optimized builds receive the same data, predicates and shuffled route order. Each build runs first in two pairs. The tables pool all recorded samples per build. Times are medians in milliseconds.

Each Metal measurement starts from the Polars frame and includes a fresh key import, one GPU dispatch, scalar readback and release. Polars evaluates every sum in one select and returns the same tuple. PyArrow checks all results. GPU counters and logical bytes copied or shared are checked outside the timer.

All routes use the same eager IPC-backed frame within a process. Each call creates and releases its own prepared key. The allocator and pipelines are warm.

| Rows | Predicates | Zero-copy before | Zero-copy after | Copying before | Copying after | Polars before | Polars after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.319 | 0.296 | 0.291 | 0.289 | 0.288 | 0.296 |
| 1,048,576 | 3 | 0.322 | 0.294 | 0.300 | 0.284 | 0.307 | 0.302 |
| 1,048,576 | 4 | 0.332 | 0.295 | 0.292 | 0.294 | 0.327 | 0.315 |
| 1,048,576 | 5 | 0.329 | 0.304 | 0.311 | 0.293 | 0.322 | 0.310 |
| 1,048,576 | 6 | 0.343 | 0.306 | 0.312 | 0.304 | 0.320 | 0.321 |
| 1,048,576 | 7 | 0.330 | 0.311 | 0.303 | 0.316 | 0.304 | 0.294 |
| 1,048,576 | 8 | 0.333 | 0.302 | 0.309 | 0.307 | 0.295 | 0.295 |
| 4,194,304 | 2 | 0.683 | 0.701 | 0.719 | 0.735 | 0.658 | 0.652 |
| 4,194,304 | 3 | 0.731 | 0.700 | 0.744 | 0.754 | 0.631 | 0.623 |
| 4,194,304 | 4 | 0.708 | 0.706 | 0.733 | 0.753 | 0.659 | 0.654 |
| 4,194,304 | 5 | 0.801 | 0.783 | 0.768 | 0.808 | 0.672 | 0.690 |
| 4,194,304 | 6 | 0.783 | 0.800 | 0.782 | 0.816 | 0.701 | 0.703 |
| 4,194,304 | 7 | 0.784 | 0.795 | 0.795 | 0.823 | 0.706 | 0.708 |
| 4,194,304 | 8 | 0.800 | 0.775 | 0.783 | 0.821 | 0.728 | 0.731 |
| 16,777,216 | 2 | 2.689 | 1.893 | 3.179 | 3.106 | 2.231 | 2.231 |
| 16,777,216 | 3 | 2.820 | 1.996 | 3.073 | 3.085 | 2.041 | 2.034 |
| 16,777,216 | 4 | 2.687 | 1.888 | 3.096 | 3.210 | 2.205 | 2.206 |
| 16,777,216 | 5 | 2.968 | 2.068 | 3.103 | 3.142 | 2.157 | 2.131 |
| 16,777,216 | 6 | 2.846 | 2.013 | 3.113 | 3.314 | 2.219 | 2.186 |
| 16,777,216 | 7 | 2.971 | 2.101 | 3.253 | 3.149 | 2.263 | 2.246 |
| 16,777,216 | 8 | 2.837 | 1.956 | 3.180 | 3.191 | 2.371 | 2.328 |

The zero-copy phases below give each median independently. The wait column subtracts GPU duration from submission-through-completion time within each sample.

| Rows | Predicates | Import before | Import after | Wait before | Wait after | GPU before | GPU after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.067 | 0.073 | 0.180 | 0.150 | 0.045 | 0.048 |
| 1,048,576 | 3 | 0.066 | 0.071 | 0.183 | 0.151 | 0.049 | 0.047 |
| 1,048,576 | 4 | 0.070 | 0.072 | 0.183 | 0.145 | 0.049 | 0.048 |
| 1,048,576 | 5 | 0.066 | 0.072 | 0.181 | 0.146 | 0.056 | 0.054 |
| 1,048,576 | 6 | 0.068 | 0.072 | 0.181 | 0.144 | 0.056 | 0.054 |
| 1,048,576 | 7 | 0.068 | 0.074 | 0.180 | 0.144 | 0.055 | 0.055 |
| 1,048,576 | 8 | 0.068 | 0.070 | 0.178 | 0.142 | 0.055 | 0.053 |
| 4,194,304 | 2 | 0.193 | 0.199 | 0.359 | 0.332 | 0.133 | 0.134 |
| 4,194,304 | 3 | 0.208 | 0.215 | 0.362 | 0.333 | 0.136 | 0.139 |
| 4,194,304 | 4 | 0.197 | 0.206 | 0.357 | 0.327 | 0.136 | 0.138 |
| 4,194,304 | 5 | 0.229 | 0.213 | 0.373 | 0.333 | 0.175 | 0.179 |
| 4,194,304 | 6 | 0.237 | 0.229 | 0.364 | 0.331 | 0.174 | 0.176 |
| 4,194,304 | 7 | 0.227 | 0.237 | 0.370 | 0.334 | 0.175 | 0.178 |
| 4,194,304 | 8 | 0.221 | 0.214 | 0.366 | 0.337 | 0.174 | 0.179 |
| 16,777,216 | 2 | 0.946 | 0.973 | 1.259 | 0.428 | 0.454 | 0.430 |
| 16,777,216 | 3 | 0.997 | 1.055 | 1.317 | 0.450 | 0.483 | 0.494 |
| 16,777,216 | 4 | 0.942 | 1.015 | 1.270 | 0.402 | 0.476 | 0.462 |
| 16,777,216 | 5 | 1.034 | 1.054 | 1.303 | 0.446 | 0.612 | 0.497 |
| 16,777,216 | 6 | 0.996 | 1.017 | 1.288 | 0.444 | 0.636 | 0.531 |
| 16,777,216 | 7 | 0.999 | 1.017 | 1.329 | 0.490 | 0.617 | 0.616 |
| 16,777,216 | 8 | 0.993 | 1.065 | 1.266 | 0.420 | 0.617 | 0.478 |

Polars 1.44.2 (16 threads), macOS 26.6.2. [Individual samples and build provenance](m4-max-2026-11-06-submission-wait.json.gz)
