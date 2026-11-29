# End-to-end Metal first-read comparison on Apple M4 Max

Four pairs of processes, 15 recorded repetitions after 3 warmups per case in each process. Within a pair, the original and optimized builds receive the same data, predicates and shuffled route order. Each build runs first in two pairs. The tables pool all recorded samples per build. Times are medians in milliseconds.

Each Metal measurement starts from the Polars frame and includes a fresh key import, one GPU dispatch, scalar readback and release. Polars evaluates every sum in one select and returns the same tuple. PyArrow checks all results. GPU counters and logical bytes copied or shared are checked outside the timer.

Each comparison opens fresh immutable IPC owners outside the timer. The first Metal registration and GPU read are inside the timer for each new owner.

| Rows | Predicates | Zero-copy before | Zero-copy after | Copying before | Copying after | Polars before | Polars after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.300 | 0.294 | 0.305 | 0.317 | 0.278 | 0.290 |
| 1,048,576 | 3 | 0.304 | 0.289 | 0.306 | 0.312 | 0.296 | 0.307 |
| 1,048,576 | 4 | 0.308 | 0.293 | 0.312 | 0.322 | 0.309 | 0.311 |
| 1,048,576 | 5 | 0.325 | 0.313 | 0.319 | 0.333 | 0.311 | 0.314 |
| 1,048,576 | 6 | 0.329 | 0.311 | 0.326 | 0.341 | 0.310 | 0.313 |
| 1,048,576 | 7 | 0.328 | 0.311 | 0.337 | 0.339 | 0.296 | 0.290 |
| 1,048,576 | 8 | 0.329 | 0.311 | 0.334 | 0.344 | 0.289 | 0.295 |
| 4,194,304 | 2 | 0.822 | 0.635 | 0.792 | 0.818 | 0.688 | 0.673 |
| 4,194,304 | 3 | 0.810 | 0.648 | 1.066 | 1.093 | 0.637 | 0.629 |
| 4,194,304 | 4 | 0.833 | 0.675 | 1.005 | 1.066 | 0.671 | 0.667 |
| 4,194,304 | 5 | 0.884 | 0.698 | 0.893 | 0.890 | 0.684 | 0.672 |
| 4,194,304 | 6 | 0.882 | 0.699 | 0.850 | 0.826 | 0.693 | 0.685 |
| 4,194,304 | 7 | 0.843 | 0.693 | 0.897 | 0.819 | 0.718 | 0.703 |
| 4,194,304 | 8 | 0.858 | 0.691 | 0.892 | 0.874 | 0.729 | 0.717 |
| 16,777,216 | 2 | 2.246 | 1.653 | 3.221 | 3.205 | 2.239 | 2.207 |
| 16,777,216 | 3 | 2.377 | 1.680 | 3.214 | 3.218 | 2.064 | 2.066 |
| 16,777,216 | 4 | 2.295 | 1.641 | 3.262 | 3.311 | 2.196 | 2.207 |
| 16,777,216 | 5 | 2.359 | 1.766 | 3.281 | 3.339 | 2.181 | 2.148 |
| 16,777,216 | 6 | 2.401 | 1.721 | 3.195 | 3.348 | 2.244 | 2.209 |
| 16,777,216 | 7 | 2.357 | 1.798 | 3.306 | 3.312 | 2.264 | 2.255 |
| 16,777,216 | 8 | 2.413 | 1.804 | 3.258 | 3.320 | 2.368 | 2.353 |

The zero-copy phases below give each median independently. The wait column subtracts GPU duration from submission-through-completion time within each sample.

| Rows | Predicates | Import before | Import after | Wait before | Wait after | GPU before | GPU after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.081 | 0.055 | 0.151 | 0.156 | 0.043 | 0.046 |
| 1,048,576 | 3 | 0.081 | 0.060 | 0.151 | 0.154 | 0.047 | 0.049 |
| 1,048,576 | 4 | 0.083 | 0.058 | 0.145 | 0.152 | 0.049 | 0.049 |
| 1,048,576 | 5 | 0.083 | 0.062 | 0.147 | 0.153 | 0.063 | 0.067 |
| 1,048,576 | 6 | 0.084 | 0.058 | 0.146 | 0.150 | 0.063 | 0.067 |
| 1,048,576 | 7 | 0.083 | 0.058 | 0.147 | 0.148 | 0.064 | 0.064 |
| 1,048,576 | 8 | 0.086 | 0.058 | 0.146 | 0.149 | 0.063 | 0.065 |
| 4,194,304 | 2 | 0.254 | 0.089 | 0.380 | 0.419 | 0.095 | 0.094 |
| 4,194,304 | 3 | 0.255 | 0.083 | 0.362 | 0.416 | 0.096 | 0.090 |
| 4,194,304 | 4 | 0.289 | 0.091 | 0.366 | 0.432 | 0.094 | 0.094 |
| 4,194,304 | 5 | 0.289 | 0.096 | 0.381 | 0.420 | 0.113 | 0.105 |
| 4,194,304 | 6 | 0.274 | 0.091 | 0.393 | 0.419 | 0.123 | 0.109 |
| 4,194,304 | 7 | 0.285 | 0.095 | 0.385 | 0.434 | 0.111 | 0.106 |
| 4,194,304 | 8 | 0.253 | 0.086 | 0.384 | 0.437 | 0.128 | 0.107 |
| 16,777,216 | 2 | 1.181 | 0.206 | 0.530 | 0.927 | 0.519 | 0.424 |
| 16,777,216 | 3 | 1.175 | 0.211 | 0.540 | 0.930 | 0.597 | 0.468 |
| 16,777,216 | 4 | 1.170 | 0.208 | 0.543 | 0.895 | 0.494 | 0.472 |
| 16,777,216 | 5 | 1.182 | 0.214 | 0.537 | 0.918 | 0.613 | 0.578 |
| 16,777,216 | 6 | 1.174 | 0.205 | 0.553 | 0.904 | 0.612 | 0.526 |
| 16,777,216 | 7 | 1.204 | 0.214 | 0.503 | 0.897 | 0.553 | 0.612 |
| 16,777,216 | 8 | 1.206 | 0.216 | 0.508 | 0.927 | 0.612 | 0.612 |

Number of optimized-build processes in which the zero-copy median was faster than the median of the single Polars query (out of 4).

| Rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 3 | 4 | 1 | 1 | 0 | 0 |
| 4,194,304 | 4 | 1 | 2 | 1 | 1 | 2 | 3 |
| 16,777,216 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |

Polars 1.44.2 (16 threads), macOS 26.6.2. [Individual samples and build provenance](m4-max-2026-11-06-first-read.json.gz)
