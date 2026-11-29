# End-to-end Metal submission comparison on Apple M4 Max

Four pairs of processes, 9 recorded repetitions after 2 warmups per case in each process. Within a pair, the original and optimized builds receive the same data, predicates and shuffled route order. Each build runs first in two pairs. The tables pool all recorded samples per build. Times are medians in milliseconds.

Each Metal measurement starts from the Polars frame and includes a fresh key import, one GPU dispatch, scalar readback and release. Polars evaluates every sum in one select and returns the same tuple. PyArrow checks all results. GPU counters and logical bytes copied or shared are checked outside the timer.

Each comparison opens fresh immutable IPC owners outside the timer. The first Metal registration and GPU read are inside the timer for each new owner.

| Rows | Predicates | Zero-copy before | Zero-copy after | Copying before | Copying after | Polars before | Polars after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.333 | 0.320 | 0.313 | 0.317 | 0.291 | 0.290 |
| 1,048,576 | 3 | 0.336 | 0.313 | 0.324 | 0.327 | 0.301 | 0.301 |
| 1,048,576 | 4 | 0.330 | 0.317 | 0.327 | 0.324 | 0.308 | 0.309 |
| 1,048,576 | 5 | 0.359 | 0.352 | 0.337 | 0.346 | 0.316 | 0.315 |
| 1,048,576 | 6 | 0.357 | 0.343 | 0.346 | 0.344 | 0.317 | 0.306 |
| 1,048,576 | 7 | 0.364 | 0.344 | 0.352 | 0.349 | 0.283 | 0.288 |
| 1,048,576 | 8 | 0.369 | 0.344 | 0.348 | 0.348 | 0.289 | 0.300 |
| 4,194,304 | 2 | 0.818 | 0.850 | 0.769 | 0.859 | 0.689 | 0.696 |
| 4,194,304 | 3 | 0.829 | 0.788 | 0.761 | 0.815 | 0.648 | 0.647 |
| 4,194,304 | 4 | 0.788 | 0.830 | 0.787 | 0.772 | 0.660 | 0.670 |
| 4,194,304 | 5 | 0.847 | 0.886 | 0.852 | 0.872 | 0.671 | 0.672 |
| 4,194,304 | 6 | 0.843 | 0.857 | 0.956 | 0.989 | 0.708 | 0.688 |
| 4,194,304 | 7 | 0.855 | 0.856 | 0.851 | 0.868 | 0.723 | 0.710 |
| 4,194,304 | 8 | 0.875 | 0.878 | 0.850 | 0.854 | 0.741 | 0.748 |
| 16,777,216 | 2 | 2.828 | 2.270 | 3.250 | 3.212 | 2.278 | 2.271 |
| 16,777,216 | 3 | 3.064 | 2.227 | 3.260 | 3.217 | 2.064 | 2.082 |
| 16,777,216 | 4 | 2.954 | 2.326 | 3.212 | 3.266 | 2.263 | 2.210 |
| 16,777,216 | 5 | 3.076 | 2.305 | 3.385 | 3.385 | 2.169 | 2.174 |
| 16,777,216 | 6 | 3.157 | 2.251 | 3.324 | 3.294 | 2.195 | 2.191 |
| 16,777,216 | 7 | 2.981 | 2.375 | 3.362 | 3.402 | 2.272 | 2.260 |
| 16,777,216 | 8 | 2.959 | 2.268 | 3.306 | 3.266 | 2.329 | 2.355 |

The zero-copy phases below give each median independently. The wait column subtracts GPU duration from submission-through-completion time within each sample.

| Rows | Predicates | Import before | Import after | Wait before | Wait after | GPU before | GPU after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.071 | 0.080 | 0.189 | 0.161 | 0.048 | 0.048 |
| 1,048,576 | 3 | 0.076 | 0.080 | 0.184 | 0.152 | 0.051 | 0.050 |
| 1,048,576 | 4 | 0.072 | 0.079 | 0.181 | 0.147 | 0.052 | 0.053 |
| 1,048,576 | 5 | 0.077 | 0.084 | 0.187 | 0.155 | 0.069 | 0.071 |
| 1,048,576 | 6 | 0.077 | 0.090 | 0.184 | 0.151 | 0.066 | 0.071 |
| 1,048,576 | 7 | 0.076 | 0.088 | 0.184 | 0.146 | 0.069 | 0.072 |
| 1,048,576 | 8 | 0.075 | 0.085 | 0.190 | 0.145 | 0.067 | 0.068 |
| 4,194,304 | 2 | 0.239 | 0.257 | 0.409 | 0.380 | 0.094 | 0.133 |
| 4,194,304 | 3 | 0.221 | 0.236 | 0.416 | 0.366 | 0.091 | 0.136 |
| 4,194,304 | 4 | 0.209 | 0.226 | 0.412 | 0.372 | 0.100 | 0.135 |
| 4,194,304 | 5 | 0.246 | 0.262 | 0.419 | 0.379 | 0.110 | 0.176 |
| 4,194,304 | 6 | 0.261 | 0.272 | 0.402 | 0.356 | 0.148 | 0.168 |
| 4,194,304 | 7 | 0.231 | 0.265 | 0.415 | 0.376 | 0.136 | 0.147 |
| 4,194,304 | 8 | 0.251 | 0.236 | 0.402 | 0.432 | 0.120 | 0.174 |
| 16,777,216 | 2 | 1.079 | 1.161 | 1.295 | 0.501 | 0.353 | 0.586 |
| 16,777,216 | 3 | 1.111 | 1.190 | 1.361 | 0.509 | 0.536 | 0.424 |
| 16,777,216 | 4 | 1.093 | 1.156 | 1.345 | 0.517 | 0.437 | 0.607 |
| 16,777,216 | 5 | 1.116 | 1.187 | 1.343 | 0.511 | 0.509 | 0.571 |
| 16,777,216 | 6 | 1.104 | 1.178 | 1.390 | 0.500 | 0.623 | 0.625 |
| 16,777,216 | 7 | 1.111 | 1.157 | 1.341 | 0.516 | 0.516 | 0.638 |
| 16,777,216 | 8 | 1.086 | 1.139 | 1.312 | 0.535 | 0.451 | 0.537 |

Polars 1.44.2 (16 threads), macOS 26.6.2. [Individual samples and build provenance](m4-max-2026-11-06-submission-wait-fresh.json.gz)
