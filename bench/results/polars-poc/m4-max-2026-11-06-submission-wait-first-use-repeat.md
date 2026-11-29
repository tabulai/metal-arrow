# End-to-end Metal submission comparison on Apple M4 Max

Four pairs of processes, 21 recorded repetitions after 3 warmups per case in each process. Within a pair, the original and optimized builds receive the same data, predicates and shuffled route order. Each build runs first in two pairs. The tables pool all recorded samples per build. Times are medians in milliseconds.

Each Metal measurement starts from the Polars frame and includes a fresh key import, one GPU dispatch, scalar readback and release. Polars evaluates every sum in one select and returns the same tuple. PyArrow checks all results. GPU counters and logical bytes copied or shared are checked outside the timer.

Each comparison opens fresh immutable IPC owners outside the timer. The first Metal registration and GPU read are inside the timer for each new owner.

| Rows | Predicates | Zero-copy before | Zero-copy after | Copying before | Copying after | Polars before | Polars after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,777,216 | 2 | 3.009 | 2.254 | 3.284 | 3.289 | 2.236 | 2.264 |
| 16,777,216 | 3 | 2.975 | 2.250 | 3.249 | 3.185 | 2.063 | 2.083 |
| 16,777,216 | 4 | 2.955 | 2.371 | 3.259 | 3.278 | 2.234 | 2.210 |
| 16,777,216 | 5 | 3.130 | 2.405 | 3.317 | 3.377 | 2.159 | 2.178 |
| 16,777,216 | 6 | 3.056 | 2.307 | 3.242 | 3.362 | 2.226 | 2.218 |
| 16,777,216 | 7 | 3.055 | 2.409 | 3.290 | 3.277 | 2.277 | 2.268 |
| 16,777,216 | 8 | 3.152 | 2.433 | 3.347 | 3.319 | 2.367 | 2.348 |

The zero-copy phases below give each median independently. The wait column subtracts GPU duration from submission-through-completion time within each sample.

| Rows | Predicates | Import before | Import after | Wait before | Wait after | GPU before | GPU after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,777,216 | 2 | 1.112 | 1.193 | 1.352 | 0.518 | 0.460 | 0.523 |
| 16,777,216 | 3 | 1.117 | 1.209 | 1.327 | 0.515 | 0.476 | 0.518 |
| 16,777,216 | 4 | 1.133 | 1.194 | 1.323 | 0.548 | 0.461 | 0.611 |
| 16,777,216 | 5 | 1.123 | 1.199 | 1.327 | 0.521 | 0.615 | 0.653 |
| 16,777,216 | 6 | 1.129 | 1.204 | 1.333 | 0.524 | 0.569 | 0.611 |
| 16,777,216 | 7 | 1.142 | 1.191 | 1.315 | 0.500 | 0.561 | 0.662 |
| 16,777,216 | 8 | 1.140 | 1.192 | 1.357 | 0.536 | 0.621 | 0.652 |

Polars 1.44.2 (16 threads), macOS 26.6.2. [Individual samples and build provenance](m4-max-2026-11-06-submission-wait-first-use-repeat.json.gz)
