# Fused snapshot counts on Apple M4 Max

Four matched pairs of independent processes, 18 measured calls per engine per cell after 2 warmups. Each build goes first in two pairs. The nullable Int64 key is one ordinary chunk of a four-column eager Polars frame. Both engines use the same predicate prefixes. Each Metal timer includes preparation, a full owned snapshot of the key and bitmap, one GPU dispatch, the returned tuple and release. Polars executes one select with prebuilt expressions and returns its row. All outputs match PyArrow; native counters verify the command count and copied bytes.

Stable uses the same existing frame for both engines. Fresh allocates new mutable Arrow buffers for every column of each engine’s own byte-identical frame, outside the timer. Both engines receive first access. Earlier keys stay alive through the cell and their byte ranges are checked for overlap. Warmups, the GPU pipelines and the destination allocation cache are part of both protocols.

Times are pooled median milliseconds. Build wins compare candidate Metal with previous Metal in four matched process pairs. Query wins compare candidate Metal with Polars in its four processes.

| Input | Rows | Predicates | Before Metal | After Metal | Before import | After import | Polars before | Polars after | Build wins / 4 | Query wins / 4 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | 1,048,576 | 2 | 0.339 | 0.314 | 0.135 | 0.099 | 0.292 | 0.310 | 3 | 1 |
| fresh | 1,048,576 | 3 | 0.335 | 0.301 | 0.135 | 0.096 | 0.298 | 0.301 | 4 | 2 |
| fresh | 1,048,576 | 4 | 0.338 | 0.307 | 0.142 | 0.101 | 0.313 | 0.320 | 4 | 4 |
| fresh | 1,048,576 | 5 | 0.465 | 0.461 | 0.145 | 0.110 | 0.329 | 0.335 | 4 | 0 |
| fresh | 1,048,576 | 6 | 0.361 | 0.350 | 0.143 | 0.104 | 0.328 | 0.329 | 3 | 0 |
| fresh | 1,048,576 | 7 | 0.378 | 0.353 | 0.142 | 0.106 | 0.318 | 0.319 | 3 | 0 |
| fresh | 1,048,576 | 8 | 0.374 | 0.360 | 0.146 | 0.109 | 0.309 | 0.316 | 3 | 0 |
| stable | 1,048,576 | 2 | 0.304 | 0.278 | 0.129 | 0.092 | 0.277 | 0.280 | 4 | 2 |
| stable | 1,048,576 | 3 | 0.332 | 0.283 | 0.131 | 0.090 | 0.298 | 0.296 | 4 | 4 |
| stable | 1,048,576 | 4 | 0.337 | 0.309 | 0.131 | 0.097 | 0.309 | 0.298 | 4 | 2 |
| stable | 1,048,576 | 5 | 0.328 | 0.298 | 0.130 | 0.093 | 0.302 | 0.306 | 3 | 2 |
| stable | 1,048,576 | 6 | 0.344 | 0.313 | 0.133 | 0.093 | 0.304 | 0.307 | 4 | 1 |
| stable | 1,048,576 | 7 | 0.337 | 0.311 | 0.129 | 0.093 | 0.279 | 0.283 | 3 | 1 |
| stable | 1,048,576 | 8 | 0.361 | 0.308 | 0.139 | 0.096 | 0.296 | 0.281 | 3 | 0 |
| fresh | 4,194,304 | 2 | 1.930 | 1.253 | 0.986 | 0.389 | 1.265 | 1.314 | 4 | 3 |
| fresh | 4,194,304 | 3 | 1.983 | 1.220 | 1.000 | 0.382 | 1.275 | 1.280 | 4 | 3 |
| fresh | 4,194,304 | 4 | 1.989 | 1.213 | 1.000 | 0.393 | 1.314 | 1.342 | 4 | 3 |
| fresh | 4,194,304 | 5 | 1.990 | 1.283 | 0.980 | 0.383 | 1.333 | 1.319 | 4 | 2 |
| fresh | 4,194,304 | 6 | 1.962 | 1.367 | 1.000 | 0.386 | 1.356 | 1.355 | 4 | 2 |
| fresh | 4,194,304 | 7 | 1.976 | 1.346 | 0.958 | 0.387 | 1.356 | 1.370 | 4 | 2 |
| fresh | 4,194,304 | 8 | 1.988 | 1.310 | 0.973 | 0.378 | 1.393 | 1.387 | 4 | 3 |
| stable | 4,194,304 | 2 | 1.119 | 0.873 | 0.483 | 0.252 | 0.713 | 0.677 | 4 | 0 |
| stable | 4,194,304 | 3 | 1.122 | 0.591 | 0.491 | 0.249 | 0.673 | 0.638 | 4 | 2 |
| stable | 4,194,304 | 4 | 0.907 | 0.588 | 0.499 | 0.245 | 0.690 | 0.674 | 4 | 3 |
| stable | 4,194,304 | 5 | 0.919 | 0.648 | 0.507 | 0.249 | 0.704 | 0.706 | 4 | 3 |
| stable | 4,194,304 | 6 | 1.247 | 0.884 | 0.498 | 0.260 | 0.742 | 0.732 | 4 | 1 |
| stable | 4,194,304 | 7 | 0.982 | 0.638 | 0.495 | 0.261 | 0.737 | 0.742 | 4 | 3 |
| stable | 4,194,304 | 8 | 1.240 | 0.835 | 0.499 | 0.266 | 0.768 | 0.767 | 3 | 2 |
| fresh | 16,777,216 | 2 | 5.392 | 2.599 | 3.935 | 1.253 | 4.493 | 4.598 | 4 | 4 |
| fresh | 16,777,216 | 3 | 5.402 | 2.668 | 3.906 | 1.245 | 4.271 | 4.390 | 4 | 4 |
| fresh | 16,777,216 | 4 | 5.402 | 2.686 | 3.929 | 1.229 | 4.518 | 4.546 | 4 | 4 |
| fresh | 16,777,216 | 5 | 5.437 | 2.706 | 3.930 | 1.248 | 4.556 | 4.597 | 4 | 4 |
| fresh | 16,777,216 | 6 | 5.519 | 2.691 | 3.942 | 1.246 | 4.643 | 4.651 | 4 | 4 |
| fresh | 16,777,216 | 7 | 5.419 | 2.670 | 3.948 | 1.221 | 4.729 | 4.698 | 4 | 4 |
| fresh | 16,777,216 | 8 | 5.446 | 2.737 | 3.917 | 1.259 | 4.812 | 4.824 | 4 | 4 |
| stable | 16,777,216 | 2 | 3.349 | 1.947 | 1.951 | 0.911 | 2.242 | 2.236 | 4 | 4 |
| stable | 16,777,216 | 3 | 3.263 | 2.153 | 1.963 | 0.926 | 2.039 | 2.047 | 4 | 0 |
| stable | 16,777,216 | 4 | 3.153 | 2.232 | 1.982 | 0.951 | 2.210 | 2.224 | 4 | 2 |
| stable | 16,777,216 | 5 | 3.366 | 2.118 | 1.973 | 0.956 | 2.148 | 2.186 | 4 | 2 |
| stable | 16,777,216 | 6 | 3.413 | 2.261 | 1.974 | 0.969 | 2.223 | 2.220 | 4 | 2 |
| stable | 16,777,216 | 7 | 3.417 | 2.293 | 1.991 | 0.934 | 2.309 | 2.271 | 4 | 1 |
| stable | 16,777,216 | 8 | 3.486 | 2.267 | 1.985 | 0.976 | 2.352 | 2.359 | 4 | 3 |

Polars 1.44.2 (16 threads), PyArrow 20.0.0, macOS 26.6.2. [Individual samples, route order and build hashes](m4-max-2026-11-06-owned-snapshot-repeat.json.gz)
