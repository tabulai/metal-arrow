# Fused snapshot counts on Apple M4 Max

Four matched pairs of independent processes, 14 measured calls per engine per cell after 2 warmups. Each build goes first in two pairs. The nullable Int64 key is one ordinary chunk of a four-column eager Polars frame. Both engines use the same predicate prefixes. Each Metal timer includes preparation, a full owned snapshot of the key and bitmap, one GPU dispatch, the returned tuple and release. Polars executes one select with prebuilt expressions and returns its row. All outputs match PyArrow; native counters verify the command count and copied bytes.

Stable uses the same existing frame for both engines. Fresh allocates new mutable Arrow buffers for every column of each engine’s own byte-identical frame, outside the timer. Both engines receive first access. Earlier keys stay alive through the cell and their byte ranges are checked for overlap. Warmups, the GPU pipelines and the destination allocation cache are part of both protocols.

Times are pooled median milliseconds. Build wins compare candidate Metal with previous Metal in four matched process pairs. Query wins compare candidate Metal with Polars in its four processes.

| Input | Rows | Predicates | Before Metal | After Metal | Before import | After import | Polars before | Polars after | Build wins / 4 | Query wins / 4 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | 1,048,576 | 2 | 0.335 | 0.295 | 0.135 | 0.094 | 0.296 | 0.303 | 4 | 3 |
| fresh | 1,048,576 | 3 | 0.646 | 0.391 | 0.131 | 0.104 | 0.307 | 0.320 | 4 | 1 |
| fresh | 1,048,576 | 4 | 0.355 | 0.305 | 0.136 | 0.098 | 0.310 | 0.319 | 4 | 3 |
| fresh | 1,048,576 | 5 | 0.375 | 0.345 | 0.137 | 0.104 | 0.316 | 0.319 | 3 | 0 |
| fresh | 1,048,576 | 6 | 0.496 | 0.352 | 0.143 | 0.107 | 0.334 | 0.331 | 3 | 0 |
| fresh | 1,048,576 | 7 | 0.376 | 0.333 | 0.140 | 0.104 | 0.310 | 0.308 | 4 | 0 |
| fresh | 1,048,576 | 8 | 0.378 | 0.336 | 0.139 | 0.104 | 0.317 | 0.310 | 4 | 0 |
| stable | 1,048,576 | 2 | 0.320 | 0.280 | 0.128 | 0.089 | 0.276 | 0.284 | 4 | 2 |
| stable | 1,048,576 | 3 | 0.316 | 0.285 | 0.123 | 0.090 | 0.300 | 0.287 | 4 | 3 |
| stable | 1,048,576 | 4 | 0.326 | 0.289 | 0.128 | 0.092 | 0.307 | 0.306 | 4 | 3 |
| stable | 1,048,576 | 5 | 0.377 | 0.347 | 0.131 | 0.102 | 0.312 | 0.313 | 2 | 0 |
| stable | 1,048,576 | 6 | 0.342 | 0.302 | 0.127 | 0.092 | 0.301 | 0.292 | 4 | 1 |
| stable | 1,048,576 | 7 | 0.338 | 0.306 | 0.126 | 0.090 | 0.287 | 0.281 | 4 | 0 |
| stable | 1,048,576 | 8 | 0.366 | 0.307 | 0.132 | 0.097 | 0.286 | 0.284 | 4 | 1 |
| fresh | 4,194,304 | 2 | 1.913 | 1.206 | 0.969 | 0.383 | 1.288 | 1.284 | 4 | 4 |
| fresh | 4,194,304 | 3 | 1.952 | 1.334 | 0.930 | 0.381 | 1.266 | 1.279 | 4 | 1 |
| fresh | 4,194,304 | 4 | 1.923 | 1.337 | 1.008 | 0.382 | 1.350 | 1.306 | 4 | 2 |
| fresh | 4,194,304 | 5 | 1.914 | 1.220 | 0.928 | 0.398 | 1.314 | 1.378 | 4 | 4 |
| fresh | 4,194,304 | 6 | 1.962 | 1.288 | 0.966 | 0.387 | 1.366 | 1.352 | 4 | 2 |
| fresh | 4,194,304 | 7 | 2.076 | 1.305 | 0.975 | 0.379 | 1.374 | 1.357 | 4 | 3 |
| fresh | 4,194,304 | 8 | 1.983 | 1.379 | 0.974 | 0.378 | 1.401 | 1.384 | 4 | 2 |
| stable | 4,194,304 | 2 | 1.149 | 0.683 | 0.484 | 0.255 | 0.680 | 0.681 | 4 | 2 |
| stable | 4,194,304 | 3 | 0.829 | 0.571 | 0.476 | 0.248 | 0.638 | 0.640 | 4 | 4 |
| stable | 4,194,304 | 4 | 1.173 | 0.681 | 0.481 | 0.249 | 0.694 | 0.693 | 4 | 3 |
| stable | 4,194,304 | 5 | 0.940 | 0.623 | 0.490 | 0.248 | 0.714 | 0.712 | 4 | 4 |
| stable | 4,194,304 | 6 | 1.151 | 0.891 | 0.489 | 0.269 | 0.737 | 0.741 | 3 | 1 |
| stable | 4,194,304 | 7 | 1.147 | 0.728 | 0.486 | 0.254 | 0.747 | 0.750 | 4 | 2 |
| stable | 4,194,304 | 8 | 1.149 | 0.978 | 0.492 | 0.259 | 0.767 | 0.756 | 3 | 1 |
| fresh | 16,777,216 | 2 | 5.331 | 2.590 | 3.891 | 1.232 | 4.445 | 4.507 | 4 | 4 |
| fresh | 16,777,216 | 3 | 5.325 | 2.618 | 3.902 | 1.240 | 4.262 | 4.425 | 4 | 4 |
| fresh | 16,777,216 | 4 | 5.312 | 2.519 | 3.917 | 1.243 | 4.538 | 4.591 | 4 | 4 |
| fresh | 16,777,216 | 5 | 5.391 | 2.682 | 3.865 | 1.256 | 4.562 | 4.605 | 4 | 4 |
| fresh | 16,777,216 | 6 | 5.427 | 2.626 | 3.821 | 1.232 | 4.598 | 4.675 | 4 | 4 |
| fresh | 16,777,216 | 7 | 5.373 | 2.724 | 3.853 | 1.249 | 4.689 | 4.705 | 4 | 4 |
| fresh | 16,777,216 | 8 | 5.380 | 2.718 | 3.908 | 1.253 | 4.821 | 4.784 | 4 | 4 |
| stable | 16,777,216 | 2 | 3.275 | 2.045 | 1.935 | 0.929 | 2.226 | 2.254 | 4 | 4 |
| stable | 16,777,216 | 3 | 3.370 | 2.220 | 1.943 | 0.934 | 2.013 | 2.068 | 4 | 1 |
| stable | 16,777,216 | 4 | 3.286 | 2.115 | 1.936 | 0.939 | 2.183 | 2.203 | 4 | 3 |
| stable | 16,777,216 | 5 | 3.314 | 2.296 | 1.964 | 0.936 | 2.164 | 2.137 | 4 | 0 |
| stable | 16,777,216 | 6 | 3.298 | 2.248 | 1.968 | 0.933 | 2.232 | 2.204 | 4 | 2 |
| stable | 16,777,216 | 7 | 3.316 | 2.309 | 1.963 | 0.969 | 2.278 | 2.279 | 4 | 1 |
| stable | 16,777,216 | 8 | 3.424 | 2.252 | 1.985 | 0.948 | 2.369 | 2.344 | 4 | 3 |

Polars 1.44.2 (16 threads), PyArrow 20.0.0, macOS 26.6.2. [Individual samples, route order and build hashes](m4-max-2026-11-06-owned-snapshot.json.gz)
