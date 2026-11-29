# Owned snapshot comparison on four IPC chunks

Apple M4 Max, macOS 26.6.2, Polars 1.44.2 (16 threads). Each call counted two or eight predicates over 16,777,216 nullable Int64 rows in four 4,194,304-row chunks. Four pairs of processes compared the serial snapshot and the optimized snapshot. Within each pair, both builds ran the same data seed and shuffled the routes in the same order. Each build went first in two pairs.

The stable-frame control reused an eager IPC-backed frame. For independent first access, each route received its own newly allocated, byte-identical frame. Each process retained all owners in a cell, including two warmups and 13 measured repetitions per route. The harness verified the 180 new key ranges occupied disjoint pages. The timer began after opening the input frame. Metal imported the key, ran one fused count, returned the tuple and released the prepared key. Polars ran one eager select and returned the same tuple. PyArrow checked every result. Every Metal call submitted one GPU command with one dispatch. Snapshot copied all 136,314,880 logical bytes and strict zero-copy borrowed them.

Times are pooled medians in milliseconds over 52 measured calls per cell and build. The two win columns count optimized-build process medians faster than the paired serial build, and faster than the single Polars query, respectively.

| Input | Predicates | Serial snapshot | Optimized snapshot | Strict zero-copy before / after | Polars before / after | Optimized vs serial / 4 | Optimized vs Polars / 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | 2 | 3.325 | 2.318 | 1.949 / 1.830 | 2.281 / 2.317 | 4 | 2 |
| Stable | 8 | 3.374 | 2.374 | 2.018 / 1.883 | 2.342 / 2.359 | 4 | 1 |
| Independent | 2 | 5.462 | 3.032 | 3.754 / 3.732 | 4.401 / 4.453 | 4 | 4 |
| Independent | 8 | 5.467 | 3.022 | 3.947 / 3.777 | 4.674 / 4.688 | 4 | 4 |

Snapshot phases in milliseconds. Each phase has its own median. GPU execution is included in the count call.

| Input | Predicates | Import before / after | Count before / after | GPU before / after |
|---|---:|---:|---:|---:|
| Stable | 2 | 1.964 / 1.036 | 1.356 / 1.258 | 0.758 / 0.611 |
| Stable | 8 | 1.974 / 1.071 | 1.390 / 1.231 | 0.874 / 0.674 |
| Independent | 2 | 3.919 / 1.661 | 1.517 / 1.424 | 0.897 / 0.783 |
| Independent | 8 | 3.971 / 1.579 | 1.572 / 1.484 | 0.937 / 0.871 |

[Individual samples, library and source hashes, and replay script](m4-max-2026-11-06-owned-snapshot-ipc.json.gz).
