# Fused integer predicate counts on Apple M4 Max

Median end-to-end milliseconds over 11 measured batches per route after 2 warmups. Both Metal routes start with a fresh key import and finish after the ordered tuple of counts is available and the snapshot is released.

| Rows | Predicates | Fused Metal | Import portion | Single Polars query | Separate Metal calls |
|---:|---:|---:|---:|---:|---:|
| 16,777,216 | 4 | 3.937 | 2.059 | 2.347 | 5.260 |
| 16,777,216 | 8 | 3.644 | 2.100 | 3.398 | 6.558 |
| 16,777,216 | 9 | 3.729 | 2.109 | 2.895 | 8.553 |
| 16,777,216 | 12 | 3.576 | 2.158 | 4.425 | 10.464 |
| 16,777,216 | 16 | 3.657 | 2.159 | 5.956 | 10.317 |
| 16,777,216 | 32 | 4.546 | 2.135 | 10.545 | 30.369 |
| 16,777,216 | 64 | 4.187 | 2.280 | 22.065 | 51.797 |
| 16,777,216 | 128 | 4.108 | 2.309 | 43.361 | 77.036 |
| 16,777,216 | 256 | 4.682 | 2.487 | 86.729 | 151.664 |
| 16,777,216 | 1024 | 6.374 | 2.205 | 384.687 | 521.755 |

The crossover uses unrounded medians. The first number is the first tested win over the single Polars query. The second is the first size that won at all remaining sampled sizes. A dash indicates no such size in this run.

| Rows | First win / win at every larger tested size |
|---:|---:|
| 16,777,216 | 12 / 12 |

The four-column Polars frame has a single-chunk Int64 key with about 5% nulls. About 95% of valid keys are zero, with the rest uniform multiples of 20 in [-1,000,000, 1,000,000). Each batch uses a prefix of the same distinct thresholds cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=`. Null keys are skipped. The input, predicate specifications and Polars expressions are prepared outside the timer. The process, GPU pipeline and allocator are warm. Route and batch-size order are shuffled each repetition.

Polars evaluates all expressions in one `frame.select(exprs).row(0)` call. Metal imports only the integer key. Fused Metal constructs the native predicate batch inside the timer. Separate Metal calls share the same fresh snapshot, counting each predicate synchronously. An untimed preflight verifies exactly one key import and zero exported columns. Each ordered tuple is checked against PyArrow, and counters verify one GPU dispatch in one command buffer for every fused batch.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The companion JSON contains samples, import times, GPU counters, expected counts, thresholds and library/source hashes.
