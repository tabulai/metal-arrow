# Fused integer predicate and filter on Apple M4 Max

Median end-to-end time for 16,777,216 rows, with 15 timed calls per route after 2 warmups. The predicate is `i64 >= 0`. Null predicate values drop the row. Each input column has about 5% independently placed nulls.

| Input | Rows kept | Polars (ms) | Polars mask + Metal (ms) | Fused Metal (ms) |
|---|---:|---:|---:|---:|
| Series | 7,969,203 | 7.71 | 5.80 | 5.06 |
| Four-column DataFrame | 7,969,203 | 9.80 | 12.54 | 11.52 |

Each route recomputes the comparison from the same prebuilt input and returns a materialized Polars result. Native Polars uses a Series comparison or a DataFrame expression. The mask route builds the mask in Polars and imports it into the existing Metal filter. The fused route evaluates the comparison inside the Metal filter. Timings include input snapshots and result conversion. Result destruction happens after the timer stops.

All routes run in one warmed process, in shuffled order per repetition and shape. Both Metal results are checked against native Polars, including row order, names, types and null positions. GPU dispatch is checked on each Metal call.

Polars 1.44.2, 16 Polars threads, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The companion JSON records each wall time and GPU counter delta, the seed, and source and library hashes.
