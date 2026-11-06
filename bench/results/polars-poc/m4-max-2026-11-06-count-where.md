# Direct integer predicate counts on Apple M4 Max

Median end-to-end time in milliseconds over 15 calls per route after 2 warmups. The predicate is `i64 >= 0` on a four-column single-chunk numeric DataFrame, targeting 50.0% of non-null Int64 keys. Each column has about 5% independently placed nulls. Null keys contribute zero.

| Input rows | Matches | Polars expression sum | Polars Series sum | Polars filter + height | Metal filter_where + height | Polars mask + Metal count | CPU count_where | Metal count_where |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 497,779 | 0.332 | 0.119 | 0.560 | 1.347 | 0.330 | 0.420 | 0.397 |
| 4,194,304 | 1,993,780 | 0.623 | 0.489 | 2.777 | 3.703 | 0.682 | 1.591 | 1.239 |
| 16,777,216 | 7,965,237 | 1.885 | 1.876 | 10.476 | 11.762 | 2.364 | 6.497 | 3.517 |

Each call starts with the same prebuilt frame, evaluates the predicate and returns a Python integer. Polars expression sum runs `frame.select((pl.col('i64') >= t).sum()).item()` using a prebuilt expression. Series sum computes `(frame['i64'] >= t).sum()` on each call. Both filter-and-height routes include creating and releasing the filtered frame. The Polars mask + Metal count route computes its Boolean mask inside the timer.

The direct adapter routes snapshot only the key. Timings include the native call, GPU completion and scalar readback where applicable. An untimed preflight checks the direct GPU route imports only the key and exports zero chunked results. Every count is checked against PyArrow compute. Each repetition shuffles routes within one warmed process. GPU counters are checked outside the timer, including one dispatch in one command buffer for each direct Metal count.

Polars 1.44.2 with 16 threads, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The JSON includes raw samples, GPU-counter deltas, workload settings, source hashes and the loaded library hash.
