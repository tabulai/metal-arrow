# Polars `cum_sum` and the native prefix-sum scan on Apple M4 Max

At 16,777,216 rows Polars' `cum_sum` took 45.7 ms on a UInt64 column. The same sums through metal-arrow, from a Polars Series to a Polars Series, took 5.82 ms with the GPU scan (7.8 times as fast) and 5.73 ms with the CPU scan (7.8 times). The scan alone, on a buffer the context already held, took 2.15 ms on the GPU with recycled buffers, 4.00 ms with new buffers and 1.81 ms on the CPU.

No native route here goes through the Polars engine or pandas accelerator mode. Each calls the scan primitive directly, so these numbers show what routing `cum_sum` could gain, not what unchanged Polars or pandas code gets.

## Back to back

Times are in milliseconds, with the speedup over Polars in parentheses. Each call directly follows a call of the same route.

| Rows | Polars `cum_sum` | NumPy `cumsum` | Series to Series, GPU scan | Series to Series, CPU scan | Scan alone, GPU, recycled buffers | Scan alone, GPU, new buffers | Scan alone, CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 0.666 | 0.382 (1.7×) | 0.697 (0.94×) | 0.253 (2.6×) | 0.666 (1.0×) | 0.644 (1.0×) | 0.177 (3.7×) |
| 1,048,576 | 2.86 | 1.54 (1.8×) | 0.702 (4.0×) | 0.480 (5.8×) | 0.733 (3.8×) | 0.830 (3.3×) | 0.314 (8.8×) |
| 4,194,304 | 11.1 | 6.55 (1.7×) | 1.93 (5.7×) | 1.52 (7.3×) | 0.898 (12.4×) | 1.53 (7.2×) | 0.790 (14.1×) |
| 16,777,216 | 45.7 | 24.3 (1.8×) | 5.82 (7.8×) | 5.73 (7.8×) | 2.15 (21.0×) | 4.00 (11.4×) | 1.81 (24.6×) |
| 67,108,864 | 184 | 98.6 (1.8×) | 20.7 (8.8×) | 24.1 (7.5×) | 4.12 (43.6×) | 15.2 (12.1×) | 10.2 (17.7×) |

## After 200 ms of work on the main thread

The main thread computes for 200 ms before every timed call, as a CPU program does between two steps, so the GPU has been idle for that long when the call starts. Polars is timed the same way.

| Rows | Polars `cum_sum` | NumPy `cumsum` | Series to Series, GPU scan | Series to Series, CPU scan | Scan alone, GPU, recycled buffers | Scan alone, GPU, new buffers | Scan alone, CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 0.788 | 0.437 (1.8×) | 1.01 (0.75×) | 0.388 (1.9×) | 1.07 (0.73×) | 0.923 (0.83×) | 0.220 (3.4×) |
| 1,048,576 | 3.01 | 1.61 (1.9×) | 1.66 (1.8×) | 0.745 (4.0×) | 1.03 (2.9×) | 1.38 (2.2×) | 0.288 (10.4×) |
| 4,194,304 | 11.6 | 6.20 (1.9×) | 3.00 (3.8×) | 2.00 (5.8×) | 1.62 (7.2×) | 2.16 (5.4×) | 1.06 (11.0×) |
| 16,777,216 | 45.0 | 24.6 (1.8×) | 7.62 (5.9×) | 6.58 (6.8×) | 3.30 (13.6×) | 5.80 (7.7×) | 2.68 (16.8×) |
| 67,108,864 | 183 | 98.8 (1.8×) | 23.1 (7.8×) | 24.4 (7.3×) | 7.89 (22.7×) | 17.7 (10.1×) | 10.9 (16.5×) |

## Polars across numeric types

Polars' own `cum_sum` at 16,777,216 rows, as the median of 20 calls in milliseconds. The columns hold random values below 100. The native scan handles only UInt64, so the other types have nothing to compare with.

| Type | `Series.cum_sum()` | `DataFrame.select` | Streaming engine |
|---|---:|---:|---:|
| UInt64 | 44.4 | 44.3 | 45.6 |
| Int64 | 44.7 | 44.5 | 44.2 |
| Float64 | 44.0 | 44.0 | 44.5 |
| UInt32 | 41.7 | 41.4 | 44.4 |
| Int32 | 42.7 | 41.7 | 43.0 |
| Float32 | 43.8 | 43.3 | 43.4 |

The three ways returned identical results, except for Float32 through the streaming engine (by up to 5.5e-07 of the sum). There the sums differ from `Series.cum_sum()` in rounding.

## Method

The column holds random values below 2^32 in one chunk without nulls. Before timing, the result of every route at every size is compared exactly with Polars'. The native scan is exclusive: each entry is the sum of the values before it, and the total is appended. Without its leading zero that is Polars' inclusive result. The native scan also fails on overflow, where Polars wraps around.

- **Polars and NumPy** run `series.cum_sum()` and `numpy.cumsum(values)`, including the allocation of their result.
- **Series to Series** takes the Series' values as a NumPy array without a copy and calls `metal_arrow.primitives.exclusive_scan_u64`. That copies the values into a native buffer, scans them, copies the sums into a new NumPy array and releases the native buffers. The array becomes a Polars Series without a copy.
- **Scan alone** calls `ma_cpu_exclusive_scan_u64` through the C ABI on a buffer uploaded before timing. It allocates its output inside the timed call. With recycled buffers, the context's buffer cache supplies the output and the scan's two work buffers from earlier calls. With new buffers the cache is off and all three are allocated on every call. The CPU scan runs on up to 16 threads and writes to host memory, which the cache does not manage.

Each size runs 3 passes, with the routes in a new order each time. In a pass a route makes 3 untimed calls and 20 timed ones back to back, then 3 untimed calls and 10 timed ones that each follow the main-thread work. A table cell is the slowest pass's median. Its speedup is the smallest of the passes' speedups, each taken against Polars' median in the same pass and regime.

Native counters are read around every timed block, outside the timer. The run fails unless the GPU routes dispatched GPU work and the others none, the recycled-buffer route allocated nothing new, and the new-buffer route reused nothing.

Polars 1.44.2 with 16 threads, NumPy 2.5.2, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The JSON has every sample and counter, the order of each pass, the seed, and the source and library hashes.
