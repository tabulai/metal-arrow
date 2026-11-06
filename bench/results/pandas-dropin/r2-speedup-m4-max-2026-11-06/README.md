# Faster explicit P2 filtering and left joins on the M4 Max

On the frozen 16M ArrowDtype workload, median repeated GPU time fell from
16.46 ms to 14.81 ms. Median first use fell from 116.14 ms to 107.25 ms.
Both include pandas conversion and materialization of the named Series. The
comparison used the original R2 Python package and native binaries, verified
against the hashes in the [original records](../r2-m4-max-2026-11-06/README.md).

## Where the work went

The GPU filter already had a bitmap of selected rows and a running count of
set bits. For eligible fixed-width columns, it now uses those counts to write
each selected value directly into its own output chunk. Nulls in the predicate
column fail the comparison. An unrelated nullable payload still takes the
general path if it contains nulls. The 16M filter went from three command
buffers and 18 dispatches to two buffers and 13 dispatches.

With one int64 right payload, the GPU join verifies build-key uniqueness and
then reads the matched payload while probing. It writes the payload and its
validity together. This removes two full-length int64 position arrays and
reduces the join from five command buffers and seven dispatches to two buffers
and two dispatches. On CPU, a validated compact key range now uses a four-byte
position per slot. Sparse domains retain the sorted lookup. Both routes preserve
left order, null matches, nullable payloads and duplicate-key rejection.

At 16M, the median warm GPU join fell from 4.13 ms to 2.59 ms. The full filter
stage, including input imports, measured 10.52 ms before and 10.73 ms after.
It still snapshots 404,750,338 bytes on every call. The per-process median
native peak fell from 936 MiB to 811 MiB and the process peak from 1,487 MiB
to 1,362 MiB. These peaks overlap.

## Measurements

The M4 Max ran macOS 26.6.2, Python 3.13.3, pandas 3.0.5 and PyArrow 20.0.0.
Each pair used two fresh processes with balanced, randomized arm order. Each
worker ran one first call and four repeated calls on the same ordinary frames,
releasing each result. Repeated latency is the median of the within-worker
medians. Every worker checked the frozen input hashes, compared the filtered
and joined rows to the stage oracle, and verified the ordered group sums and
pandas dtypes. Each arm stayed inside the frozen native and process budgets.

The [16M GPU records](16M-gpu-paired.json.gz) contain 20 pairs. The repeated
speedup was **1.11×** (paired pointwise 95% bootstrap interval 1.06–1.14×).
First-use speedup was **1.08×** (1.02–1.12×). All three public operations ran
on both arms. These figures apply to the explicit R2 calls.

| Size and route | Pairs | First call, R2 → optimized (ms) | Repeated call, R2 → optimized (ms) | Repeated speedup |
|---|---:|---:|---:|---:|
| [16M GPU](16M-gpu-paired.json.gz) | 20 | 116.14 → 107.25 | 16.46 → 14.81 | 1.11× |
| [16M CPU](16M-cpu-paired.json.gz) | 4 | 1,626.64 → 237.80 | 1,511.55 → 170.81 | 8.85× |
| [1M GPU](1M-gpu-paired.json.gz) | 4 | 57.88 → 58.54 | 5.03 → 4.18 | 1.20× |
| [1M CPU](1M-cpu-paired.json.gz) | 4 | 49.51 → 21.35 | 38.69 → 11.62 | 3.33× |

In the four-pair CPU control at 16M, the repeated join fell from 1,386.25 ms
to 46.36 ms. First-use GPU results at 1M varied enough that the interval
includes parity. The paired records contain every first and repeated sample.

A [10-pair filter control](16M-gpu-filter-only.json.gz) held the original
Python join path fixed and changed just the native library. It confirmed 13
filter dispatches and seven join dispatches. Repeated end-to-end time fell
from 18.94 to 17.51 ms in this run, with a wide 95% speedup interval of
0.77–1.39×. The filter consistently eliminates work, while the evidence for
a standalone latency gain is inconclusive.

The [64M GPU](64M-gpu.json) and [64M CPU](64M-cpu.json) scaling checks also
verified every intermediate row and group against the frozen oracle. They
used the candidate alone and are separate from the paired comparisons.

## Reproduction

From the repository root, point the baseline options at the original R2 Python
package directory and native library. The example uses the copies preserved in
the M4 Max build directory before this change. The raw records contain hashes
for both loaded packages and libraries, the runner, the fixture and its manifest.

```sh
cmake -S . -B .build/pandas-r2-opt -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/pandas-r2-opt -j 8
python3 -B -m bench.pandas_dropin.p2_speedup \
    --size 16M --execution gpu --pairs 20 --repeats 5 \
    --baseline-python .build/p2-opt-r2/python --baseline-library .build/p2-opt-r2/metal/libmetalarrow.dylib \
    --candidate-python python --candidate-library .build/pandas-r2-opt/libmetalarrow.dylib \
    --out /tmp/p2-16m-gpu-paired.json.gz
```
