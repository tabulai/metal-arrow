# R2 explicit pandas P2 pipeline on the M4 Max

The explicit CPU and Metal implementations matched the frozen ArrowDtype oracle.
At 16,777,216 fact rows, the filter selected 8,116,520 rows. The unique left join
matched 7,214,068 and emitted missing right payloads for 902,452. All 128 group
sums, their first-observed order, index, names and dtypes matched. The ordered
result SHA-256 was `9b009d51cc8888882efae9e57773b615dfe7747752a67957c20f65bc8650b9cf`.
The runner also compared every intermediate row, including the selected index.

## Measurement

Each execution mode and row count ran in its own process on the M4 Max with
macOS 26.6.2, Python 3.13.3, pandas 3.0.5 and PyArrow 20.0.0. The CPU reference
used a CPU-only library. After preparing the two ordinary pandas frames, the
timer covered package import on first use, conversion to Arrow tables including
the fact index, native setup, the three public operations, and materialization
of the pandas Series. Each process made one first call and three further calls
on the same frames. Input hashing and intermediate verification ran separately.
The result records the first call and each repeat. These are descriptive
explicit-API timings. R3 will measure the unchanged pandas expression.

| Input and route | First call (ms) | Median of 3 repeats (ms) | Peak native charge (MiB) | Peak process footprint (MiB) |
|---|---:|---:|---:|---:|
| [1M GPU](1M-gpu.json) | 53.0 | 6.5 | 59 | 320 |
| [1M CPU](1M-cpu.json) | 47.9 | 37.1 | 40 | 134 |
| [16M GPU](16M-gpu.json) | 111.7 | 29.1 | 936 | 1,487 |
| [16M CPU](16M-cpu.json) | 1,504.0 | 1,377.2 | 636 | 1,250 |
| [64M GPU](64M-gpu.json) | 256.9 | 62.3 | 3,623 | 4,997 |
| [64M CPU](64M-cpu.json) | 5,617.7 | 5,307.5 | 2,543 | 4,716 |

All six cases stayed within their frozen native and process memory ceilings.
At 16M, the three repeat medians on Metal were 17.5 ms for filtering,
9.5 ms for joining and 1.2 ms for grouped sum. The corresponding CPU times
were 51.1 ms, 1,253.2 ms and 70.5 ms. Each stage includes its native import
and result export. The end-to-end samples also include pandas conversion
and object cleanup.

The 16M GPU replay recorded 18 dispatches for filtering, seven for the join
(uniqueness check, lookup, validity and payload gather), and one for grouped sum.
The native input copies were 404,750,338 bytes in the filter, 33,554,432 in the
join, and zero in the grouped sum. These counts cover the snapshot copies into
the native context. They include the materialized fact index at import.
Time and process memory also cover pandas and Arrow work outside the native
allocator. Native and process peaks overlap.

For the frozen inputs the GPU lookup uses a dense index. It switches to a
sorted lookup for sparse signed keys. The independent CPU reference sorts build
keys and binary-searches for each probe. Grouped sum accumulates on the GPU,
then the host checks overflow when requested, orders the observed groups by
their earliest row and assembles the output. P2 requests wraparound.

## Reproduction

From the repository root, use the pinned pandas/PyArrow environment. Each
JSON record includes the native library and package hashes, build provenance,
per-stage times, replay counters, input and result checks, and memory ceilings.

```sh
cmake -S . -B .build/pandas-r2-metal -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/pandas-r2-metal -j 8
cmake -S . -B .build/pandas-r2-cpu -DMA_ENABLE_METAL=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/pandas-r2-cpu -j 8
for size in 1M 16M 64M; do
    PYTHONPATH=python MA_LIBRARY="$PWD/.build/pandas-r2-metal/libmetalarrow.dylib" \
        python3 -B -m bench.pandas_dropin.p2_explicit --size "$size" --execution gpu --repeat 4 --out "/tmp/r2-$size-gpu.json"
    PYTHONPATH=python MA_LIBRARY="$PWD/.build/pandas-r2-cpu/libmetalarrow.dylib" \
        python3 -B -m bench.pandas_dropin.p2_explicit --size "$size" --execution cpu --repeat 4 --out "/tmp/r2-$size-cpu.json"
done
```

For the relational tests with poisoned buffers, Metal validation, and the
16M-by-2M duplicate-null refusal case, use the Metal build above.

```sh
export MA_LIBRARY="$PWD/.build/pandas-r2-metal/libmetalarrow.dylib"
PYTHONPATH=python MA_S1_LIBRARY="$MA_LIBRARY" MA_S1_ARROW_STORAGE=metal \
    MA_S1_POISON=1 MA_P2_LARGE=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
    python3 -B -m unittest discover -s tests/s1 -p '*relational*.py' -v
```
