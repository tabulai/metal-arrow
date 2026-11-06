# H2O group-by results on the M1 Ultra, November 6, 2026

The [project README](../../../README.md#h2o-group-by-benchmarks-on-m1-ultra) compares Metal Arrow, DuckDB and PyArrow. Each file below contains the individual wall times, warm-ups, engine order, GPU counters, DuckDB query plan, setup times and Polars validation for one query and input size. The merged Metal Arrow build is labeled `candidate` in the JSON.

| Query | 10 million rows | 100 million rows |
|---|---|---|
| Q1 | [samples](q1-10m.json) | [samples](q1-100m.json) |
| Q2 | [samples](q2-10m.json) | [samples](q2-100m.json) |
| Q3 | [samples](q3-10m.json) | [samples](q3-100m.json) |
| Q4 | [samples](q4-10m.json) | [samples](q4-100m.json) |
| Q5 | [samples](q5-10m.json) | [samples](q5-100m.json) |
| Q7 | [samples](q7-10m.json) | [samples](q7-100m.json) |
| Q8 | [samples](q8-10m.json) | [samples](q8-100m.json) |
| Q10 | [samples](q10-10m.json) | [samples](q10-100m.json) |

## Measurement

- **Host and build.** Mac Studio, M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB unified memory, macOS 26.5.1. The Metal-enabled library was rebuilt from merged commit `66f7eaacdb1bdec66732924469f6ad2c1ef731ad` with CMake's `RelWithDebInfo` configuration. Its SHA-256 was `ff53e15326068c7fca3dff83818534fe654a4521c0fea5675c76ae69534437b2`. Python 3.14.2 used pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0 and PyArrow 23.0.0.
- **Input and output.** Both fixtures use the H2O generator's unsorted data with 100 groups for the low-cardinality keys, seed 108 and no missing values. All engines start each query with the same projected pandas frame. String keys are categorical, integer keys and measures are int32, and `v3` is float64. The timer includes input conversion or snapshots, query execution and creation of the complete pandas result. Reading Feather, constructing the common input frame, creating reusable contexts, registering the frame with DuckDB, garbage collection and correctness checks happen outside the timer. Both CPU engines use 20 threads. [Fixture generator recipe](../../h2o_input.py)
- **Engine paths.** Metal Arrow calls its explicit pandas operations with `execution="gpu", output="pandas"` and takes fresh input snapshots. Float64 sums and means can also use CPU accumulation. DuckDB scans the registered frame and returns `.df()`. PyArrow converts the frame to an Arrow table and returns `.to_pandas()`. On Q8 DuckDB uses grouped top-two and PyArrow uses two grouped maxima while preserving ties. [Query implementations and timer](../../h2o_suite_pandas.py)
- **Repetitions.** Each query and size runs in its own process. Each engine gets one warm-up, then eight timed calls, or four for Q10. The four-way schedule rotates engine positions and predecessors. It includes a historical Metal control at `540fdc2`, labeled `before` in the samples. Only the merged build and the two requested peers appear in the project README. Reported times are medians of the timed calls.
- **Output checks.** Every warm-up and timed result is checked against the complete Polars 1.40.0 reference. Keys, integer results and the Q8 top-two values are checked exactly. Float aggregates use `rtol=atol=1e-11`. For Q10 the checker compares all six keys, sums and counts across every output row and checks that every reference group was visited. [Verifier](../../h2o_suite_oracle.py)

Across both sizes the three reported engines produced 360 timed outputs and 48 warm-up outputs. All 408 matched the Polars reference under the checks above. Metal Arrow had the lowest time among these engines in 118 of 120 paired rounds. DuckDB finished first once on 100M Q4 and once on 100M Q10. In the 100M Q10 process, building the shared pandas frame took 9.03 s and registering it with DuckDB took another 0.72 s before the repeated query calls. [Q4 samples](q4-100m.json) · [Q10 timings and setup](q10-100m.json)

## Reproduce

Use the [full-suite replay commands](../h2o-full-pandas-m1-ultra-2026-11-06/README.md#reproduce) from checkout `66f7eaa`. Build its `macore` target with `-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo` and set `LIB` to that dylib. Keep the replay's historical checkout at `540fdc2`, use the canonical Feather files and Polars references, and select a fresh output directory. The run used schedule seed `20261106` and a 48 GiB native memory budget per Metal context.
