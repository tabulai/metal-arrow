<!-- begin generated two-key report -->
# Two-key H2O group-by on Apple M1 Ultra

With 100 million rows already in memory, the direct two-key Metal operator computed H2O Q2 in **18.64 ms**, versus 152.77 ms for the previous packed-key Metal path and 65.34 ms for PyArrow. Including conversion from and back to pandas, the 100M medians were 285.03 ms for the explicit Metal Arrow call and 308.92 ms for PyArrow.

## Q2 on resident inputs

Q2 sums the integer column `v1` by two categorical columns, `id1` and `id2`. Each tier has 100 labels per key and produces 10,000 observed groups. Both native arms materialize labeled dictionary keys and int64 sums. Each cycle includes all six possible engine orders, shuffled with a fixed seed. The table uses 12 timed rounds per input size after one warm-up per engine. Speedups divide the comparator’s median by the direct Metal median. Wins count individual paired rounds with a shorter Metal time.

| Input rows | Packed Metal (ms) | Direct Metal (ms) | PyArrow (ms) | vs packed | vs PyArrow | Wins vs packed | Wins vs PyArrow |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10M | 20.46 | 4.27 | 12.14 | 4.79× | 2.84× | 12/12 | 12/12 |
| 100M | 152.77 | 18.64 | 65.34 | 8.19× | 3.50× | 12/12 | 12/12 |

The baseline widens both category codes and the value to int64 during setup. Each query then packs the two keys into one int64 column on the CPU and copies the result into native storage. The candidate consumes the separate int32 code columns and int32 values directly. Its native query took one GPU dispatch per measured call. The previous path took five and snapshotted 80 MB per call at 10M or 800 MB at 100M. The direct path eliminated that per-call input copy. [10M samples and counters](10m/q2-resident.json) · [100M samples and counters](100m/q2-resident.json)

The resident comparison excludes input preparation and the first query. These are their measured costs in milliseconds. Each cell shows **input setup / first query**. The first query uses prepared inputs and warms the engine before the paired rounds.

| Rows | Packed Metal | Direct Metal | PyArrow |
|---:|---:|---:|---:|
| 10M | 470.7 / 42.7 | 178.5 / 10.0 | 187.1 / 57.6 |
| 100M | 2593.1 / 278.7 | 1982.1 / 35.6 | 1859.5 / 116.1 |

## Q2 from pandas to pandas

All three arms started from the same pre-created DataFrame with two pandas categorical columns and an int32 measure. Metal Arrow used the public `group_sum(frame, ["id1", "id2"], "v1", execution="gpu")` entry point. PyArrow converted the frame and grouped the resulting table. Stock pandas called `groupby(..., observed=True, sort=False).sum()`. Each timer includes its route’s input conversion and production of a pandas DataFrame with a RangeIndex, two categorical keys and an int64 sum. All engine orders are balanced across 12 timed rounds per input size after one warm-up per engine.

| Input rows | Explicit Metal Arrow (ms) | PyArrow (ms) | Stock pandas (ms) | vs PyArrow | vs pandas | Wins vs PyArrow | Wins vs pandas |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10M | 31.03 | 35.60 | 178.65 | 1.15× | 5.76× | 12/12 | 12/12 |
| 100M | 285.03 | 308.92 | 1770.32 | 1.08× | 6.21× | 12/12 | 12/12 |

One-time costs are shown in milliseconds. Frame setup converts the shared Arrow source into a pandas categorical DataFrame. The first-call columns time the query after frame and context setup. Each later public Metal call also converted the input frame and snapshotted its two int8 category codes and int32 value into native storage, totaling 60 MB at 10M and 600 MB at 100M per call. [10M public-API samples](10m/q2-pandas.json) · [100M public-API samples](100m/q2-pandas.json)

| Rows | Read Feather | Build frame | Metal context | First Metal | First PyArrow | First pandas |
|---:|---:|---:|---:|---:|---:|---:|
| 10M | 38.3 | 96.9 | 47.3 | 44.3 | 77.7 | 203.6 |
| 100M | 444.9 | 1197.1 | 47.6 | 359.1 | 351.4 | 2091.0 |

## All measured query and size combinations

Median wall times in milliseconds. Q2 uses the interleaved resident runs above. The other controls ran in separate engine processes with five timed calls at 10M and three at 100M after one warm-up. Q1 uses the existing fused single-key operator on both builds. Other Metal queries use the same GPU-assisted composition, including native CPU float64 sums where needed. Small control differences can reflect workstation timing variation.

The previous Metal path had a lower median than PyArrow on **9/15** measured query-size combinations. The candidate did so on **11/15**. Each query-size combination counts once, regardless of its runtime.

| Rows | H2O query | Previous Metal (ms) | New Metal (ms) | PyArrow (ms) |
|---:|---|---:|---:|---:|
| 10M | Q1 · Sum by one key | 1.26 | 1.01 | 6.64 |
| 10M | Q2 · Sum by two keys | 20.46 | 4.27 | 12.14 |
| 10M | Q3 · Sum and mean | 46.41 | 46.10 | 40.55 |
| 10M | Q4 · Three means | 20.44 | 20.88 | 8.36 |
| 10M | Q5 · Three sums | 49.76 | 51.83 | 44.97 |
| 10M | Q7 · Maximum minus minimum | 34.10 | 37.16 | 37.21 |
| 10M | Q8 · Largest two | 61.08 | 59.43 | 1,459.55 |
| 10M | Q10 · Six-key sum and count | 224.33 | 231.97 | 871.84 |
| 100M | Q1 · Sum by one key | 3.54 | 3.87 | 56.07 |
| 100M | Q2 · Sum by two keys | 152.77 | 18.64 | 65.34 |
| 100M | Q3 · Sum and mean | 559.52 | 560.56 | 1,377.27 |
| 100M | Q4 · Three means | 148.33 | 149.11 | 49.27 |
| 100M | Q5 · Three sums | 672.96 | 671.27 | 1,363.81 |
| 100M | Q7 · Maximum minus minimum | 496.19 | 496.99 | 1,365.32 |
| 100M | Q8 · Largest two | 824.58 | 823.81 | 35,469.66 |

Raw controls at [10M rows](10m/) and [100M rows](100m/) include each sample, build-specific Q1 and aggregate timings, and full-result verification. H2O Q10 returned 10M output rows at 10M input and was omitted at 100M to bound memory use. The measured suite covers eight group-by queries at 10M and seven at 100M.

## Scope and reproduction

The M1 Ultra Mac Studio has 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. PyArrow 23.0.0 used 20 compute threads and the pandas diagnostic used pandas 2.3.3. Both H2O fixtures use K=100, random input order and 0% missing values, generated from the pinned upstream R script with seed 108. Each Q2 warm-up and timed result was decoded and compared by both keys and every integer sum to the full Polars reference outside the timer. The Q2 raw JSONs include fixture, reference-output and dylib SHA-256 hashes. [Generator and commands](../../h2o_input.py) · [Upstream H2O workload](https://github.com/duckdblabs/db-benchmark/tree/2f05a6fca95116ab65e9cf8af53f9dc144a8023f)

The direct kernel supports two dictionary keys with signed int8, int16 or int32 codes, an int32 value, up to 65,536 possible pairs and fewer than 2³² input rows. For a wider category domain the public wrapper packs the keys and uses the existing sparse grouped-sum path. Null keys drop the row. Null values are skipped and an observed all-null group yields zero. The resulting int64 sum is exact under those limits. These timing fixtures exercised the non-null case. The pandas timing measures an explicit Metal Arrow API call.

To reproduce the run, build the two native libraries, prepare the canonical inputs, create the Polars references with `bash bench/results/h2o-two-key-m1-ultra-2026-11-06/replay.sh references`, then run `bash bench/results/h2o-two-key-m1-ultra-2026-11-06/replay.sh` from the benchmark checkout. The driver accepts overrides for the libraries, candidate Python bindings, input paths and results directory. [Replay driver](replay.sh) · [Resident harness](../../h2o_q2_paired.py) · [Pandas harness](../../h2o_q2_pandas.py)
<!-- end generated two-key report -->

## Build and correctness checks

The baseline was `cf9a585922645e9c3116b12f0675607657c149a9`. The candidate
source was `b294006f7c3b4da3004258591c963e40f683b4dc`. Both dylibs were
built in separate directories with CMake 4.2.1, Xcode 16.3, the vendored
metal-cpp headers, `-DMA_ENABLE_METAL=ON`, and `-DCMAKE_BUILD_TYPE=RelWithDebInfo`.
The timings were collected on macOS 26.5.1 (25F80). The paired harness checked the
loaded path and SHA-256 of each dylib. The old and new embedded metallib SHA-256
digests were `e008b86ad73f48fd67de6a1ee56b9a17ae3efbe9d27adb75c8a4980db9c79513`
and `8077e4bfecd2ac19b7f5d3f97500d214753495193f2de15a71f7566a630d1225`.

All 43 CTest cases passed. The Python run passed all 31 tests across ABI coverage,
the relational API and native grouped sums. The 12 native grouped-sum tests
also ran with the Metal API and shader validators enabled. Tests cover signed
carry under contention, independently sliced chunks, absent categories, nulls,
invalid indices, the last legal dense slot, and memory-budget failure and retry.
The CPU-only build and its targeted two-key API tests also passed.
