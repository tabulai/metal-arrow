# Four engines on TPC-H at SF1, SF10 and SF100

We ran the [Metal Arrow 0.1.3 PyPI wheel](https://pypi.org/project/metal-arrow/0.1.3/)
alongside Quixote, DuckDB and Polars on December 26, 2026. Each cell links to
the raw timings for all 22 queries. Lower times are better.

| Engine | SF1 | SF10 | SF100 |
| --- | ---: | ---: | ---: |
| Metal Arrow 0.1.3 | [0.283 s](sf1/metal_optimized.json) | [1.036 s](sf10/metal_optimized.json) | [9.84 s](sf100/metal_optimized.json) |
| Quixote 0.5.1 | [1.084 s](sf1/quixote.json) | [7.609 s](sf10/quixote.json) | [64.87 s](sf100/quixote.json) |
| DuckDB 2.0.1 | [1.346 s](sf1/duckdb.json) | [10.422 s](sf10/duckdb.json) | [90.38 s](sf100/duckdb.json) |
| Polars 2.2.0 | [1.347 s](sf1/polars.json) | [8.920 s](sf10/polars.json) | [75.47 s](sf100/polars.json) |

![Suite times in seconds for each engine and scale, as listed in the table above.](comparison.png)

**Other workloads shared this Mac.** They used about 54.3% of total CPU
capacity during the last 53 seconds sampled at SF10 and 35.3% over SF100.
The [load samples](load.csv) use changes in CPU time outside the benchmark
process group at roughly four-second intervals. Sampling began partway
through SF10. It excludes SF1 and cannot measure competing GPU work or heat.
These conditions can affect CPU and GPU plans differently. Use the
[quieter two-engine study](../tpch-fast-decoding-m4-max-2026-12-23/README.md)
for a comparison under lighter load.

## What the numbers measure

* Each total sums **22 per-query medians**. Each query ran once to warm up and
  three more times for measurement. The timer includes Parquet reads and Arrow
  output. It excludes setup and answer checking.
* The [runner](../../tpch/compare.py) kept one process per engine and allowed
  only one to run a query at a time. It rotated the starting engine after each
  trial. Across the warm-up and three timed trials, each engine went first once.
* The [verifier](../../tpch/run.py) checked all **1,056 outputs**, including
  warm-ups, against answers generated from DuckDB 1.5.5 tables. It compares
  row counts, ordering with ties and values, allowing a relative or absolute
  tolerance of 1e−7 only for designated floating-point columns.
* All engines read the same eight Zstd Parquet files at each scale. DuckDB
  1.5.5 generated them with a 65,536-row group target. The files occupied
  0.22, 2.21 and 22.64 GiB respectively. This is an unofficial comparison
  with fixed parameters, outside the TPC-H power and throughput tests.

## Plans and hardware

The Mac had an M4 Max with 16 CPU cores and 128 GiB of unified memory, running
macOS 26.6.2. Every engine used CPython 3.13.3, PyArrow 27.0.0 and a 16-thread
setting. The engines used different memory policies.

* **Metal Arrow** used its [specialized TPC-H plans](../../tpch/README.md#plans-and-input)
  for all 264 executions. They use CPU and Metal kernels and can skip the GPU
  for some queries. These plans are private to the benchmark. The context
  limit was 32 GiB at SF1 and SF10 and 80 GiB at SF100.
* **Quixote** ran hand-written plans with a 16 GiB runtime limit and an
  8 GiB query limit. **Polars** used its default lazy engine. Both used
  [the upstream query builders](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch).
* **DuckDB** ran SQL from `tpch_queries()` over Parquet views. DuckDB and
  Polars used their default memory policies.

## Reproduce

Follow the [data preparation instructions](../../tpch/README.md#reproduce-on-an-apple-silicon-mac)
to generate SF1, SF10 and SF100 and check out the upstream query builders.
For timing, use a fresh Python 3.13 environment at the repository root.
The [wheel](https://pypi.org/project/metal-arrow/0.1.3/#files) used here has
SHA-256 `1d38521a8906e23d314bfe692e07d5e9e5e33cf5aabd599a11ba690c9c88702d`.

```sh
python -m pip install 'metal-arrow[native-parquet]==0.1.3' 'pyarrow==27.0.0' \
    'quixote-engine==0.5.1' 'duckdb==2.0.1' 'polars==2.2.0'
unset MA_LIBRARY MA_S1_LIBRARY MA_MEMORY_LIMIT MA_PARQUET_LIBZSTD
export PYTHONPATH="$PWD/.build/tpch/upstream" POLARS_MAX_THREADS=16
for sf in 1 10 100; do
    if [ "$sf" = 100 ]; then export MA_MEMORY_LIMIT=85899345920; fi
    python -m bench.tpch.compare ".build/tpch/sf$sf" --threads 16 --repeats 3 \
        --engines metal_optimized quixote duckdb polars \
        --out ".build/tpch/four-engines/sf$sf"
done
```

To regenerate the chart from the archived results, install Matplotlib and
run the following from the repository root.

```sh
PYTHONPATH=. python bench/results/tpch-four-engines-m4-max-2026-12-26/plot.py
```
