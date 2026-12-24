# TPC-H on Parquet files of DuckDB, Polars and PyArrow

**Metal Arrow won all 22 queries on each of six kinds of Parquet files** against Quixote 0.5.1’s hand-written plans on
an M4 Max, with 1 GB of data (SF1) and with 10 GB (SF10). Its programs for these queries used to read only files like
those that DuckDB writes with Zstd. On other files the benchmark ran slower plans, and with PyArrow’s default decimals
17 of the 22 queries failed. Now the programs read what DuckDB, Polars and PyArrow write by default.

The two sides are different kinds of plans. Quixote’s are hand-written plans for its general query engine, which runs
on the CPU. Metal Arrow’s are C++ and Metal programs, each written for one of these 22 queries, that use the CPU and
the GPU. No public function of Metal Arrow runs them, so these times do not show how fast it answers other queries.
[Below](#public-functions) are plans with its public functions.

| Files, SF1, 1 GB | Before | This version | Quixote plans | Quixote / this version | Smallest advantage | Queries won |
|---|---:|---:|---:|---:|---:|---:|
| DuckDB with Zstd | 0.085 s | **0.086 s** | 0.263 s | 3.1× | 2.39× (Q6) | 22/22 |
| DuckDB, its defaults | 0.282 s | **0.095 s** | 0.383 s | 4.0× | 2.39× (Q4) | 22/22 |
| Polars, its defaults | 0.435 s | **0.145 s** | 0.358 s | 2.5× | 1.75× (Q4) | 22/22 |
| PyArrow with Zstd and integer decimals | 0.772 s | **0.102 s** | 0.467 s | 4.6× | 2.31× (Q6) | 22/22 |
| PyArrow with Zstd | 17 queries fail | **0.111 s** | 0.469 s | 4.2× | 2.23× (Q6) | 22/22 |
| PyArrow, its defaults | 17 queries fail | **0.117 s** | 0.653 s | 5.6× | 3.09× (Q6) | 22/22 |

| Files, SF10, 10 GB | Before | This version | Quixote plans | Quixote / this version | Smallest advantage | Queries won |
|---|---:|---:|---:|---:|---:|---:|
| DuckDB with Zstd | 0.544 s | **0.536 s** | 2.101 s | 3.9× | 2.86× (Q6) | 22/22 |
| DuckDB, its defaults | 1.416 s | **0.716 s** | 3.003 s | 4.2× | 3.06× (Q12) | 22/22 |
| Polars, its defaults | 2.660 s | **1.053 s** | 2.974 s | 2.8× | 1.90× (Q12) | 22/22 |
| PyArrow with Zstd and integer decimals | 3.298 s | **0.629 s** | 4.947 s | 7.9× | 2.19× (Q6) | 22/22 |
| PyArrow with Zstd | 17 queries fail | **0.751 s** | 4.950 s | 6.6× | 2.24× (Q6) | 22/22 |
| PyArrow, its defaults | 17 queries fail | **0.951 s** | 6.743 s | 7.1× | 2.58× (Q17) | 22/22 |

A suite time is the sum of 22 query medians. Each median pools ten timed samples from two runs in which the engines
took turns. The Quixote times come from the runs of this version. In every query on every kind of file, even the
slowest of the ten Metal Arrow samples was faster than the fastest of Quixote’s. The smallest advantage was Q4 on the
SF1 files of Polars at 1.75× (4.8 ms vs 8.4 ms), the largest Q9 on the SF10 files that PyArrow wrote with Zstd and
integer decimals at 16.6× (59.9 ms vs 992 ms).

[Every query](queries.csv) · [Every run with its CPU load](rounds.csv) · [Build and checksums](build.json)

## How the files differ

| Writer | Compression | Rows in a row group | Data pages of a column chunk | Decimals |
|---|---|---:|---|---|
| DuckDB with Zstd | Zstd | 65,536 | one | 64-bit integers |
| DuckDB 2.0.1 | Snappy | 122,880 | one | 64-bit integers |
| Polars 2.2.0 | Zstd | up to 131,072 | several, of up to about 1 MiB | 64-bit integers |
| PyArrow 20.0.0 | Snappy | up to 1,048,576 | several, of up to about 1 MiB | seven bytes, the highest first |

The files of the first row are those of the [earlier comparisons](../tpch-fast-decoding-m4-max-2026-12-23/README.md).
Polars and PyArrow declare all columns as nullable, although these tables have no nulls. PyArrow starts every column
chunk with a dictionary. When that has grown to 1 MiB, the rest of the chunk holds plain values, so the pages of one
chunk can be of both kinds. All of these pages have version 1.

## What changed

* **Any number of pages.** The programs read column chunks with any number of version 1 and 2 pages, with plain values,
  indices of a dictionary or both. Nullable columns are fine as long as they have no nulls.
* **Large row groups.** The programs see a row group of more than 131,072 rows as pieces of up to 65,536, so that
  several CPU cores can work on it. A page that reaches into several pieces is decoded once. While one core does that,
  the others go on with other pieces.
* **Snappy.** The CPU cores have a decoder of their own for Snappy, which takes two pages at a time.
* **Decimals** of up to eight bytes become 64-bit integers right after their page was decoded.
* **Public reader.** `read_parquet` uses the same code. It used to leave Snappy and version 2 pages to the Parquet
  library of Arrow C++ and decimals that are stored as bytes to PyArrow. One CPU core also had to read a whole column
  chunk, however large.

The GPU only decodes plain Zstd pages. In Snappy files it has none to decode, but it still joins and adds up in 17 of
the 22 queries.

## Public functions

These plans (`metal_scan`) are written with Metal Arrow’s Python functions, as Quixote’s are with Quixote’s. Only Q11
also calls a private one.

| Files | Before | This version | Quixote plans | Quixote / this version | Queries won |
|---|---:|---:|---:|---:|---:|
| SF1, Polars, its defaults | 0.484 s | **0.367 s** | 0.357 s | 0.97× | 11/22 |
| SF1, PyArrow, its defaults | fails | **0.353 s** | 0.657 s | 1.86× | 17/22 |
| SF10, Polars, its defaults | 3.117 s | **1.993 s** | 2.902 s | 1.46× | 20/22 |
| SF10, PyArrow, its defaults | fails | **1.802 s** | 6.691 s | 3.71× | 20/22 |

Quixote stays ahead in half of the queries on the SF1 files of Polars. In Q16 it is ahead on all four, where these
plans take 2.5 to 3.2 times as long.

## Checks

* All answers of all executions with this version matched the stored DuckDB answers, including one warm-up per query
  and run. That makes 3,168 executions of the programs, which declined none of the files, and 1,056 of the plans with
  public functions.
* **DuckDB’s Zstd files are read as fast as before.** In a separate test only the two versions took turns, and the sum
  of the medians was 82.7 ms before and 82.6 ms now at SF1, and 429 ms and 431 ms at SF10. In the runs of the tables
  the GPU rests while Quixote runs. Some queries then take one of two times, for example 13 or 30 ms in Q12 at SF10,
  so the median of a single query can differ much between two runs of the same version.
* New tests compare what the readers return with the values that were written, for combinations of codecs, page
  versions, dictionaries and decimals with pages that end at other rows in each column. Some files have a null, or a
  codec that the readers do not know. Another test has all 22 programs answer from eleven kinds of files.
* The programs decline files with nulls, with other codecs than Zstd and Snappy or with other encodings. The benchmark
  then runs its earlier plans, which are slower and do not check everything that they rely on. The public reader leaves
  other codecs and encodings to the Parquet library, and columns with nulls to PyArrow.
* Damaged pages were only tested on the CPU, as before.
* The version before was measured on the same day. Its runs on files with DuckDB’s and Polars’ defaults and on those
  with integer decimals of PyArrow came about two hours before the others.
* Every run waited for 30 seconds with at least 90% of the CPU idle. While it ran, other programs could use at most 10%
  of the CPU on average and 20% at peak. Three runs did not pass and were repeated. Memory limits, the Mac and the versions
  are the same as in the [earlier comparison](../tpch-fast-decoding-m4-max-2026-12-23/README.md#checks).

## Reproduce

Build the revision that added this page with the [build and data preparation instructions](../../tpch/README.md), and
set `PYTHONPATH` as they say, so that DuckDB 2.0.1 and Polars 2.2.0 write the files. Use a fresh output directory.

```sh
for sf in 1 10; do
    for writer in duckdb polars pyarrow-integers pyarrow pyarrow-snappy; do
        python -m bench.tpch.rewrite ".build/tpch/sf$sf" ".build/tpch/sf$sf-$writer" "$writer"
        python -m bench.tpch.idle ".build/tpch/sf$sf-$writer" --out ".build/tpch/quiet/sf$sf-$writer" \
            --threads 16 --engines metal_optimized quixote --repeats 5 --schedules interleaved
    done
done
```

For the public functions, use the engines `metal_scan quixote`. For the version before, set `MA_LIBRARY` to a build of
revision `6ba5c98` and choose other `--out` folders. Both builds call themselves 0.1.2, but the checksums in the
reports tell them apart.
