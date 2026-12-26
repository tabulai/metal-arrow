# Metal Arrow 0.1.3 wheel validation on M4 Max

## Public Parquet reads

The 0.1.3 wheel read four columns of 59,986,052 rows in 30–60 ms. The published
0.1.2 wheel took 650–966 ms. This comparison measures the effect of making the
native reader available to wheel users. The 0.1.2 wheel always used PyArrow.
A source build of 0.1.2 with its optional reader enabled has a different baseline.

| Writer | Include price | 0.1.2 wheel | 0.1.3 wheel | Speedup |
|---|---|---:|---:|---:|
| DuckDB Zstd | Yes | 662.5 ms | 29.7 ms | 22.30× |
| DuckDB Zstd | No | 410.2 ms | 22.5 ms | 18.27× |
| Polars defaults | Yes | 650.7 ms | 39.8 ms | 16.35× |
| Polars defaults | No | 403.8 ms | 35.0 ms | 11.53× |
| PyArrow defaults | Yes | 966.2 ms | 59.6 ms | 16.22× |
| PyArrow defaults | No | 273.9 ms | 36.5 ms | 7.51× |

[The script](projection.py) calls `ma.read_parquet` with automatic engine selection
on SF10 lineitem. It reads order key, part key and ship date as days, optionally
including extended price as integer cents. The timer ends when the resident table
returns. The script then compares every column of the last result to PyArrow.
All comparisons passed. The Snappy file written by PyArrow used zero GPU dispatches.

Both environments used Python 3.13.3, PyArrow 27.0.0, NumPy 2.5.5 and pandas
3.1.2. Each cell takes the median of ten samples from two runs of five, each
after one warm-up. The second round reversed the order of versions and files.
These are warm reads of flat, non-null columns on one machine. The results
depend on the projection, file format and layout. For example, the four-column
DuckDB Zstd median for 0.1.3 was 36.1 ms in one run and 29.7 ms in the other.

[Round one, 0.1.3](projection-0.1.3.json) · [Round one, 0.1.2](projection-0.1.2.json) ·
[Round two, 0.1.2](projection-0.1.2-repeat.json) · [Round two, 0.1.3](projection-0.1.3-repeat.json)

To regenerate the [four-column chart](projection.png) from these samples,
run `python plot_projection.py` in this directory with Matplotlib installed.

## Installed wheel query checks

All 1,144 executions across 12 suites matched the stored DuckDB answers,
including warm-ups. All 880 specialized executions used the fused route.
Those plans are private to the benchmark. The Python plans use the library's
public operations except for a private helper in Q11. Each time sums the 22
per-query medians. Links give individual samples, routes, counters and hashes.

| Data | Parquet writer | Specialized plans | Python plans |
|---|---|---:|---:|
| SF1 | DuckDB Zstd | [0.083 s](sf1-zstd.json) | — |
| SF1 | PyArrow 27 defaults | [0.170 s](sf1-arrow27.json) | — |
| SF10 | DuckDB Zstd | [0.436 s](sf10-zstd.json) | [1.541 s](sf10-zstd-public.json) |
| SF10 | DuckDB defaults | [0.702 s](sf10-duckdb.json) | — |
| SF10 | Polars defaults | [1.065 s](sf10-polars.json) | [2.004 s](sf10-polars-public.json) |
| SF10 | PyArrow 20 Zstd with integer decimals | [0.615 s](sf10-pyarrow-integers.json) | — |
| SF10 | PyArrow 20 Zstd | [0.827 s](sf10-pyarrow.json) | — |
| SF10 | PyArrow 20 defaults | [1.012 s](sf10-pyarrow-snappy.json) | [1.784 s](sf10-pyarrow-public.json) |
| SF100 | DuckDB Zstd | [4.647 s](sf100-zstd.json) | — |

These are unofficial TPC-H checks on macOS 26.6.2, M4 Max with 16 CPU cores
and 128 GiB of memory. One process ran each suite with one warm-up and three
timed trials per query, or five timed trials for specialized DuckDB Zstd at
SF1 and SF10. The memory limit was 32 GiB, raised to 80 GiB at SF100.
There was no idle gate or cooling pause between suites. Use the
[controlled runs](../tpch-fast-decoding-m4-max-2026-12-23/README.md) for
cross-engine comparisons and the effect of heat at SF100.

## Reproduction

The [wheel instructions](../../../README.md#build-and-test-the-native-foundation)
cover the build and installation checks. The same cp311-abi3 wheel passed on
Python 3.11, 3.12, 3.13 and 3.14 with PyArrow 27. Python 3.13 with PyArrow 20
passed the fallback checks. The archive passed `twine check --strict`.

The measured 0.1.3 candidate predates the [M1/M2 grouped-sum fix](https://github.com/tabulai/metal-arrow/pull/47).
The [release](https://github.com/tabulai/metal-arrow/releases/tag/v0.1.3) uses the same Parquet reader.

* Candidate source revision `5fcdc6d21f735370293527eb2aaf0cf9fda85029`
* 0.1.3 candidate wheel SHA-256 `9ff54c810e8018a02bc231c3af547b04333d8cc5cd0fd07f3c3d5ae2183e2bf1`
* 0.1.2 wheel SHA-256 `ec0ca2ffea8be8e151b7b26c3121a041e0700fd31be49a25a02241270d6efd29`

Prepare the [original tables and query specifications](../../tpch/README.md)
and the [rewritten files](../tpch-file-layouts-m4-max-2026-12-24/README.md).
Run the projection command from each wheel environment. Run the query checks
from the 0.1.3 environment. Leave the checkout's Python package off the import
path and use a new output directory.

```sh
unset MA_LIBRARY MA_S1_LIBRARY
export PYTHONPATH="$PWD/.build/tpch/upstream"
data=.build/tpch
out=.build/wheel-check
mkdir -p "$out"
python -I bench/results/tpch-parquet-wheel-m4-max-2026-12-24/projection.py \
  "$data/sf10" "$data/sf10-polars" "$data/sf10-pyarrow-snappy" --out "$out/reads.json"
python -m bench.tpch.rewrite "$data/sf1" "$out/sf1-arrow27" pyarrow-snappy
python -m bench.tpch.run metal_optimized "$out/sf1-arrow27" --threads 16 --repeats 3 --out "$out/sf1-arrow27.json"
for sf in sf1 sf10; do
  python -m bench.tpch.run metal_optimized "$data/$sf" --threads 16 --repeats 5 --out "$out/$sf-zstd.json"
done
for writer in duckdb polars pyarrow-integers pyarrow pyarrow-snappy; do
  python -m bench.tpch.run metal_optimized "$data/sf10-$writer" --threads 16 --repeats 3 --out "$out/sf10-$writer.json"
done
for name in sf10 sf10-polars sf10-pyarrow-snappy; do
  python -m bench.tpch.run metal_scan "$data/$name" --threads 16 --repeats 3 --out "$out/$name-scan.json"
done
MA_MEMORY_LIMIT=85899345920 python -m bench.tpch.run metal_optimized "$data/sf100" \
  --threads 16 --repeats 3 --out "$out/sf100-zstd.json"
```
