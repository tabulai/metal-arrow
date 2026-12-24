# TPC-H after speeding up the Parquet page decoders

**Metal Arrow won all 22 queries in each of four quiet comparisons** against Quixote 0.5.1’s hand-written plans on
10 GB of data (SF10) on an M4 Max. Pooling all 28 timed samples per query and engine gives **0.440 s for Metal Arrow
and 2.148 s for Quixote**. Release 0.1.2, measured the same way in the same session, took 0.826 s. This version
takes 47% less time.

The two sides are different kinds of plans. Quixote’s are hand-written plans for its general query engine, which
runs on the CPU. Metal Arrow’s are C++ and Metal programs, each written for one of these 22 queries, that use the
CPU and the GPU. No public function of Metal Arrow runs them, so these times do not show how fast it answers other
queries. [Below](#where-the-advantage-is-smaller) are plans with its public functions and other conditions that suit
it less.

![Suite times and each query at SF10](comparison.png)

| Data | Metal Arrow 0.1.2 | This version | Less time than 0.1.2 | Quixote plans | Quixote / this version | Queries won |
|---|---:|---:|---:|---:|---:|---:|
| SF1, 1 GB | 0.237 s | **0.084 s** | 65% | 0.260 s | 3.1× | 22/22 |
| SF10, 10 GB | 0.826 s | **0.440 s** | 47% | 2.148 s | 4.9× | 22/22 |
| SF100, 100 GB | 8.218 s | **3.798 s** | 54% | 21.05 s | 5.5× | 22/22 |

A suite time is the sum of 22 query medians. SF1 and SF10 pool 28 timed samples per query from four runs, SF100
pools six from two runs. The Quixote times come from the runs of this version. Wins compare unrounded medians.

At SF10 the smallest advantage over Quixote was Q11 at 3.31× (5.3 ms vs 17.6 ms), the largest Q21 at 8.28× (22.1 ms
vs 183.0 ms). In every query even the slowest of the 28 Metal Arrow samples was faster than the fastest of
Quixote’s. That also holds at SF1 and SF100. At SF10, Q16 became 5.4 times as fast as in release 0.1.2 (26.2 ms to
4.8 ms) and Q21 1.5 times (33.7 ms to 22.1 ms), the largest and the smallest gain.

[Every query at each size](queries.csv) · [Every accepted run of Metal Arrow with its CPU load](rounds.csv) · [Build
and checksums](build.json)

## Where the advantage is smaller

| Conditions | Metal Arrow 0.1.2 | This version | Less time than 0.1.2 | Quixote plans | Quixote / this version | Queries won |
|---|---:|---:|---:|---:|---:|---:|
| SF10, half a second of rest before each execution | 1.253 s | **0.909 s** | 27% | 2.511 s | 2.8× | 22/22 |
| SF1, half a second of rest before each execution | 0.546 s | **0.292 s** | 47% | 0.557 s | 1.91× | 22/22 |
| SF10, only public functions of Metal Arrow | 2.033 s | **1.824 s** | 10% | 2.189 s | 1.20× | 19/22 |
| SF1, only public functions of Metal Arrow | 0.346 s | **0.318 s** | 8% | 0.260 s | 0.82× | 8/22 |
| SF1, files by DuckDB with Snappy, its default | 0.287 s | **0.281 s** | 2% | 0.380 s | 1.35× | 16/22 |
| SF1, files by Polars with its defaults | 0.457 s | **0.431 s** | 6% | 0.357 s | 0.83× | 2/22 |
| SF1, files by PyArrow with Zstd and integer decimals | 0.785 s | **0.770 s** | 2% | 0.467 s | 0.61× | 2/22 |

The rows with public functions pool 28 samples per query from four runs. Those with a rest pool ten and those with
other files 14, each from two runs.

* **Rest.** In all other runs, the executions of a query follow each other closely, so the CPU is awake, and so is
  the GPU unless Quixote ran just before. After a rest both sides take longer, as when somebody runs one query at a
  time. Also, the medians leave out the first execution of each query. At SF10 these took 0.62 to 0.80 s in total
  with this version and 2.09 to 2.16 s with Quixote. macOS had stored the compiled GPU kernels from earlier runs. In
  a separate test, compiling them for the first time added about 0.4 s at SF10 and 0.2 s at SF1.
* **Public functions.** These plans of Metal Arrow (`metal_scan`) are written with its Python functions, as
  Quixote’s are with Quixote’s. Only Q11 also calls a private one. Quixote’s SQL took longer than its plans (2.321 s
  and 2.166 s at SF10, 0.289 s and 0.259 s at SF1).
* **Other files.** The programs for the 22 queries read only column chunks with a single version 1 page, compressed
  with Zstd or not at all, with decimals stored as integers and without nulls. DuckDB writes such files with
  `COMPRESSION ZSTD`. The files of the first table have row groups of 65,536 rows. With DuckDB’s default of 122,880,
  SF1 took 0.090 s and Quixote 0.273 s. All 22 programs decline the files of the last three rows, and the benchmark
  then runs its earlier plans, as in release 0.1.2. These files hold the same tables, written with DuckDB 2.0.1,
  Polars 2.2.0 and PyArrow 20.0.0. By default, PyArrow stores decimals as fixed-length bytes. With those, 17 of the
  22 earlier plans fail in both versions.

## Queries that leave out the GPU

Some inputs are so small that the CPU has finished before the GPU could help. The plan of Q16 no longer has a GPU
step, and Q22 uses the GPU from 21 million orders on. The other plans give the GPU pages to decode only where that
saves time. For this, the page queue compares how long both sides would need. It starts from times that were
measured on this M4 Max, some of them for each query, and corrects them with the speeds that it measures while
decoding. Other Macs may get a less suitable split. With these programs, the following queries made no GPU dispatch
in any run, although each made at least one in release 0.1.2:

* SF1: Q1, Q2, Q11, Q16 and Q22
* SF10: Q2, Q11, Q16 and Q22
* SF100: Q16

Their times are still those of Metal Arrow’s native plans, and they count as wins above. Without them, the SF10
suite takes 0.417 s for Metal Arrow and 2.053 s for Quixote. The `gpu_dispatches` of every timed trial are in the
engine reports.

## What changed

* **Pages of numbers.** Most of the time went into unpacking Zstd pages. Two new GPU kernels take the place of six
  and rebuild whole pages in the columns that the next kernels read. The CPU cores unpack the literals and the
  entropy tables for them at one end of a queue and decode pages themselves from the other end, two at a time in
  each core. The GPU’s share is chosen so that both sides finish together.
* **Comments in Q13.** The GPU decodes the Zstd sequences of some of the text pages. The CPU cores rebuild their
  text block by block, read the other pages alone, and search the text while it is in their caches.
* **Last steps on the CPU cores.** The CPU cores now also find the lowest costs in Q2, add up the values in Q11,
  join in Q16, and do the last join and the sums in Q22. The GPU did this in release 0.1.2.
* **Sums while decoding.** Q1 adds up each page of prices on the side that decoded it, while others are still being
  decoded.
* **Memory.** The peak footprint of a process that runs the 22 queries fell from 9.0 to 5.3 GiB at SF10 and, with a
  memory limit of 80 GiB, from 59.2 to 30.4 GiB at SF100 ([measurement](memory.json)).

Every execution reads and decodes its input again. Between queries the library keeps the compiled GPU kernels,
working memory of the threads and freed memory blocks, but no file contents, decoded values, metadata or results.

## Consistency across runs

| SF10 run | Metal Arrow | Quixote plans | Speedup | Metal wins | Other CPU, mean |
|---|---:|---:|---:|---:|---:|
| Interleaved 1 | 0.505 s | 2.078 s | 4.12× | 22/22 | 1.1% |
| Consecutive 1 | 0.416 s | 2.143 s | 5.15× | 22/22 | 1.1% |
| Interleaved 2 | 0.546 s | 2.162 s | 3.96× | 22/22 | 1.1% |
| Consecutive 2 | 0.444 s | 2.161 s | 4.87× | 22/22 | 1.5% |

The interleaved schedule changes which engine runs first after every trial. The consecutive schedule runs one whole
suite at a time. Metal Arrow came first in round 1 and Quixote in round 2. Metal Arrow’s queries that use the GPU
took 22% longer in total in the interleaved run than in the consecutive one in round 1, and 24% longer in round 2.
The totals of its other queries and of Quixote’s differed by less than 5%. The likely reason is that the GPU rests
while Quixote runs. The runs of release 0.1.2 and those at SF1 followed the same plan. SF100 used only the
consecutive schedule. Each run waited for 30 seconds averaging at least 90% idle. During the run, other programs
could use at most 10% of the CPU on average and 20% at peak. One run did not pass and was repeated. These checks do
not see heat or other GPU work.

**Heat matters at SF100.** After several seconds of full load this 14-inch MacBook Pro lowers its clock speeds, more
so if it is still warm from earlier work. In [one more run](clock-states.csv) of this version after a rest, macOS’s
performance counters showed the performance cores at step 20 of 20 in the first five seconds and at 9 on average
after seven, the GPU at step 15 of 15 and then at 11. In every SF100 run of the table above, each engine therefore
started after three minutes of rest. This version took 3.78 and 3.82 s, release 0.1.2 8.17 and 8.30 s and Quixote
20.97 and 21.02 s.

Without these rests ([this version](sf100-no-rest), [0.1.2](sf100-no-rest-release)) the second engine starts right
after the first. This version then took 4.04 and 4.45 s, release 0.1.2 9.25 and 9.50 s and Quixote 22.71 and 21.40
s. The pooled sums are 4.222 s, 9.141 s and 22.05 s. That is 54% less time than 0.1.2 and 5.2 times Quixote’s speed,
with 22 of 22 queries won.

The [SF100 comparison of December 22](../tpch-fused-sf100-m4-max-2026-12-22/README.md) has 13.18 s for the same code
as release 0.1.2 and 31.95 s for Quixote. The reason for this difference is not known. Compare only times of the
same session.

## Checks

* All answers of all executions, including one warm-up per query and run, matched the stored DuckDB answers. With
  the programs of this version, that makes 1,320 executions at SF1, 968 at SF10 and 352 at SF100.
* Except for the other files above, all engines read the same Zstd-compressed Parquet files, made with DuckDB’s
  generator. Files always came from a warm cache. The query time includes reading the input and producing the Arrow
  result.
* Quixote had a memory limit of 16 GiB in total and 8 GiB per query. In short tests at SF10 and SF100 it was not
  faster with 80 GiB. Metal Arrow had its default limit, a quarter of the memory (32 GiB), and 80 GiB at SF100. With
  16 GiB, its Q5, Q7, Q8 and Q9 fail at SF100.
* The programs for the 22 queries check what they rely on. Most need some keys to be unique, and those of Q18 and
  Q21 need the line items sorted by order key, as the TPC-H generator writes them. They decline other tables, and
  the benchmark then runs its earlier plans. These are also written for the 22 queries and are slower. They do not
  check everything they rely on. With duplicate keys, for example, they can raise an error or return wrong results.
* This was measured on one Mac, a 14-inch MacBook Pro with an M4 Max (16 CPU and 40 GPU cores), 128 GiB of memory
  and macOS 26.6.2. A test compiles the kernels of these programs for the GPUs of the M1 to M4, but they ran only on
  the M4 Max. Quixote 0.5.1 was its newest release at the time. Its unreleased development version was not measured.
  This is an unofficial TPC-H comparison with fixed parameters.

## Reproduce

Build the revision that added this page with the [build and data preparation instructions](../../tpch/README.md).
The Python environment needs psutil as well as the benchmark dependencies. Use a fresh output directory.

```sh
for sf in 1 10; do
    python -m bench.tpch.idle ".build/tpch/sf$sf" --out ".build/tpch/quiet/sf$sf" \
        --threads 16 --engines metal_optimized quixote --repeats 7
done
MA_MEMORY_LIMIT=85899345920 python -m bench.tpch.idle .build/tpch/sf100 --out .build/tpch/quiet/sf100 \
    --threads 16 --engines metal_optimized quixote --repeats 3 --schedules consecutive --rest 180
```

For the other conditions, use `--schedules consecutive --repeats 5 --pause 0.5`, the engines `metal_scan quixote`,
or files from `bench.tpch.rewrite` with `--schedules interleaved`. For the release, set `MA_LIBRARY` to a build of
revision `6ed21b0` and choose other `--out` folders. Both builds call themselves 0.1.2, but the checksums in the
reports tell them apart. To get the pooled totals, join the times of a query from all runs, take their median and
add up the 22 medians.
