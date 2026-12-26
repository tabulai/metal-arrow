# Local TPC-H comparison

Run the 22 DuckDB TPC-H extension queries over identical compressed Parquet
files. See [the four-engine comparison at SF1, SF10 and SF100](../results/tpch-four-engines-m4-max-2026-12-26/README.md),
[the comparison on files of DuckDB, Polars and PyArrow](../results/tpch-file-layouts-m4-max-2026-12-24/README.md),
[the comparison after speeding up the page decoders](../results/tpch-fast-decoding-m4-max-2026-12-23/README.md),
[the four-engine SF100 comparison](../results/tpch-fused-sf100-m4-max-2026-12-22/README.md),
[the fused SF10 comparison](../results/tpch-neon-sf10-m4-max-2026-12-22/README.md),
[the Q6 and Q13 rerun](../results/tpch-q6-q13-sf10-m4-max-2026-12-16/README.md),
[the Q1, Q16 and Q18 study](../results/tpch-fused-m4-max-2026-12-16/README.md),
[the native scan results](../results/tpch-parquet-m4-max-2026-12-16/README.md)
and [the original comparison](../results/tpch-m4-max-2026-12-16/README.md).
This is an engineering comparison
with fixed query parameters and warm filesystem caches. It does not measure
the official TPC-H power and throughput metrics.

## Plans and input

* DuckDB and Quixote SQL receive the same SQL from `tpch_queries()`.
  DuckDB uses Parquet views. Quixote registers files with the TPC-H primary
  keys, as in its [SQL benchmark](https://github.com/kenn-io/quixote/blob/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch/eval.py).
* Quixote plans and Polars use the [Quixote query builders](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch)
  unmodified. Polars uses its default collect engine.
* Metal Arrow runs hand-written plans on the local native build. Each
  scan reads only the specified Parquet columns. The timed adapter converts
  date32 to days, DECIMAL(15,2) to exact hundredths and dbgen quantities
  to whole units. It also handles string predicates and label encoding.
  The plans use Metal Arrow joins, filters, grouping, reductions and sorting.
  CPU operations are allowed for unsupported layouts and small result sets.
  The benchmark requires a Metal context and records actual GPU dispatches.
* `metal_parallel` spreads independent input conversions over up to 16
  workers. `metal` performs the same conversions serially. Both have
  multithreaded Parquet reads and the same relational plans. Q16 needs
  global category codes, so it encodes each column as a whole.
* `metal_scan` uses [direct Parquet reads](../../README.md#direct-parquet-reads)
  for eligible projections. It requires the native reader. For reads
  needing raw strings or custom conversions it runs the same parallel
  PyArrow path as `metal_parallel`. The harness records both read counts
  and counts the fused scan once, separate from fallback read, conversion
  and import times. Both configurations now encode Q4 priorities and use
  a Boolean priority predicate on Q12.
* `metal_optimized` attempts a specialized plan for each of the 22
  queries. The C++ plans combine Parquet reads, CPU preparation, Metal
  kernels and Arrow output. They can split Zstd decompression between
  Metal and the CPU, and leave out the GPU where an input is too small
  for it to help. On an M4 Max that applies to Q1, Q2, Q11 and Q22 at SF1
  and to Q2, Q11 and Q22 at SF10, as their dispatch counts of zero show.
  The plan of Q16 uses only the CPU at every size. Each execution reads its
  inputs again. The plans read uncompressed, Snappy and Zstd files with any
  number of version 1 or 2 pages in a column chunk, plain or
  dictionary-encoded values, and decimals stored as INT64 or in up to eight
  bytes. DuckDB, Polars and PyArrow write such files by default. There must
  be no nulls. The GPU only takes plain Zstd pages, so it has less to do in
  files with other pages. The plans always use all cores:
  `--threads` does not limit them, so compare engines only with `--threads`
  set to the number of cores.
  If a plan declines the schema, layout or key range, the benchmark uses
  its previous implementation, including the earlier specialized reductions.
  Plans that need a key to be unique also decline when it occurs twice.
  Those of Q18 and Q21 decline unless `lineitem` is sorted by order key, as
  the TPC-H generator writes it.
  The previous implementations rely on the same properties without checking
  them all. For such tables they can raise an error or return wrong results.
  The report records `warmup_route` and one entry in `routes` per timed
  trial. Values are `fused`, `fallback_unsupported` or
  `fallback_missing_symbol`. The scan counters and input times cover
  Python-adapted reads only. Time in the private native reader is included
  in the query time. These specialized plans are specific to the TPC-H
  benchmark and are not used to execute arbitrary user queries.

The integer expressions assume the non-null, scale-2 dbgen schema, whole
quantities and valid primary and foreign keys. The fused plans have been
checked at SF1, SF10 and SF100. Q1 preserves 128-bit totals and uses a
Decimal128 column when the unscaled charge exceeds signed 64-bit range.
Q4, Q5, Q7, Q8, Q9, Q12, Q18 and Q21 accept positive order keys through
`UINT32_MAX`. Dense order maps use the span from minimum to maximum key,
including gaps. Q18 keeps the original keys in its compact result.
Q11 retains DuckDB's fixed 0.0001 coefficient and returns zero rows at SF10.

## Reproduce on an Apple Silicon Mac

Use Python 3.13 with the [native Metal build](../../README.md#build-and-test-the-native-foundation)
in `.build/s1`. From the repository root, prepare an isolated local environment
and the upstream query builders. The generator needs the DuckDB 1.5.5
`tpch` extension. Install it once if it is missing.

```sh
python3 -m venv .build/tpch/venv
source .build/tpch/venv/bin/activate
python -m pip install 'numpy==2.5.2' 'pyarrow==20.0.0' 'duckdb==1.5.5' 'quixote-engine==0.5.1'
python -m pip install --target .build/tpch/peers 'duckdb==2.0.1' 'polars==2.2.0'
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON \
    -DMA_ENABLE_PARQUET=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build .build/s1 --target ma_parquet -j 6
python -c "import duckdb; duckdb.install_extension('tpch')"
git clone https://github.com/kenn-io/quixote.git .build/tpch/upstream
git -C .build/tpch/upstream checkout --detach 1c91c98072e07932882e57e5f60553c4664ec02a
for sf in 1 10; do
    python -m bench.tpch.generate ".build/tpch/sf$sf" --sf "$sf"
done
```

Data generation uses DuckDB 1.5.5 to create the eight tables and independent
answers from its dbgen tables. The timed DuckDB is 2.0.1, matching
Quixote's comparison. All engines read the same files written with Zstd
and a 65,536-row group target. Each configuration runs in a separate process.

```sh
export PYTHONPATH=python:.build/tpch/peers:.build/tpch/upstream
export MA_LIBRARY="$PWD/.build/s1/libmetalarrow.dylib"
```

### Compare four engines at SF100

Generate the dataset once with DuckDB 1.5.5 before adding the timed peers
to `PYTHONPATH`. SF100 stages a temporary database on the output volume
with a 68 GiB DuckDB memory limit. Allow space for the database and spill
files in addition to the 22.64 GiB of compressed input. Skip generation
when reusing an existing SF100 dataset.

```sh
env -u PYTHONPATH python -m bench.tpch.generate .build/tpch/sf100 --sf 100
export MA_MEMORY_LIMIT=85899345920 POLARS_MAX_THREADS=16
for engine in metal_optimized quixote duckdb polars; do
    python -m bench.tpch.run "$engine" .build/tpch/sf100 --threads 16 --repeats 3 \
        --out ".build/tpch/optimized/sf100/$engine.json"
done
```

The published run also waited for 30 seconds of idle CPU before each
engine and sampled background load throughout. Each run verifies one
warm-up and three timed outputs per query against the same reference.

### Compare the optimized plans

The interleaved schedule keeps one process per configuration and allows
only one at a time to execute. It rotates the starting engine after each
trial of the same query. The second schedule runs each engine's complete
suite in its own process with consecutive trials. Keep the outputs separate
to check how sensitive the ranking is to scheduling and machine load.

```sh
for sf in 1 10; do
    python -m bench.tpch.compare ".build/tpch/sf$sf" \
        --threads 16 --repeats 5 --out ".build/tpch/optimized/sf$sf"
done
for sf in 1 10; do
    for engine in metal_scan quixote metal_optimized quixote_sql duckdb polars; do
        python -m bench.tpch.run "$engine" ".build/tpch/sf$sf" --threads 16 --repeats 5 \
            --out ".build/tpch/optimized/blocked/sf$sf/$engine.json"
    done
done
```

### Repeat SF10 on a quiet Mac

The [Q6 and Q13 comparison](../results/tpch-q6-q13-sf10-m4-max-2026-12-16/README.md)
follows the [previous idle run](../results/tpch-idle-sf10-m4-max-2026-12-16/README.md) and
uses the three configurations `metal_optimized`,
`quixote` and `quixote_sql`. It runs all 22 queries with both schedules,
rotating which configuration goes first across three rounds. Use a new
output directory for each experiment. Rerunning with the same directory
skips completed rounds.

```sh
python -m pip install 'psutil==7.0.0'
python -m bench.tpch.idle .build/tpch/sf10 --out .build/tpch/quiet --threads 16
```

To compare only the hand-written plans, use two rounds with opposite
engine orders. Both schedules run in each round.

```sh
python -m bench.tpch.idle .build/tpch/sf10 --out .build/tpch/plans-quiet \
    --threads 16 --engines metal_optimized quixote --repeats 7
```

The program takes the SF1 and SF100 files too. At SF100 a 14-inch MacBook Pro
with an M4 Max lowers its clock speeds after several seconds, and it stays
slower while it is warm.
`--rest` adds a pause before each engine, and `--schedules` leaves out the
interleaved runs:

```sh
MA_MEMORY_LIMIT=85899345920 python -m bench.tpch.idle .build/tpch/sf100 --out .build/tpch/sf100-quiet \
    --threads 16 --engines metal_optimized quixote --repeats 3 --schedules consecutive --rest 180
```

All executions of a query normally follow each other, so the CPU is awake, and
so is the GPU unless a CPU engine ran just before. `--pause 0.5` leaves both
idle for half a second before each execution, as in interactive work.
`metal_scan` can be compared here too.

Other programs lay out Parquet files differently. This writes the SF1 tables
again as Polars does by default. The other choices are `duckdb`, `duckdb-zstd`,
`pyarrow`, `pyarrow-integers` and `pyarrow-snappy`:

```sh
python -m bench.tpch.rewrite .build/tpch/sf1 .build/tpch/sf1-polars polars
```

`pyarrow-snappy` has PyArrow's defaults: Snappy and decimals of a fixed
length in bytes. The other two choices for PyArrow use Zstd, and
`pyarrow-integers` also stores the decimals as integers.

Each attempt waits for 30 seconds averaging at least 90% CPU idle with no
five-second sample below 85%. During execution the monitor samples process
CPU times every two seconds and excludes the benchmark process group.
If other processes average over 10% of total CPU capacity or exceed 20%
in any interval of at least a second, the entire attempt is
retained and repeated, up to five attempts per schedule per round.
`load.json` records the measurements, the acceptance decision and the
checksums of the Metal Arrow library alongside the timing files. To measure
another build, set `MA_LIBRARY` and choose another output directory.
This CPU check can miss short-lived processes and does not measure
unrelated GPU work or thermal throttling.

### Reproduce the earlier scan comparison

```sh
run_tpch_round() {
    sf=$1
    directory=$2
    shift 2
    for engine in "$@"; do
        python -m bench.tpch.run "$engine" ".build/tpch/sf$sf" \
            --threads 16 --repeats 5 --out ".build/tpch/results/$directory/$engine.json" || return 1
    done
}
for sf in 1 10; do
    run_tpch_round "$sf" "sf$sf" metal_parallel quixote metal_scan quixote_sql duckdb polars
done
run_tpch_round 10 sf10/round2 quixote_sql metal_scan polars duckdb quixote metal_parallel
run_tpch_round 10 sf10/round3 duckdb polars metal_parallel quixote metal_scan quixote_sql
```

### Timing and validation

The timer includes building each plan, scanning files, adapter work and
materializing an Arrow result. Runtime setup, table registration, data
generation and validation are outside the timer. Each query gets one
warm-up and five timed executions per round. Only the earlier scan study
pools 15 SF10 trials across three rounds with different engine orders. Each invocation
is checked against the reference for shape, value and order, allowing
reordering inside tied sort keys. Numeric values compare exactly except
the floating means and ratios in Q1, Q8, Q14 and Q17, with absolute and
relative tolerances of 1e-7. Column aliases and physical types may differ.
A failed comparison sets a nonzero exit status and suppresses the total.

The reported time is the sum of 22 median wall times. Input timings include
the synchronous time spent inside the Metal Arrow adapter. They help locate
costs but cannot isolate device kernel time or overlapping host and GPU work.

To recreate the chart and CSV after both scales finish, install Matplotlib
and run `python -m bench.tpch.summarize .build/tpch/optimized`. Use
`.build/tpch/optimized/blocked` for consecutive trials or
`.build/tpch/results` for the earlier scan comparison. The breakdown
uses the actual trial with the median elapsed time for each query, so use
an odd number of repeats.
