# Fused pandas joins on the M1 Ultra

This comparison reruns all five H2O join questions at 10M and 100M rows from the same prepared pandas inputs through complete, writable pandas results. The fixed Metal Arrow baseline is `985f8f0b86c868d4cf043ffc2db2d6aba647bac9`; the candidate is `df86a295adb8316ecfec45a7b2395176434916f9`. DuckDB and PyArrow retain the published join queries and output contract, with the categorical-code access improvement described below applied symmetrically to both peers and the candidate. The before and candidate Python packages load under separate module namespaces with independent native contexts and explicitly verified libraries.

All **360 warm-up and timed outputs** passed exact full-payload and representation checks. Current Metal Arrow had the lowest median against DuckDB and PyArrow in **all ten cases**. Among the three current implementations, Metal Arrow finished first in **75 of 80 rounds**. Times are median wall-clock milliseconds, with the fastest current implementation bolded.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **49.10** | 222.20 | 116.13 | **857.45** | 2,387.41 | 1,425.33 |
| J2 | Medium inner join on id2 | **44.47** | 260.52 | 125.79 | **2,158.68** | 3,489.21 | 3,668.68 |
| J3 | Medium left join on id2 | **72.17** | 463.36 | 165.07 | **897.12** | 5,418.38 | 2,835.59 |
| J4 | Medium inner join on categorical id5 | **62.04** | 295.77 | 140.38 | **1,811.92** | 3,673.06 | 4,573.03 |
| J5 | Large inner join on id3 | **105.97** | 362.41 | 496.84 | **5,615.95** | 12,202.75 | 8,610.45 |

Previous/current end-to-end median ratios for the four inner joins ranged from 1.34–6.12× in the same run. Ratios below 1 mean the current version was slower. The table below separates ratios of medians from paired round wins. J3 keeps its original algorithm and serves as the unchanged-path control.

| Case | Previous Metal, ms | Current Metal, ms | Previous / current median | Paired wins vs previous / DuckDB / PyArrow |
|---|---:|---:|---:|---:|
| [J1 · 10M](j1-10m.json) | 165.51 | 49.10 | 3.37× | 8/8 / 8/8 / 8/8 |
| [J2 · 10M](j2-10m.json) | 215.94 | 44.47 | 4.86× | 8/8 / 8/8 / 8/8 |
| [J3 · 10M](j3-10m.json) | 71.79 | 72.17 | 0.99× | 3/8 / 8/8 / 8/8 |
| [J4 · 10M](j4-10m.json) | 293.82 | 62.04 | 4.74× | 8/8 / 8/8 / 8/8 |
| [J5 · 10M](j5-10m.json) | 648.12 | 105.97 | 6.12× | 8/8 / 8/8 / 8/8 |
| [J1 · 100M](j1-100m.json) | 1,895.96 | 857.45 | 2.21× | 7/8 / 7/8 / 6/8 |
| [J2 · 100M](j2-100m.json) | 2,892.78 | 2,158.68 | 1.34× | 5/8 / 8/8 / 7/8 |
| [J3 · 100M](j3-100m.json) | 835.43 | 897.12 | 0.93× | 3/8 / 8/8 / 8/8 |
| [J4 · 100M](j4-100m.json) | 3,303.95 | 1,811.92 | 1.82× | 6/8 / 7/8 / 7/8 |
| [J5 · 100M](j5-100m.json) | 10,823.74 | 5,615.95 | 1.93× | 8/8 / 8/8 / 8/8 |

All eight targeted inner-join cases improved their median over the previous version. J3 did not use the new fused path: its observed median was 0.53% higher at 10M and 7.38% higher at 100M, with overlapping ranges and three of eight paired wins at each size. Those control results are retained without claiming an improvement.

Each range covers all eight timed calls. No slow samples were excluded. The JSON receipts retain every per-arm timing and the paired-ratio median and range. Individual paired ratios can be recomputed from those timings; their median differs from the ratio of medians above.

| Case | Previous Metal range, ms | Current Metal range, ms | DuckDB range, ms | PyArrow range, ms |
|---|---:|---:|---:|---:|
| J1 · 10M | 156.40–194.82 | 19.10–89.60 | 198.96–266.49 | 108.84–135.82 |
| J2 · 10M | 206.42–236.56 | 23.71–64.31 | 231.80–318.08 | 123.86–133.30 |
| J3 · 10M | 68.00–73.01 | 68.12–73.56 | 457.47–504.42 | 148.58–172.38 |
| J4 · 10M | 288.64–335.89 | 30.74–102.29 | 268.00–333.81 | 132.51–151.20 |
| J5 · 10M | 637.49–679.91 | 91.10–139.84 | 321.71–455.30 | 459.00–521.14 |
| J1 · 100M | 1,750.75–2,491.74 | 534.83–2,838.21 | 1,827.83–3,070.86 | 967.72–2,315.29 |
| J2 · 100M | 2,404.77–3,336.69 | 654.40–3,478.36 | 3,269.76–4,112.42 | 1,464.63–5,297.41 |
| J3 · 100M | 773.98–1,036.30 | 722.65–1,058.29 | 5,036.17–5,928.02 | 1,721.02–5,116.09 |
| J4 · 100M | 3,083.23–3,835.01 | 877.26–3,624.72 | 3,147.11–4,413.62 | 1,197.52–5,632.12 |
| J5 · 100M | 9,572.34–11,695.96 | 1,665.13–6,143.84 | 9,728.31–13,020.13 | 6,683.89–9,960.22 |

The shared host had recorded one-minute load averages of 6.52–14.36. Native allocator peaks reached 2.99 GiB for the previous version and 15.26 GiB for the fused version; these include cached buffers and pending reservations and are not process RSS or simultaneous physical storage. Reserving all outputs can temporarily count capacity already available in cache before reuse. Both contexts had a 48 GiB limit. [Load, swap and per-case snapshots](run.json)

[Independent receipt audit](audit.json) · [Qualification and test logs](qualification/README.md) · [Optimization diagnostics](diagnostics/README.md) · [Superseded first pass](../h2o-fused-joins-first-pass-m1-ultra-2026-11-07/README.md)

The original [query definitions, canonical fixture hashes, hardware and package versions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md) apply unchanged. The environment uses pandas 3.0.5, NumPy 2.3.5, PyArrow 23.0.0, DuckDB 2.0.0 and Polars 1.40.0 on an M1 Ultra with 128 GiB memory. Both CPU peers use 20 compute threads. Each Metal context has a 48 GiB budget. Input reading and categorical construction occur once before timing and are shared by all four arms.

For J1, J2, J4 and J5, the candidate imports fresh physical values for both keys and **every output payload column**, including categorical row codes. It reuses an imported left-key handle only when that payload is the identical int32 buffer. No input residency hit is accepted. Thus these calls include substantially more snapshot traffic than the baseline, which imports only the keys and gathers payloads with pandas on the CPU. Category labels remain dictionary metadata; all output row codes participate in gathering.

The fused GPU route builds and validates the unique-right index, creates a stable match bitmap, and scans match counts to determine output positions. It then probes the index again and gathers all payload columns directly into compact outputs in left-row order. This removes the baseline's CPU match compaction and indexed payload gathering. Each native output receives a sequential copy into writable NumPy storage before pandas construction; categorical columns are rebuilt with their source dictionaries. That copy is inside timing.

Large right sides can additionally pack payloads into aligned row records before gathering. Admission requires at least 2²⁰ right rows, at least three right payload columns, and at least half as many matched output rows as right rows. Optional packing scratch must fit; otherwise the native operation can use the direct gather. Both canonical J5 cases qualify, and the benchmark requires their seven-dispatch route. Other inner cases use six dispatches. All use one recorded GPU operation and three command buffers. [Derived snapshot and execution contracts](candidate-contract.json)

J3 retains the original left-join lookup and pandas gathering, including sharing unchanged left payload blocks under pandas copy-on-write. It is the control for a query without the new inner-gather route: two key imports, three dispatches and three command buffers. The comparison is therefore between public API paths and complete output construction, rather than isolated GPU kernels.

Both peer adapters project numeric values and categorical codes inside each timed call, aligning categorical join keys by exact labels. DuckDB also repeats registration, SQL execution, numeric `.df()` export and categorical reconstruction inside the timer. PyArrow repeats numeric `Table.from_pandas`, full-payload `Table.join`, numeric `.to_pandas()` and categorical reconstruction. Connections, native contexts, file reads, common input preparation, garbage collection and validation are outside timing. [Peer adapters](../../h2o_join_pandas.py) · [Shared materialization](../../h2o_join_materialize.py)

Under pandas 3, `Series.cat.codes` constructs a copied Series, even when only its dtype is requested. The candidate and both peer adapters instead read `Series.array.codes`, a public read-only view. This avoids unnecessary row-sized copies while preserving the fresh native snapshot boundary for Metal and writable result construction for every engine. The peer change is limited to three code-value/dtype accesses; SQL, native Arrow joins, dtypes and validation semantics are unchanged. The original published evidence remains intact. Final receipts record both the old and actual materializer hashes, and the replay requires an explicit `--materializer-sha256` pin for this intentional shared change.

Each query and size runs in a separate process, with no overlap between benchmark processes. One warm-up per arm precedes two randomized Williams cycles: eight timed rounds, with every arm occupying each position twice and every ordered adjacent pair appearing twice. This yields 36 checked outputs per case and 360 across the full ten-case protocol. Before/candidate medians, sample ranges and paired comparisons should be read together, particularly where samples overlap. [Paired harness](../../h2o_join_paired.py) · [Serial runner](run_suite.py)

The independent Polars oracle uses the original join labels and records the matched right row for every unique left `id3`. Its saved digest and metadata are verified before use. Every output is checked against the complete source payloads in bounded batches, including all values, null masks, columns, row count and unique-left-row coverage. The replay additionally requires exactly the published pandas dtype map and every categorical dictionary to equal its source dictionary; logically equivalent string/object outputs or reordered dictionaries are rejected. J3's missing right integer payloads are float64/NaN in all arms. Row ordering is reconciled for comparison, while Metal Arrow itself preserves left order. [Replay and validation checks](../../h2o_join_replay.py)

Receipts record Python and harness hashes, clean implementation status, actual `dladdr` binding paths, Metal-context status, native library/metallib hashes, per-call GPU counters, and exact imported bytes. Snapshot expectations are derived from fixture row counts and archived physical dtypes, independently of measured counters. The source gate covers native implementation, headers, Python, tests and benchmark code; generated result files are excluded. Run configuration and native budgets are recorded in [run.json](run.json).

The scope is the canonical, unsorted, unique-right, null-free input fixtures and their full payloads. It does not establish performance for duplicate-right joins, arbitrary key distributions or missing source values. The 100M cases return about 90M rows, or all 100M for J3. This remains a prepared-pandas comparison; CSV loading and string-category creation are excluded for every engine. Background host activity is recorded by the runner, so the results characterize this shared-machine run rather than an otherwise idle M1 Ultra.

For an exact local replay, preserve the original baseline library (`b704b8e88d63526c0bd4c6c3e06055620140ff8b28dae654a13c80a80cbadb50`) and canonical manifests. Start in the candidate checkout above, use the pinned environment, and set `PY`, `DATA`, `BEFORE`, `BEFORE_LIB`, `BUILD`, `CHECKS` and `OUT` to the interpreter, existing fixture directory, baseline checkout, preserved baseline dylib, new build directory, external oracle directory and fresh output directory. The baseline checkout can be created with the first command if needed. No published build or results directory should be overwritten.

```bash
MATERIALIZER_SHA256=9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307
git worktree add --detach "$BEFORE" 985f8f0b86c868d4cf043ffc2db2d6aba647bac9
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/candidate-contract.json"
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_paired \
      --manifest "$DATA/$tier-manifest.json" --query "$query" \
      --baseline-root "$BEFORE" --baseline-library "$BEFORE_LIB" \
      --library "$BUILD/libmetalarrow.dylib" \
      --candidate-contract "$BUILD/candidate-contract.json" \
      --materializer-sha256 "$MATERIALIZER_SHA256" \
      --scratch "$CHECKS" --cycles 2 --seed 20261107 \
      --out "$OUT/$query-$tier.json" || exit
  done
done
```

To build the baseline independently, use a separate directory:

```bash
cmake -S "$BEFORE" -B "$BEFORE_BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BEFORE_BUILD" --target macore -j 8
```

A rebuilt baseline may have a different binary digest. Likewise, regenerated manifests can differ because they record local paths and timestamps. For that independent rerun, first create fresh primary receipts with `bench.h2o_join_pandas` from the baseline checkout and its rebuilt library, then pass the matching receipt through `--primary` in each paired command. The primary receipt must use the same manifest, pinned peer versions and unchanged SQL/join harness and validator; the explicit materializer pin still applies. Do not relabel rebuilt files with archived hashes. Canonical data generation and the baseline harness CLI are documented in the [original report](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md); large Polars index files remain external and can be regenerated by the replay.

The archived receipt audit can be rerun from the repository root with `python3 bench/results/h2o-fused-joins-pandas-m1-ultra-2026-11-07/audit_results.py --root "$PWD"`. It verifies small receipt, source, native-image and manifest hashes and follows the already-verified large-file hash chains; add `--rehash-large` to reread the external input and reference files as well.
