# Safe zero-copy fact imports for the fused Polars star query

For fresh **16,777,216-row** fact frames already backed by eligible immutable bytes, the prepared Metal query beat both PR #12 and a single optimized stock Polars query **from the first frame**, including adapter startup and dimension preparation. It won **all 30 matched blocks** on each Polars version at every measured prefix from one to eight frames on the M4 Max. Primary first-result medians were **58.23 vs 82.73 vs 149.16 ms** (zero-copy, PR #12, stock) on 1.3.0 and **61.32 vs 83.94 vs 119.18 ms** on 1.44.2.

For **1,048,576-row** frames, the cold median crossover against stock was **nine frames on Polars 1.3.0** in both schedules, and **ten then nine on 1.44.2**. In each schedule and version this was one frame earlier than PR #12's own crossover against stock on the identical immutable inputs. The cold crossover **against PR #12 itself** varied between runs. It took three and nine frames in the primary run, then one on each wheel in the confirmation. At sixteen frames zero-copy won 16/20 matched blocks on 1.3.0 and 17/20 on 1.44.2.

In a longer 1M sweep, the prepared zero-copy path won at least 90% of paired comparisons against PR #12 from **31 frames on 1.3.0** and **32 on 1.44.2** through the end of the measurement. For ordinary mutable frames, the cost of creating eligible storage changed the result: freeze-then-borrow had no sustained crossover against directly snapshotting the inputs at either workload size.

## How many immutable fact frames repay the cold start?

Each number is a frame count. A dash means the sweep ended before a sustained crossover. The primary and confirmation sweeps run through 16 fresh frames at 1M and eight at 16M.

| Fact rows | Polars | Run | vs PR #12, median | vs PR #12, ≥90% wins | vs stock, median | vs stock, ≥90% wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | Primary | 3 | — | 9 | 10 |
| 1M | 1.44.2 | Primary | 9 | — | 10 | 11 |
| 16M | 1.3.0 | Primary | 1 | 1 | 1 | 1 |
| 16M | 1.44.2 | Primary | 1 | 1 | 1 | 1 |
| 1M | 1.3.0 | Confirmation | 1 | — | 9 | 10 |
| 1M | 1.44.2 | Confirmation | 1 | 16 | 9 | 11 |
| 16M | 1.3.0 | Confirmation | 1 | 1 | 1 | 1 |
| 16M | 1.44.2 | Confirmation | 1 | 1 | 1 | 1 |

## Cumulative time on already immutable inputs

Each cell is a median in milliseconds from the cold start through the requested number of sorted results. Both native engines pay the full prepared-dimension cost. Wins count matched blocks. [1M primary samples](m4-max-2026-11-06-zero-copy-facts-1m.json.gz) · [16M primary samples](m4-max-2026-11-06-zero-copy-facts-16m.json.gz)

| Fact rows | Polars | Frames | Zero-copy ms | PR #12 ms | Stock ms | Wins vs PR #12 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 1 | 48.30 | 47.64 | 8.71 | 4/10 | 0/10 |
| 1M | 1.3.0 | 4 | 52.17 | 53.09 | 28.78 | 4/10 | 0/10 |
| 1M | 1.3.0 | 8 | 57.67 | 59.32 | 53.92 | 4/10 | 2/10 |
| 1M | 1.3.0 | 16 | 68.09 | 75.36 | 105.98 | 8/10 | 10/10 |
| 1M | 1.44.2 | 1 | 52.75 | 50.69 | 8.63 | 4/10 | 0/10 |
| 1M | 1.44.2 | 4 | 57.22 | 56.55 | 28.61 | 4/10 | 0/10 |
| 1M | 1.44.2 | 8 | 63.15 | 63.00 | 53.32 | 4/10 | 1/10 |
| 1M | 1.44.2 | 16 | 72.98 | 78.02 | 104.41 | 7/10 | 10/10 |
| 16M | 1.3.0 | 1 | 58.23 | 82.73 | 149.16 | 20/20 | 20/20 |
| 16M | 1.3.0 | 4 | 85.80 | 106.42 | 545.77 | 20/20 | 20/20 |
| 16M | 1.3.0 | 8 | 114.14 | 138.97 | 1,116.99 | 20/20 | 20/20 |
| 16M | 1.44.2 | 1 | 61.32 | 83.94 | 119.18 | 20/20 | 20/20 |
| 16M | 1.44.2 | 4 | 88.87 | 109.64 | 439.15 | 20/20 | 20/20 |
| 16M | 1.44.2 | 8 | 116.79 | 141.16 | 882.27 | 20/20 | 20/20 |

The second schedule used different fact data after the frozen first frame. Final-prefix medians and matched wins follow. [1M confirmation](m4-max-2026-11-06-zero-copy-facts-1m-confirmation.json.gz) · [16M confirmation](m4-max-2026-11-06-zero-copy-facts-16m-confirmation.json.gz)

| Fact rows | Polars | Frames | Zero-copy ms | PR #12 ms | Stock ms | Wins vs PR #12 / stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 16 | 67.27 | 75.43 | 108.24 | 8/10 · 10/10 |
| 1M | 1.44.2 | 16 | 68.66 | 74.10 | 104.71 | 10/10 · 10/10 |
| 16M | 1.3.0 | 8 | 113.25 | 136.76 | 1,114.13 | 10/10 · 10/10 |
| 16M | 1.44.2 | 8 | 110.97 | 140.86 | 877.14 | 10/10 · 10/10 |

## Longer 1M check against PR #12

The first two 1M schedules disagreed on the early crossover against PR #12. A third schedule measured 32 distinct frames in 20 matched blocks per wheel. Each process paid the full cold startup and dimension preparation. The table gives sustained median and 90%-paired-win thresholds against each comparator, followed by cumulative medians at 32 frames. [32-frame samples and all prefix results](m4-max-2026-11-06-zero-copy-facts-1m-extended.json.gz)

| Polars | vs PR #12, median / ≥90% | vs stock, median / ≥90% | Zero-copy ms, 32 frames | PR #12 ms | Stock ms | Wins vs PR #12 / stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 / 31 | 9 / 10 | 89.09 | 94.95 | 212.76 | 18/20 · 20/20 |
| 1.44.2 | 1 / 32 | 9 / 11 | 90.85 | 97.97 | 205.26 | 18/20 · 20/20 |

## Where the time went

In the 16M primary run, after dimension preparation, the first fact query took **9.89 vs 31.15 ms** on Polars 1.3.0 and **10.23 vs 31.95 ms** on 1.44.2 (zero-copy vs PR #12). Later queries were much closer. Both arms use the same compiled Metal kernels, while PR #12 can reuse its destination allocations after the first frame. Across eight frames the candidate borrowed **2,164,260,880 fact bytes** and copied only the **33,554,432 dimension bytes**. PR #12 copied **2,197,815,312 bytes** total. Both submitted nine GPU dispatches. At 1M, the 16-frame sequence borrowed **270,532,640 fact bytes** and copied the **2,097,152 dimension bytes** once.

These are primary medians. For later facts, each process contributes its median query time after the first result. Startup and preparation are separate measurements. The crossover tables use cumulative wall time from each complete sequence.

| Fact rows | Polars | Adapter + context ms | Dimension preparation ms | Later fact, zero-copy ms | Later fact, PR #12 ms | Later fact, stock ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 32.66 | 12.70 | 1.32 | 1.60 | 6.42 |
| 1M | 1.44.2 | 37.62 | 12.78 | 1.35 | 1.62 | 6.37 |
| 16M | 1.3.0 | 32.45 | 16.18 | 7.70 | 7.99 | 140.13 |
| 16M | 1.44.2 | 35.07 | 16.06 | 7.44 | 8.10 | 108.89 |

## Ordinary frames with the cost of making them immutable

Starting with ordinary Polars frames, **freezing and then borrowing never sustained a median lead over PR #12** through sixteen 1M frames or eight 16M frames on either wheel. At 16M, staging alone cost 12.44–12.47 ms per frame. At eight frames the candidate took 215.46 and 220.35 ms, compared with 128.89 and 127.65 ms for directly snapshotting the same ordinary inputs with PR #12. The freeze-then-borrow path still crossed stock from one 16M frame, or from ten and eleven 1M frames, respectively. The default snapshot path is the better measured choice when the source would need a fresh immutable copy on every call.

The two win counts in each row are against PR #12 and stock. Staging milliseconds are the median of each process's per-frame median for constructing the immutable frame and owners. Total wall time includes registration and temporary-owner release. [1M ordinary-input samples](m4-max-2026-11-06-zero-copy-facts-1m-freeze.json.gz) · [16M ordinary-input samples](m4-max-2026-11-06-zero-copy-facts-16m-freeze.json.gz)

| Polars | Fact rows | Median crossover vs PR #12 / stock | Frames | Freeze + borrow ms | PR #12 ms | Stock ms | Wins vs PR #12 / stock | Staging per frame ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1M | — / 10 | 16 | 72.18 | 68.36 | 100.09 | 1/10 · 10/10 | 0.32 |
| 1.44.2 | 1M | — / 11 | 16 | 76.66 | 69.60 | 98.72 | 3/10 · 10/10 | 0.41 |
| 1.3.0 | 16M | — / 1 | 8 | 215.46 | 128.89 | 1,079.11 | 0/10 · 10/10 | 12.47 |
| 1.44.2 | 16M | — / 1 | 8 | 220.35 | 127.65 | 852.62 | 0/10 · 10/10 | 12.44 |

## What qualifies for zero-copy

The prepared dimension still takes an owned snapshot, checks key uniqueness, and builds its Metal lookup. For each **fresh** fact frame, strict mode separately proves the key, amount and any validity buffers are backed by the supplied exact Python `bytes` objects. It registers the witnessed pages as read-only inputs to the fused query. The native buffer retains the Arrow producer and its bytes owner until Metal releases it. The synchronous call waits for the GPU before returning. An Arrow or NumPy view with a read-only flag can still alias writable storage, so the flag alone cannot qualify it for borrowing.

The logical slices and page-rounded registration spans must fit within their owners and the Metal device's limits. Values must be element aligned. A nullable slice needs byte-aligned validity and zero unused tail bits. Strict mode rejects an unsupported chunk, and releases the handles imported so far. Automatic mode borrows eligible chunks and uses the validating importer for the others. Ordinary calls default to PR #12's snapshot behavior. [Adapter](../../../python/metal_arrow/polars.py) · [Native integer import](../../../src/column/column.cpp) · [Buffer-address and failure-path tests](../../../tests/polars/test_zero_copy_facts.py)

## Input and timing boundaries

All modes evaluate the same filter (`amount > 0`), left join on customer and grouped row count, non-null amount count and Int64 sum. They include the null-region group and sort by region, null last. Stock Polars constructs and collects one optimized lazy query per arriving frame. The reference calls the prepared-dimension API in the exact PR #12 checkout. Both Metal paths copy and index the dimension once per fresh process. Their cumulative clock starts before importing the adapter or creating a context, and includes fact import, registration or copying, the first GPU read, GPU completion, export and sorting through the requested frame. Final disposal of the prepared dimension is measured separately. Frame generation and oracle verification are outside the clock.

The **already immutable** comparison uses the same fresh, eligible physical layout for all three implementations. Each frame has four independently cut chunks in each fact column. Each nonempty chunk has a separate built-in `bytes` owner with one page of padding at each end and aligned values and validity. All frames and their distinct owners stay live through the sequence. The first registration of those pages takes place inside the timed query. The fixture models a producer that already supplies immutable storage. File I/O and IPC decoding are outside the benchmark.

The **ordinary-input** comparison starts all three implementations with PR #12's original ordinary frames. The candidate projects the two fact columns and builds the guarded immutable layout inside each timed query, including the new allocation, payload copy, bitmap normalization, wrapping the Polars frame and dropping the temporary owners. PR #12 snapshots the ordinary frames directly. Stock reads them directly. Staging creates a fresh allocation on each call. The allocator can recycle released addresses in this control. [Immutable fixture](../../polars_relational/fact_inputs.py) · [Timing harness](../../polars_relational/prepared_dimension.py)

| Fact rows per frame | Dimension rows | Dimension bytes copied once | Bytes borrowed per eligible fact (PR #12 copies these) | Bytes written to stage one ordinary fact |
| ---: | ---: | ---: | ---: | ---: |
| 1,048,576 | 131,072 | 2,097,152 | 16,908,290 | 17,170,448 |
| 16,777,216 | 2,097,152 | 33,554,432 | 270,532,610 | 270,794,768 |

The runner requires the native copy and borrow receipts to match these totals, as well as one dimension-build dispatch plus one fused dispatch per fact frame. It verifies disjoint logical buffers across incoming frames. All 8,640 timed results matched an independent NumPy oracle row-for-row, in order and with exact dtypes. The first frame of each sequence also matches the frozen workload. The first 16M frame yields 129 groups, including a null region with 902,452 rows, 902,452 valid amounts and 1,848,307,749 revenue. [Oracle](../../polars_relational/fixture.py) · [PR #12 report](m4-max-2026-11-06-prepared-dimension.md)

A block runs all three engines and both wheels, one process at a time, in randomized order. Both adapters have precompiled Python bytecode. System and driver caches can carry between processes. The confirmation changes the schedule and regenerates all fact frames after the first with a new seed. A **median break-even** is the first prefix whose cumulative median beats the comparator at that and every larger tested prefix. Paired wins compare the two engines in the same block. A stricter crossover uses wins in at least 90% of matched blocks at every remaining prefix.

## Reproduce

The M4 Max has 128 GiB of unified memory and ran macOS 26.6.2. Both wheels used Python 3.13.3, PyArrow 20.0.0, NumPy 2.5.2, UInt32 indices and 16 Polars threads. This prototype changes the Python adapter. Both Metal engines loaded the identical Release library from PR #12 (SHA-256 `dda1e5b1959a3930a9340d54ac6ee3b0c5552ec8a8f8f6b1bc50585852938771`). The JSON files record source, library and wheel fingerprints. [Pinned environment setup](m4-max-2026-11-06-stock.md#reproduce)

```sh
git worktree add --detach .build/star-pr12 09cbe8bfb68153e178b308d5124409b2dca4821f
cmake -S .build/star-pr12 -B .build/star-pr12-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-pr12-metal --target macore -j 8

run_facts() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-pr12-metal/libmetalarrow.dylib \
    --reference-tree .build/star-pr12 --reference-library .build/star-pr12-metal/libmetalarrow.dylib \
    --threads 16 --host 'Apple M4 Max, 128 GiB' "$@"
}
run_facts --size 1M --batches 16 --blocks 10 --fact-import immutable --seed 20261110 --out .build/zf-1m.json.gz
run_facts --size 16M --batches 8 --blocks 20 --fact-import immutable --seed 20261106 --out .build/zf-16m.json.gz
run_facts --size 1M --batches 16 --blocks 10 --fact-import immutable --seed 20261111 --fact-seed 20261109 --out .build/zf-1m-confirmation.json.gz
run_facts --size 16M --batches 8 --blocks 10 --fact-import immutable --seed 20261107 --fact-seed 20261109 --out .build/zf-16m-confirmation.json.gz
run_facts --size 1M --batches 32 --blocks 20 --fact-import immutable --seed 20261112 --fact-seed 20261109 --out .build/zf-1m-extended.json.gz
run_facts --size 1M --batches 16 --blocks 10 --fact-import freeze --seed 20261110 --out .build/zf-1m-freeze.json.gz
run_facts --size 16M --batches 8 --blocks 10 --fact-import freeze --seed 20261106 --out .build/zf-16m-freeze.json.gz
```
