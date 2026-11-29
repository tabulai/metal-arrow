# S1 GPU column routes: selection, sorting and inversion

The ninth S1 increment gives the column, chunk and table operations forced-GPU
routes. They build on the [Metal runtime and raw GPU primitives](gpu-execution.md)
and the [buffer cache](buffer-cache.md). With `MA_EXECUTION_GPU`, these entry
points in [`ma_arrow.h`](../../include/ma_arrow.h) run Metal kernels:

| Family | Entry points | GPU layouts |
|---|---|---|
| Selection | `ma_{column,chunked,table}_{take,filter}`, `ma_{chunked,table}_combine` | null, Boolean, fixed-width (any width, zero included), variable-width binary / UTF-8 (`z`, `Z`, `u`, `U`), variable-length list (`+l`, `+L`) and struct trees, including dictionary codes |
| Predicate filter | `ma_table_filter_where` | One plain signed or unsigned 8–64 bit integer key. Payloads follow the selection rules. |
| Projection | `ma_table_project` | Expression DAG over integer, float32 and Boolean columns, comparisons, casts and Kleene logic (float64 arithmetic runs on CPU). |
| Top-k / group top-k | `ma_table_top_k` | Global or grouped top-k rows over GPU-sortable keys and GPU-selectable table columns, with GPU group factorization and specialized dense int32 group top-2 float64 fast path. |
| Grouped aggregation | `ma_table_group_aggregate` | Multi-aggregate grouping (`COUNT_ALL`, `COUNT_VALID`, `SUM`, `MEAN`, `MIN`, `MAX`, `VAR_SAMP`, `STD_SAMP`, `MEDIAN`, `CORR`, `COV_SAMP`, `FIRST`, `LAST`), including wait-free inline-key int64 hash reductions (with optional null-key retention), GPU multi-key factorization + CSR segmented reductions, two-key layout stats and int32 extrema/correlation fast paths. |
| Relational joins | `ma_table_join_indexers`, `ma_table_join`, `ma_table_join_writable` | `INNER`, `LEFT`, `SEMI` and `ANTI` joins (`BUILD_ANY` GPU hash-bucket CSR multimap + 2-pass probe and `BUILD_UNIQUE` dense/sorted lookup), GPU multi-column key packing / equivalence coding, fused int64 left gather, fused int32 inner gather, and zero-copy `MA_JOIN_WRITABLE_RIGHT_INDEXER` leases. |
| Factorization | `ma_{column,chunked,table}_factorize` | numeric, temporal, decimal, Boolean and null keys (`FIRST` / `SORTED`, `MASK` / `SENTINEL` / `ENCODE`, `BITWISE` / `NUMERIC`). |
| Filter count | `ma_chunked_filter_count` | Boolean mask, nulls dropped. Returns a scalar row count. |
| Predicate count | `ma_chunked_count_where` | One plain signed or unsigned 8–64 bit integer key. Counts valid rows satisfying a scalar comparison. |
| Sorting | `ma_{column,chunked,table}_sort_indices` | numeric, temporal, decimal, Boolean, dictionary and null keys (with narrow `<= 64`-bit multi-key packing and shared-memory staged radix scatter) |
| Inversion | `ma_{column,chunked}_invert_permutation` | every index type the CPU accepts |

Every result equals the native CPU route's: output chunking, buffer bytes
including null slots, null counts, the copied, owned-capacity and empty-array
accounting, the identity of retained dictionaries, statuses and diagnostics.
Validation shared with the CPU route runs first. Then a GPU route returns
`MA_ENOTSUP`, with no fallback, for layouts it does not cover (fixed-size list,
union and run-end trees for selection; string and binary keys, fixed-size
binaries included, for sorting and standalone factorization). It does the same
for a context without Metal storage, for 2^32 or more rows, and for value
offsets that are not element-aligned. Index and selection data are checked on
the GPU, so on CPU storage an invalid index meets `MA_ENOTSUP` first. AUTO uses
these routes above fixed row thresholds and reruns on the CPU after a GPU
`MA_ENOTSUP` or `MA_EOOM` ([AUTO routing](gpu-execution.md#auto-routing)).
Dictionary encode/decode stay CPU-only. The decision record is
[ADR 0005](../adr/0005-chunk-tables-and-host-planned-outputs.md).

## Chunk tables

A column is read through a chunk table: one `MAChunk` per nonempty chunk, with
the GPU addresses of its values and validity buffers, its first logical row and
row count, and a dictionary rank base. Kernels binary-search the entry holding a
logical row. One dispatch per tree node therefore covers every chunk, whatever
the chunking of the values, indices or selection. Struct children get tables of
their own over the same chunks. Every buffer reached through a table is declared
to the encoder with `useResources(..., Read)`. Without that declaration, results
are wrong (a mutation test checks this), and shader validation could not check
the reads.

## Routes

The materializing selection routes check data and count nulls on the GPU (skipping
the GPU null-count kernel when a segment cannot introduce selection nulls and
every nonempty source chunk has `null_count == 0`), then plan their outputs on
the host as the CPU builder does. The host sums each node's per-threadgroup null
counts, sizes its validity and values buffers, retains a dictionary, and computes
copied bytes, page-padded capacity and empty arrays. It reserves each output
array tree atomically, in the CPU builder's order, so admission failures surface
in the same order. A final command buffer gathers the payloads and commits
asynchronously via `MTLSharedEvent` (`Batch::commit_async`), so chained GPU
operations wait on the GPU (`encodeWait`) without an intermediate host stall
while host/Arrow reads synchronize automatically. Gathers write every logical
byte (null slots are zero; bit words have one owning thread), and padding/poison
fills execute on device via `MTLBlitCommandEncoder::fillBuffer`.

| Route | Command buffers |
|---|---|
| take | (1) index check to global rows, first failing row per kind, dictionary chunk tracking, null counts (when needed); (2) gathers (`commit_async`) |
| filter / filter_where | Eligible fixed-width filters use two batches. The first packs selection words and scans counts. The second writes the selected values (`commit_async`). The general path uses three batches for selection and scan, compaction and null counts, then gathers (`commit_async`). |
| filter_count / count_where | One reduction dispatch in one command buffer for a nonempty mask or key. Empty inputs return zero with no dispatch. |
| combine | (1) single command buffer (`commit_async`): host sums exact `ArrayData::null_count` (guarded by an invariant check) and gathers every column directly |
| project | One command buffer evaluating each non-column DAG node into owned output/scratch buffers, plus optional packed validity bitmaps (`commit_async` when no checked-overflow or newly-nullable root readback is needed). |
| top_k | Specialized dense int32 / float64 top-2 runs tiled selection and compaction on the GPU before `gpu::take`; general GPU top-k sorts keys on the GPU and gathers the selected prefix. |
| group_aggregate | Specialized physical fast paths (dense/hashed int64/codes sums, dense int32x2 + float64 reduction, int32 extrema `MIN`/`MAX`, int32 correlation moments, two-key ordered layout) dispatch directly on Metal; general group shapes sort/segment and reduce. |
| join / join_indexers / join_writable | `BUILD_UNIQUE` builds and checks a dense or sorted row index, then probes indexers, gathers one int64 left payload directly, or runs fused int32 inner gather (with optional aligned RHS record packing); `BUILD_ANY` composes factorization/CSR with `gpu::take`. |
| sort_indices | Two command buffers across all keys: (1) record encoding and global digit histograms for every slice across all active keys; (2) all needed LSD radix passes across active slices (`commit_async`), or a single iota dispatch when all keys are constant. Falls back automatically to sequential per-key sorting when a tight memory budget rejects the fused workspace with `MA_EOOM`. |
| invert permutation | (1) check: seen bitmap, first negative and out-of-range rows, null counts; (2) the scatter (`commit_async`), or, when a repeat and a range failure both occur, a recheck of the rows before the range failure, which then reports the first failure |

**Take.** Indices become global source rows, with -1 for a null index. The
kernel records the first row failing each check: a null index into a
non-nullable root, a negative index, an index past the values. The host reports
the earliest of those rows, which is what the CPU's sequential scan meets first.
For dictionary columns, a second kernel records each index chunk's first valid
row and which value chunks it references. The host then retains dictionaries by
the CPU rule: the chunk of the first valid row first, the other referenced
chunks after it, and an error if their dictionaries differ unless they are
byte-identical. An output with no referenced chunk retains the fallback chunk's
dictionary, or an empty dictionary when there is none.

**Filter.** Flags mark selected rows, and emitted nulls under
`MA_NULL_SELECTION_EMIT_NULL`. The raw scan kernels turn them into output
positions. Each values chunk's output is the range of positions between its
chunk boundaries, so the output keeps the values chunking. When the mask and
every values column have exactly one chunk, the filter instead packs the
selection into 32-bit words, scans their population counts and computes each
selected row's within-word rank. This avoids expanding one flag and one scanned
position per input row; the multi-chunk and empty cases keep the original path.
For one to four fixed-width, non-dictionary columns with that single-chunk
layout, a prototype also counts output nulls while packing the mask. The host
then reserves exact-size outputs, and the second command buffer compacts and
gathers them. Other layouts, wider tables, and tight budgets that cannot reserve
the extra count scratch use the established three-buffer route. All paths
preserve output bytes and null handling.

For that two-buffer route, when every fixed-width column has width 1, 2, 4, 8
or 16 bytes, a direct-scatter prototype writes each selected input row to its
final output position instead of materializing int64 row positions. Nullable
output validity is built as packed fragments with 32-bit atomic OR into a
zeroed bitmap; output null payloads remain zero. A four-column frame can share
the rank calculation in one payload kernel. If its small optional descriptor
cannot be admitted, four independent scatter kernels run instead. Other widths
retain the two-buffer compact-and-gather path.

**Integer predicate filter.** `ma_table_filter_where` takes a predicate column
index and versioned `ma_predicate_options`. It compares a signed or unsigned
integer key with a same-type scalar and drops null keys. A Metal SIMD group
compares 32 rows and packs the comparison results into one word. Eligible
single-chunk payloads use the same count, scan and direct scatter described
above. Other supported payloads also use packed predicate words. At each
payload chunk boundary, the scanned word count plus the number of preceding
set bits gives the exact boundary in the output. This preserves independently
chunked columns, including empty chunks. The CPU reference builds one budgeted
Boolean bitmap shared across the existing table filter.

For independently chunked fixed-width columns of 1, 2, 4, 8 or 16 bytes, a
direct scatter also applies when each payload is either the predicate column
itself or has zero nulls. The predicate drops its own nulls. Each selected
row's global rank minus its chunk's starting rank gives the destination
within that output chunk. This saves the row-position buffer, the null-count
pass and one wait. Other nullable payloads use the general path.

**Unique left gather.** An explicit GPU join with one int64 right payload can
use the verified build index to load the payload directly. It supports
independent build and payload chunk boundaries, a single null build key,
unmatched keys and null payload values. The output has zero in each null
value slot. Multiple payloads continue to share one position lookup across
gathers. If the combined operation runs out of native memory, the Python
join retries the separate lookup and take. Each invocation still snapshots
foreign inputs and checks the entire build for duplicates.

**Filter count.** Each thread counts set bits in the intersection of the
Boolean values and validity words. Chunk descriptors index words within each
physical bitmap, so the final word of each chunk is bounded by its own row
count. Each threadgroup sums locally and adds its subtotal to one 32-bit
counter. The existing forced-GPU row limit bounds that counter. The synchronous
call returns the result as a 64-bit count. GPU scratch occupies 48 bytes per
nonempty chunk plus a four-byte result, suballocated from a shared `256 KiB`
arena slab when headroom permits (or page-rounded under tight budgets).
The CPU route accumulates directly into a 64-bit count.

**Integer predicate count.** `ma_chunked_count_where` takes the same comparison
options as the predicate filter. Each SIMD group reads up to 32 consecutive
integers within a chunk and counts valid lanes that satisfy the comparison.
The threadgroup reduction, scalar readback and GPU row limit are shared with
the Boolean count. This route needs only the chunk descriptors and a four-byte
result. The CPU route also accumulates matches directly.

**Combine.** One identity segment per column covers every row in order, and the
nonempty chunks are its referenced chunks. Because every internal chunk already
maintains an exact `ArrayData::null_count`, `combine` sums those counts on the
host (guarded by a permanent invariant check) and submits a single gather
command buffer with no GPU null-count pre-pass (or two command buffers when
variable-width binary or list offset lengths are scanned first).

**Sort.** Each key is encoded on the GPU into the CPU's byte-normalized record:
signs flipped, floats ordered with -0 tied to +0, descending keys inverted,
and a class for values, NaN and nulls set by the null placement. Consecutive
narrow keys whose total value + class width fits in `<= 64` bits are packed
into a single `uint64_t` radix slice; standalone keys are split into 4- or
8-byte radix keys:

| Key | Radix keys, least significant first |
|---|---|
| 1-, 2-byte, Boolean | value with class above it, 16 or 24 bits |
| 4-byte | value with class above it, 40 bits |
| 8-byte | value, then class |
| 16-, 32-byte decimals | 2 or 4 value words, then class |
| dictionary, up to 2^32 ranked entries | rank with class above it, 40 bits |
| larger dictionaries | rank, then class |

Batch 1 encodes every active key's radix slices and computes all global digit
histograms at once (since digit frequencies are invariant under permutation).
After a single host synchronization to drop constant class keys and constant
digits, Batch 2 gathers each subsequent slice by the running permutation and
executes all active LSD radix passes back-to-back in a single command buffer.
When a tight memory budget rejects the simultaneous multi-key workspace with
`MA_EOOM`, `sort_indices` falls back to encoding and sorting one key at a time.
Null keys are all ties and are skipped. Dictionary ranks still come from the
CPU's dictionary ranking.

**Inversion.** A seen bitmap finds repeats. The seen bitmap is also the output
validity, and unwritten rows are null with a zero payload. When a repeat and a
range failure both occur, rechecking only the rows before the first range
failure decides which comes first, as for the raw primitive.

## Accounting

GPU scratch is Metal storage charged to the context while the call runs. Small
scratch allocations (`<= 32 KiB` padded) suballocate 256-byte-aligned slices
from `256 KiB` `ArenaSlab`s when budget and cache headroom permit, falling back to
page-rounded allocations under tight budgets; larger scratch allocations are
page-rounded:

| Route | Scratch |
|---|---|
| every route | a chunk table (48 bytes per nonempty chunk) per read node; 4 bytes per 256 rows per output node when GPU null counting is needed |
| take | 8 bytes per index row; per dictionary column, 4 bytes per index chunk plus 4 bytes per (index chunk, value chunk) pair; variable-width binary and list nodes add `8 * (rows + 1)` scanned offset scratch (plus child indices for lists) |
| filter | multi-chunk: 16 bytes per selection row, 8 per scan tile and 8 per selected row; packed-word path: 12 bytes per 32-row word, 8 per 1024-word scan tile and, except on direct scatter, 8 per selected row, plus optional null-count tiles for nullable columns only and descriptor-driven multi-column scatter tables |
| filter_where | Nonempty inputs use the packed word, scan and output scratch described above across all chunk layouts. The adapter imports each input column once. |
| filter_count / count_where | One chunk table and one four-byte counter for nonempty input. |
| sort_indices | fused path: every active key's encoded radix slices (with narrow `<= 64`-bit multi-key packing) and digit histograms plus shared radix ping-pong buffers; under tight budgets, falls back to one key's radix slices and raw sort scratch at a time |
| invert permutation | one bit per row and 4 bytes per 256 rows |

A budget that admits the CPU route can therefore reject the GPU route with
`MA_EOOM`, before any output exists. The dictionary tracking matrix grows with
the product of index and value chunk counts. With many chunks on both sides, the
GPU route can fail where the CPU succeeds. The converse also holds: the CPU's
run lists have no GPU counterpart, so a budget can admit the GPU route and
reject the CPU route.

## Tests

`tests/native/gpu_columns_test.cpp` runs every case through the CPU route and
then forced on the GPU, in a context that poisons unwritten output with 0xA5.
It compares statuses, messages, schemas, lengths, null counts and logical buffer
bytes, recursively. It also compares accounting, dictionary identity, chunking
and table structure. Cases cover:

- **Take:** every selectable layout (8-64-bit integers, floats, decimals,
  temporal types, fixed binary of widths 0, 3 and 16, Boolean, null, nested
  structs, dictionaries and a dictionary under a struct) with random chunkings,
  empty chunks, garbage under nulls, and every index type with and without
  nulls.
- **Filter and combine:** both null-selection modes, with selection chunking
  independent of the values chunking, up to 20,000 rows, so bit outputs span
  several threadgroups.
- **Tables:** independently chunked columns sharing one selection, including
  dictionary columns at the root and under a struct.
- **Failures and edge cases:** row-order errors in either kind, a null index or
  emitted null into a non-nullable root or table column, dictionary conflicts
  across chunks at the root and under a struct (take and combine), zero-chunk
  collections, layouts without a GPU route, and CPU storage.
- **Sorting:** every key type, both orders and both null placements, up to
  70,000 rows across several chunks; multi-key tables; chunks whose
  dictionaries differ but overlap; string and fixed-size binary keys refused.
- **Inversion:** every index type, with nulls, every error order, and an index
  type too narrow for the rows.
- **Steady state:** repeated calls allocate no new Metal storage.

The binary makes 2428 comparisons. ctest runs it plainly and again under Metal
API and shader validation, failing on any validation report, and the ASan/UBSan
and ThreadSanitizer builds run it too. `tests/s1/test_native_gpu_columns.py`
compares the same routes with PyArrow 20 and with the CPU route. It checks
byte-identical buffers and that the same dictionary objects are retained, and
asserts identical failure diagnostics. It covers the same layout additions,
outputs past 8192 rows, and dictionary sorts across differing dictionaries
against PyArrow's sort of the decoded values.

**Seeded mutations.** Thirty mutations covered:

- index checks, error precedence and repeat detection;
- dictionary tracking, conflicts, nested tracking and rank bases;
- Boolean null clearing, zero-width gathers and byte gathers;
- chunk lookup, null counting and bit words past the first threadgroup;
- filter emission, compaction and chunk boundaries;
- sign, -0 and descending encoding, class keys, key order and dictionary class
  packing;
- gathering positions, unwritten inversion payloads, validity planning, combine
  order and residency.

The native test catches 29, plainly and under validation, and so does the
Python suite. The survivor swaps two branches that can never both apply,
because each row records at most one error kind, so it is equivalent.

The suites reached that coverage in two rounds:

- **First mutation pass.** Python caught 15 of the first 25 mutations. It missed
  error precedence, null-slot payloads and dictionary identity. The suite then
  gained byte-level comparisons, dictionary identity checks, failure-diagnostic
  cases and fixtures with garbage under nulls.
- **Review.** A read-only multi-agent review, with two independent verifiers
  per finding, found one defect. A non-empty zero-width fixed binary column
  failed on the GPU with `MA_EINVAL` "null buffer", while the CPU returned
  `MA_OK`. That is now fixed. The review also found:
  - wrong command-buffer counts in these documents;
  - missing struct-size assertions for the new kernel structs;
  - a sort diagnostic that named fixed-width keys while refusing fixed-size
    binaries;
  - the test gaps behind the last four mutations above.

  All of these were fixed. Each fix of a test gap was confirmed by its mutation.

## Measurements

`bench/s1/gpu_columns.py` records the [local M4 Max measurements](../../bench/results/s1-columns/m4/gpu-columns.md).
The JSON companion has every sample and the source and library hashes for that
historical checkpoint; subsequent CPU and construction changes mean those
hashes no longer identify the current tree. Inputs are PyArrow arrays snapshotted into a Metal-storage and
a CPU-storage context. Before timing, each case checked that the GPU result
equals the native CPU result (values, nulls, chunking and accounting) and that
PyArrow's result agrees after combining chunks. The report gives medians of 20
warm calls after three warm-ups. Medians at 64M rows, in milliseconds:

| Case | GPU wall | GPU busy | Native CPU | PyArrow |
|---|---|---|---|---|
| column take, int64 with nulls | 28.3 | 27.9 | 3122.5 | 436.5 |
| chunked take, float64, 8 value and 4 index chunks | 29.0 | 28.6 | 4387.0 | 468.2 |
| column filter, int64, drop | 18.7 | 15.7 | 1362.4 | 280.3 |
| chunked filter, Boolean, emit null | 18.1 | 15.0 | 1398.4 | 289.2 |
| chunked combine, dictionary codes | 8.7 | 8.4 | 77.1 | 14.9 |
| table take, 4 columns | 146.5 | 145.9 | 16001.8 | 1590.2 |
| table filter, 4 columns | 31.9 | 28.8 | 5394.5 | 474.0 |
| table combine, 4 columns | 30.3 | 29.8 | 481.6 | 76.9 |
| column sort, int64 with nulls | 116.1 | 115.2 | 2422.4 | 6793.0 |
| chunked sort, float64 descending | 111.4 | 110.4 | 2643.5 | 8985.8 |
| chunked sort, dictionary | 33.0 | 31.8 | 1550.0 | n/a |
| table sort, int32 then float64 | 154.1 | 152.6 | 5564.8 | 15295.6 |
| chunked inversion, int64 | 21.0 | 19.5 | 1102.1 | 359.4 |

"Native CPU" is the CPU route on CPU storage; on Metal storage it is within 1%.

**Against PyArrow.** Against PyArrow at 16M and 64M rows, forced GPU is:

- 10.9-17.8x faster for take, filter and inversion;
- 1.5-2.5x faster for combine.

At 1M rows the take, filter and inversion routes are still 1.5-4.8x faster, but
PyArrow's combines win: 0.09 ms against 0.80 ms for the dictionary column and
0.46 ms against 0.90 ms for the table. PyArrow sorts these keys by comparison,
so the 36-99x sort ratios measure the algorithm, not the device. PyArrow 20 has
no sort for chunked dictionaries.

**Against the native CPU.** Forced GPU was 9-180x faster than the native CPU
routes at 16M and 64M rows, but most of that gap was the CPU routes. They have
since been [rewritten](selection.md#performance-rewrite) and are 5.7-18.8x faster;
the numbers here are the record of the earlier routes. The native
CPU column take needs 3.1 s for 64M random indices. That is 7.2x PyArrow and
3.5-4.8x the raw native take primitive's 655.5-895.0 ms, without nulls and
with nulls on both sides
([buffer-cache measurements](../../bench/results/s1-reuse/m4/after/gpu-primitives.md)).
The CPU selection builders, which compiled indices into runs of source rows,
were the first CPU candidate for optimization; that rewrite is now done.
The GPU column take itself costs 1.2-1.5x the raw GPU take (19.0-22.9 ms). It
adds a check pass, null counting and chunk-table searches.

**Host time.** At 16M and 64M rows, wall time is within 0.1-3.1 ms of GPU busy
time, and warm calls allocate no new Metal storage (4-82 reused buffers per
call). The routes are GPU-bound there. A table take costs 5.2x a single int64
column take. Its four columns include a Boolean column, whose bit gather looks
up 32 rows per thread.

**Cold calls.** The first GPU call in a fresh process costs 6-15 ms, against
0.8-7.7 ms for the second call at 1M rows. The difference is library and
pipeline creation.

These are single-host, single-run measurements on the M4 Max against
single-threaded native CPU routes and PyArrow 20.0.0. Polars, the
plan's binding CPU baseline, is not measured, and there is no M1 Ultra run.
They were routing inputs while AUTO stayed on the CPU, and no release or
application speedup is claimed.

## Limits and next steps

- AUTO's row thresholds are fixed constants, not measurements
  ([AUTO routing](gpu-execution.md#auto-routing)). Measured routing constants
  still need Polars baselines and the M1 Ultra reference host.
- Fixed-size list, union and run-end layouts have no GPU gather. Strings and
  binaries cannot be GPU sort or standalone factorization keys. Dictionary
  encode/decode remain CPU-only.
- Host planning costs one synchronous pre-pass (plus an async gather submission)
  per fixed-width selection call (or an additional offset-scan pass per
  variable-width/list level), and multi-key sorting uses two command buffers
  overall (with async final submission).
- Dictionary ranking for sort keys runs on the CPU.
