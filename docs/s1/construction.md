# S1 construction and segment primitives

The tenth S1 increment adds the construction primitives the S1 gate lists
(histogram, run boundaries, stable COO→CSR fill, gather by unsigned indices,
stable descending ordering) and segment reductions. Every primitive has a native
CPU route and a forced-GPU route, except float segment sums, which are CPU-only
for now (forced GPU returns `MA_ENOTSUP`), and float min/max, which neither route
supports. Composed, the primitives reproduce metal-graph's `Graph::build` byte
for byte. The decision record is
[ADR 0006](../adr/0006-segments-and-csr-construction.md); declarations and
per-route scratch statements are in [`ma_runtime.h`](../../include/ma_runtime.h).

| Primitive | Inputs | Output |
|---|---|---|
| `ma_cpu_histogram` | unsigned 4/8-byte keys, bin count | counts, 4 or 8 bytes each |
| `ma_cpu_sort_positions` | unsigned 4/8-byte keys, significant bits, order | stable source positions, 4 or 8 bytes |
| `ma_cpu_gather` | values of width 1–16, unsigned 4/8-byte indices | gathered values |
| `ma_cpu_symmetrize_coo` | rows, columns, optional values, vertex count, entry limit | stored entries with input-row ids |
| `ma_cpu_coo_to_csr` | rows, columns, optional values, options | offsets, columns, values, slot positions |
| `ma_cpu_segment_boundaries` | keys of width 1–16 | run starts plus the key count |
| `ma_cpu_segment_reduce` | offsets, typed values with optional validity, options | one result per segment, with nulls |

The raw-primitive contract applies unchanged: CPU runs natively, AUTO picks a
route by row count ([AUTO routing](gpu-execution.md#auto-routing)); GPU is
forced and never falls back; both routes give identical results, statuses and
messages; validation precedes any output; inputs belong to the context; scratch
is charged while a call runs. `ma_sort_order` moved from `ma_arrow.h` to
`ma_runtime.h` with its values unchanged; `ma_arrow.h` includes `ma_runtime.h`,
so C and C++ consumers compile as before.

## Check order

Every primitive checks in one order, so both routes fail the same way:

1. Output pointer, then execution mode.
2. Each view in argument order: structure, validity, width; then that
   argument's scalar options (count width, order, id width).
3. Options structs: missing or short is `MA_EINVAL`; another ABI version,
   flags or reserved fields are `MA_ENOTSUP`.
4. Data-independent sizes and widths (`MA_EOVERFLOW`), for example 4-byte
   counts over more than `UINT32_MAX` keys.
5. GPU capability (`MA_ENOTSUP`): Metal storage, element-aligned offsets,
   fewer than 2^32 rows, integer values for segment reductions.
6. Data checks in sequential-scan order (`MA_EINVAL`). `coo_to_csr` reports
   what a sequential scan meets first, the row key before the column within an
   entry, with distinct messages.
7. Data-dependent limits (`MA_EOVERFLOW`): the symmetrized entry limit, exact
   integer segment sums.
8. Reservation (`MA_EOOM`).

GPU routes run their data checks on the GPU, read the flags after completion,
and only then reserve outputs or any scratch beyond flag and count words. One
exception: the GPU integer segment-sum overflow check reads per-block partials,
so under a budget that admits the output but not that scratch it can return
`MA_EOOM` where the CPU returns `MA_EOVERFLOW`.

## Routes

**Histogram.** CPU: one pass of increments. GPU: a range-check pass, then 32-bit
atomic adds into host-zeroed counts (the low word of an 8-byte count). Lanes of
a SIMD group that share the first active lane's key add once, so the keys of a
hub do not serialize on one counter.

**Stable positions.** Both routes run the existing stable LSD radix sort with
iota positions. A descending sort XORs every 8-bit digit with 0xFF, in the CPU
digit counts and scatter and in the GPU global histogram, tile histogram and
scatter kernels (`MARadixParams.flip`). Equal keys keep input order in both
directions. When every digit is shared no pass runs and the positions are the
identity (a 4- or 8-byte iota).

**Gather.** A range-check pass, then one thread per output element.

**Symmetrization.** CPU: an endpoint pass that counts self-loops, the entry
limit, then one write pass (and one for values). GPU: a check pass sets an
endpoint flag and counts self-loops into one word, so the host reports a bad
endpoint and checks the entry limit before any other scratch exists; then each
256-row tile totals its entries (one per self-loop, two otherwise), the totals
are scanned with the checked scan kernels, and emit kernels recompute each
row's place in its tile with a SIMD prefix sum.

**COO → CSR.** CPU: a counting fill, metal-graph's own algorithm: row counts,
prefix sums into `num_rows + 1` uint64 cursors, then entries placed in input
order (a second pass for values). GPU: two `atomic_min` first-failure words (the
row error wins iff its row is not after the column error's), a stable radix
order of the row keys over only the bits `num_rows − 1` needs, the histogram
kernel and the checked scan for the offsets (narrowed when 4-byte), then gathers
of columns and values by that order. Stable radix order and the sequential
cursor fill give the same slots.

**Segment boundaries.** CPU: a counting pass and an emit pass. GPU: per-tile
counts of run starts, scanned and read back before the output is reserved, then
emitted; the host writes the final key count.

**Segment reductions.** CPU: integer sums accumulate in 128 bits and are checked
once per non-null segment before any output is reserved, so `[INT64_MAX, 1, −1]`
succeeds, `[INT64_MAX, 1]` returns `MA_EOVERFLOW`, and the same segment made
null by `min_count` succeeds with a null row: a null segment publishes no sum. Float sums follow ADR
0006's positional tree, built as a binary counter over the 64-value blocks and
folded from the right: no scratch, the same tree as combining level by level.
GPU (integer types only): a flag-only pass checks that offsets never decrease
and the host checks the last offset, before any per-segment scratch; then one
thread per 64-value block writes a 128-bit sum or a min/max and a valid count,
and one dispatch per tree level pairs nodes within each segment, so a hub
segment never runs on one thread; a check pass counts nulls per 256 segments and
flags non-null sums outside the result type.

GPU float reductions return `MA_ENOTSUP`. Float64 has no Metal type, and float32
sums wait for a recorded probe on the M4 Max and the M1 Ultra that subnormal
operands and results survive under `-fno-fast-math -ffp-contract=off` (closure
rule I11). Float min and max return `MA_ENOTSUP` on both routes.

## Graph::build as a composition

[`tests/s1/mg_composition.py`](../../tests/s1/mg_composition.py) composes
metal-graph's build from the primitives, the stand-in for the S2 Arrow edge
adapter:

1. Host checks A0 and A1: V and E limits, then finite non-negative float32
   weights, with metal-graph's messages. When a weight is bad, the endpoints of
   the edges up to it are checked too, so the first failing edge's kind is
   reported, as metal-graph does within one parallel chunk.
2. Undirected: `symmetrize_coo` with `max_entries` 2^31−1 and 4-byte ids; the ids
   are `edges_orig_id`. Directed: the input is the stored list.
3. `histogram` of the stored rows: the out-degrees.
4. `sort_positions` descending with 4-byte positions: `user_of_canon`, exactly
   metal-graph's `stable_sort(iota, deg[a] > deg[b])`.
5. `invert_permutation`: `canon_of_user`.
6. Two `gather`s: `edges_src_canon`, `edges_dst_canon`.
7. `coo_to_csr` with 4-byte offsets and positions: the OUT CSR; `edge_orig` is
   the positions (directed) or the ids gathered by them (undirected). Host check
   A2: every weighted OUT row's sequential float32 sum from 0.0f must be finite,
   as metal-graph requires. A row whose exact sum times (1 + 2^−24)^degree stays
   below FLT_MAX cannot overflow; the others are summed exactly in slot order.
8. Directed: `coo_to_csr` with rows and columns swapped and no positions: the IN
   CSR. Undirected: IN is OUT.

Each `MA_EINVAL` along the way means a bad endpoint and the symmetrization
`MA_EOVERFLOW` the stored-edge limit; the composition maps them to metal-graph's
messages. Out-weight sums, the dangling list, worklists and huge-row tiles stay
in metal-graph, which derives them from the CSR; out-weight sums must not use
`segment_reduce`, whose tree differs from metal-graph's sequential sum.

## Tests

- **Native** ([`construction_test.cpp`](../../tests/native/construction_test.cpp)):
  every primitive against simple references on CPU storage, and on Metal storage
  forced GPU against the CPU route, under poisoned contexts, without leaks; also
  under the Metal API and shader validators, ASan/UBSan and ThreadSanitizer.
- **Python** ([`test_native_construction.py`](../../tests/s1/test_native_construction.py)):
  every primitive against NumPy references across tile boundaries, widths,
  offsets, validity bit offsets, hubs, ties, empty inputs, 8-byte keys, indices
  and endpoints of 2^32 + k, exact overflow (null segments included), float
  trees against a replica of the tree, refusals of forced GPU, the
  output-pointer and execution-mode checks first, AUTO equal to the CPU route
  without GPU work, charged CPU scratch, and GPU segment checks that precede
  per-segment scratch under a budget. Every rejection message is asserted on
  both routes, except size checks that need inputs of 2^32 or more rows and
  internal consistency checks.
- **Float sum accuracy** (same file), independent of the tree replica: an exact
  rational reference bounds every float32 and float64 sum by γ_k·Σ|x| (ADR 0006),
  over random and cancellation-heavy segments of 1 to 4,097 values; normal
  inputs with subnormal results and the minimum-normal boundary are exact and
  not flushed; magnitudes 30 decades apart; overflow to ±∞ in a block and in the
  tree; NaN and infinities; signed zeros, empty and all-null sums; the same
  segment at six positions with different neighbours gives identical bits; and
  repeated calls agree. The worst observed error is a small fraction of the
  bound.
- **metal-graph** ([`test_metal_graph_csr.py`](../../tests/s1/test_metal_graph_csr.py)):
  the composition on CPU storage, on Metal storage and forced on the GPU against
  `Graph::build` linked from metal-graph's static library in a separate process
  ([oracle](../../tests/oracle/mg_build_oracle.cpp),
  [build script](../../tests/oracle/build_mg_oracle.sh)), with `MG_FORCE_CPU=1`.
  It compares V, E_input, stored edges, both permutations, the canonical edge
  list and ids, the OUT CSR with weights and edge ids, and a directed graph's IN
  CSR with weights, over logical lengths. Fixtures: no vertices, isolated
  vertices, self-loops, duplicates and ties, isolated tail vertices, −0.0
  weights, random graphs across the 256/1024/4096-row tiles up to 70,001 edges,
  and a 20,000-edge hub past `MG_BIN_HUGE_MIN`; directed and undirected; at
  metal-graph's default thread count and with `MG_THREADS=1`. Rejections compare
  messages: bad endpoints and weights, alone and mixed wherever metal-graph's
  answer does not depend on chunking, and out-weight sums that overflow
  (including one only symmetrization causes, and a pair of rows at FLT_MAX whose
  outcome depends on the slot order). Without the oracle the suite is skipped
  as unavailable.

## Measurements

[`bench/s1/csr_build.py`](../../bench/s1/csr_build.py) times the composition
against `Graph::build` on the M4 Max
([report](../../bench/results/s1-construction/m4/csr-build.md), JSON companion
with every sample, counters, source and oracle hashes). Edge lists have 1M, 16M
or 64M float32-weighted edges over E/8 vertices, with uniform or Zipf-skewed
sources, directed and undirected. Every case first matched `Graph::build` byte
for byte on both routes. Medians of 20 warm runs; metal-graph runs at its
default 16 threads, the native CPU primitives on one.

| 64M edges | metal-graph build (+ IN) | CPU composition | GPU, buffer cache on | GPU, cache off |
|---|---|---|---|---|
| uniform, directed | 1,604 + 767 ms | 2,562 ms | 169 ms (14.0x) | 270 ms (8.8x) |
| uniform, undirected | 2,908 ms | 3,665 ms | 260 ms (11.2x) | 429 ms (6.8x) |
| skewed, directed | 4,127 + 771 ms | 1,689 ms | 164 ms (29.9x) | 262 ms (18.7x) |
| skewed, undirected | 2,762 ms | 2,913 ms | 228 ms (12.1x) | 397 ms (7.0x) |

Ratios are metal-graph's time over the GPU route's. At 16M edges the GPU route
is 11–31x faster with the cache and 6.4–19x without it; at 1M, 2.3–3.6x and
1.6–2.3x. The single-threaded CPU composition runs at 0.79–1.43x metal-graph's
speed on uniform graphs and 0.80–4.7x on skewed ones, where metal-graph's
directed build itself slows down. At 64M edges the composition's peak is lower
directed (1.94 GiB on the CPU route, 2.38 on the GPU, against 2.53–2.56) and
about 11% higher undirected (4.09–4.13 GiB against 3.72), where it holds the
symmetrized list and its ids.

Where the time goes at 64M edges:

- **CPU route:** the COO→CSR fill takes 0.3–2.4 s per orientation, 60–85% of
  each build: a random scatter in two passes, one for the columns and
  positions, one for the values.
- **GPU route:** 18–19 command buffers per build, one per check read-back.
  The host steps (weight scan 17 ms, out-weight sums 6–10 ms) are 10–14% of
  the cached time; the S2 adapter can move them into native code.
- **Without the cache:** new Metal storage costs about 100–170 ms per build,
  the pattern the [buffer cache](buffer-cache.md) measurements showed.

These are local M4 Max measurements of one composition; there is no M1 Ultra
run. They were taken while AUTO still selected the CPU.

## Limits and next steps

- Float segment sums are CPU-only until the subnormal probe is recorded on both
  reference machines; float min/max, float64 GPU reductions, segmented count and
  mean, run lengths, scatter and transpose from a CSR wait for consumers.
- The CPU COO→CSR fill could place every payload in one pass, or partition by
  row first for locality; a specialized GPU fill could replace the radix
  composition once profiles justify it.
- The Arrow edge adapter (S2) owns the host steps, factorization and the
  float64→float32 cast, chunk coalescing and dropping all-valid bitmaps.
- `ma_cpu_` names join the pending rename (`gpu-execution.md`).
