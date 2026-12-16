# ADR 0006: segment primitives and stable CSR construction

Status: accepted for the tenth S1 increment, 2026-10-22.

## Context

The S1 exit gate lists histogram, exclusive scan, segment boundaries and stable
CSR/CSC fill under construction, and integer reductions with an explicit
overflow policy plus a deterministic fp32 tree under segments. The metal-graph
consumer (plan §9) needs Arrow edges to become its CSR without changing
semantics. `mg::Graph::build` (metal-graph 08daf25, `src/graph/build.cpp`):

- Checks V ≤ 2^31−1 and E ≤ 2^31−1 before reading data.
- Checks endpoints against the vertex count with one generic message,
  "edge endpoint index out of range (>= num_vertices)", naming no edge, and
  weights for finite, non-negative float32 values (−0.0 passes). Each edge's
  endpoints are checked before its weight, and each parallel chunk stops at its
  first failure; an endpoint failure in any chunk wins. In one chunk (fewer
  than 65,536 edges, or `MG_THREADS=1`) the kind of the first failing edge is
  reported; only when that edge has a bad weight and a later chunk a bad
  endpoint does the kind depend on chunking. Its Python layer factorizes or
  range-checks endpoints and casts weights to float32 before the core runs.
- Keeps duplicate edges and self-loops. Undirected input is symmetrized: each
  u≠v edge is stored forward, then reversed, in input order; each self-loop is
  stored once. The stored count must not exceed 2^31−1.
- Renumbers vertices by a stable descending out-degree order: `user_of_canon`
  is `stable_sort(iota, deg[a] > deg[b])`, `canon_of_user` its inverse.
- Keeps the stored edge list in canonical ids (`edges_src_canon`,
  `edges_dst_canon`, `edges_orig_id`), builds the OUT CSR by a counting fill in
  stored order, which PageRank determinism relies on, and builds the IN CSR of a
  directed graph lazily by the same fill keyed by destination, without edge ids.
  An undirected graph's IN orientation is its OUT orientation.
- Derives out-weight sums, the dangling list, degree-bin worklists and huge-row
  tiles from the CSR. A weighted row whose sequential float32 sum from 0.0f,
  in slot order, is not finite fails the build after the OUT CSR exists:
  "outgoing edge weights must have a finite float32 sum per vertex".

Plan §9.4 prefers composing construction from reusable primitives until
profiling justifies a specialized builder, with checked output sizes, every
narrowing checked, and scratch callers can see. Graph algorithms stay in
metal-graph. metal-arrow already has the checked exclusive scan, stable radix
sort pairs, signed-index take and permutation inversion as raw primitives with
forced-GPU routes.

## Decision

Add seven raw buffer primitives to `ma_runtime.h`. Each follows the raw
primitive contract: CPU and AUTO run natively; GPU is forced and never falls
back; every route gives identical results, statuses and messages; inputs belong
to the context, are validated before any output exists, and carry no validity
unless stated; scratch is charged while the call runs.

Checks run in one global order: output pointer; execution mode; each view in
argument order (structure, validity, width), then its scalar options; options
structs (short → `MA_EINVAL`; version, reserved fields or flags → `MA_ENOTSUP`);
data-independent sizes and widths (`MA_EOVERFLOW`); GPU capability
(`MA_ENOTSUP`); data checks in sequential-scan order (`MA_EINVAL`);
data-dependent limits (`MA_EOVERFLOW`); reservation (`MA_EOOM`). GPU routes
reserve no output and no scratch beyond flag and count words before reading
their check flags, with one exception: the GPU integer segment-sum overflow
check needs the per-block partials, so under a budget that admits the output but
not that scratch it can return `MA_EOOM` where the CPU returns `MA_EOVERFLOW`.

*Exact input-sized outputs*: A GPU route whose exact final output byte sizes and schema/dictionary retention follow strictly from input metadata (`length`, `byte_width`, exact `ArrayData::null_count`, scalar options) may reserve and write outputs inside the check command buffer under three invariants: (1) upper-bound over-allocation and post-trim remain prohibited; (2) on `MA_EOOM` during output reservation, the route executes a minimal check-only pass so `MA_EINVAL`/`MA_EOVERFLOW` precedence over `MA_EOOM` is identical to CPU; (3) the batch waits synchronously before returning, and on any failure drops outputs unpublished with zero change to `owned_bytes`/`reserved_bytes`/`allocation_count`. **Sole observable delta**: `ma_memory_info.peak_bytes` may transiently include the exact output capacity during a failing data-check call when the budget admitted it.

**`ma_cpu_histogram`.** Unsigned 4/8-byte keys give `bins` counts in 4- or
8-byte unsigned storage. A 4-byte count needs keys->length ≤ UINT32_MAX. A key
at or past `bins` is `MA_EINVAL`; `bins = 0` admits only empty keys. Counts are
exact and independent of order. GPU: a check pass, then 32-bit atomic adds into
host-zeroed output (the low word of an 8-byte count), with lanes of a SIMD group
that share a key adding once, so hub vertices do not serialize.

**`ma_cpu_sort_positions`.** Stable source positions of unsigned 4/8-byte keys
by their low `key_bits` bits, ascending or descending (`ma_sort_order`, moved
here from `ma_arrow.h` with its values unchanged), as 4- or 8-byte positions.
Equal keys keep input order in both directions, so descending equals
`std::stable_sort` with `a > b`. Both routes complement each 8-bit digit for a
descending sort.

**`ma_cpu_gather`.** `out[i] = values[indices[i]]` for values of width 1–16 and
unsigned 4/8-byte indices; an index at or past the values length is `MA_EINVAL`.

**`ma_cpu_symmetrize_coo`.** For each input row i in order it emits
(rows[i], columns[i]), then (columns[i], rows[i]) when they differ, each with
id i, so ids are nondecreasing and optional values (width 1–16) are copied to
both entries. Endpoints are checked against `vertices` with one message. After
the data checks the stored count is checked against `max_entries`
(`MA_EOVERFLOW`). The GPU route needs 2·length ≤ UINT32_MAX; its check pass
counts self-loops into one word, so both checks precede its tile scratch.

**`ma_cpu_coo_to_csr`.** Rows and columns (unsigned 4/8 bytes, widths may
differ) and an optional payload (1–16 bytes, moved exactly) become row offsets
(`num_rows + 1` entries, 4 or 8 bytes), columns, payload and optionally the
input row of every slot (`positions`, 4 or 8 bytes; a permutation). Slots group
entries by row ascending and keep input order within a row: exactly a
sequential counting fill, metal-graph's own algorithm. Every row key is checked
against `num_rows` and every column against `num_columns`; the error reported is
the one a sequential scan meets first, row before column within an entry, with
distinct messages. A CSC is the same call with views and counts swapped. There
is no symmetrize option and no entry limit: the input length is the entry count.

- CPU: histogram, prefix sums and `num_rows + 1` sequential cursors.
- GPU: two 32-bit `atomic_min` first-failure words (the row error wins iff its
  row is not after the column error's), a row-count histogram and checked scan
  for the offsets, a stable LSD radix order of the row keys over only the
  significant bits of `num_rows − 1`, then gathers by that order.

**`ma_cpu_segment_boundaries`.** The start of every maximal run of
byte-identical adjacent keys (widths 1–16), then the key count: runs + 1 uint64
entries; empty keys give `[0]`. NaN payloads and signed zeros are distinct. GPU:
neighbour flags counted per tile, scanned, read back before the output is
reserved, then compacted.

**`ma_cpu_segment_reduce`.** Offsets (unsigned 4/8 bytes, nondecreasing, the
last at most the values length, the first possibly above zero) delimit segments
of typed values (`ma_value_type`, width equal to the view's) with optional
validity; nulls are skipped. SUM, MIN and MAX:

- Results: SUM of signed values is int64, of unsigned uint64, of float32
  float32, of float64 float64; MIN and MAX keep the value type.
- MIN/MAX of a segment without valid values is null; otherwise fewer than
  `min_count` valid values is null. SUM with `min_count = 0` over no valid
  values is zero (+0.0). Null rows have zero payload; validity is NULL when no
  row is null.
- Integer SUM returns `MA_EOVERFLOW`, publishing nothing, iff the exact sum of
  some non-null segment lies outside the result type; a null segment publishes
  no sum. Both routes accumulate exactly (128 bits) and check once, so
  [INT64_MAX, 1, −1] succeeds.
- Float SUM follows one positional tree. Each segment splits into blocks of 64
  positions counted from its first offset. A block's partial is −0.0 plus its
  valid values, left to right; a block without valid values yields −0.0 and
  keeps its place. Partials combine level by level, node j = node 2j + node
  2j+1, and an odd last node is carried up. A NaN result is written as the
  canonical quiet NaN. Without overflow, underflow or flushing,
  |err| ≤ γ_k·Σ|x| with k = 63 + ⌈log2 ⌈n/64⌉⌉, γ_k = ku/(1−ku) and u = 2^−24
  (float32) or 2^−53 (float64). Tests check this bound against an exact
  rational reference, independently of the tree, with every case the S0 freeze
  lists for float32 segmented reductions (cancellation, subnormal results,
  minimum-normal boundaries, distant magnitudes, overflow, NaN and infinities,
  signed zeros, position changes, repeat determinism).
- Float MIN/MAX return `MA_ENOTSUP` on every route.
- GPU: integer reductions only. Float64 has no Metal type, and float32 SUM
  returns `MA_ENOTSUP` until a probe recorded on the M4 Max and the M1 Ultra
  shows subnormal operands and results survive under `-fno-fast-math
  -ffp-contract=off` (closure rule I11: not inferred from compiler flags). The
  integer route runs one thread per 64-block and one dispatch per tree level, so
  a hub segment never serializes on one thread.

### Composition of `Graph::build`

Inputs: uint32 `src`, `dst` of E rows, an optional float32 `w`, V, and
`directed`; one execution mode for every call.

- A0 (adapter, O(1)): V and E limits with metal-graph's messages.
- A1 (adapter, host O(E)): weights finite and ≥ 0. When one is not, the
  endpoints of the edges up to the first bad weight are checked too, so the
  kind of the first failing edge is reported, as metal-graph does in one chunk.
  In S2 the endpoint factorization or range check and the float64→float32 cast
  precede it, as in metal-graph's Python layer.

1. Stored list. Undirected: `S = symmetrize_coo(src, dst, w, V, 2^31−1, ids 4)`;
   `S.ids` is `edges_orig_id`. Directed: S is the input; `edges_orig_id` is the
   identity.
2. `deg = histogram(S.rows, V, counts 4)`.
3. `user_of_canon = sort_positions(deg, 32, DESCENDING, positions 4)`.
4. `canon_of_user = invert_permutation(user_of_canon)`.
5. `edges_src_canon = gather(canon_of_user, S.rows)`,
   `edges_dst_canon = gather(canon_of_user, S.columns)`.
6. `OUT = coo_to_csr(src_c, dst_c, S.values, {V, V, offsets 4, positions 4})`;
   `edge_orig` is `OUT.positions` (directed) or `gather(S.ids, OUT.positions)`.
   A2 (adapter, host): every weighted OUT row's sequential float32 sum must be
   finite, with metal-graph's message. Rows whose exact sum times
   (1 + 2^−24)^degree stays below FLT_MAX cannot overflow; the others are summed
   exactly in slot order. `segment_reduce` cannot serve here: its tree differs
   from the sequential sum near FLT_MAX.
7. Directed: `IN = coo_to_csr(dst_c, src_c, S.values, {V, V, 4, none})`.
   Undirected: IN is OUT.

Each `MA_EINVAL` has one meaning per step (a bad endpoint), and each
`MA_EOVERFLOW` from step 1 the stored-count limit, so the adapter maps them to
metal-graph's messages. Out-weight sums, the dangling list, worklists, tiles,
the A0–A2 checks, the weight cast and external-ID factorization stay outside
the primitives; out-weight sums must never use `segment_reduce`, whose tree
differs from metal-graph's sequential sum for rows longer than 64 entries.

### Verification against metal-graph

An out-of-tree oracle links metal-graph's static `mgcore`, built from the
metal-graph checkout, and runs `Graph::build` with `MG_FORCE_CPU=1`. metal-arrow
never depends on metal-graph; without the oracle the comparison reports
unavailable, never passed. The oracle records the metal-graph commit and the
SHA-256 of `build.cpp`, `graph.hpp` and `mg_common.hpp`.

Compared over logical lengths: V, E_input, `stored_edges()`, both
permutations, `edges_src_canon`, `edges_dst_canon`, `edges_orig_id`, OUT
`row_offsets`, `col_indices`, `weights` and `edge_orig`, and a directed graph's
IN `row_offsets`, `col_indices` and `weights`. Every case runs on the CPU route
and on forced GPU, which must agree byte for byte. Rejections compare messages,
including mixed endpoint and weight failures wherever metal-graph's answer does
not depend on its chunking.

## Consequences

- Construction stays reusable: histograms and segment reductions serve pandas
  group sizes and spatial indexes; gather and `sort_positions` take 4-byte
  indices and positions, so graph ids stay uint32 without a narrowing step.
- The composition costs several passes and holds the symmetrized list, the
  positions and radix scratch where metal-graph's fill needs one pass; peak and
  time are measured against `Graph::build` before any specialized builder.
- The names join the pending `ma_cpu_` rename (`gpu-execution.md`).
- The adapter's host weight scan is host work in any forced-GPU claim.
- Deferred: transpose from a CSR without its COO, scatter, run lengths,
  segmented count and mean, float min/max, float64 and float32-sum GPU
  reductions, capability advertisement, a no-data scratch query, a checked
  narrowing primitive, and the Arrow edge adapter (S2: drop all-valid bitmaps,
  coalesce chunked edges with accounting, reject float ids, narrow int64
  factorization codes).
