# ADR 0009: route composition and command-buffer fusion

Status: proposed, 2026-11-04. The composition seam is stage X0 work; the
command-buffer reductions are stage X2 work. When accepted, this ADR amends the
scratch clause of the check order in
[ADR 0006](0006-segments-and-csr-construction.md).

## Context

Every GPU route is a chain of synchronous command buffers.
[ADR 0003](0003-synchronous-gpu-routes.md) made each batch one serial compute
encoder, committed and waited before the host reads results. It accepted a
second command buffer and a host synchronization per call as the price of
checking inputs before allocating outputs.
[ADR 0005](0005-chunk-tables-and-host-planned-outputs.md) plans outputs on the
host exactly as the CPU builder does, so a route waits wherever the host must
read a GPU result. For nonempty inputs the routes use these command buffers
today (line references are to commit abbea92):

| Route | Command buffers | Code |
|---|---|---|
| take | 2: index checks and null counts; gathers | `src/runtime/gpu_columns.cpp:363-400`, `materialize` (`:300-307`) |
| combine | 2: null counts; gathers | `src/runtime/gpu_columns.cpp:517-530`, `materialize` |
| filter | 3: flags and scan; compaction and null counts; gathers | `src/runtime/gpu_columns.cpp:458-469`, `:476-499`, `materialize` |
| sort_indices | per key, 1 to encode, then per radix key up to 2 (gather and digit histograms; digit passes); 1 more when no key reorders anything | `src/runtime/gpu_columns.cpp:611-614`, `:640-646`; `src/runtime/gpu_primitives.cpp:274-288`, `:315-341` |
| coo_to_csr | 4: data checks; digit histogram; digit passes; row counts, scan and gathers | `src/runtime/gpu_construction.cpp:283-298`, `:72-78`, `:112-138`, `:326-347` |
| segment_reduce | 4: order check; block counts and scan; partials, tree levels and overflow check; write | `src/runtime/gpu_construction.cpp:421-427`, `:443-453`, `:466-491`, `:501-516` |
| symmetrize_coo | 3: endpoint check; tile counts and scan; emit | `src/runtime/gpu_construction.cpp:224-232`, `:237-250`, `:254-270` |

Not every wait serves a decision the host must make. Combine's GPU null counts
repeat `ArrayData::null_count`, which is exact. Digit histograms do not depend
on row order, so sort_indices could count every key's digits in the batch that
encodes them. coo_to_csr sizes its outputs from input lengths
(`src/runtime/gpu_construction.cpp:323-325`); only its status and its digit
passes depend on the data.

Each command buffer costs host time. The plan's hard-constraints table states
these costs from repo records of 20 warm repetitions:

- M4 Max: 0.10 ms per call, plus 0.15 ms per command buffer (0.07-0.30 ms),
  plus at most 5 µs per dispatch;
- M1 Ultra: 0.15 ms per call, plus 0.25 ms per command buffer at up to 1M rows,
  rising to 0.55 ms at 16M rows and more.

No checked-in report states these per-command-buffer figures directly. The table
notes that command-buffer counts matter most below about 4M rows. The recorded
column routes show the same pattern. At 1M rows PyArrow's combine of a
dictionary column took 0.09 ms against 0.80 ms for the two-command-buffer GPU
route, while at 16M and 64M rows GPU wall time was within 0.1-3.1 ms of busy
time ([GPU column routes](../s1/gpu-columns.md#measurements)).

The relational families compose routes from existing passes: predicates feed
selection, factorization feeds group reduction and joins. They need the chunk
tables, the output planner and the sort encoder, which are file-local in
`src/runtime/gpu_columns.cpp` (anonymous namespaces at lines 17-334 and 540-619),
and `outputs<N>`, the scan helpers and `radix_order`, which are file-local in
`src/runtime/gpu_construction.cpp` (lines 19-149).

## Decision

**One host wait per data-dependent allocation boundary.** A route waits only
where the host must read a GPU result to decide the status, to size an output or
to size data-dependent scratch. Every other pass joins a neighbouring command
buffer.

**Outputs only after the wait that sizes them.** Outputs are reserved after that
wait, in the CPU builder's order, so admission failures surface as on the CPU.
Nothing is published on failure.

**Scratch before a wait is bounded by input sizes.** A route may reserve scratch
before it reads its check results only when the scratch size follows from input
lengths and options, never from data values. Each route documents that scratch
in its header comment, together with its consequence: under a budget that admits
the outputs but not the scratch, the GPU route returns `MA_EOOM` where the CPU
route returns a data error. `include/ma_runtime.h:327-329` already states this
for `segment_reduce`. This replaces ADR 0006's rule that a GPU route reserves no
scratch beyond flag and count words before reading its check flags.

**Internal callers may skip checks on data they produced.** A composition that
feeds one pass's output to another, such as sort positions into a gather,
scanned offsets into an emit or factorization codes into a reducer, may call
internal entry points that skip the checks the producer already guarantees. The
segment kernels' internal entry that skips the order check (S-A4) is the first
planned case. These entry points are not exported in the C ABI. An assertion
mode, `MA_ASSERT_INTERNAL=1`, runs the skipped checks and reports a violation as
`MA_EBACKEND`, as internal invariant failures already do
(`src/runtime/gpu_primitives.cpp:289`, `src/runtime/gpu_construction.cpp:249`).
X0's `_validated` ctest variants set it, the route harness
(`tests/native/route_harness.hpp`) reads it, and debug runs can set it too. No
X0 route skips a check, so the core gains its reader of the variable with the
first route that does.

**Speculative output reservation stays rejected.** No route reserves outputs at
an upper bound before the count is known and trims them afterwards. That would
change which failure surfaces first under a budget and the peak a call charges
(ADR 0003, ADR 0005). Speculative outputs remain a conditional join lever
(COND-J) that needs its own amendment of ADR 0005.

**The composition seam lands in X0 as a pure refactor.**
`src/runtime/gpu_internal.hpp` declares the chunk tables (`make_table`, `Table`,
`Node`), the `Out`/`Segment` planner (`count`, `plan`, `reserve_and_allocate`,
`fill`, `build`, `materialize`), `encode()`, the scan helpers, `outputs<N>` and
`radix_order`; their definitions stay in the route files, out of the anonymous
namespaces. The LSD radix sort splits into phases that encode into a batch the
caller owns: `encode_global_histograms` (every digit's histogram and the
key-bits check), `radix_pass_digits` (the digits worth a pass, read from the
histogram once) and `encode_radix_passes` (counts, scan and stable scatter per
pass, with the ping-pong buffers in `RadixBuffers`). `sort_pairs`,
`sort_positions` and `radix_order` now share them instead of three copies of
the pass loop. A matching CPU seam, `src/column/selection_internal.hpp`,
exposes the selection walk, the chunk directory and the gather planner. X0
changes no result, status, message, allocation order or command-buffer count.
abbea92 and X0 commit the same number of command buffers on every route,
measured on both libraries, and the native tests now pin today's counts:
`construction_test` (with `expect_command_buffers(n)`), `gpu_test` for the raw
primitives and `gpu_columns_test` for the column routes.

**Command-buffer reductions are X2 work.** Filter's reduction belongs to
selection v2 in the filter lane:

| Route | Today | Target | Stage | Remaining waits |
|---|---|---|---|---|
| combine | 2 | 1 | X2 | none: the host plans from the exact `ArrayData::null_count`, which a permanent invariant check guards |
| sort_indices | 1 per key plus up to 2 per radix key | 2 | X2 | one, after every key is encoded and every digit counted; a per-key fallback is mandatory when the fused reservation returns `MA_EOOM` |
| coo_to_csr | 4 | 2 | X2 | one, after the data checks |
| segment_reduce | 4 | 3 | X2 | one after the block counts, which size the per-block scratch, and one after the overflow check |
| symmetrize_coo | 3 | 2 | X2 | one, after the endpoint check and the tile counts |
| filter | 3 | 2 | F2b, selection v2 | one, after the selected rows are counted |

Each reduction keeps the CPU route's bytes, statuses and messages. Its tests
assert the new count with `expect_command_buffers(n)` from the route harness.

## Consequences

- Every removed command buffer saves its submission cost (above) at every input
  size. The saving matters most at small sizes, where fixed costs dominate.
- Tight budgets can surface `MA_EOOM` earlier on the GPU route. Fusing
  symmetrize_coo to two command buffers reverses a fix from the ADR 0006 review,
  which made the GPU route check endpoints and the entry limit from two words
  before any tile scratch exists ([PROGRESS](../PROGRESS.md), 2026-10-22). Under
  this ADR that order becomes a documented deviation instead. Budget sweeps in
  the route harness test every documented deviation.
- Fused batches hold more scratch at once. sort_indices keeps every key's
  records and histograms until its passes run, which is why its per-key fallback
  is mandatory.
- Internal skip paths add a second path through each composed route. The
  assertion mode and the mutation pass, whose listed mutant classes include
  removing a skipped check, cover it.
- Execution stays synchronous, so the buffer cache's reuse stays safe
  ([ADR 0004](0004-context-buffer-cache.md)) and the context counters keep their
  meaning.
- `src/runtime/gpu_internal.hpp` becomes a hot shared file. The
  [ownership map](../s1/ownership.md) assigns it to the shared lane.
- ADR 0006's status line should gain an amendment note when this ADR is
  accepted, as ADR 0002's did for ADR 0007.

## Out of scope

- **Metal 4 submission and untracked resources.** They require a measured
  advantage and their own dependency and synchronization tests
  (`docs/implementation-plan-v0.1.md:822`).
- **Asynchronous compute.** Every route still completes before it returns.
  Asynchronous I/O submission is a conditional runtime lever with its own ADR
  (0021).
- **GPU-planned outputs.** Output planning stays on the host (ADR 0005). Moving
  it onto the GPU would change how failures and budgets surface.
- **Device fill and scratch size classes.** These are ADR 0010, also X2.
