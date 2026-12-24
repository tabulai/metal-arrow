# S1 kernel conventions

These rules apply to every Metal kernel in `src/kernels/` and to the host code
that dispatches it. Most of them restate what the current kernels and runtime
already do. The rest are rules the relational-operations plan sets for new
kernels in stages X0 and X4. The runtime contract is in
[GPU execution](gpu-execution.md), [ADR 0003](../adr/0003-synchronous-gpu-routes.md)
and [ADR 0005](../adr/0005-chunk-tables-and-host-planned-outputs.md). Rules for
new C entry points are in [ABI conventions](abi-conventions.md), and the lane
that may change each shared file is in [ownership](ownership.md).

Line references are to commit abbea92, the base of stage X0. X0 moves code out
of `src/runtime/gpu_columns.cpp` into `src/runtime/gpu_internal.hpp`, so names
are the stable reference, not line numbers.

## Where each rule is enforced

| Rule | Enforced by |
|---|---|
| 256-thread threadgroups of 32-lane SIMD groups | pipeline creation, `MA_ENOTSUP` otherwise (`src/runtime/metal_compute.cpp:81-85`) |
| Parameter struct sizes | the `static_assert` list (`src/runtime/metal_compute.cpp:16-22`) |
| Parameters trivially copyable, a multiple of 8 bytes and at most 4 KiB; at most 30 bound buffers | `Batch` guards, added in X0: `static_assert` in the typed `dispatch` (the `batch_params_*` tests build misuses that must fail with each message), `MA_EBACKEND` before encoding in the raw one (`batch_guards`) |
| Static threadgroup memory at most 16 KiB; SIMD width; kernel names | `kernel_inventory` (`tests/native/kernel_inventory_test.cpp`, X0): in a plain run over the built metallib, every function is an `ma_*` kernel whose pipeline has 32-lane SIMD groups, admits 256-thread threadgroups and declares at most 16 KiB of static threadgroup memory. `kernel_inventory_rejects_*` run it over a fixture that breaks the naming and memory rules |
| Every kernel compiles for the GPUs of the M1 to M4 | `tests/s1/test_kernels_for_gpus.py`: offline with `metal-tt`, over the built metallib, for the oldest macOS that the build supports (15.0 by default), for the version of the SDK and for every major version between them from 26 on, such as 26.0 with the SDK of macOS 27. macOS 15 and macOS 26 have different GPU compilers, so covering macOS 26 needs Xcode 26 or later |
| Exact IEEE arithmetic | compile flags (`CMakeLists.txt:48-50`) |
| No out-of-bounds access | `_validated` ctest runs under Metal API and shader validation (`CMakeLists.txt:135-143`) |
| Every logical output byte written | poisoned runs, where unwritten bytes read 0xA5 (`include/ma_runtime.h:24-27`) |
| No `double`, no 64-bit atomics outside the Apple9 library, no float instructions in compare or identity paths | AIR inspection, planned as an F1 exit gate |

## Build

All kernels compile at build time into one metallib. It is embedded in
`libmetalarrow` and loaded on the first GPU route (`CMakeLists.txt:35-72`,
`cmake/EmbedMetallib.cmake`). CPU execution never loads it. Every source
compiles with the same command (`CMakeLists.txt:48-50`):

```sh
xcrun -sdk macosx metal -std=metal3.1 -O2 -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET} \
    -fno-fast-math -ffp-contract=off -Wall -Wextra -c <source> -o <air>
```

The deployment target defaults to 15.0 (`CMakeLists.txt:4-6`). The Metal
compiler defaults to fast math, so `-fno-fast-math -ffp-contract=off` is part of
the exactness contract (ADR 0003). No source overrides these flags.

*Wave 3D `X1` opt-in exception*: Under `MA_JIT=1` or `MA_JIT=auto` (default `MA_JIT=0`),
`src/runtime/gpu_jit.cpp` may asynchronously compile specialized projection kernels via
`MTL::Device::newLibrary` into a bounded in-memory LRU cache (`cap = 256`, `max_pending = 8`).
Every generated shader embeds verbatim build-generated slices of `src/kernels/ma_msl.h`
(`cmake/ExtractMslSlices.cmake`), starts with `#pragma clang fp contract(off)` on line 1,
sets `LanguageVersion3_1` + `MathModeSafe` + `MathFloatingPointFunctionsPrecise`, interpolates
zero user strings (`<= 64 KiB`, constants via `lits[64]` excluded from the structural SHA-256 key),
and enforces the same runtime pipeline invariants (`width == 32`, `maxThreads >= 256`,
`staticTG <= 16 KiB` plain / `32 KiB` validated) before insertion into the cache. See the
Wave 3D amendment in [ADR 0003](../adr/0003-synchronous-gpu-routes.md).

- Sources are listed in `MA_METAL_SOURCES` (`CMakeLists.txt:39-40`). An unlisted
  source is not built.
- Headers are globbed into `MA_METAL_HEADERS` (every `src/kernels/*.h`, with
  `CONFIGURE_DEPENDS`), and every kernel source depends on all of them, so an
  edit to any kernel header recompiles every kernel. At abbea92 the list was
  explicit (`CMakeLists.txt:41`) and an unlisted header did not trigger a
  rebuild.
- New kernels go in a new file per family, not into `columns.metal` or
  `construction.metal`: `predicate.metal`, `select.metal`, `grouping.metal`,
  `join.metal`, `util.metal`, `probe.metal`.
- `src/kernels/ma_kernels.h` is the only host/kernel contract. MSL-only helpers
  live in `src/kernels/ma_msl.h`. X4 adds the tile cursor, `ma_tile_total64`,
  IEEE-on-bits comparators, order keys with both min/max tie modes, lo/hi add64
  lanes, 96- and 128-bit accumulators, a SIMD-leader merge, word-wise bitmap
  shifts, Binary row access and `ma_key_stats` there, each with a self-test
  kernel.
- Kernels that need Apple9-only features (non-returning `ulong` atomic min and
  max) go in a second metallib under `src/kernels/apple9/` (X3), which is never
  loaded on Apple7. The M1 Ultra toolchain compiles those atomics and fails only
  at pipeline creation or dispatch (plan constraints table), so a compile-time
  guard is not enough.

## Threadgroup geometry

Every kernel runs threadgroups of 256 threads: eight SIMD groups of 32 lanes
(`MA_GPU_THREADS`, `MA_GPU_SIMD_WIDTH`, `MA_GPU_SIMD_GROUPS`;
`src/kernels/ma_kernels.h:25-29`). Ballot ranking and every threadgroup layout
depend on this.

- Pipeline creation fails with `MA_ENOTSUP` when the pipeline's SIMD width is
  not 32 or its threadgroup capacity is below 256
  (`src/runtime/metal_compute.cpp:81-85`). A kernel whose register or
  threadgroup-memory use lowers its pipeline's capacity below 256 threads is
  refused the same way.
- `Batch::dispatch` always dispatches `MA_GPU_THREADS` threads per threadgroup
  (`src/runtime/metal_compute.cpp:123`). It submits nothing for zero
  threadgroups (line 118) and refuses more than `UINT32_MAX` threadgroups with
  `MA_ENOTSUP` (line 119).
- Tile sizes follow from the geometry. A scan tile holds 1,024 elements, four
  per thread (`MA_SCAN_TILE`, `src/kernels/ma_kernels.h:31-33`). A radix tile
  holds 4,096 keys, sixteen rounds of one key per thread (`MA_RADIX_TILE`, lines
  35-39).

## Parameters and bindings

**One parameter struct per kernel.** It is declared in `ma_kernels.h`, taken as
`constant MA...Params& p [[buffer(0)]]` and bound with `setBytes` at index 0
(`src/runtime/metal_compute.cpp:121`). The header states the layout rules
(`src/kernels/ma_kernels.h:7-10`):

- Fixed-width fields only (`ma_u64`, `ma_u32`, `ma_address`), 8-byte fields
  first.
- Size a multiple of 8 bytes. An odd number of 4-byte fields ends with a
  `reserved` field, as in `MAScanParams` and `MAHistogramParams`.
- One entry per struct in the `static_assert` at
  `src/runtime/metal_compute.cpp:16-22`, changed together with the struct and
  its kernels.
- Trivially copyable and at most 4 KiB, the `setBytes` limit (plan constraints
  table). X0's `Batch` guards assert this and the multiple of 8.

Reserved fields are zero. They are the only way to extend a struct without
changing its size: X4 turns `MAChunk.reserved` into the Binary data address and
`MASortEncodeParams.reserved` into a flags word, and S-A4 turns
`MASegmentParams.reserved` into flags plus a sum mode. Operations are uniform
parameters (`MASegmentParams.op`, `MASortEncodeParams.transform`), not separate
kernels.

**A binding table per kernel.** The comment above each struct lists, for every
kernel that takes it, the buffer at each index from 1 and what it holds; take is
an example (`src/kernels/ma_kernels.h:60-63`). Each `.metal` file's header
points there. Metal allows 31 buffer bindings (plan constraints table) and
index 0 holds the parameters, so a kernel binds at most 30 buffers. X0's `Batch`
guards return `MA_EBACKEND` above 30. An absent optional buffer is bound to a
stand-in the kernel never reads, usually the flag word
(`src/runtime/gpu_primitives.cpp:74`).

**Offsets travel in the parameters.** Buffers bind at their resource start:
`Binding` carries no offset (`src/runtime/metal_compute.hpp:13-17`,
`src/runtime/metal_compute.cpp:122`). Element and bit offsets go in the
parameters (`element_offset`, `bit_offset`; `src/runtime/gpu_primitives.cpp:24-32`),
so binding offsets never need Metal alignment. An offset that is not a whole
number of elements returns `MA_ENOTSUP`. A buffer the route allocates must start
its resource, which `bind_new` checks (`src/runtime/gpu_primitives.cpp:37-40`).

**Chunk tables.** Kernels read chunked columns through `MAChunk` entries
(`src/kernels/ma_kernels.h:186-198`) that hold GPU addresses: `gpuAddress()`
plus the view's offset (`src/runtime/metal_compute.cpp:92-95`). Every buffer
reached through an address is declared to the batch with `Batch::use`
(`src/runtime/metal_compute.cpp:126-131`), which makes it resident and lets
shader validation check the access. Without the declaration results are wrong,
and a mutation test checks this ([GPU column routes](gpu-columns.md)). At
abbea92 `use()` declares read access only. X0's `Batch` guards give it a usage
argument and declare each resource once; a buffer that a kernel writes through
an address is declared with `MTL::ResourceUsageWrite`.

## Variants and naming

Kernel names start with `ma_` and name the family and the step:
`ma_take_check`, `ma_scan_u64_reduce`, `ma_segment_partial_o4_i8`. A type or
width variant is a template instantiated through a macro, one kernel per
variant. The host builds the name with `kernel(stem, width)`
(`src/runtime/gpu_support.hpp:15`). New kernels reuse these suffixes with the
same meaning:

| Suffix | Meaning | Example |
|---|---|---|
| `_w1` to `_w32` | value width in bytes | `ma_gather_w8`, `ma_sort_encode_w32` |
| `_k4`, `_k8` and `_v1` to `_v16` | radix key width and payload width | `ma_radix_scatter_k8_v4` |
| `_i4`, `_i8`, `_o4`, `_o8`, `_e4`, `_e8`, `_d4`, `_d8`, `_r4_c8` | width of unsigned indices, offsets, endpoints, ids, rows and columns | `ma_gather_i8_w2`, `ma_csr_check_r4_c8` |
| `_i4`, `_i8`, `_u4`, `_u8` after an offset suffix | signed or unsigned value type (`type_suffix`, `src/runtime/gpu_construction.cpp:392-401`) | `ma_segment_partial_o8_u4` |
| `_c`, `_C`, `_s`, `_S`, `_i`, `_I`, `_l`, `_L` | Arrow format character of an index type | `ma_column_take_check_l` |

No kernel uses function constants today. A function constant is added only after
a measurement shows that a uniform branch costs that kernel more than 10%, and
the measurement is recorded with the change.

## Threadgroup memory

Kernels use static threadgroup arrays only, sized by compile-time constants. The
limit is 16 KiB per kernel, half the 32 KiB device limit (plan constraints
table), because Metal shader validation, under which every `_validated` test
runs, doubles static allocations. Measured during X0 on the M4 Max (macOS
26.6.2, Metal compiler 32023.883): with `MTL_SHADER_VALIDATION=1`, every one of
the 57 kernels that declares static threadgroup memory reports exactly twice its
plain `staticThreadgroupMemoryLength` (`ma_radix_scatter_*` 9,216 bytes plain,
18,432 validated). A pipeline therefore cannot check the limit at creation: under
validation it would refuse kernels that are within it. X0's kernel inventory
test enforces the limit in a plain run instead.

The largest allocations today are in the radix sort. `ma_radix_scatter_*` uses
9 KiB: `running[256]` and `group_counts[8 * 256]` in 4-byte words
(`src/kernels/radix.metal:125-126`). `ma_radix_global_*` uses 8 KiB
(`src/kernels/radix.metal:46`).

## Arithmetic and atomics

- **No fp64.** MSL has no `double` (plan constraints table). Float64 data moves
  and compares as bits; float64 arithmetic stays on the CPU.
- **64-bit values cross SIMD lanes as two 32-bit halves.** The `simd_*`
  functions reject 64-bit types (plan constraints table), so `ma_shuffle_up`
  splits them (`src/kernels/ma_msl.h:8-14`). Wide sums carry a count of carries
  (`MAWide`, `src/kernels/ma_msl.h:16-25`) or use 128-bit two's-complement
  pairs (`ma_add128`, `src/kernels/construction.metal:329-334`).
- **Join the halves of a threadgroup atomic pair as a vector:**
  `as_type<ulong>(uint2(lo, hi))`. When each load is widened and shifted
  instead, the GPU compiler of macOS 26 can refuse the kernel for the M1 and M2,
  and the route then fails with `MA_EBACKEND`, which `AUTO` does not answer with
  the CPU route. The M3 and M4 and macOS 15 accept both forms
  (`ma_code_sum_tile_rep`, `src/kernels/relational_group.metal`).
- **No required 64-bit atomics.** Apple7 (M1 Ultra) has none. Apple9 (M4 Max)
  has only non-returning `atomic_min` and `atomic_max` on `device atomic_ulong`
  (plan constraints table). Use 32-bit atomics, with a carry into a high word
  where a count can exceed 32 bits, or sort and segment structures. A `ulong`
  min/max path is an Apple9 fast path in the Apple9 library, with a fallback
  that produces the same bytes.
- **Float sums never use atomics.** `atomic_float` adds are order-dependent
  (plan constraints table).
- **Compare and identity paths run no float instruction.** Floats are compared
  and grouped through order-preserving transforms of their bits (`ma_normalize`,
  `src/kernels/columns.metal:199-212`), so flush-to-zero cannot change a result.
  Float32 arithmetic routes return `MA_ENOTSUP` until the X3 device probe has
  records for both hosts (ADR 0006, rule I11).
- **No 64-bit division or modulo in hot loops.** Both are slow on these GPUs
  (plan constraints table); buckets come from a multiply-high, never from a
  modulo.

## Synchronization and forward progress

- **No threadgroup waits for another.** Neither reference GPU family (Apple7,
  Apple9) guarantees forward progress between threadgroups (plan constraints
  table). So there is no decoupled look-back, no spin wait and no polling of a
  flag that another threadgroup sets. Multi-pass algorithms reduce tiles, scan
  the tile results in one threadgroup, then apply
  (`src/kernels/scan.metal:1-6`).
- **Order between passes comes from the encoder.** Dispatches in one batch run
  in order and see earlier writes, because each batch has one serial compute
  encoder (`src/runtime/metal_compute.hpp:2-5`). The host reads results only
  after it has waited for the batch. The decoders of Parquet pages are an
  exception to the serial encoder ([GPU execution](gpu-execution.md)).
- **All threads stay alive through barriers.** A helper that contains a
  `threadgroup_barrier` must be called by every thread of the threadgroup
  (`ma_block_sum`, `src/kernels/columns.metal:24-36`; `ma_tile_total` and
  `ma_tile_exclusive`, `src/kernels/construction.metal:12-34`). A thread past
  the last row contributes zero instead of returning (`ma_take_check`,
  `src/kernels/take.metal:18-50`). A loop that contains barriers keeps inactive
  threads in the loop with an `active` flag (`ma_radix_scatter`,
  `src/kernels/radix.metal:84-117`). SIMD scans and ballots need every lane of
  the group for the same reason (`src/kernels/ma_msl.h:26-40`).

## Checks and first-failure words

Data checks run on the GPU before any output exists. The host reads their result
after the batch completes and only then reserves outputs (ADR 0003, ADR 0005).
Every GPU route has fewer than 2^32 rows (`require_gpu`,
`src/runtime/gpu_primitives.cpp:18-23`), so a row index fits 32 bits and
`UINT32_MAX` never names a row.

- **One first-failure word per check kind.** When a route can fail in more than
  one way, each kind gets a 32-bit word. The host sets it to `UINT32_MAX`
  (`src/runtime/gpu_columns.cpp:351-352`), and kernels lower it with
  `atomic_fetch_min_explicit(..., memory_order_relaxed)`
  (`src/kernels/columns.metal:50-55`). The host reports the kind whose word
  holds the smallest row: the failure a sequential scan meets first. Where one
  row can fail two ways, the route breaks the tie in sequential order, for
  example row key before column in `coo_to_csr`
  (`src/kernels/construction.metal:233-243`,
  `src/runtime/gpu_construction.cpp:294-297`).
- **Kinds.** Today's kinds are `MA_FIRST_NULL`, `MA_FIRST_NEGATIVE` and
  `MA_FIRST_OUTSIDE` (`src/kernels/ma_kernels.h:200-204`). The plan's list for
  new routes is NULL, NEGATIVE, OUTSIDE, OVERFLOW, INVALID_UTF8, KEY_RANGE and
  ORDER.
- **Flag bits** (`MA_GPU_ERROR_*`, `src/kernels/ma_kernels.h:41-46`), set with
  `atomic_fetch_or`, serve checks that have one kind or whose order cannot
  matter.
- **Rechecks** settle precedence when a flag cannot carry a row. Inversion
  reruns the repeat check over the rows before the first out-of-range row
  (`src/runtime/gpu_columns.cpp:688-697`).
- Error words are single addresses, but only failing rows touch them.

## Outputs

- **Every logical byte is written.** Outputs and fully overwritten scratch are
  allocated `Fill::unfilled` (`include/ma/detail/storage.hpp:14-17`,
  `src/runtime/gpu_columns.cpp:237-243`). Poisoned runs fill those bytes with
  0xA5, so a skipped byte fails the comparison with the CPU route. Accumulators
  that atomics add into start zeroed (`Fill::zero`,
  `src/runtime/gpu_construction.cpp:164`).
- **Null slots are zero.** Gathers write `T(0)` for a null index or a null
  source row (`src/kernels/columns.metal:94-106`, `src/kernels/take.metal:52-62`).
- **Bitmaps use destination-word ownership.** One thread builds one 32-bit
  output word, so no two threads write the same word and no atomics are needed
  (`ma_gather_bits`, `src/kernels/columns.metal:135-152`; `ma_take_validity`,
  `src/kernels/take.metal:77-95`; `ma_segment_validity`,
  `src/kernels/construction.metal:467-478`). Bits past the last row stay zero,
  inside the allocation's padding.
- **Empty inputs submit no work** (`src/runtime/gpu_primitives.cpp:52-57`).
- **Counters.** A route that succeeds records one completed GPU operation with
  `record_gpu(context, 1, 0, 0, 0)`. `commit_and_wait` records command buffers,
  dispatches and GPU time (`src/runtime/metal_compute.cpp:132-142`), so tests
  can assert which route ran. Since X0 it also adds the host time from commit
  until the wait returns to `host_wait_ns`, and storage adds the bytes it
  zero-fills to `host_fill_bytes` (`ma_execution_info`). Poisoning is not
  counted, so a route that zero-fills scratch the GPU overwrites anyway shows
  up there.

## Counting and compaction

Data-dependent outputs follow count, scan, emit. A first pass counts per tile,
the checked uint64 scan turns tile totals into offsets, the host reads the total
and reserves, and an emit pass recomputes each row's place in its tile
(`src/kernels/construction.metal:5-8`).

`ma_tile_total` sums each SIMD group in 32 bits, with `simd_sum` into a
`threadgroup uint` array, and only the sum over the eight groups in 64 bits
(`src/kernels/construction.metal:14-24`). `ma_tile_exclusive` is 32-bit
throughout (lines 27-34). Counts that can exceed 2^32 within one SIMD group,
such as join matches per row, need the 64-bit `ma_tile_total64` that X4 adds.

## Rules for new kernels

These come from the plan's kernel verdicts and apply from X0 on, in addition to
the rules above:

- **4,096-row tiles with one chunk lookup per tile.** Today every thread finds
  its row's chunk by binary search (`ma_find`, `src/kernels/columns.metal:11-20`),
  a `log2(chunks)` search per row (ADR 0005). New kernels process 4,096-row
  tiles (`MA_RADIX_TILE`, 16 rows per thread) and walk the chunk table with the
  X4 tile cursor.
- **At least 8-16 rows per thread**, and at least 16 bytes per thread in
  bandwidth-bound kernels (plan constraints table). The plan bases the row rule
  on a thread-dispatch rate measured during planning; no repo record holds that
  measurement yet.
- **No hot single-address atomics.** Merge equal keys within a SIMD group before
  the device atomic (`ma_histogram_count`, `src/kernels/construction.metal:51-63`),
  or count in threadgroup memory and merge once per threadgroup over a capped
  grid (`ma_radix_global`, `src/kernels/radix.metal:12-40`; `histogram_groups`,
  `src/runtime/gpu_support.hpp:10-12`).
- **64-bit tile totals** for any count that can exceed 2^32 per SIMD group (see
  [counting and compaction](#counting-and-compaction)).
- **All threads alive through barriers** (see
  [synchronization](#synchronization-and-forward-progress)).
- **Hot tables sized for the cache.** The plan's guideline is at most 8 MiB for
  a table that atomics update and 12 MiB for one that is gathered from, on
  Apple9, and 2 MiB on Apple7 until X1 measures it (plan constraints table).
  Larger tables still work at DRAM rates; each route states its own admission
  cap.

## Adding a kernel

1. **Contract and CPU reference first.** No kernel starts before its contract
   and its CPU oracle land (the freeze rule). The CPU route defines the bytes,
   statuses and messages the GPU route must reproduce.
2. **Parameters.** Add the struct and its binding table to `ma_kernels.h`, in
   the family's own section, by the rules above.
3. **Size check.** Add the struct to the `static_assert` in
   `src/runtime/metal_compute.cpp:16-22`.
4. **Kernel.** Write it in the family's `.metal` file. List a new file in
   `MA_METAL_SOURCES`. Name variants with the suffixes above.
5. **Host route.** In `src/runtime/gpu_<family>.cpp`: call `require_gpu`; put
   element and bit offsets in the parameters; run the checks, wait, reserve,
   fill; declare every chunk-table buffer with `use()`; record the operation.
   Declare the route in `include/ma/detail/gpu.hpp` and add its `MA_ENOTSUP`
   stub to `src/runtime/metal_disabled.cpp` (see
   [ABI conventions](abi-conventions.md#gpu-stubs)).
6. **Differential test.** Build it on `tests/native/route_harness.hpp`, which
   uses only the public C ABI:
   - `both(context, run)` runs the CPU route, then forced GPU in a poisoned
     context, and compares status, message and output bytes; the CPU route must
     leave every GPU counter alone, and nothing may leak.
   - `gpu_rejects(context, run, status, message)` covers refusals that happen
     before any GPU work, allocation or cache reuse.
   - `expect_command_buffers(n)` is a scope in which every successful forced-GPU
     route commits exactly `n` command buffers.
   - `budget_sweep(setup, extras)` reruns the route in fresh contexts at a range
     of memory limits: identical outcomes, or `MA_EOOM` that publishes and leaks
     nothing, admitted monotonically.
   - `steady_state` and `jittered_steady_state` repeat the GPU route warm, and
     under buffer-cache churn with a small cache limit, so storage is reused,
     missed and evicted.
   - `internal_assertions()` reports `MA_ASSERT_INTERNAL=1` (ADR 0009).

   `tests/native/construction_test.cpp` is the worked example. Add a Python test
   against PyArrow 20, or against the consumer's oracle where it differs.
7. **Validated run.** Register the test so that it also runs poisoned, on Metal
   storage and validated (`CMakeLists.txt:116-143`). X0's
   `ma_add_gpu_test(<name> <target> PLAIN POISONED METAL VALIDATED ...)`
   registers `<name>`, `<name>_poisoned`, `<name>_shared_storage` and
   `<name>_validated`. The validated variant runs under Metal API and shader
   validation with `MA_ASSERT_INTERNAL=1`. Shader validation only logs a bad
   access and lets the command buffer complete, so the test fails on any report.
8. **Mutation pass.** Add the family's mutants to a suite and run
   `python3 tests/mutation/run.py --suite tests/mutation/<suite>.json`
   ([mutations](mutations.md)). Kernel mutants rebuild the metallib from source.
   Each survivor is either fixed by a new test or argued as equivalent in the
   suite.
