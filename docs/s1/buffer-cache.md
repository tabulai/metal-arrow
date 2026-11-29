# S1 buffer cache: reusing Metal storage

The eighth S1 increment stops GPU routes from paying for fresh allocations on
every call. Each Metal-storage context keeps a cache of idle buffers and reuses
them for later allocations of the same capacity. Producers that overwrite every
byte also stop zero-filling their outputs. The decision record is
[ADR 0004](../adr/0004-context-buffer-cache.md); the API is in
[`ma_runtime.h`](../../include/ma_runtime.h) and the implementation in
`src/runtime/storage.cpp`.

## Why

The [first GPU measurements](../../bench/results/s1-gpu/m4/gpu-primitives.md) put
wall time at 2-6.5x the GPU busy time. Fresh Metal storage zero-fills at about
29 GB/s because every page faults in, against about 270 GB/s for reused CPU
heap memory. Each GiB of new outputs and scratch then costs 48-58 ms of host
time per call.

## Cache contract

- **What is cached.** Owned Metal storage, when its last reference goes away:
  the buffer handle, slices and exports. Live storage is never cached, and
  borrowed or CPU storage never is.
- **Two-tier reuse.**
  - **Tier 1 (`256 KiB` `ArenaSlab` scratch suballocator).** Internal GPU scratch
    allocations up to `32 KiB` (padded + `256`-byte aligned, `logical <= 32,704`
    bytes) suballocate 256B-aligned slices from persistent `256 KiB` shared
    `MTLBuffer` arena slabs (`allocate_scratch` / `gpu::scratch`) when the
    context has at least `256 KiB` of cache limit and `4 MiB` of budget headroom;
    tight budgets transparently fall back to regular page-rounded allocation. An
    active slab charges `256 KiB` to `owned_bytes`; once its last slice releases,
    it transitions to `cached_bytes` inside the same LRU eviction list as
    whole-buffer entries.
  - **Tier 2 (exact capacity + bounded `<= 1.5x` over-fit for `>= 1 MiB`).**
    Page-rounded `allocate_reserved` calls check exact `equal_range(capacity)`
    first (most recently cached buffer, under a new allocation ID). When no
    exact match exists and `capacity >= 1 MiB`, `allocate_reserved` falls back
    to `lower_bound(capacity)` bounded at `<= 1.5x` (`capacity + (capacity >> 1)`),
    picking the most recently cached buffer at that matched physical capacity.
    `owned_capacity()` continues to report deterministic `logical_capacity` for
    Arrow export accounting, while `owned_bytes` and `cached_bytes` charge the
    physical `MTLBuffer` capacity. Allocations below `1 MiB` remain exact-match
    only.
- **Contents.** Reused storage reads like new storage (below).
- **Large paged-out buffers.** Before initializing an exclusively checked-out
  owned buffer of at least 256 MiB, the Metal backend samples eight interior VM
  pages. It discards the old contents only when at least two samples explicitly
  report `PAGED_OUT` and every sample has a recognized, successful disposition.
  A missing `PRESENT` flag alone, contradictory flags, an unfamiliar disposition
  or a failed query keeps ordinary reuse. Smaller buffers are not sampled.
  Discard and restoration to nonvolatile storage happen outside the cache lock,
  inside the allocation call, before any host initialization or GPU access.
- **Accounting.** Cached bytes stay charged to the context, as `cached_bytes`
  inside `total_bytes`; `owned_bytes` and `allocation_count` cover live
  storage only.
- **Automatic limit.** Starts at a quarter of
  `memory_limit_bytes - external_reservation_bytes`. After each successful
  owned allocation, it grows to the observed physical footprint of live and
  cached owned storage, up to half that available budget. Counting idle scratch
  from earlier phases lets a recurring operation retain its complete working
  set. Borrowed storage and pending reservations do not grow the limit; a
  reservation can temporarily count cached bytes a second time. Varying shapes
  can grow retention toward the half-budget ceiling even when their simultaneous
  live footprint is smaller.
- **Explicit limit.** `ma_context_cache_limit` reads the current limit.
  `ma_context_set_cache_limit` fixes a caller-selected limit and disables
  automatic growth for that context. Shrinking evicts, and 0 disables caching.
  Explicit limits are not capped by the automatic ceiling; the context's hard
  memory budget still applies to every admission.
- **Eviction.** Least recently cached first: when an admission needs room
  (before `MA_EOOM`), when the cache would exceed its limit, and when Metal
  refuses an allocation (then one retry). `ma_context_trim` frees everything
  cached without changing the limit or re-enabling automatic growth. Releasing
  the last context handle frees the cache; buffers that
  outlive their context free their storage directly.
- **In-flight `MTLSharedEvent` safety.** Asynchronous GPU batches record their
  `MTLSharedEvent` ticket on every touched owned `MTLBuffer` and `ArenaSlab`.
  Reusing an in-flight buffer with a device fill chains `encodeWait` on the GPU
  before the blit encoder runs; reusing it for a host fill or mutating it on the
  CPU waits on that event first. Exported `MA_BUFFER_METAL` descriptors surface
  incomplete producers via `completion_event` / `completion_value` (omitting
  `MA_BUFFER_PRODUCER_COMPLETE`), and `ma_buffer_import` preserves that event
  across contexts.
- **CPU storage** never caches: the limit is 0 and a nonzero limit returns
  `MA_ENOTSUP`. Reused heap memory is already cheap there.

Admission precedes reuse, so under budget pressure a reservation may evict the
very buffer it would have reused.

## Initial contents, GPU device fills and poisoning

New storage has a fill policy. Padding from the logical end to the capacity is
zero either way, so the Arrow padding guarantee holds for reused storage too:

- **`zero`**, the default for host allocations (`ma_buffer_zeros`), zeroes the
  whole capacity on the CPU (`host_fill_bytes`).
- **`unfilled`** is reserved for host producers that write every logical byte
  (CPU primitives, `ma_buffer_copy_from_host`, CPU chunk tables), zeroing only
  trailing padding on the CPU.
- **`device_zero`** and **`device_unfilled`** are used by GPU routes for
  accumulators, scratch and GPU outputs. Instead of faulting or zeroing unified
  memory on the CPU (`host_fill_bytes == 0`), initialization is deferred into a
  `MTLBlitCommandEncoder::fillBuffer` pass at the start of the first `Batch`
  command buffer that consumes the allocation (zeroing capacity for
  `device_zero`, or zeroing `[logical, capacity)` padding and filling `[0, logical)`
  with `0xA5` when `MA_CONTEXT_POISON_UNWRITTEN` is set for `device_unfilled`).
  If a buffer is read on the host before any GPU batch claims it, the pending
  fill materializes on the CPU transparently.

The context flag `MA_CONTEXT_POISON_UNWRITTEN` fills unfilled bytes with 0xA5
(via CPU `memset` on host paths and `MTLBlitCommandEncoder::fillBuffer` on GPU
paths). A producer that skips a byte then differs from the CPU oracle or the
expected value, instead of passing by reading zeroed or stale memory. The
forced-GPU tests run with it.

`ma_context_execution_info` reports `native_allocations` (new CPU or Metal
allocations), `cached_reuses` (cache and arena slab hits) and `host_fill_bytes`
(bytes zeroed on the host CPU), so tests and benchmarks can assert where storage
and initialization came from.

Discarding dead cached contents retains the Metal resource object and its full
budget charge. It does not make a live allocation purgeable, change snapshot
semantics, or guarantee that pages stay physically resident. After restoring a
resource to nonvolatile state, the backend refreshes its host pointer and applies
the same zero/poison/padding initialization as for any other reuse. If restoration
fails, the unpublished allocation is freed and its pending charge is unwound.

## Tests

`tests/native/buffer_cache_test.cpp` checks, on Metal storage:

- reuse by exact capacity with a new identity, most recently cached first;
- Tier 1 `ArenaSlab` 256B-aligned scratch suballocation, accounting, eviction
  and trimming;
- Tier 2 bounded `<= 1.5x` over-fit reuse for `>= 1 MiB` buffers (preserving
  deterministic `owned_capacity`) and rejection above `1.5x` or below `1 MiB`;
- `MA_BUFFER_METAL` descriptor export and cross-context import with in-flight
  `MTLSharedEvent` completion synchronization;
- zeroed and re-padded contents after dirty reuse, and poison hidden by
  complete producers;
- eviction order under budget pressure, including the admission-before-reuse
  case;
- cache limits, trimming and context release;
- bounded automatic growth from owned storage, including scratch released
  before later outputs, while excluding borrowed bytes and reservations;
- repeated multi-phase working sets without new allocations, with sticky
  explicit limits and live exports protected during automatic growth;
- exports and slices that pin live storage;
- eight threads reusing buffers without aliasing a live one;
- an untouched cache across `fork`.

On CPU storage it checks that nothing is cached.

`tests/native/metal_cache_policy_test.cpp` checks conservative page classification,
late failures, interior sampling with unaligned bases, overflow and the size
threshold. Metal builds also check actual page-query observations, reset state,
host-pointer refresh, rejection of retained raw owners and malformed resources,
and the fork guard. These checks run with Metal validation as well. Existing cache
tests continue to cover initialization, retained slices/exports and budget rollback.

`tests/native/gpu_test.cpp` now poisons every context. A steady-state case
requires each route to allocate nothing new on its second and third calls.
`tests/s1/test_native_gpu.py` checks warm reuse, cached accounting and trimming
through the C ABI. Three existing Metal-storage assertions that expected
`total_bytes == 0` after release now expect `total_bytes == cached_bytes`;
one also checks that a trim returns it to zero.

## Measurements

Same-session records on the M4 Max, from `bench/s1/gpu_primitives.py` with the
NumPy and PyArrow baselines skipped:

- [before](../../bench/results/s1-reuse/m4/before/gpu-primitives.md), library
  `ef68f30d`;
- [after](../../bench/results/s1-reuse/m4/after/gpu-primitives.md), library
  `221db9c1`;
- a [control](../../bench/results/s1-reuse/m4/after-no-cache/gpu-primitives.md)
  from the same build with the cache disabled.

`bench/s1/compare.py` generated the [comparison](../../bench/results/s1-reuse/m4/comparison.md).
Medians of 20 warm calls at 64M rows, in milliseconds:

| Primitive | GPU before | GPU after (busy) | No cache | Speedup |
|---|---|---|---|---|
| checked exclusive scan, uint64 | 32.5 | 4.0 (3.8) | 14.2 | 8.1x |
| take int64 | 50.5 | 19.0 (18.6) | 29.2 | 2.7x |
| take int64, 10% nulls on each side | 51.5 | 22.9 (22.5) | 33.1 | 2.2x |
| sort positions, 32-bit keys | 116.1 | 39.6 (39.2) | 70.3 | 2.9x |
| sort positions, 64-bit keys | 203.7 | 101.5 (100.9) | 142.5 | 2.0x |
| invert permutation, uint64 | 52.1 | 19.7 (19.3) | 30.7 | 2.6x |

**Warm calls.** Warm GPU calls allocate nothing: zero new and 3-8 reused buffers
per call. They finish within 0.2-0.7 ms of GPU busy time at 16M and 64M rows,
where before wall time was up to 5.4x busy time. The GPU routes are 2.0-3.9x
faster at 16M rows and 1.2-1.9x faster at 1M.

**Where the gain comes from.** The control splits it: skipping the zero fill
gives 60-68% at 64M rows, and reuse gives the rest. Reuse also cut the scan's
GPU busy time from 6.1 to 3.8 ms, so fresh pages cost the GPU as well as the
host. A reused zeroed Metal buffer fills at 267 GB/s, like reused CPU heap
memory, against 30 GB/s fresh.

**Native CPU routes.** On Metal storage they are 1-14% faster: outputs are
reused and written once. On CPU storage they are unchanged within run-to-run
variation; the scalar CPU scan alone varies about 10% between runs.

**What remains.** The first call in a process still costs 6-9 ms: runtime load,
pipeline creation and fresh storage. Idle gaps also remain. After 3.5 s of
idle, a 16M-row call takes 9-32 ms longer than its warm median, because the
operating system unwires idle pages whether pooled or not.

**Against the earlier baselines.** Compared with the
[earlier NumPy and PyArrow baselines](../../bench/results/s1-gpu/m4/gpu-primitives.md),
PyArrow's 1M-row take (0.82 ms) is now level with the GPU route (0.87 ms),
rather than ahead of it.

These are single-host runs against single-threaded native CPU routes. Polars
is not measured. They were taken while AUTO still selected the CPU; see
[AUTO routing](gpu-execution.md#auto-routing) for its current rule.

## Limits and next steps

- Allocations between `64 KiB` and `1 MiB` still match exact page-rounded
  capacities, while `< 64 KiB` scratch suballocates from `1 MiB` arena slabs
  and `>= 1 MiB` buffers allow bounded `<= 1.5x` over-fit reuse.
- Admission precedes reuse. Capacity-aware reservations would let a reservation
  claim cached storage instead of evicting it under pressure.
- Page sampling can miss a paged-out region, and pages may change state after
  sampling. The policy handles only explicit sampled evidence on large idle
  buffers; it does not pin pages or eliminate every source of driver latency.
- `scratch_bytes` is still not tracked separately from owned and reserved bytes.
