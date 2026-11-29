# S1 first increment: shared storage and native CPU foundations

This increment starts the S1 stage in the [implementation plan](../implementation-plan-v0.1.md).
It creates the experimental `macore` target and `libmetalarrow` shared library.
The core links neither Python, libarrow nor MLX. Its public surface is the C ABI
in [`ma_runtime.h`](../../include/ma_runtime.h), using the unchanged version-1
buffer descriptor layout from S0. New error values are additive.
The staging and ownership decisions are recorded in [ADR 0001](../adr/0001-s1-storage-foundation.md).

This documents the first S1 checkpoint. The subsequent
[Arrow representation increment](arrow-columns.md) adds columns, chunks, schema
preservation and C import/export. S1 is still incomplete; there is no Python
package or production pandas/graph/geospatial adapter yet.

## Implemented boundary

| Component | First increment |
|---|---|
| CPU storage | Aligned owned buffers, zero-initialized payload/padding, synchronous host snapshots |
| Metal storage | Optional owned hazard-tracked shared buffers; lazy device initialization and checked device capacity |
| Views/exports | Retained immutable slices; native descriptor owner survives original handles/context; offsets applied once |
| CPU descriptor import | Explicit borrow/auto/snapshot policy; owner retained; strict immutable borrowing; full-capacity accounting |
| Admission | Native atomic reservation/commit/release, rollback, unique-allocation accounting, configured external headroom |
| Fixed-width take | Native CPU, widths 1/2/4/8/16, int64 indices, separate sliced validity bitmaps, exact payload movement |
| Exclusive scan | Native CPU uint64, checked prefixes/total, optional terminal offset, defined empty input |
| Execution | CPU and AUTO use native CPU for these two operations; forced GPU returned `MA_ENOTSUP` until the later [GPU routes](gpu-execution.md) |

Owned buffers use dedicated allocations in this first increment; Metal storage
later gained a [buffer cache](buffer-cache.md) that reuses released allocations,
and producers that write every byte later skipped the zero fill. Capacity is
`round_up(logical_bytes + 64, alignment)`: CPU alignment is 64; Metal capacity
rounds to the host VM page size before reservation. Even an empty owned buffer
consumes its rounded capacity. Metal's reported `allocatedSize` must not exceed
that charge; a larger result fails rather than bypassing the budget.
The full capacity is zero-initialized and charged before publication. CPU
storage uses aligned allocation; Metal uses `MTLResourceStorageModeShared` with
tracked hazards. Metal allocation is lazy: context creation does not create a
device. A CPU-only build has no Metal or Foundation linkage.

There are no command queues, asynchronous results, arenas, cached slabs or
scratch reuse yet. Dedicated allocations establish ownership and budget
correctness before adding those optimizations. Only the original allocation's
tail is padding; a slice must not overread into adjacent logical values.

## Ownership and import rules

Handles retain the allocation and its accounting state. Native exported
descriptors acquire an independent reference, released exactly once via their
callback. Their owners are thread-safe and independent of Python/the GIL.
An allocation remains charged while a slice or exported owner retains it, even
after all original handles are released. Read-only access is a caller contract,
not an operating-system protection against a caller casting away `const`.

All foreign imports currently require a structurally valid, completed,
host-readable CPU descriptor. Raw foreign Metal resources and events reject
with `MA_ENOTSUP`; validation of arbitrary native objects has not been claimed.
Core-owned Metal buffers support slices/exports and CPU reads directly.

| Policy | CPU destination | Metal destination |
|---|---|---|
| `MA_COPY_NEVER` | Borrow only with `IMMUTABLE`, preserving owner/offset | Unsupported for foreign CPU memory |
| `MA_COPY_ALWAYS` | Owned snapshot | Owned shared Metal snapshot |
| `MA_COPY_AUTO` | Borrow immutable input; snapshot mutable input | Owned shared Metal snapshot |

Snapshot copying requires a stable source during the synchronous call. Merely
retaining the source does not stop another producer from writing it. Imports
copy descriptor fields rather than consuming the caller's reference, and report
payload bytes copied and capacity retained. Source capacity remains charged
during a snapshot alongside the destination allocation. Unknown source heaps
used by raw `ma_buffer_copy_from_host` are covered only by configured external
headroom, not by automatic interception.

Native CPU operations require all input buffers to be admitted to the supplied
context. This prevents a second context from bypassing its budget by reading
uncharged input handles. To use another context's CPU buffer, explicitly export
and import it; the destination then retains and charges that allocation.

Inherited contexts and buffers fail before touching inherited locks after
`fork`. Child release is deliberately a no-op rather than calling inherited
Metal/allocator state. The Metal backend separately guards its lazy device
initialization and native resource destruction.

A process that has forked and not called exec never initializes Metal. This
covers multiprocessing `fork` and `forkserver` workers, pre-fork server workers
and daemons that do not re-exec; use `spawn` or exec when children need the
GPU. Metal storage in such a process fails with `MA_ESTATE` before the device
or the Objective-C runtime is touched. That holds whether it forked after the
library loaded or loaded the library itself after the fork. `src/runtime/process.cpp` reads the
kernel's fork-until-exec flag (`AFORK`) at load and registers a
`pthread_atfork` child handler. Fresh CPU-storage contexts work in such a
child. Its parallel CPU loops run on short-lived threads rather than
libdispatch, which poisons its queues in the child of a process that had
started dispatch workers. `parallel::apply` is the only caller of
`dispatch_apply`. The Python package resets its module locks in the child, and
the shared context it creates there uses CPU storage. `tests/native/fork_test.cpp`,
`fork_late_load_test.cpp` and `tests/s1/test_fork.py` cover fork after import,
after the first native call and during first context creation.

Two limits remain. Metal maps shared buffers with `VM_INHERIT_NONE`, so Arrow
data a parent exported from Metal storage is not mapped in the child, and
reading it there faults. Copy what a child needs before forking, or use
`spawn`. A host that never loaded Foundation can still abort inside
Foundation's own initializers when a child of its multithreaded process first
loads the Metal build. CPython links CoreFoundation, so Python is not affected.

## Admission and failures

Reservations are internal and atomic under the context's accounting lock.
Allocation converts reserved capacity into owned capacity; failure releases the
unused reservation and any partial private outputs. Take reserves its value
and optional validity buffers together before allocation. Context memory
information distinguishes owned, borrowed, reserved and external bytes; cached
and scratch bytes are currently zero. Aliases are charged once per allocation
identity, and conflicting declared identities reject rather than merging
unrelated storage.

This coordinator covers registered allocations in one context. It does not
intercept Arrow/MLX/graph heaps or coordinate the combined limits of independent
contexts on a device. `external_accounting_complete` remains false. Capacity
accounting is not process footprint or total driver allocation overhead.
Cross-library coordination, cache pressure handling and GPU submission retention
remain S1 work.

C calls contain C++ exceptions and leave public outputs unchanged on failure.
They return explicit invalid-input, unsupported, overflow, allocation, backend
or invalid-state statuses. Context diagnostics are copied into caller storage;
they describe the latest context call, not a per-thread error history.
Retain/release callbacks supplied by foreign owners must not throw.

## CPU semantics

Take consumes raw fixed-width storage rather than inferring a logical Arrow
type. It copies defined payload bits exactly, including fp64 NaNs, signed zero
and subnormals. Valid int64 indices are checked before allocating; null indices
produce null output without interpreting their payloads. Source nulls propagate.
Output null payloads and unused bitmap bits are zero. All-valid output omits
its bitmap. The [Arrow representation layer](arrow-columns.md) now preserves
metadata/schema at interchange; connecting these primitives to it remains open.

Scan reads uint64 values, including unaligned sliced storage, with checked host
arithmetic. Without a terminal offset it returns `n` prefixes; with it, `n+1`.
Empty input with a terminal offset returns `[0]`. An overflowing final total
fails even when the final total was not requested. No floating arithmetic,
parallel reduction tolerance or GPU route is implied.

## Reproduction

```sh
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON
cmake --build .build/s1 -j 6
ctest --test-dir .build/s1 --output-on-failure
python3 -B -m unittest discover -s tests/s1 -v

cmake -S . -B .build/s1-cpu -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=OFF
cmake --build .build/s1-cpu -j 6
ctest --test-dir .build/s1-cpu --output-on-failure
```

The Python differential tests call the actual shared C library through ctypes;
PyArrow supplies independent take results and an external ownership consumer.
Set `MA_S1_LIBRARY` to test a different build. A missing library is a test
configuration failure, not a skipped success.

New Apple build directories default to deployment target 15.0. For an existing
CMake cache, pass `-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0` explicitly. This build
setting does not establish runtime qualification on macOS 15.

CPU sanitizers use a separate build with `-fsanitize=address,undefined
-fno-omit-frame-pointer` in C/C++ flags and the same sanitizer flags in executable
and shared linker flags. They cover CPU runtime/primitive behavior, not the
Metal driver. The [validation record](../../bench/results/s1/validation.md)
records passing M4 Max and M1 Ultra native/PyArrow/regression suites, with
additional CPU ASan/UBSan coverage on the M4 Max.

S0 reports remain historical snapshots of their recorded sources. Starting S1
changes source hashes; it does not rewrite or retroactively requalify those
reports. No performance claim is made by this correctness increment.

## Next S1 work

Connect the new column/chunk/schema layer to primitives, extend the CPU
inventory, then implement qualified GPU primitives. Shared
storage still needs bounded slab/scratch reuse, pending-command ownership,
legal foreign-resource admission and cross-library pressure coordination.
Production pandas, metal-graph and mlx-geospatial adapters remain S2.
