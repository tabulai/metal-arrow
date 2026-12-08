# ADR 0003: forced, synchronous GPU routes checked against native CPU

Status: accepted for the seventh S1 increment, 2026-10-21.

## Context

Six S1 increments built storage, Arrow representation and the primitive
inventory as native CPU code; Metal held storage but never ran a kernel. The
plan requires forced GPU execution to take the advertised route or fail, CPU
execution never to initialize Metal, and AUTO to choose only measured routes
whose routing constants come from versioned benchmarks. It also requires
rejecting invalid inputs before output allocation, with unchanged outputs on
failure, and forced-GPU assertions in tests. There are no routing measurements
yet, and Metal's default fast-math compilation is not exact.

## Decision

Add a Metal compute runtime to the native core: a kernel library compiled at
build time with `-fno-fast-math -ffp-contract=off`, embedded in the shared
library and loaded on the first GPU route. Pipelines are cached and must have
32-lane SIMD groups and 256-thread capacity. Command batches are synchronous:
one serial compute encoder per command buffer, committed and waited before
results are read. Command errors become `MA_EBACKEND`. The fork guard runs
before any runtime state is touched.

Give the four raw primitives (fixed-width take, checked uint64 exclusive scan,
stable key/value radix sort and permutation inversion) forced GPU routes. A
route needs a Metal-storage context, element-aligned offsets and fewer than
2^32 rows; otherwise it returns `MA_ENOTSUP` and never falls back. Structural
validation is shared with the CPU route. Data checks (index ranges, overflow,
key bits, permutation validity) run as a GPU pass whose flags the host reads
before reserving outputs. Results, statuses and messages must equal the CPU's.
Where two errors are possible, the GPU reports the one a sequential scan meets
first. GPU scratch is Metal storage charged to the context.

AUTO stays on the CPU until measured routing constants exist. Column, chunk and
table operations keep their CPU-only execution. Per-context counters
(`ma_context_execution_info`) expose completed GPU operations, command buffers,
dispatches and GPU time, so tests and benchmarks can tell which route ran.

## Consequences

Forced-GPU tests compare every case with the native CPU route, byte for byte,
status for status and message for message, and run under Metal API and shader
validation. Shader validation only logs invalid accesses and lets command
buffers complete, so the validated test fails on any report.

Checking before allocating costs a second command buffer and a host
synchronization per call. A one-pass design that discards outputs on failure
would change error precedence and peak accounting, so this cost stays until
measurements justify revisiting it. Page-sized Metal scratch and output
zero-fill add host work to every call. Arena reuse and asynchronous submission
remain later S1 work. Routes beyond the raw primitives need their own GPU
implementations and tests.

## Amendment (Wave 3C, `S4b`)

*Exact input-sized outputs*: A GPU route whose exact final output byte sizes and schema/dictionary retention follow strictly from input metadata (`length`, `byte_width`, exact `ArrayData::null_count`, scalar options) may reserve and write outputs inside the check command buffer under three invariants: (1) upper-bound over-allocation and post-trim remain prohibited; (2) on `MA_EOOM` during output reservation, the route executes a minimal check-only pass so `MA_EINVAL`/`MA_EOVERFLOW` precedence over `MA_EOOM` is identical to CPU; (3) the batch waits synchronously before returning, and on any failure drops outputs unpublished with zero change to `owned_bytes`/`reserved_bytes`/`allocation_count`. **Sole observable delta**: `ma_memory_info.peak_bytes` may transiently include the exact output capacity during a failing data-check call when the budget admitted it.

## Amendment (Wave 3D, `X1` Opt-In Runtime MSL JIT)

*Narrow exception to build-time-only kernel compilation*: When opted in via `MA_JIT=1` or `MA_JIT=auto` (default `MA_JIT=0`, completely disabled with zero compiler traffic), single-chunk projection stages with `insts >= 3` (non-`bin_*`; and `rows >= 4,194,304` under `MA_JIT=auto`) may compile specialized typed-GPR Metal kernels asynchronously into a bounded in-memory LRU cache (`cap = 256`, `max_pending = 8`, drop-on-full). Call #1 always executes the precompiled Tier-2 route (`S3-f32` or bytecode VM) with zero compile stall; `Compiling` or `Failed` entries remain on Tier 2. Every JIT shader MUST satisfy: (1) line 1 `#pragma clang fp contract(off)` together with `MTL::LanguageVersion3_1`, `MTL::MathModeSafe`, and `MTL::MathFloatingPointFunctionsPrecise` (required because `MathModeSafe` alone contracts FMA on macOS 26.4 SDK); (2) IEEE-754 helpers sliced verbatim from `src/kernels/ma_msl.h` at build time (`cmake/ExtractMslSlices.cmake`); (3) structural SHA-256 cache keying excluding runtime literal constants (`constant ulong lits[64]` via `setBytes`); (4) zero user strings interpolated into generated MSL (`<= 64 KiB` source cap); (5) runtime PSO validation (`threadExecutionWidth() == 32`, `maxTotalThreadsPerThreadgroup() >= 256`, `staticThreadgroupMemoryLength() <= 16,384` plain / `32,768` validated); and (6) `require_original_process()` fork safety plus non-blocking shutdown (`std::shared_ptr<JitState>` + GCD `dispatch_group_t`, no `std::thread::join()` in static destructors).

See the [GPU execution contract](../s1/gpu-execution.md).
