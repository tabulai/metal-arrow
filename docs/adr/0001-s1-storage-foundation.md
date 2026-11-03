# ADR 0001: establish storage ownership and CPU semantics before GPU submission

Status: accepted for the first S1 increment, 2026-10-20.

## Context

The three consumers need retained, offset-aware storage and checked movement
before their production adapters can share allocations. S0 established the
descriptor layout and exposed risks from immutable MLX input donation,
foreign-memory wrapping and incomplete allocation accounting. The full S1
runtime also needs columns, queues, reusable arenas and more primitives; those
parts should build on a tested ownership boundary.

## Decision

Keep the S0 `ma_buffer_view` layout intact. Add an experimental runtime C ABI
in `ma_runtime.h` and a shared library independent of Python, libarrow and MLX.
Start with completed immutable buffers, retained slices/exports and dedicated
allocations. Make CPU storage available in a build without Metal linkage and
owned shared Metal storage an explicit build/context option. Initialize Metal
lazily and reject inherited resources after `fork` before entering locks or
Metal runtime state.

Charge capacity, including initialized padding, to a native per-context budget.
Round Metal capacity to VM pages before admission and reject a native allocation
whose reported size exceeds its reservation. Reserve multiple outputs together;
count aliases once; retain source capacity during snapshot copies. Registered
inputs must belong to the operation's context. Independent contexts and unknown
external heaps are not a device-wide memory coordinator; expose that limit in
the API and documentation.

Admit completed CPU descriptors with explicit borrow/snapshot policies. Defer
foreign Metal admission and `bytesNoCopy` until their native-resource contracts
are implemented and tested. An immutable flag is a caller agreement, not a
defense against a producer writing concurrently. Exporting to arbitrary MLX
computation still requires S0's owned-copy policy.

Implement fixed-width take and checked uint64 exclusive scan first. These give
pandas/attribute gathering exact movement and graph/spatial construction checked
offsets. CPU and AUTO execute native CPU code; forced GPU returns unsupported.
GPU storage alone does not imply GPU execution. Canonical Arrow schemas,
nullable logical types and metadata remain the next representation layer.

## Consequences

The first increment can verify C ownership, offsets, arithmetic, budget rollback,
concurrency and independent Arrow results without command-queue complexity.
Dedicated page-sized Metal allocations are expensive for small buffers. Bounded
slabs/scratch reuse and cross-library coordination remain required S1 work.
The remaining primitive inventory, command retention and full column/Arrow C
ownership must pass their own tests before S1 can be marked complete.

See the [implemented contract](../s1/storage-cpu-foundation.md) and
[validation record](../../bench/results/s1/validation.md).
