# ADR 0005: chunk tables of GPU addresses, outputs planned as on the CPU

Status: accepted for the ninth S1 increment, 2026-10-21.

## Context

The column, chunk and table operations read Arrow trees whose chunks are
separate Metal buffers. A collection may hold up to `MA_ARROW_MAX_CHUNKS`
chunks, and a table's columns are chunked independently. A compute kernel binds
at most 31 buffers, so it cannot take one argument per chunk. Concatenating the
chunks first would copy every input. One dispatch per chunk would cost a
dispatch, and often a command buffer, per chunk.

The CPU builders already define every observable detail of the results: output
chunking, buffer sizes, null-slot payloads, copied and owned-capacity bytes,
normalized empty arrays, which input dictionary each output retains, and which
failure a sequential scan reports first. The plan requires forced GPU routes to
match the CPU exactly, to reject invalid input before allocating outputs, and to
fail with `MA_ENOTSUP` rather than fall back.

## Decision

Kernels read columns through **chunk tables**. A table holds one `MAChunk` entry
per nonempty chunk: the GPU addresses of its values and validity buffers (from
`MTLBuffer::gpuAddress()`, Metal 3), its first logical row, its row count and a
dictionary rank base. A kernel finds a row's chunk by binary search, so one
dispatch per tree node covers any number of chunks. Every buffer reached through
a table is declared to the encoder with `useResources(..., Read)`, which makes
it resident and lets shader validation check the access.

Outputs are **planned on the host as the CPU planner plans them**. A first
command buffer runs the data checks and counts each output node's nulls on the
GPU. The host reads the first failing row of each kind and reports the earliest
row's failure. It then sizes, reserves and allocates each output array in the
CPU builder's order, with the same accounting, and retains dictionaries by the
CPU rule. A later command buffer gathers the payloads. Sort keys are encoded on
the GPU into the CPU's byte-normalized records, split into 4- and 8-byte radix
keys and sorted by the existing stable radix primitive. Dictionary ranks still
come from the CPU code.

Only layouts with a GPU gather or encoder are routed. Selection takes null,
Boolean, fixed-width and struct trees, including dictionary codes. Sorting
takes numeric, temporal, decimal, Boolean, dictionary and null keys. Everything
else returns `MA_ENOTSUP` after the validation the routes share with the CPU.

## Consequences

The cost per call does not depend on the chunk count, apart from a
`log2(chunks)` search per row and a 48-byte table entry per nonempty chunk.
Exactness is easy to test: the differential tests compare the GPU and CPU
results byte for byte, including null slots, accounting and the identity of
retained dictionaries. A mutation that skips the residency declaration produces
wrong results, which the tests catch.

Host planning costs synchronization. Take and combine use two command buffers,
filter three, and sorting one per key plus up to two per radix key. Inversion
uses two: the check, then the scatter or, when it must decide which failure
comes first, a recheck. Moving the planning onto the GPU would remove those
round trips but would change how failures and budgets surface. That change
waits for measurements that justify it.

Tracking which value chunks a dictionary take references costs one flag per
(index chunk, value chunk) pair. With many chunks on both sides, the GPU route
can therefore fail with `MA_EOOM` where the CPU route succeeds. Variable-width,
list, union and run-end layouts, and factorization and dictionary encoding,
need their own kernels before they leave the CPU.

## Amendment (Wave 3C, `S4b`)

*Exact input-sized outputs*: A GPU route whose exact final output byte sizes and schema/dictionary retention follow strictly from input metadata (`length`, `byte_width`, exact `ArrayData::null_count`, scalar options) may reserve and write outputs inside the check command buffer under three invariants: (1) upper-bound over-allocation and post-trim remain prohibited; (2) on `MA_EOOM` during output reservation, the route executes a minimal check-only pass so `MA_EINVAL`/`MA_EOVERFLOW` precedence over `MA_EOOM` is identical to CPU; (3) the batch waits synchronously before returning, and on any failure drops outputs unpublished with zero change to `owned_bytes`/`reserved_bytes`/`allocation_count`. **Sole observable delta**: `ma_memory_info.peak_bytes` may transiently include the exact output capacity during a failing data-check call when the budget admitted it.

See the [GPU column routes](../s1/gpu-columns.md).
