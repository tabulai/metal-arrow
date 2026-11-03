# ADR 0004: a per-context cache of whole Metal buffers

Status: accepted for the eighth S1 increment, 2026-10-21.

## Context

The first GPU routes allocated every output and scratch buffer as a new
`MTLBuffer` and zero-filled its whole capacity on the host. Measurements showed
that this dominated the host time of a GPU call. Fresh Metal storage zero-fills
at about 29 GB/s, because every page faults in, and is then made GPU-resident.
Wall time was 2-6.5x the GPU busy time, at 48-58 ms per GiB of new storage. The
plan calls for bounded arena reuse and a scratch pool; cached bytes reported
separately; caches trimmed before an allocation fails; and Arrow
alignment/padding guarantees kept for owned buffers.

## Decision

Each Metal-storage context keeps a cache of whole idle `MTLBuffer`s. When the
last reference to an owned allocation goes away (handle, slice or export), its
storage enters the cache of its context while a context handle remains. A later
allocation of exactly the same page-rounded capacity reuses the most recently
cached buffer under a new allocation ID. Exact capacities keep charged
capacities identical to fresh allocations. Size classes and slab sub-allocation
of small buffers are left for measured follow-up.

Cached bytes stay charged to the context and are reported as `cached_bytes`
inside `total_bytes`. Eviction is least recently cached first:

- when an admission needs room, before `MA_EOOM`;
- when the cache exceeds its limit;
- when Metal refuses an allocation, followed by one retry.

The default limit is a quarter of the context budget after external headroom.
`ma_context_set_cache_limit` changes it (0 disables), `ma_context_trim` empties
the cache, and releasing the last context handle frees it. CPU storage does not
cache, because the system allocator already reuses memory: reused heap memory
zero-fills at about 270 GB/s.

Reused storage reads like new storage. Allocation takes a fill policy: `zero`,
the default, zeroes the whole capacity. `unfilled` is reserved for producers
that write every logical byte, and zeroes only the padding. GPU routes, the
raw CPU primitives and copies into owned storage use `unfilled`. Column-level
builders keep `zero`, since their bitmaps rely on it. The
`MA_CONTEXT_POISON_UNWRITTEN` flag fills unfilled bytes with 0xA5, so tests
expose a producer that skips bytes. `ma_context_execution_info` counts native
allocations and cache reuses.

Reuse is safe because execution is synchronous: no GPU work references storage
after its route returns. Exports and slices keep their allocation live, so live
storage is never cached.

## Consequences

Repeated calls of the same shape stop allocating: after one call, the tests
require zero new allocations. Accounting changes for Metal storage: releasing
every buffer leaves `total_bytes` equal to `cached_bytes`, not zero, until a
trim. Admission happens before reuse, so under budget pressure a reservation
can evict a buffer it could have reused. Fixing that needs capacity-aware
reservations.

Pooled pages stay mapped. After an idle gap the operating system still unwires
them, so the first call afterwards pays residency again. Shapes that vary
between calls miss the exact-capacity cache. Asynchronous submission will need
completion tracking before storage can be recycled.

See the [buffer cache contract](../s1/buffer-cache.md).
