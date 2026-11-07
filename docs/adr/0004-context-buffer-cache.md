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

The initial automatic limit is a quarter of the context budget after external
headroom. The bounded growth amendment below lets it retain an observed working
set larger than that initial limit. `ma_context_set_cache_limit` fixes an explicit
limit (0 disables), `ma_context_trim` empties the cache, and releasing the last
context handle frees it. CPU storage does not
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

## Bounded growth amendment, 2026-11-07

A recurring operation can own more reusable storage than the fixed quarter
budget, causing repeated eviction and native allocation despite a larger hard
memory budget. After a successful owned allocation, the automatic cache target
grows to the physical footprint of owned plus cached buffers, bounded by half
the budget after external headroom. Including idle scratch from an earlier
phase retains buffers that are not simultaneously live with the final outputs.
Pending reservations and borrowed storage are excluded: neither contributes
reusable owned storage, and reservations can double-count cached bytes.

The target grows only after allocation succeeds; it does not preallocate or
change admission charges. Existing eviction and initialization rules remain.
An explicit setter permanently disables automatic growth for the context,
including when it sets zero. Trimming empties the cache without changing its
target or mode. Varying shapes can increase retention toward the bounded
ceiling; callers needing a fixed retention limit can continue setting one.

## Paged-out contents amendment, 2026-11-07

Retaining resource objects does not prevent their unused backing pages from
being paged out. Restoring old contents can make subsequent CPU writes and GPU
preparation expensive even though a producer will replace those contents.

On checkout of an owned buffer of at least 256 MiB, inspect eight evenly spaced
interior pages using `mach_vm_page_query`. Reset the resource only when at least
two samples explicitly report `PAGED_OUT`, every query succeeds, and every
disposition is recognized. Exactly one of `PRESENT` and `PAGED_OUT` must be set;
only `REF`, `DIRTY` and `COPIED` may accompany it. Missing, contradictory or
unfamiliar flags retain ordinary reuse. Smaller buffers retain ordinary reuse
without queries.

Run this work after removing the idle buffer from the cache and releasing the
cache lock, before initializing or publishing the new allocation. Reset with
Metal's `Empty` then `NonVolatile` states, checking prior and current states
separately, then refresh and validate the host pointer. These states are
specified by [Apple's resource API](https://developer.apple.com/documentation/metal/mtlresource/setpurgeablestate(_:)).
No public policy switch, background maintenance or custom VM allocation is
introduced. The complete work stays in the allocation call.

Only the final release of every handle, slice and export can make owned storage
eligible. Borrowed resources and live outputs remain excluded. Full capacities
stay charged, initialization and poisoning remain unchanged, and a failed reset
frees unpublished storage before pending charges unwind. Sampling is a bounded
heuristic: it can miss cold pages and is not a guarantee of physical residency.
