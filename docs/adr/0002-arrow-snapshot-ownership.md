# ADR 0002: owned Arrow snapshots with independently retained exports

Status: accepted for the second S1 increment, 2026-10-20. Copy policy amended by
[ADR 0007](0007-own-export-reimport.md): own exports re-import without copying.

## Context

The first native foundation accounts for retained allocations by capacity and
owner identity. Arrow C arrays expose logical layouts and release callbacks but
not physical allocation capacities, immutability guarantees or a common allocator.
Treating logical buffer extents as retained allocation sizes would understate
memory use; borrowing arbitrary sources would also weaken immutable storage.

pandas, metal-graph and mlx-geospatial need reliable schema, dictionary and nested
layout exchange before their production adapters can adopt native allocations.
S0 also established an empty-sliced-chunk interoperability policy for PyArrow 20.

## Decision

Add a core-native Arrow representation and C import/export interface independent
of libarrow/Python. AUTO and ALWAYS imports produce owned snapshots; NEVER fails
explicitly. Preserve every supported schema field and binary metadata byte.
Normalize nested offsets/bitmaps and empty variable-width arrays during the
snapshot, retaining chunk boundaries and individual dictionaries.

Plan and reserve the complete output tree before allocating payload buffers.
Foreign source capacity remains an explicit external-headroom responsibility.
Bound schema/control structures separately and disclose their exclusion from
payload counters. Do not label this accounting complete across foreign heaps.

Consume array/schema roots only after successful construction. Release producer
resources on that calling thread. Each native export independently retains its
schema and payload, supports Arrow C moves, and requires no foreign release
callback or Python runtime after import. Do not infer logical child nullability
violations from physical nulls that can be masked by a parent.

Keep chunk collections immutable, schema-exact and context-local. Provide
independent C streams and incremental snapshot import with row/chunk limits;
import failure may consume stream input but publishes no partial result.
A materialized collection must fit the native output budget. A producer's own
batch allocation cannot be controlled after the fact by a consumer-side limit.

## Consequences

This introduces a visible ingestion copy and canonical buffer materialization.
Repeated native exports share storage without further payload copying. Schema and
ownership behavior can now be tested with real Arrow/pandas consumers on CPU and
shared Metal storage before adding chunk-aware compute and adapter integrations.

No-copy Arrow adoption needs a separate negotiated allocation/immutability
contract. Table alignment, the remaining CPU primitives, GPU execution, allocation
reuse and the three production adapters remain subsequent work. This increment
adds no acceleration or full-S1 completion claim.
