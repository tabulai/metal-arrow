# S1 Arrow columns, chunks and native C ownership

The second S1 increment adds immutable Arrow columns and ordered chunk collections
on top of the native storage runtime. The public C API is
[`ma_arrow.h`](../../include/ma_arrow.h); implementation is in `src/column/`.
The core still links neither Python, libarrow nor MLX. Stable Arrow C declarations
are isolated in `ma/arrow_c_abi.h`, with attribution in `third_party/arrow/`.

This is an interchange and representation layer. It does not finish S1, add GPU
kernels, expose a Python package, or activate production
pandas/metal-graph/mlx-geospatial adapters. Schema-preserving column and chunk
[take/filter](selection.md) is a subsequent increment built on this layer.

## Supported representation

Columns preserve format strings, field names, nullability and other schema flags,
full binary field/schema metadata, child fields and dictionaries. Metadata keeps
embedded NULs, duplicate keys and original ordering; absent and empty metadata
remain distinct. Time zones, dictionary ordering, pandas index descriptions and
unknown extension/GeoArrow metadata survive identity import/export. Unknown
extensions are storage passthrough, not authorization to compute on their values.

Supported layouts are null, packed Boolean, signed/unsigned integers through
64 bits, float16/32/64, binary/string and their large-offset variants,
fixed-size binary, decimal32/64/128/256 storage, temporal/interval storage,
struct, list/large-list/fixed-size-list, and integer-indexed dictionaries.
Maps, unions, run-end encoding and view layouts return an explicit unsupported
status. These are storage capabilities, not a compute capability matrix.

Snapshots recursively normalize offsets to zero. Parent and child offsets are
applied independently; string/list offsets are rebased, bitmaps are repacked,
exact defined value bits are retained, and actual null counts are computed.
All-valid output omits the bitmap. Variable-width empty arrays receive a zero
terminal offset, including nested empties. Chunk boundaries and dictionary
contents remain separate. This is the native counterpart of S0's PyArrow 20
empty-sliced-chunk normalization policy, now tested through Arrow C consumers.

After bounding the bitmap's address range, the importer counts validity a word
at a time. Byte-aligned bitmaps are copied directly and their tail bits masked;
unaligned bitmaps use a bounded word-wise repack. Copy and bitmap destinations
are fully overwritten, so their logical bytes need no initial zero fill; their
padding is still zeroed. A missing all-null values buffer still uses zero-filled
storage. These choices preserve the same snapshot, null-count validation and
tail-bit normalization as the earlier bit-at-a-time implementation.

The importer checks layout/count consistency, checked sizes/ranges, bitmap null
counts, monotonic nonnegative offsets, defined dictionary indices and UTF-8 in
valid string values. It preserves nullability flags without treating physical
child nulls as violations: a null parent can mask a non-nullable child's null
slot. It is not a complete semantic validator for every producer constraint.
Arrow C supplies no buffer or metadata allocation extents. Producer pointers must
be readable and stable for the declared layout; structural checks cannot make
arbitrary foreign pointers safe.

## Ownership and copy policy

`ma_column_import` consumes both ArrowArray and ArrowSchema roots only on success.
It marks their original `release` pointers NULL, releases their producer resources
on the calling thread, and publishes a column retaining its storage. On failure, neither
root nor the caller's output handle changes. Producer release callbacks must not
throw.

The generic importer snapshots foreign payload. It recognizes the context's own
exports ([ADR 0007](../adr/0007-own-export-reimport.md)): every live exported
native buffer is registered by its first byte for as long as its export owner
lives. After the usual full validation, a buffer whose normalized bytes are
exactly a registered buffer of the importing context is retained, not copied. The
match covers start address and logical length, offsets starting at zero,
bitmaps starting on a byte with zero tail bits, and a buffer that is still alive
in the same context and process. Recognition goes by buffer, not by the root's
`release` callback. PyArrow re-exports an imported array under its own callback
but passes our buffer pointers through, so `native -> PyArrow -> native` (and
chained pandas operations) stays zero-copy. Direct, moved and re-exported roots
are recognized the same way, recursively through children and dictionaries,
chunk by chunk in streams.

Recognition never trusts the struct. A consumer slice (`offset != 0`, or fewer
rows than the native buffer holds), a substituted buffer pointer or an export of
another context fails the exact match and that buffer is snapshotted as before.
Buffers that still match in the same import stay shared, so `copied_bytes` reports
exactly what was copied. Retained buffers are already charged to the context and
are not reserved again. `owned_capacity_bytes` covers owned storage in the tree.

AUTO retains matches and snapshots the rest. ALWAYS snapshots everything. NEVER
succeeds only when nothing would be copied, i.e. for unmodified own exports. Any
array with a payload byte to copy (foreign memory, a consumer slice, another
context) returns `MA_ENOTSUP` without consuming its roots. A stream fails at its
first such chunk. For this generic entry point, external headroom must cover
foreign source heaps whose capacity is unknown.

`ma_column_import_for_execution` accepts the same options and ownership
contract as `ma_column_import`. Preparing a Polars GPU count uses this hint
to snapshot an integer key, including ineligible chunks in `auto` import
mode. A plain integer values buffer of at least 8 MiB can be copied into
the admitted Metal allocation in up to 12 ranges. At most one hinted copy
uses parallel ranges at a time. It joins them before releasing the producer
or returning the column. The bitmap follows the usual snapshot path.

`ma_column_import_integer_nocopy` is a separate strict Metal entry point for
plain integer keys. Its caller supplies the allocation bounds for values and
validity and guarantees those bytes remain immutable and alive through the
Arrow producer's release. The Polars adapter establishes this by comparing
the actual buffer addresses to exact Python `bytes` owners and pinning those
owners in the Arrow array. A read-only NumPy or Arrow view can still have
writable aliases, so it cannot establish ownership by itself.

Registration checks the whole page-rounded span and binds only the logical
integer and bitmap ranges used by the kernels. Adjacent buffers that share a
page within the same owner can share one Metal registration. Each span must
fit inside its owner and one readable VM region. The short Mach region query
returns the region's extent and protections without collecting page statistics.
The adapter can snapshot an ineligible chunk in `auto` mode. [Apple's Metal buffer requirements](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29)

Each Metal resource retains the Arrow producer through its deallocator.
The context charges wrapped page capacity as borrowed storage, and these
resources bypass the writable allocation cache. The prepared key reports
logical bytes copied and shared. A large IPC bytes object backing a small
key slice stays alive in its entirety while the resource needs it.

For a prepared GPU count, the adapter uses
`ma_column_import_integer_nocopy_for_execution` when the library provides it.
It can request residency while the host prepares the remaining chunks.
On macOS 15 or later with Apple GPU family 6 support, the hint applies to
registered spans of at least 8 MiB. Up to four spans per process can hold
such requests. Release joins any outstanding request and ends its residency.
Every dispatch still declares its input resources to Metal. [Metal residency requests](https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency%28%29)

Every exported array and schema has independent native release state. Repeated
exports share immutable native payload buffers without duplicating their budget
charge. Roots, children and dictionaries can be moved under Arrow C ownership
rules. Export owners survive original columns, chunk collections and contexts;
release never frees the consumer's root struct. Native releases can run on another
thread without Python or the GIL. Inherited native handles and exports reject
use after `fork`; child cleanup avoids inherited allocator/Metal state.

All exported buffers are completed and CPU-readable, including those allocated
in shared Metal storage. GPU storage does not imply GPU execution. Array/schema
export targets must be zero-initialized or already released; live targets are
rejected without overwriting them.

## Chunks and streams

`ma_chunked_create` retains columns from the same context, requiring exact full
schema equality. It checks cumulative signed-64-bit row offsets, preserves
empty leading/interior/trailing chunks and allows a zero-chunk collection with
its schema. `ma_chunked_get_chunk` and `ma_chunked_chunk_offset` provide retained
chunk access and checked prefix offsets. No concatenation or dictionary
unification occurs. A schema is shared across chunks; dictionary values may
legitimately differ between chunks.

An exported ArrowArrayStream has its own cursor. Each returned array/schema is
independently owned and survives stream release; EOF is a released array.
Callbacks return errno-compatible errors and retain error text until the next
callback. Serialize operations on one stream; independent streams may be used
concurrently.

Stream import imports one returned array at a time (snapshotting foreign
chunks, retaining own exports) into a materialized chunk collection. The caller retains and releases the input stream. Failure rolls back
accumulated native outputs but may already have advanced that stream. There is
no rewind or partial-result publication. `max_rows` and `max_chunks` constrain
accumulation, and a hard 1,048,576-chunk limit applies to both constructors and
streams, including empty chunks. The producer may allocate an entire returned
batch before the core can reject it; this is not a guarantee of producer memory
control or a streaming algorithm with bounded total output.

## Accounting and limits

The importer plans and validates a complete array tree, then atomically reserves
all padded native output buffer capacities before payload allocation. Partial
allocation/materialization failure releases the whole unpublished result.
Streams retain previously admitted chunks and admit each next tree against the
remaining context budget. Snapshot source heaps are covered only by explicit
external headroom; `external_accounting_complete` remains false.

`ma_column_info.copied_bytes` counts logical output buffer bytes initialized by
snapshotting, including generated/rebased offsets and repacked bitmaps. It
excludes padding, schema/control copies and retained own-export buffers, so an
unmodified own export re-imports with zero. `owned_capacity_bytes` counts padded
payload capacities across that tree, retained buffers included. `normalized_empty_arrays` counts zero-length nodes
materialized recursively, including dictionary nodes when empty.

Control allocations are bounded but are not payload-budget counters: schema and
array traversal allow at most depth 64 and 65,536 nodes; schema strings are capped
at 1 MiB, each metadata blob at 16 MiB/65,536 pairs, and aggregate schema bytes at
64 MiB. Chunk collections have the separate hard count cap. These limits do not
turn the context budget into a whole-process or device-wide memory coordinator.

## Reproduction and evidence

```sh
cmake -S . -B .build/s1-arrow -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON
cmake --build .build/s1-arrow -j 6
ctest --test-dir .build/s1-arrow --output-on-failure
MA_S1_LIBRARY="$PWD/.build/s1-arrow/libmetalarrow.dylib" \
  python3 -B -m unittest discover -s tests/s1 -v
MA_S1_LIBRARY="$PWD/.build/s1-arrow/libmetalarrow.dylib" MA_S1_ARROW_STORAGE=metal \
  python3 -B -m unittest discover -s tests/s1 -p test_native_arrow.py -v
```

The [validation record](../../bench/results/s1-arrow/validation.md) covers both
reference Macs, CPU/Metal storage, sanitizer checks and the existing regressions.
Tests include pandas index/category/time-zone metadata, nested GeoArrow storage,
independent parent/child offsets, masked non-nullable child nulls, real PyArrow
streams, moved owners, producer deletion and failure atomicity. No performance
claim follows from these correctness tests.

Native [take/filter](selection.md) now runs on these columns/chunks, and
[tables](tables.md) align independently chunked columns without copying. Next S1
work includes the remaining CPU inventory beyond [sorting](sorting.md) and
[factorization](factorization.md), and qualified GPU execution. Foreign no-copy adoption, arenas/scratch reuse and cross-library
pressure coordination remain open. See [ADR 0002](../adr/0002-arrow-snapshot-ownership.md).

Protocol references: [Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html),
[Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html),
and [Arrow layouts](https://arrow.apache.org/docs/format/Columnar.html).
