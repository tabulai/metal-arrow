# S1 stable sorting and permutation inversion

The fifth S1 increment adds the plan's ordering family as native CPU code: stable
key/value radix sorting, Arrow-compatible `sort_indices` on columns, chunks and
tables, and exact permutation inversion. Raw-buffer primitives are in
[`ma_runtime.h`](../../include/ma_runtime.h). Column, chunk and table entry points
are in [`ma_arrow.h`](../../include/ma_arrow.h). The kernels live in
`src/cpu/sort.cpp`; Arrow keys, shared with [factorization](factorization.md), are
in `src/column/keys.cpp`, and the sort entry points in `src/column/sort.cpp`. The core still
links neither Python, libarrow nor MLX. The raw sort and inversion primitives later
gained [forced-GPU routes](gpu-execution.md). Column, chunk and table sorts with
numeric, temporal, decimal, Boolean, dictionary and null keys, and inversion of
index columns, followed as [GPU column routes](gpu-columns.md). Forced GPU sorts
with string or binary keys, fixed-size included, return `MA_ENOTSUP`.

## Raw primitives

`ma_cpu_sort_pairs` is a stable LSD radix sort of unsigned 4- or 8-byte keys by
their low `key_bits` bits. Values of width 1, 2, 4, 8 or 16 move with their
keys exactly; without values it returns the sorting permutation as uint64
positions. A key with a bit above `key_bits` returns `MA_EINVAL` before anything
is reserved. One read pass builds every digit histogram, because digit
populations do not depend on record order. A digit shared by every key costs no
scatter pass, so keys with constant high bytes sort in fewer passes.

`ma_cpu_invert_permutation` inverts a complete permutation of `[0, length)` in
the same unsigned width. Out-of-range or repeated entries return `MA_EINVAL`
before output allocation. These are the shapes that graph construction and
permutation maps consume directly.

## Arrow sort semantics

`ma_column_sort_indices`, `ma_chunked_sort_indices` and `ma_table_sort_indices`
return a non-nullable uint64 column of logical row positions. Equal keys keep
input order. The comparator is pinned to PyArrow 20:

| Case | Rule |
|---|---|
| Null placement | `MA_NULLS_AT_END` or `MA_NULLS_AT_START`, independent of direction |
| Floating NaN | Between nulls and values on the null side, in either direction; all payloads tie |
| Signed zero | `-0` ties with `+0` and keeps input order |
| Integers, decimal, temporal | Mathematical order of the signed or unsigned storage; intervals are rejected |
| Boolean | `false` before `true` |
| String, binary, fixed binary | Bytewise; a proper prefix sorts first |
| Dictionary | By value: entries ranked ascending with NaN above every value, then ranks follow the order |
| Tables | Lexicographic over keys, first most significant; one null placement for all keys |

The dictionary NaN rule differs from plain floats. PyArrow 20 ranks dictionary
values with an ascending, nulls-last sort and then orders the ranks, so a
dictionary NaN follows the values rather than the null placement. The core
reproduces that per operation instead of applying one total order everywhere.
Dictionaries of all chunks are ranked together. PyArrow 20 rejects chunked
dictionary sorting and dictionary table keys; the core applies the same
single-array rule there, and tests compare against an independent statement of it.

Float16, nested, union, interval and extension-typed keys return `MA_ENOTSUP`,
as do nested dictionaries. Extension storage is not reinterpreted as logical
values without a registered adapter, which PyArrow 20 also refuses for
`arrow.uuid`. PyArrow 20 can sort structs; the core does not yet. A table sort
needs one or more keys, as in PyArrow.

## Algorithm and accounting

Each key stably reorders one shared permutation, least significant key first.
Fixed-width and dictionary keys become little-endian records: order-preserving
value bytes, inverted for descending order, then a class byte for value, NaN or
null under the placement. Signed integers flip their sign bit. Floats
canonicalize `-0` and map their bits to an unsigned order, and NaNs collapse to
one class. The records go through the radix sort. Variable-width and fixed binary
keys use a stable bottom-up merge sort over byte views on the CPU, which the plan
permits for strings beyond graph IDs. Dictionary keys first rank all distinct
dictionary entries, then sort fixed records of rank plus class.

Record arrays, merge buffers, views, dictionary ranks and seen-bitmaps are host
scratch charged to the context while the call runs. The output is reserved and
allocated after every key type and option has been validated. Digit histograms
(at most 33 x 256 counters) are bounded control allocations.

## Permutation inversion on columns

`ma_column_invert_permutation` and `ma_chunked_invert_permutation` follow PyArrow 20's
`inverse_permutation`: `out[indices[i]] = i`, typed like the indices, one row per
index row. Null indices are skipped and unwritten rows are null. Chunked indices
give global positions. Unlike PyArrow, a repeated index returns `MA_EINVAL`,
because the plan admits no last-writer-wins scatter. PyArrow 20 lets the last
duplicate win. Unsigned index types are accepted; PyArrow 20 has no unsigned
kernel. An index type too narrow for the positions returns `MA_EOVERFLOW`, where
PyArrow reports an invalid argument.

## Tests

`tests/native/sort_test.cpp` checks the raw primitives against `std::stable_sort`
with 16-byte payloads, skipped digits, key-bit rejection and inversion. It sorts
random int64, float64 (several NaN payloads, signed zeros, infinities,
subnormals), UTF-8 and Boolean columns, single and randomly chunked, under every
order and placement. It also covers random multi-key tables and cross-chunk
dictionaries. The oracle is a comparator over the original values, never the
record encoding. Validation, accounting and fork guards complete it; the same
test runs on Metal storage and under ASan/UBSan.

`tests/s1/test_native_sort.py` compares exact permutations with `pyarrow.compute`
for every sortable type, sliced, under all order and placement combinations. It
also covers randomized stability, chunked and multi-key tables with independent
chunks, and a pandas `sort_values(kind="stable")` reproduced through native sort
and table take. Inversion is checked against PyArrow and a reference, and raw
primitives against NumPy's stable argsort. Unsupported and invalid requests are
rejected with an unchanged peak where nothing is reserved.

Local results on 2026-10-21, Apple M4 Max, macOS 26.6.2, Apple clang 21:

| Configuration | Result |
|---|---|
| Metal-enabled native | 18/18 ctest, including sorting on shared Metal storage |
| CPU-only native | 13/13 ctest; library links only libc++/libSystem |
| CPU ASan/UBSan native | 13/13 ctest |
| S1 Python, CPU storage | 61 tests, against the Metal-enabled and CPU-only libraries |
| S1 Arrow + selection + sort + table Python, Metal storage | 56 tests |
| S0 regressions | 89 tests |

Eleven seeded mutations of the sort code were each caught by both suites. They
covered NaN and signed-zero handling, direction, merge and radix stability,
dictionary tie ranks, duplicate inversion, sign transforms, key order, prefix
order and key-bit checks. A one-off check also matched PyArrow exactly on
4M-row int64 and float64 columns and 1M strings. That run is not benchmark
evidence, and this increment makes no performance claim. There is no M1 Ultra
run or hashed evidence bundle yet.
