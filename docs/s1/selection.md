# S1 schema-preserving take and filter

The third S1 increment connects native CPU selection to the
[Arrow column and chunk layer](arrow-columns.md). The public C API is in
[`ma_arrow.h`](../../include/ma_arrow.h); implementation is
`src/column/selection.cpp`, with host bit/arithmetic kernels shared with the raw
primitives in `ma/detail/cpu.hpp`. The core still links neither Python, libarrow
nor MLX. This is the native CPU reference path; it is not a performance claim.
Null, Boolean, fixed-width and struct trees, including dictionary codes, later
gained [forced-GPU routes](gpu-columns.md) that match it exactly.

| Function | Output |
|---|---|
| `ma_column_take` | Rows of values at integer indices, in index order |
| `ma_column_filter` | Rows whose Boolean selection is true, in row order |
| `ma_chunked_take` | One output chunk per indices chunk; indices address logical rows across all value chunks |
| `ma_chunked_filter` | One output chunk per values chunk; selection chunking may differ |

## Semantics

Every layout admitted by import is selectable, recursively: null, Boolean,
fixed-width (including fixed binary, decimal and temporal storage), binary/string
and large variants, list/large-list/fixed-size-list, struct and dictionary.
Outputs reuse the values schema object: format, names, flags, binary metadata,
children, dictionary types and ordering are exact. Snapshots are normalized at
offset zero, so outputs are too.

Indices are any non-dictionary signed or unsigned 8–64 bit integer column. Null
indices produce null rows. Negative or out-of-range indices return `MA_EINVAL`.
Selections are Boolean columns with exactly the values' row count;
`MA_NULL_SELECTION_DROP` omits null selection rows and
`MA_NULL_SELECTION_EMIT_NULL` emits null rows. `null_selection` is a `uint32_t`
so that any caller value is defined and validated.

Each output node's own null slots have zero fixed-width payload, zero Boolean
value bits and empty variable-width segments, even where the source slot held
bytes or a nonempty null list segment. Unused bitmap bits are zero; all-valid
output omits its bitmap. Children of a null parent keep the selected child slots.
Where the selection introduces the parent null, they are child nulls, matching
PyArrow's struct take. Masked physical child nulls are allowed even for a
non-nullable child field, as at import.

Introducing a null into a root field without `ARROW_FLAG_NULLABLE` returns
`MA_EINVAL`; existing source nulls still propagate because import preserves,
rather than validates, that flag. A record batch imports as a non-nullable
struct root, so null indices into a batch are rejected. PyArrow 20 instead
returns a schema that claims non-null and contains nulls, or for a table
take pushes nulls into each child column. [Table take](tables.md#table-selection)
adds a null to every column, under the same nullability rule for each field.

## Dictionaries and chunks

Dictionaries are retained from the input by reference; they are never copied or
unified. An output chunk drawing on value chunks with different dictionaries
returns `MA_ENOTSUP` unless those dictionaries are byte-identical normalized
trees, such as snapshots of chunks sharing one PyArrow dictionary. Logically
equal dictionaries whose null slots hold different bytes do not qualify.
Unification is a separate operation with its own memory cost; PyArrow unifies
implicitly. A filter output chunk keeps its own value chunk's dictionary, even
when empty. With no value chunk at all, null indices receive a canonical empty
dictionary.

Chunked filter preserves value-chunk boundaries, including empty results.
PyArrow 20 instead emits one chunk per aligned value/selection piece and drops
empty pieces; logical rows agree. Chunked take preserves indices-chunk
boundaries, including empty chunks, as PyArrow does. Zero index chunks produce
a zero-chunk result that keeps the values schema.

## Validation, accounting and limits

All arguments, index ranges and introduced nulls are checked before any output
allocation, including every chunk of a chunked take. A 32-bit offset total
above `INT32_MAX` returns `MA_EOVERFLOW` before allocation; the large variants
allow up to `INT64_MAX`. Dictionary conflicts are found while planning their
output chunk. All inputs must belong to the operation context. CPU runs
natively. GPU runs the [GPU column routes](gpu-columns.md) for the layouts they
cover and returns `MA_ENOTSUP` otherwise. AUTO takes the GPU route above a fixed
row threshold and reruns on the CPU when that route refuses
([AUTO routing](gpu-execution.md#auto-routing)). Calls on inherited handles after `fork`
return `MA_ESTATE`.

Selected rows are named in one of two forms:

- **Picks:** one logical source row per output row. A take uses picks. 64-bit
  index columns are read in place, with no copy; narrower ones are widened once.
- **Runs:** ordered, coalesced runs of source rows. Combine uses one run per
  chunk.

A filter uses whichever form needs less scratch, estimated from the run starts
in its selection words. Variable-width and fixed-size-list nodes gather runs; a
take or sparse filter converts its picks into runs once per output tree for
them. Struct children share their parent's selection rather than copying it per
field.

Host scratch proportional to rows is reserved against the context while the
call runs:

| Scratch | Size |
|---|---|
| Widened indices (8-, 16- and 32-bit) | 8 bytes per index row |
| Filter picks | 8 bytes per selected row, plus one bit per row when null selections are emitted |
| Run lists | 24 bytes per run |
| Chunk ids for a sparse take, when the values span 2 to 65536 chunks | 1 or 2 bytes per pick |
| Contiguous copy of a node's chunks, for a dense take over several chunks | the node's value and validity bytes, held until that column's take finishes |
| Output validity of a picks node that can have nulls | 1 bit per row, gathered while planning; released at once if the node has none |

Each output array tree is planned and reserved atomically before payload
allocation, as for import. Chunked outputs are admitted one output chunk at a
time; failure releases every unpublished chunk and publishes nothing. Because
scratch amounts depend on the form, which allocation fails under a nearly
exhausted budget can differ from earlier versions. Validation errors still come
first, before any scratch exists.

Index columns are checked 64 rows at a time. At the first failing block a
row-by-row scan reports exactly the first failing row, as before. Each source
array's buffers are resolved once per output node, not once per row or run, and
a directory of row buckets finds the chunk of a logical row in constant time.
A take touching at least a quarter as many rows as several chunks hold, over no
more chunks than it has picks (or 64), gathers instead from a contiguous copy of
each node's chunks. The copy is built once per column, shared by every index
chunk of that column, and released when the column's take finishes. It costs
less than locating every pick's chunk; PyArrow concatenates chunked values in
the same way.
Bitmaps are read and written a word at a time at any bit offset. Output bitmaps
and fixed-width values are written in full, so they skip the zero fill. Null
slots are still zero.

`ma_column_info` for a selection output reports `copied_bytes` as the logical
buffer bytes the operation wrote, including offsets and bitmaps.
`owned_capacity_bytes` covers the complete tree, including retained dictionaries;
memory counters charge a retained dictionary once, through its original
allocation. `normalized_empty_arrays` counts zero-length nodes the operation
materialized.

## Performance rewrite

The CPU routes were rewritten on 2026-10-21, in two passes.

- **First pass.** A profile of the run-list version showed per-run buffer
  validation dominating: a fork-guard `getpid` call for every row of a random
  take, plus coalescing and filling 24-byte runs twice per row. This pass
  introduced picks, runs, resolved parts and word-wise bitmaps.
- **Second pass.** It addressed multi-chunk takes and combines, which still
  trailed PyArrow:
  - per-pick calls into the part table are now inline;
  - dense takes over several chunks gather from a contiguous copy;
  - the zeroing of null slots in runs uses typed stores;
  - `load_bits` reads full words with a fixed-size load.

Both passes keep every observable result.

**Verification.** An out-of-tree differential compared the original and final
libraries in separate processes, call by call, on seeded random inputs.

- **Inputs:** every importable layout, sliced inputs, garbage under nulls, up to
  66000 chunks with runs of empty chunks, every index type and every error kind.
- **Checks:** statuses, messages, every buffer byte, accounting and which
  dictionary each output retains.
- **Result:** all 78,216 calls matched, on CPU and Metal storage, plainly and
  with poisoned contexts. Read-only multi-agent reviews of each pass found no
  output defect.

**New tests.**

- Poisoned registrations of the selection, table and encode suites.
- Precedence across 64-row blocks and garbage under null index slots.
- Narrow negative and high unsigned indices.
- Takes over 3, 300 and 70000 chunks, in short, mid-size and dense forms.
- Byte-level checks of runs-form outputs at every typed width.
- The scratch each form holds, the reuse of a contiguous copy across index
  chunks, and the exact quarter threshold.
- Unit tests of the bitmap helpers.

All 39 seeded mutations of the new code are caught by the native tests.

**Measurements.** [Local M4 Max measurements](../../bench/results/s1-cpu-selection/m4/comparison.md)
compare the original and final versions: medians of 20 warm calls, one thread,
CPU storage, in milliseconds at 64M rows. The [first pass](../../bench/results/s1-cpu-selection/m4/first-pass/comparison.md)
and the [second pass's gains](../../bench/results/s1-cpu-selection/m4/multi-chunk.md)
have their own records.

| Case | Original | First pass | Final | PyArrow 20 |
|---|---|---|---|---|
| column take, int64 with nulls | 3122.5 | 297.0 | 307.9 | 435.2 |
| chunked take, float64, 8 value and 4 index chunks | 4386.9 | 512.4 | 345.6 | 473.7 |
| column filter, half selected | 1362.4 | 80.1 | 74.2 | 280.9 |
| chunked filter, Boolean, emitting nulls | 1398.4 | 104.4 | 101.2 | 287.4 |
| chunked combine, dictionary codes | 77.1 | 20.4 | 13.5 | 15.0 |
| table take, 4 columns | 16001.8 | 1847.0 | 1159.2 | 1587.4 |
| table filter | 5394.5 | 316.4 | 287.6 | 480.7 |
| table combine | 481.6 | 84.8 | 56.2 | 84.8 |

**Against the original.** Selection is 5.7-18.8x faster at every size measured.

**Against PyArrow.** At 16M and 64M rows every case beats PyArrow:

- takes by 1.37-1.49x;
- filters by 1.66-3.86x;
- combines by 1.11-1.51x.

At 1M rows PyArrow is still ahead on multi-chunk takes (by 1.15-1.25x) and on
combines (by 1.4-1.7x), where fixed costs and null-slot zeroing, which PyArrow
does not do, dominate.

**Noise.** The single-chunk column take reads 4% slower than in the first pass.
Bisecting showed this to be code layout: built with 64-byte loop alignment, the
first-pass source runs at the same speed as the final one. Sorting and
inversion, which neither pass touched, moved by at most 4%.

## Tests

`tests/native/arrow_selection_test.cpp` checks exact payload/bitmap bytes, shared
dictionary storage, scratch charging, offset overflow before allocation,
dictionary identity, threads, fork guards and 300 randomized
`list<struct<int32, utf8>>` rounds against an independent reference model. Those
rounds include sliced parents, a nonzero first child offset and nonempty null
segments. `tests/s1/test_native_selection.py` uses `pyarrow.compute` as an
oracle across every imported layout and index type, randomized nested and
chunked inputs with independent boundaries, pandas and GeoArrow metadata, and
failure atomicity.

```sh
cmake --build .build/s1 -j 6 && ctest --test-dir .build/s1 --output-on-failure
python3 -B -m unittest discover -s tests/s1 -v
MA_S1_ARROW_STORAGE=metal python3 -B -m unittest discover -s tests/s1 -p "test_native_[aest]*.py" -v
```

Local results on 2026-10-20, Apple M4 Max, macOS 26.6.2, Apple clang 21:

| Configuration | Result |
|---|---|
| Metal-enabled native | 14/14 ctest, including selection on shared Metal storage |
| CPU-only native | 11/11 ctest; library links only libc++/libSystem |
| CPU ASan/UBSan native | 11/11 ctest |
| S1 Python, CPU storage | 40 tests, against the Metal-enabled and CPU-only libraries |
| S1 Arrow + selection Python, Metal storage | 35 tests |
| S0 regressions | 89 tests |

Six seeded source mutations of the selection code were each caught by at least one
suite. Null-payload zeroing is visible only to the byte-level native test,
because PyArrow equality ignores null slots. macOS blocks loading the ASan
runtime into the hardened Python interpreter, so the PyArrow differential tests
ran unsanitized; the native randomized test covers the sanitized build. Unlike
earlier increments, there is no M1 Ultra run or hashed evidence bundle for this
increment yet.
