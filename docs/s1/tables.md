# S1 tables over independently chunked columns

The fourth S1 increment adds native tables whose columns keep their own chunk
boundaries, as the plan's data model requires. The public C API is in
[`ma_arrow.h`](../../include/ma_arrow.h); implementation is `src/column/table.cpp`,
with table selection in `src/column/selection.cpp`. It builds on the
[Arrow column/chunk layer](arrow-columns.md) and [take/filter](selection.md).
The core still links neither Python, libarrow nor MLX.

## Representation

A table is a struct-format root schema (`+s`, carrying table metadata such as
pandas' `b"pandas"` key), one retained chunked column per root field, and an
explicit row count. `ma_table_create` borrows the schema for the call and
requires each column to exactly match its field, in order, including names,
flags and binary metadata. Every column must have `num_rows` rows and belong to
the context. A table with zero columns still has `num_rows` rows.

Columns are never rechunked to agree. **Aligned ranges** are the nonempty intervals
between the union of all column chunk boundaries; each lies inside exactly one
chunk of every column. `ma_table_get_range` returns a range's rows plus, per column,
the containing chunk and the range's first row within it. That lookup serves
kernels that process aligned logical ranges. At most `MA_ARROW_MAX_CHUNKS` ranges
are admitted; more return `MA_EOOM`. The boundary list is a control allocation
outside payload counters, bounded like chunk lists.

## Alignment without copying

`ma_table_export_stream` emits one record batch per aligned range. Each batch child
is an Arrow C **offset view** of an existing chunk: it shares that chunk's buffers
and dictionary, with `offset` set to the range's position in the chunk and an exact
slice null count. Struct children keep their full extent, because Arrow applies a
struct parent's offset to them. No payload is copied or concatenated. Batches and the
stream outlive the table and context handles. Callbacks on one stream are serialized
by the caller; independent streams have independent cursors.

Empty ranges are never emitted, so a zero-row table yields only end of stream with
its schema. PyArrow 20's table batch reader instead emits empty batches at empty-chunk
positions; batch boundaries otherwise agree, and logical rows always agree. Avoiding
empty offset slices also sidesteps the PyArrow 20 empty-sliced-chunk failure recorded
in S0. Batches with zero columns carry only a row count.

`ma_table_import_stream` snapshots a record batch stream under the
[stream import rules](arrow-columns.md#chunks-and-streams). The schema must be a
struct and no batch may contain null rows: a record batch has no row validity, and
Arrow consumers reject null struct rows as batches. Every column is chunked by batch,
including empty batches; aligned ranges then omit the empty ones.

Explicit coalescing is the only copying form of alignment. `ma_chunked_combine`
gathers every chunk, in order, into one owned chunk, and `ma_table_combine` does so
for every column. The copy is reported through `ma_column_info.copied_bytes`.
Chunks with differing dictionaries return `MA_ENOTSUP` unless byte-identical,
as for chunked take; unification remains a separate operation.

## Table selection

`ma_table_take` and `ma_table_filter` apply the [chunked selection rules](selection.md)
to every column. Indices are validated once against the table rows before any column
allocates. Take output gives every column one chunk per indices chunk, so the output
is aligned. Filter output keeps each column's own chunks, so independent chunking
survives. A zero-column table's take produces one row per index, with index chunks
as its ranges. PyArrow 20 returns zero rows for that take.

A table row has no validity, so a null index or emitted null selection adds a null
to every column. That returns `MA_EINVAL`, before any allocation, if any field lacks
`ARROW_FLAG_NULLABLE`. PyArrow 20 instead returns a non-nullable field containing
nulls. Failure in any column, such as a dictionary conflict, releases the columns
already built and publishes no table.

## Tests

`tests/native/arrow_table_test.cpp` checks range lookups and offset views that share
chunk buffers. It covers streams outliving their table, stream round trips, null-row
batch rejection, and selection and coalescing results and chunking. It also checks
validation without allocation, including an unchanged peak, plus zero-column and
zero-row tables, the range limit (600,000 interleaved chunks per column) and fork
guards. `tests/s1/test_native_table.py` uses PyArrow as producer, consumer and
oracle. It covers metadata-exact round trips and zero-copy buffer identity, range
lookups against an independent boundary computation, and pandas frames under
independent rechunking. Randomized nested, string, Boolean and dictionary tables are
checked against PyArrow take/filter. Further cases cover GeoArrow batches, PyArrow
reader import, zero-column/zero-row tables, coalescing, distinct chunk dictionaries,
lifetimes and invalid arguments.

```sh
cmake --build .build/s1 -j 6 && ctest --test-dir .build/s1 --output-on-failure
python3 -B -m unittest discover -s tests/s1 -v
PYTHONPATH=python MA_S1_ARROW_STORAGE=metal python3 -B -m unittest discover -s tests/s1 -p "test_native_*.py" -v
```

Local results on 2026-10-20, Apple M4 Max, macOS 26.6.2, Apple clang 21:

| Configuration | Result |
|---|---|
| Metal-enabled native | 16/16 ctest, including tables on shared Metal storage |
| CPU-only native | 12/12 ctest; library links only libc++/libSystem |
| CPU ASan/UBSan native | 12/12 ctest |
| S1 Python, CPU storage | 52 tests, against the Metal-enabled and CPU-only libraries |
| S1 Arrow + selection + table Python, Metal storage | 47 tests |
| S0 regressions | 89 tests |

Eight seeded mutations of the table code were each caught by both suites, except
null-row batch rejection, which PyArrow cannot produce and the native test catches.
Two had initially survived: ignored zero-column boundaries, and rejection only after
a rolled-back allocation. Both exposed test gaps, now closed. The Python rejection
helper checks the peak as well as final counters. There is no M1 Ultra run or hashed
evidence bundle for this increment yet, and no performance claim.
