# S1 factorization and dictionary encoding

The sixth S1 increment adds the plan's encoding family as native CPU code:
factorization with first-occurrence and sorted policies, and Arrow dictionary
encode/decode on columns, chunks and tables. Entry points are in
[`ma_arrow.h`](../../include/ma_arrow.h); implementation is `src/column/encode.cpp`,
over key machinery shared with [sorting](sorting.md) in `src/column/keys.cpp`. The
core still links neither Python, libarrow nor MLX, and forced GPU execution
returns `MA_ENOTSUP`. Membership remains open.

## Sorted grouping, not hashing

Factorization groups rows by sorting, as the plan suggests for graph IDs. A stable
sort by *identity* records makes equal key tuples contiguous, earliest row first.
A group starts wherever any key's record changes. There is no hash table, so no
fingerprint or cardinality cap applies; the int32 index limit of dictionary
encoding is checked before output allocation.

- **First-occurrence order** ranks groups by their earliest row, globally across chunks.
- **Sorted order** stably re-sorts those first-occurrence representatives with the
  pinned [sort comparator](sorting.md): ascending, NaN then missing last. Distinct
  values that tie under it, such as bitwise-distinct signed zeros or NaN payloads,
  therefore keep first-occurrence order.

Every result also returns `representatives`: the first-occurrence row of each
unique, in code order. Uniques are a schema-preserving take of those rows, so they
keep the key column's field, metadata and exact bits. Representatives also serve
`drop_duplicates(keep="first")` and original-row remapping.

## Equivalence and missing values

The plan pins floating-key equivalence per consumer, and the two consumers differ:

| `float_equivalence` | Pinned to | -0 vs +0 | NaN |
|---|---|---|---|
| `MA_FLOAT_EQUIVALENCE_BITWISE` | PyArrow 20 `dictionary_encode`, `unique` and `value_counts` | Distinct | A value; each payload is distinct |
| `MA_FLOAT_EQUIVALENCE_NUMERIC` | pandas `factorize` and `groupby` on numpy floats | Equal | Missing, like null |

All other types compare by exact storage: integers, decimals and temporal values
by their bits, strings and binaries bytewise. Exact 64-bit identities never pass
through float64.

A row is missing when a key is null, or NaN under `NUMERIC`; for tables, when any
key is missing. `MA_FACTORIZE_NULLS_MASK` gives missing rows a null code,
`SENTINEL` gives `-1`, and `ENCODE` makes missing one more value, as pandas
`use_na_sentinel=False` and Arrow `null_encoding="encode"` do. Codes are int64,
nullable only under `MASK`.

pandas 3.0.5 *object*-dtype `factorize` treats strings as NUL-terminated, so
`"a\x00"`, `"a"` and `"a\x00b"` become one value. Its default `str` dtype,
`ArrowDtype`, NumPy and Arrow keep them distinct, as the core does. A pandas
adapter must not route object-dtype NUL strings expecting identical codes.

## Columns, chunks and tables

`ma_column_factorize` and `ma_chunked_factorize` return codes, uniques and
representatives with global row positions. A collection of two columns' chunks
factorizes them jointly: metal-graph's sorted `np.unique` over source and
destination endpoints becomes one `SORTED` call. `ma_table_factorize` groups by
several columns, as `groupby(...).ngroup()` does. Its uniques are a table of the
key fields without root metadata.

Keys may be integer, Boolean, float32/64, decimal, temporal, string, binary, fixed
binary or null-typed. Intervals are allowed in first order only, since they have an
identity but no order. Dictionary keys must be decoded first, because unifying
dictionaries is a separate operation. Float16, nested and extension keys return
`MA_ENOTSUP`, as PyArrow 20's `dictionary_encode` does.

## Dictionary encode and decode

`ma_column_dictionary_encode` matches PyArrow 20's `dictionary_encode`. Indices are
int32 into a dictionary of the uniques, under `MASK` or `ENCODE`; `SENTINEL`
returns `MA_EINVAL`. The field keeps its name, flags and metadata, and the value
field is anonymous and nullable. Two PyArrow rules are reproduced: a non-empty
null-typed input gets a one-entry null dictionary even under `MASK`, and an
already dictionary-encoded input is returned unchanged under first order. Sorted
order is an extension; sorted re-encoding of a dictionary returns `MA_ENOTSUP`.

`ma_chunked_dictionary_encode` keeps every input chunk, including empty ones, and
all output chunks share one dictionary built across the chunks. PyArrow 20 drops
empty chunks. Shared dictionaries remain byte-identical, so later chunked take
across chunks needs no unification.

Decoding is a take of each chunk's own dictionary by its indices, so chunks with
different dictionaries decode without unification. The field keeps its name and
nullability, plus both its own metadata and the value type's. For
`dictionary<arrow.uuid>`, that keeps the extension type beside field metadata.
`ma_table_dictionary_encode` and `ma_table_dictionary_decode` replace only the
listed columns and share the rest. Root metadata is kept, as PyArrow's `set_column`
does; a pandas adapter owns any dtype descriptions it implies.

## Accounting and validation

Options, types and column lists are validated before anything is reserved.
Identity and order records, permutations, group flags, remaps and representatives
are host scratch charged to the context while the call runs. Outputs are published
together or not at all.

## Tests

`tests/native/encode_test.cpp` compares every order, null policy and equivalence
with a `std::map` reference over random int64, float64 (NaN payloads, signed zeros),
UTF-8 and Boolean columns. Columns are randomly chunked, and multi-key tables are
included. It also checks shared dictionaries and round trips, the null-type rule,
merged metadata, table column sharing, validation with an unchanged peak,
accounting and fork guards. It runs on Metal storage and under ASan/UBSan.
`tests/s1/test_native_encode.py` covers:

- Exact PyArrow `dictionary_encode`/`dictionary_decode` results for every encodable type.
- Bitwise factorization against PyArrow hashing.
- pandas `factorize` with every sort/sentinel combination.
- Multi-key `groupby(...).ngroup()` and `drop_duplicates`.
- Graph IDs against `np.unique`.
- A P1-style first-occurrence factorization.
- Table encode/decode through pandas.
- Rejections, accounting and lifetimes.

Local results on 2026-10-21, Apple M4 Max, macOS 26.6.2, Apple clang 21:

| Configuration | Result |
|---|---|
| Metal-enabled native | 20/20 ctest, including encoding on shared Metal storage |
| CPU-only native | 14/14 ctest; library links only libc++/libSystem |
| CPU ASan/UBSan native | 14/14 ctest |
| S1 Python, CPU storage | 72 tests, against the Metal-enabled and CPU-only libraries |
| S1 Arrow + encode + selection + sort + table Python, Metal storage | 67 tests |
| S0 regressions | 89 tests |

Twelve seeded mutations of the encoding code were each caught by both suites.
They covered bitwise versus numeric float identity, missing rows, first and sorted
order, multi-key grouping, the sentinel, the null-type rule, decoded metadata, the
ordered flag and representative rows. The native test gained an ordered-flag check
to catch the last of them.

These checks exposed a stale-build artifact. Make compares timestamps at
one-second resolution, so a fast mutate-and-rebuild loop can reuse old objects.
All 37 selection, table, sort and encoding mutations were therefore rerun with
forced recompilation, and every earlier conclusion held. A one-off check matched
PyArrow and pandas exactly on 4M int64 rows (1.79M distinct) and 1M strings; it
is not benchmark evidence.

There is no M1 Ultra run or hashed evidence bundle for this increment, and no
performance claim.
