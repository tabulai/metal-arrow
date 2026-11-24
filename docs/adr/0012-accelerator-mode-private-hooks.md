# ADR 0012 — Accelerator mode may hook pandas' private internals

Status: accepted by the owner, 2026-11-23. For accelerator mode only, it
reverses decision 1 of [ADR 0010](0010-pandas-zero-hack-rescope.md).
`metal_arrow.pandas.enable()` keeps the scope of ADR 0010 and
[ADR 0011](0011-pandas-accelerator-mode.md).

## Context

ADR 0010 retired every patch of pandas' private relational and `BlockManager`
internals because such hooks are tied to pandas versions, covered few cases,
and rebuilt pandas objects at every step. ADR 0011 then added accelerator mode
and native sorting for pandas' default NumPy-backed columns within that rule.

Two measurements showed where the rule stops the owner's goal of faster
unchanged pandas code.

- After ADR 0011, a 16,777,216-row `sort_values` took 0.59 s, of which the
  native sort was 39 ms. The rest was pandas gathering the columns into the
  new order, one thread at a time.
- Merges, group-bys and Boolean filters on a default frame reach none of the
  five entry points ADR 0011 allows.

The owner was asked whether accelerator mode may patch pandas' private
internals for take, merge and group-by, and answered yes.

## Decision

1. **Accelerator mode may install hooks on private pandas internals.**
   `install()`, `%load_ext metal_arrow.pandas` and
   `python -m metal_arrow.pandas` install them. `enable()` does not, so the
   guarantees of ADR 0010 still hold for programs that call `enable()`.
2. **Each hook is tied to tested pandas versions.** A hook is installed only
   when pandas' version is one it was verified against (today the 3.0 series)
   and the target has the expected signature. On any other version accelerator
   mode installs the ADR 0011 entry points alone.
   `status()["accelerator_hooks"]` lists the hooks in place.
3. **Each hook delegates to pandas' original whenever it cannot reproduce it.**
   Unsupported dtypes, options and small inputs call the saved original.
4. **The gather**, `pandas.core.array_algos.take._take_nd_ndarray`, is the
   function behind `take`, `iloc`, Boolean filtering, reindexing and the
   reordering after a sort or merge for NumPy-backed arrays. Operation name:
   `numpy_take`.
   - A gather of at least the threshold number of elements runs on slices of
     the positions in a pool of threads. Each thread calls pandas' own kernel,
     which releases the interpreter lock, on same-width integers. The gathered
     bytes are therefore exactly pandas'.
   - It handles one- and two-dimensional arrays of fixed-width numeric,
     Boolean, `datetime64`, `timedelta64` and 8-byte complex values, in C or
     Fortran order.
   - Where positions are missing (`-1`), each thread lets pandas fill its
     slice, and the result has the dtype pandas promotes to. A fill that
     promotes to object stays on pandas' single call, as do object arrays.
   - It uses no GPU. Gathers are bound by memory, and the M4 Max's twelve
     performance cores are the right tool. The pool uses three quarters of the
     logical cores, at most 16.
5. **Merge key matching**, `pandas.core.reshape.merge.get_join_indexers`, turns
   the keys of `merge` and `join` into row positions. Operation name:
   `numpy_join`.
   - It is routed for one key of integer, `datetime64` or `timedelta64` values
     with the same dtype on both sides, `how="inner"` or `"left"`, without
     `sort=True`, when the keys on the right are unique. Unsigned 64-bit keys
     are not routed.
   - The native unique-key lookup, on the GPU, returns for every left row the
     position of its key on the right or -1. That is pandas' left join. For an
     inner join several threads drop the unmatched rows.
   - The lookup itself finds right keys that repeat and hands the merge back
     to pandas.
   - The same increasing keys on both sides stay on pandas, which recognizes
     them and matches nothing. A sample of 1,024 keys decides.
   - Several keys, outer and right joins, float and text keys and keys of
     different dtypes stay on pandas.
6. **Group keys**, `pandas.core.algorithms.factorize`, turns a key into codes
   and its distinct values for `groupby`, `pivot_table`, `crosstab`,
   `Categorical` and `pd.factorize`. Operation name: `numpy_factorize`.
   - It is routed for `sort=True`, the default of `groupby`, on a
     one-dimensional integer array whose values span at most twice the row
     count. Unsigned 64-bit keys are not routed.
   - A table with one entry per possible value replaces pandas' hashing and
     sorting. Threads mark the values that occur, number the marked entries in
     order and look every row's value up. It uses no GPU.
   - Keys in first-seen order (`sort=False`), keys with a wider range and
     other dtypes stay on pandas. So do the combining of several group keys,
     which pandas hashes, and the aggregation.
   - The native `ma_chunked_factorize` runs on the CPU and was slower than
     pandas' hash table, so it is not used.

## Consequences

- **Default-frame sorts are an order of magnitude faster again.** On the M4
  Max at 16,777,216 rows and five columns, `sort_values` went from 1.95 s on
  stock pandas to 97 ms with one integer key (0.59 s with the sort alone), and
  from 8.74 s to 129 ms with two keys. Selecting rows by position went from
  551 ms to 59 ms and a Boolean filter from 72 ms to 24 ms.
- **Merges with a lookup table are faster.** At the same size, against a table
  of 1,887,436 customers, a left merge went from 630 ms to 45 ms and an inner
  merge from 409 ms to 74 ms.
- **A group-by gains what its key step cost.** `groupby(customer_id).size()`
  went from 434 ms to 49 ms. With a sum and a mean it went from 794 ms to
  405 ms, nearly all of it pandas' aggregation on one thread. With two keys it
  went from 3.19 s to 2.78 s, because pandas combines the keys through a hash
  table and a sort of its own.
  [All cases](../../bench/results/pandas-accelerator/README.md)
- **Version coupling returns, by choice.** A pandas release outside the tested
  series loses the hooks until they are verified against it. The signature
  check and the version gate fail closed.
- **`enable()` and `install()` now differ.** `enable()` is the ADR 0010 scope
  plus NumPy-backed sorting. `install()` is that plus the hooks in this record.
- **Each hook has its own threshold.** On the M4 Max the gather is routed from
  524,288 gathered elements (rows times columns in the block), merge key
  matching from 1,048,576 rows on both sides together, and group keys from
  524,288 rows. They were measured with the main thread busy for 200 ms before
  each call, so that the GPU and the pool's threads had gone idle, and each
  came out the same in two runs. The merge and group-key thresholds come from
  the inputs pandas handles fastest, sorted merge keys and a key with 50
  distinct values. Unsorted merge keys and keys with many distinct values
  would gain from fewer rows.
- **Equal counts can change places in a group-by `value_counts`.** pandas
  orders the values inside each group with an unstable sort, which accelerator
  mode replaces with the stable native sort (ADR 0011). Seven of 6,000
  randomized group-by cases differed from stock pandas in this way only.
- **Verification.** Thirty tests in `tests/pandas/test_accelerator.py` cover
  accelerator mode: seven the gather, six the merge hook and five the
  group-key hook. Randomized comparisons with stock pandas found no mismatch
  in 6,000 group-bys and other uses of `factorize` (2,541 with counted keys),
  6,000 merges (1,535 matched natively), 3,000 row selections (2,339 through
  the threaded gather) and 1,500 sorts. pandas' own test suite was not run: it
  needs `hypothesis`, which no Python environment on the development machine
  has.
