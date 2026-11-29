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
   guarantees of ADR 0010 still hold for programs that call `enable()`
   without having called `install()`, or after `uninstall()`. `enable()` does
   not remove hooks that `install()` put in place.
2. **Each hook is tied to tested pandas versions.** A hook is installed only
   when pandas' version is one it was verified against (today the 3.0 series)
   and the target has the expected signature. On any other version accelerator
   mode installs the ADR 0011 entry points alone.
   `status()["accelerator_hooks"]` lists the hooks in place.
3. **Each hook delegates to pandas' original whenever it cannot reproduce it.**
   Unsupported dtypes, options and small inputs call the saved original. So
   do calls made while the interpreter shuts down, when the thread pool takes
   no more work, and merges when the native library cannot load. The saved
   originals outlive `uninstall()`, so a hooked function that code bound to a
   name before it keeps delegating to pandas.
4. **The gather**, `pandas.core.array_algos.take._take_nd_ndarray`, is the
   function behind `take`, `iloc`, Boolean filtering, reindexing and the
   reordering after a sort or merge for NumPy-backed arrays. Operation name:
   `numpy_take`.
   - A gather of at least the threshold number of elements runs in a pool of
     threads, one tile per thread: a span of the positions in a band of the
     block's columns, of at least 131,072 values. Each thread runs pandas'
     own kernel once for its tile, on same-width integers, and the kernel
     writes straight into the result and releases the interpreter lock. The
     gathered bytes are therefore exactly pandas'. A gather too small for two
     tiles stays on pandas' single call. The calling thread takes tiles as
     well and waits only for tiles a pool thread has started, so pool threads
     that a busy machine starts late do not hold it up.
   - It handles one- and two-dimensional arrays of fixed-width numeric,
     Boolean, `datetime64`, `timedelta64` and 8-byte complex values, in C or
     Fortran order.
   - Where positions are missing (`-1`) and the fill keeps the dtype, pandas'
     kernel fills each tile. Where the fill changes it, as NaN does for
     integers, pandas' two-dimensional kernels hold the interpreter lock, so
     each thread runs pandas' one-dimensional kernel column by column. Blocks
     of several columns need 32,768 positions for that. Shorter blocks,
     Fortran-ordered blocks and promotions pandas runs without a kernel of its
     own stay on pandas' single call. A fill that promotes to object stays on
     pandas' single call, as do object arrays.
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
   - pandas does not call `get_join_indexers` for a left join on the right
     frame's index, which `DataFrame.join` does by default and
     `merge(..., right_index=True, how="left")` asks for, or for a join of two
     indexes. Those are not routed; the same joins with `how="inner"` are.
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


## Amendment, 2026-11-28: hardening after review

A review of the unmerged branch on an M1 Ultra (pandas 3.0.5) confirmed the
speedups above and found these problems, all fixed in
`python/metal_arrow/pandas/` and covered by
`tests/pandas/test_accelerator_hardening.py`.

- **Wide frames were up to 4,000 times slower.** The gather handed the pool
  one task per column per slice of the positions: 30,015 tasks for `iloc` on
  300 rows of 2,000 columns, which took 395 ms against 0.33 ms on stock
  pandas. It now hands at most one tile per thread, each of at least 131,072
  values, and pandas' kernel writes each tile straight into the result. On
  the M1 Ultra, 174 cases (`iloc`, Boolean filters and `reindex` with
  missing rows on frames from 300 x 2,000 to 4,000,000 x 5, in C and Fortran
  order, with float, integer and datetime columns) ran with and without the
  hook. The 107 that ran on the threads were 1.07 to 8.5 times faster than
  stock pandas, with a median of 1.8; the others were within measurement
  noise of it. Tiles of 65,536 values had left 600,000-value gathers from
  wide frames up to 6% slower. When the hook leaves a call to pandas, as for
  a fill that changes the dtype of a block with fewer than 32,768 rows,
  deciding that costs about 8 µs. `bench/pandas_dropin/default_frame.py` has
  wide-frame cases. Every threaded pass (gathers, merge passes, group keys)
  now shares its items with the calling thread, which waits only for items a
  pool thread has started. With 16 CPU-bound processes running beside it on
  the 20-core M1 Ultra, that brought a 1,048 x 1,000 `iloc` back to stock
  speed (1.28 ms against 1.26 ms; 1.51 ms before). The group keys of a
  1M-row `groupby` still took 9 ms against 6 ms on stock pandas there,
  because a thread the system deschedules while it holds the interpreter lock
  stalls the others. Threaded passes need idle cores to pay off.
- **Interpreter shutdown raised `RuntimeError`.** In `atexit` handlers and
  threads still running after the main thread ended, the pool refuses new
  work. The gather, merge and group-key hooks now hand such calls to pandas.
- **A merge raised `OSError`** when the native library could not load,
  although the other hooks fell back. It now falls back too, unless
  `MA_PANDAS_STRICT=1`.
- **`uninstall()` broke names bound before it** (`KeyError`). The originals
  now stay saved.
- **`disabled()` saved and restored one process-wide flag**, so overlapping
  blocks in two threads could leave routing off. It now covers the thread or
  asyncio task that opens it.
- **The runner** gave a relative `__file__`, ran `-c` code outside
  `sys.modules["__main__"]` and had no `-` for standard input. It now sets up
  `__main__` as `python` does, and leaves it in place after the program's
  last line for threads and `atexit` handlers.
- **Unmeasured chips used aggressive defaults** that routed the Arrow-backed
  `argsort` from 32,768 rows, where it was up to 20 times slower than PyArrow
  on the M1 Ultra. The defaults are now the highest threshold any measured
  chip needed: the M4 Max's, and never for the Arrow-backed filter.
- **Smaller fixes.** The routing statistics lock and the installation lock
  are recreated in a forked child. `MA_PANDAS_MIN_ROWS` accepts whole
  numbers such as `1e6` and warns about other values instead of failing at
  import, and `configure()` rejects unknown operations and invalid thresholds
  before changing anything.
