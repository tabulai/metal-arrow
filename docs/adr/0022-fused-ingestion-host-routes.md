# ADR 0022 — Fused ingestion: host routes that compute from caller memory

Status: proposed, 2026-11-24. It adds a route beside the snapshot import of
[ADR 0002](0002-arrow-snapshot-ownership.md) and follows the fusion rule of
[ADR 0009](0009-route-composition-and-command-buffer-fusion.md). It does not
change what the runtime retains, wraps or caches.

## Context

The owner asked for `cum_sum`, the integer `where` operations and `rank` to
run at least twice as fast from a Polars column to a Polars result.

A stage profile at 16,777,216 rows on the M4 Max showed where the time went.
Every route first copied each column it read into native storage, as ADR 0002
requires of an import.

| Call | Total | Copying columns in and results out |
|---|---:|---:|
| `count_where` on the GPU | 2.4 ms | 1.35 ms |
| `filter_where`, one column, on the GPU | 3.3 ms | 1.3 ms |
| `filter_where`, four columns, on the GPU | 8.6 ms | 5.2 ms |
| `project` of one `if_else`, on the GPU | 7.9 ms | 3.9 ms |
| `cum_sum` through `primitives.exclusive_scan_u64` | 5.8 ms | about 4 ms |

One 128 MiB column takes 1.35 ms to copy. The kernels themselves already run
near the machine's memory bandwidth, about 230 GB/s for a pass that only
reads, so a faster kernel could not halve these calls. The copy had to go.

The adopted plan keeps foreign buffers out of native storage: an unproven
foreign buffer gets a fresh validated snapshot on every call, and zero-copy
adoption needs proof of immutability and lifetime for every buffer. Wrapping
Polars or NumPy memory for the GPU is therefore not available. A snapshot is
itself a read of the caller's memory during the call, under the caller's
agreement not to write to it meanwhile.

## Decision

1. **Add host routes: synchronous entry points that compute straight from
   caller memory.** A host route takes `ma_host_view` descriptions of
   fixed-width values (pointer, length, width, signedness and an optional
   validity bitmap), reads them in place during the call and returns owned
   buffers of the context. Its contract is the one `ma_buffer_copy_from_host`
   already has: the bytes are readable and stable until the synchronous
   return. Nothing of an input is retained, wrapped for Metal or cached, so
   ADR 0002's storage rules and the plan's rule against foreign zero-copy
   stand unchanged.
2. **A host route returns what the snapshot route returns.** It reads the
   same bytes under the same no-concurrent-write agreement and skips only the
   copy. Results are exact-sized, as ADR 0009 requires: no route reserves an
   output at an upper bound and trims it.
3. **A caller that breaks the agreement gets a wrong result or an error, never
   a write outside a buffer.** `count_where` and the select read each input
   once. `filter_where` fixes its output sizes from a bitmap written in its
   first pass, so its second pass cannot write more than was counted.
   `cum_sum` reads its input twice and writes a fixed-size output. `rank`
   reads its keys up to four times. It checks every table index against the
   extent it measured and every bucket's fill against the count it took, and
   returns `MA_EINVAL` if a key leaves that extent or would overfill a bucket.
4. **Five routes**, declared in `include/ma_arrow.h`:
   - `ma_host_count_where`: the count of `ma_chunked_count_where`, for the
     eight integer types, with an optional validity bitmap.
   - `ma_host_filter_where`: the selected rows of any number of fixed-width
     columns without nulls, the key optionally nullable.
   - `ma_host_select_where`: `when_true` or `when_false` per row, by an
     integer comparison on a key.
   - `ma_host_cum_sum`: wrapping running sums of 4- and 8-byte integers.
   - `ma_host_rank`: the five rankings of Polars' `Series.rank` for integer
     keys.
   The first four run on the CPU and refuse `MA_EXECUTION_GPU`. `rank` runs
   on the CPU unless its keys call for the library's sort.
5. **`rank` counts narrow keys and sorts wide ones on the host, by as few
   bytes as decide the order.** Keys spanning at most 65,536 values are
   counted in three passes. Other keys are sorted by a 32-bit prefix: the
   offset from the smallest key when that fits 32 bits, and otherwise its top
   32 bits, with the rows whose prefixes tie ordered by their whole keys.
   - One pass over the keys counts, and a second scatters (prefix, row) pairs
     into 256 buckets by the top eight bits of the prefix. A bucket fits a
     core's cache. The core that takes it sorts it in three radix passes and
     settles its ties.
   - A bucket's ranks go back into the bucket first, grouped by the stretch of
     rows each belongs to. A last pass per stretch of rows writes them to the
     result. Writing each rank straight to its row has every core writing all
     over the result, and the cores then spend their time taking cache lines
     from each other.
   - Dense keys such as row ids give every scatter shares of one size, whose
     write positions fall into a few sets of the cache. Such a scatter
     collects each share's entries in a line of its own and writes them out
     eight at a time.
   - A sample of 1,024 keys decides beforehand whether prefixes are worth
     trying. When they are not, when a bucket would hold more than a
     thirty-second of the rows, or when more than 1,024 rows share a prefix,
     the keys go to the library's radix sort instead. In a Metal context that
     sort runs on the GPU: by prefix, with the host settling ties while the
     GPU inverts the positions, or by whole 64-bit offsets.
   - `MA_EXECUTION_GPU` always takes the library's sort on the GPU.
6. **The Polars adapter uses the host routes for `execution="cpu"` and
   `"auto"`** when every column involved is a single chunk of a fixed-width
   type without nulls (a nullable key is fine for the count and the filter).
   Anything else takes the snapshot route as before. `execution="gpu"` keeps
   the snapshot and the GPU kernels. `project` takes the host route when every
   expression is `if_else(column <cmp> integer, column, column)` and its
   signed integer literal can be compared with the key by the projection DAG.
   `cum_sum` and `rank` are new adapter functions and `s.ma` methods.

## Consequences

- **Speed.** Measured in one run against the routes they replace, back to
  back at 16,777,216 rows: `cum_sum` 5.72 ms to 1.60 ms, `count_where`
  1.95 ms to 0.62 ms, `filter_where` on one column 3.88 ms to 1.51 ms and on
  four columns 8.20 ms to 4.10 ms, the select 8.04 ms to 2.07 ms. The average
  rank of distinct 64-bit keys went from 50.5 ms, composed from the raw
  primitives, to 11.1 ms, and that of keys with 1,000 distinct values from
  24.1 ms to 4.64 ms. The
  [results page](../../bench/results/polars-poc/m4-max-2026-11-24-host-routes.md)
  has every size, method and regime.
- **None of these operations uses the GPU by default on host data.** For a
  single pass over columns that live in host memory, copying them to the GPU
  costs more than the pass. For `rank`, the host's sort was faster than the
  library's GPU sort in every recorded case: 10.6 to 11.4 ms against 15.6 to
  19.8 ms at 16,777,216 distinct keys back to back, and against 26 to 31 ms
  after main-thread work, when the GPU has gone idle. Dense row ids, where the
  GPU sort is at its best, came out about level in a spot check outside the
  record. The GPU sort remains for `execution="gpu"` and for keys the host
  sort gives up on.
- **The twofold target was met in 50 of 55 measured cases back to back and
  in 51 of 55 after main-thread work.** A gain is the smallest of three
  passes' gains. The cases below it back to back:
  - Filters at 16,777,216 rows that keep half or nearly all of the rows: one
    column gains 1.9 and 1.7 times, four columns 1.7 and 1.4 times. They move
    320 MB to 1.1 GB at the machine's bandwidth, about 210 GB/s, and the only
    smaller design would write its outputs before their sizes are known,
    which ADR 0009 rejects.
  - The ordinal rank of 1,048,576 distinct keys gains 1.8 times: 1.0 ms
    against the 1.8 to 2.9 ms of its three passes before.
- **After main-thread work four small or bandwidth-bound cases stay below
  it:** `cum_sum` at 262,144 and 1,048,576 rows (1.5 and 1.8 times),
  `count_where` at 1,048,576 rows (1.7 times) and the four-column filter that
  keeps 99% of 16,777,216 rows (1.7 times). At the small sizes both the old
  and the new routes pay to wake cores and refill caches, which a faster
  kernel does not shorten.
- **`execution="cpu"` behaves differently in one observable way:** the
  adapter no longer calls `Context.import_chunked` for eligible inputs.
  `tests/polars/test_polars.py` pinned that call and now expects none on the
  CPU route.
- **Scope.** Integer keys and fixed-width payloads. No nulls except in a count
  or filter key. `cum_sum` takes 32- and 64-bit integers; float sums are not
  offered because a parallel sum does not reproduce Polars' rounding. `rank`
  is ascending only.
- **Verification.** `tests/native/host_routes_test.cpp` checks every route
  against plain loops on CPU and Metal storage, poisoned and under the Metal
  validators. `tests/polars/test_host_routes.py` checks the adapter against
  Polars and asserts that a host route takes no snapshot. The ABI layout,
  conformance and binding-coverage tests cover the new structs and entry
  points.

## Fusion left for later

- **The host sort could count while it scatters.** Its first pass over the
  keys only counts. Scattering into chunks that each core fills as it goes
  would drop that pass, about a tenth of an ordinal rank of 16,777,216
  distinct keys.
- **Repeated keys take a branch per run of equal keys.** A pass without
  branches over each bucket would rank 32-bit keys with repeats as fast as
  distinct ones.
- **Unevenly spread keys leave the host sort.** Splitting an overfull bucket a
  second time would keep them on the host, and so would sorting whole 64-bit
  keys in the buckets for wide keys that repeat often.
- **The library's GPU sort could write the ranks in its last radix pass.**
  The final scatter knows each row's destination; writing that place at the
  row's position would replace the separate inversion. It needs a scatter
  kernel with a third output. The GPU could also number the positions itself,
  as `sort_positions` does internally, instead of the host writing them.
- **The expression route could evaluate in cache-sized blocks.** The CPU
  `project` computes each node over whole columns. Blocked evaluation would
  give every expression what the select route gives one pattern.
- **Validity for payload columns** would let nullable frames take the host
  filter.
