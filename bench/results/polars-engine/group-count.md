# The fused star query as the number of result groups grows

Every earlier benchmark of this query used at most 128 regions. With many
more groups, MetalEngine was slower than stock Polars: in 7 of the 20 cases
below, down to half of stock's speed. After the change described here, the
engine was faster than stock in all 20, from 1.09× to 5.95×, and its results
still match stock Polars exactly.

The query filters positive amounts, left-joins customers, sums by region with
an order count, and sorts by region. Only the regions in the customer table
change between cases. Times are medians on the M4 Max.

| Case | Groups | Stock Polars | MetalEngine before | MetalEngine after | Speedup before | Speedup after | GPU passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,777,216 rows, 128 regions | 129 | 50.5 ms | 7.8 ms | 8.4 ms | 6.56× | 5.95× | 2 → 2 |
| 16,777,216 rows, 257 regions | 258 | 52.4 ms | 19.1 ms | 18.5 ms | 2.72× | 2.84× | 3 → 3 |
| 16,777,216 rows, 1,000 regions | 1,001 | 88.9 ms | 19.9 ms | 20.7 ms | 4.49× | 4.26× | 4 → 3 |
| 16,777,216 rows, 10,000 regions | 10,001 | 89.4 ms | 22.7 ms | 17.1 ms | 4.01× | 5.14× | 6 → 3 |
| 16,777,216 rows, 100,000 regions | 100,001 | 91.9 ms | 35.4 ms | 19.4 ms | 2.62× | 4.71× | 8 → 3 |
| 16,777,216 rows, 1,000,000 regions | 868,879 | 112.7 ms | 120.9 ms | 29.8 ms | 0.93× | 3.80× | 9 → 3 |
| 16,777,216 rows, one per customer | 2,030,065 | 156.3 ms | 261.3 ms | 44.5 ms | 0.60× | 3.50× | 10 → 3 |
| 1,048,576 rows, 128 regions | 129 | 6.1 ms | 2.6 ms | 2.2 ms | 2.33× | 2.71× | 2 → 2 |
| 1,048,576 rows, 257 regions | 258 | 6.0 ms | 3.3 ms | 3.4 ms | 1.79× | 1.78× | 3 → 3 |
| 1,048,576 rows, 1,000 regions | 1,001 | 6.4 ms | 4.5 ms | 3.7 ms | 1.42× | 1.74× | 4 → 3 |
| 1,048,576 rows, 10,000 regions | 10,001 | 7.1 ms | 6.2 ms | 4.3 ms | 1.17× | 1.62× | 6 → 3 |
| 1,048,576 rows, 100,000 regions | 71,927 | 8.0 ms | 11.9 ms | 5.4 ms | 0.68× | 1.46× | 7 → 3 |
| 1,048,576 rows, one per customer | 126,799 | 8.6 ms | 17.2 ms | 6.6 ms | 0.50× | 1.31× | 8 → 3 |
| 65,536 rows, 128 regions | 129 | 2.1 ms | 1.7 ms | 1.7 ms | 1.17× | 1.27× | 2 → 2 |
| 65,536 rows, 257 regions | 258 | 2.1 ms | 1.9 ms | 1.9 ms | 1.15× | 1.09× | 3 → 3 |
| 65,536 rows, 1,000 regions | 1,001 | 2.4 ms | 2.5 ms | 2.0 ms | 0.99× | 1.17× | 4 → 3 |
| 65,536 rows, one per customer | 7,930 | 2.9 ms | 3.7 ms | 2.3 ms | 0.80× | 1.21× | 6 → 3 |
| 16,777,216 rows, one per customer, 300 customers hit | 300 | 34.0 ms | 16.5 ms | 16.3 ms | 2.08× | 2.07× | 3 → 3 |
| 16,777,216 rows, 100 spread region ids | 101 | 54.7 ms | 20.3 ms | 12.9 ms | 2.70× | 4.26× | 3 → 3 |
| 1,048,576 rows, 8,388,608 customers, one per customer | 438,860 | 54.2 ms | 58.6 ms | 14.0 ms | 0.93× | 3.84× | 9 → 3 |

"Before" is the library built from commit `16dbff4`, where this change starts.
A GPU pass is one dispatch in an engine collection: building the customer
index, the attempt on the 256 dense slots, and each hash-table attempt.
[Before (JSON)](m4-max-2026-11-23-group-count-before.json) · [After (JSON)](m4-max-2026-11-23-group-count-after.json)

## What changed

1. **Ordering the result.** The fused call returns groups in the order of
   their first surviving fact row. A single-threaded comparison sort over
   every populated slot produced that order, and with two million groups it
   took about half of the call. The library's radix sort now does it, and the
   slot scan and the output gather run in parallel lanes. This alone took the
   one-region-per-customer case at 16,777,216 rows from 247 ms to 55 ms.
2. **Sizing the hash table.** Past the dense slots, the kernel restarted with
   512 slots and quadrupled the table each time it overflowed, discarding up
   to eight passes over the fact table. The dense attempt now records a
   HyperLogLog sketch (1,024 registers) of the regions it rejects, and the
   host sizes the table once so that it is at most half full. The old growth
   path remains as a fallback if the estimate is ever too low.

No group-count limit was added to MetalEngine, because no measured case is
slower than stock any more.

## Costs that remain

- **Sketching rejected rows.** When a few regions have ids outside 0–255,
  every matched row is sketched during the dense attempt. Calling the fused
  kernel back to back at 16,777,216 rows with 100 spread ids, that added about
  0.25 ms to 8.2 ms. With 128 regions the kernel time was unchanged, and
  with 257 it stayed within 0.1 ms.
- **Sorting in the engine.** MetalEngine sorts the fused result by region.
  With two million groups that sort is about 18 ms of the 44.5 ms.
- **Small inputs.** At 65,536 rows every time is near 2 ms and the margins
  over stock are small.

## Method

One process runs stock Polars, the same lazy query with `MetalEngine`, and
the explicit `fused_star_agg` call on the same in-memory frames, seven rounds
per case. Fact keys reach one eighth more ids than there are customers, so
some rows match no customer, and every 31st amount is null. The engine result
of each case is checked against stock for schema, order and values.

Metal timings depend on what ran just before. After 100 ms without GPU work
the same query took about three times as long as when called back to back.
The table therefore uses engine times measured right after a stock
collection, as in a pipeline that mixes both. The reports also hold
back-to-back times and the direct fused call.

The run used an Apple M4 Max (16 CPU cores, 40 GPU cores), macOS 26.6.2,
Python 3.13.3 and Polars 1.44.2 with 16 threads. The machine was in ordinary
desktop use, so single cases vary between runs, by a few tenths of a
millisecond and occasionally by several milliseconds at 16,777,216 rows.
Changes larger than about 20% repeated across three complete runs, the first
two on a version with a larger sketch.

## Reproduce

Build the library with the Metal preset and use a Python environment with the
`polars-engine` extra.

```sh
cmake --preset metal && cmake --build --preset metal
PYTHONPATH=python python -B -m bench.polars_relational.group_count \
  --library .build/s1/libmetalarrow.dylib --out .build/group-count.json
```

For the earlier numbers, build commit `16dbff4` the same way in another
directory and pass its library with `--library`.

The cases added to the tests fail on the earlier library where it restarted:
`tests/polars/test_fused_star.py` and `tests/native/fused_star_test.cpp`
require a single hash pass for 300 regions, 5,000 regions and one region per
customer, and check group order, counts and sums against a reference. A third
case hides its regions from the size estimate and requires the table to grow.
