# A default pandas frame in accelerator mode

With accelerator mode on, a 16,777,216-row default frame sorts 15 to 68 times
faster, merges with a lookup table 5.5 to 14 times faster and counts its
groups 8.9 times faster. A group-by that sums and averages runs 2.0 times
faster, and one on two keys is unchanged. Results equal stock pandas, and
single-key sorts equal its stable sort.

| 16,777,216 rows | pandas | Accelerator mode | Speedup |
| --- | ---: | ---: | ---: |
| `sort_values`, one int key | 1.95 s | 97 ms | 20.0× |
| `sort_values`, two keys | 8.74 s | 129 ms | 67.9× |
| `df.iloc[positions]` | 551 ms | 59 ms | 9.4× |
| `merge(customers, how="left")` | 630 ms | 45 ms | 14.1× |
| `merge(customers)` | 409 ms | 74 ms | 5.5× |
| `groupby(customer_id).size()` | 434 ms | 49 ms | 8.9× |
| `groupby(customer_id)`: sum, mean | 794 ms | 405 ms | 2.0× |
| `groupby([store, customer_id]).sum()` | 3.19 s | 2.78 s | 1.1× |

A default frame is what pandas builds without being asked for Arrow dtypes:
NumPy-backed integers and floats and a datetime column. Times are medians of
five alternating runs on the M4 Max.

## All cases

| Rows | Operation | pandas | Accelerator mode | Speedup | Time in routed steps |
| ---: | --- | ---: | ---: | ---: | --- |
| 1,048,576 | sort_values, one int key | 66.1 ms | 6.9 ms | 9.6× | sort 3.5 ms, gather 2.0 ms |
| 1,048,576 | sort_values, one float key | 79.9 ms | 8.6 ms | 9.3× | sort 4.8 ms, gather 2.0 ms |
| 1,048,576 | sort_values, date key descending | 47.3 ms | 7.5 ms | 6.3× | sort 3.8 ms, gather 1.9 ms |
| 1,048,576 | sort_values, two keys | 235.1 ms | 10.6 ms | 22.1× | sort 6.7 ms, gather 2.0 ms |
| 1,048,576 | sort_values, three keys | 117.2 ms | 12.0 ms | 9.8× | sort 8.0 ms, gather 2.0 ms |
| 1,048,576 | one column: Series.sort_values | 71.2 ms | 6.4 ms | 11.1× | sort 4.8 ms |
| 1,048,576 | positions only: Series.argsort | 55.6 ms | 3.7 ms | 14.9× | sort 3.4 ms |
| 1,048,576 | rows by position: df.iloc[...] | 10.0 ms | 3.6 ms | 2.8× | gather 1.9 ms |
| 1,048,576 | Boolean filter: df[amount > 100] | 4.2 ms | 3.1 ms | 1.4× | gather 1.3 ms |
| 1,048,576 | drop_duplicates(customer_id) | 4.7 ms | 4.7 ms | 1.0× | – |
| 1,048,576 | merge(customers), left | 17.9 ms | 6.3 ms | 2.9× | gather 0.9 ms, match 4.7 ms |
| 1,048,576 | merge(customers), inner | 19.4 ms | 10.7 ms | 1.8× | gather 3.0 ms, match 5.5 ms |
| 1,048,576 | groupby(customer_id).size() | 17.9 ms | 3.6 ms | 4.9× | keys 1.4 ms |
| 1,048,576 | groupby(customer_id): sum, mean | 29.6 ms | 28.5 ms | 1.0× | keys 1.4 ms |
| 1,048,576 | groupby(store).amount.sum() | 3.8 ms | 3.1 ms | 1.2× | keys 0.8 ms |
| 1,048,576 | groupby([store, customer_id]).sum() | 100.6 ms | 85.3 ms | 1.2× | keys 2.2 ms |
| 1,048,576 | customer_id.value_counts() | 8.6 ms | 8.6 ms | 1.0× | – |
| 4,194,304 | sort_values, one int key | 364.5 ms | 22.7 ms | 16.1× | sort 10.1 ms, gather 9.1 ms |
| 4,194,304 | sort_values, one float key | 436.0 ms | 28.3 ms | 15.4× | sort 14.9 ms, gather 8.8 ms |
| 4,194,304 | sort_values, date key descending | 275.7 ms | 23.3 ms | 11.8× | sort 10.3 ms, gather 8.1 ms |
| 4,194,304 | sort_values, two keys | 1.37 s | 36.8 ms | 37.3× | sort 24.4 ms, gather 8.2 ms |
| 4,194,304 | sort_values, three keys | 633.6 ms | 35.3 ms | 17.9× | sort 22.6 ms, gather 8.4 ms |
| 4,194,304 | one column: Series.sort_values | 356.8 ms | 29.4 ms | 12.1× | sort 15.8 ms |
| 4,194,304 | positions only: Series.argsort | 283.3 ms | 9.6 ms | 29.4× | sort 9.2 ms |
| 4,194,304 | rows by position: df.iloc[...] | 88.0 ms | 12.9 ms | 6.8× | gather 7.9 ms |
| 4,194,304 | Boolean filter: df[amount > 100] | 17.5 ms | 7.6 ms | 2.3× | gather 2.3 ms |
| 4,194,304 | drop_duplicates(customer_id) | 18.7 ms | 19.5 ms | 1.0× | gather 0.7 ms |
| 4,194,304 | merge(customers), left | 107.8 ms | 16.7 ms | 6.4× | gather 1.8 ms, match 13.7 ms |
| 4,194,304 | merge(customers), inner | 85.4 ms | 26.0 ms | 3.3× | gather 6.6 ms, match 15.4 ms |
| 4,194,304 | groupby(customer_id).size() | 80.2 ms | 12.9 ms | 6.2× | keys 4.0 ms |
| 4,194,304 | groupby(customer_id): sum, mean | 112.5 ms | 45.6 ms | 2.5× | keys 3.9 ms |
| 4,194,304 | groupby(store).amount.sum() | 15.2 ms | 10.9 ms | 1.4× | keys 2.1 ms |
| 4,194,304 | groupby([store, customer_id]).sum() | 619.1 ms | 554.5 ms | 1.1× | keys 6.1 ms |
| 4,194,304 | customer_id.value_counts() | 37.7 ms | 17.7 ms | 2.1× | sort 2.0 ms |
| 16,777,216 | sort_values, one int key | 1.95 s | 97.3 ms | 20.0× | sort 41.5 ms, gather 42.7 ms |
| 16,777,216 | sort_values, one float key | 2.35 s | 108.9 ms | 21.6× | sort 49.7 ms, gather 45.6 ms |
| 16,777,216 | sort_values, date key descending | 1.43 s | 96.5 ms | 14.8× | sort 38.0 ms, gather 42.5 ms |
| 16,777,216 | sort_values, two keys | 8.74 s | 128.8 ms | 67.9× | sort 67.8 ms, gather 43.7 ms |
| 16,777,216 | sort_values, three keys | 4.96 s | 136.1 ms | 36.4× | sort 74.0 ms, gather 44.1 ms |
| 16,777,216 | one column: Series.sort_values | 1.82 s | 123.2 ms | 14.8× | sort 49.7 ms |
| 16,777,216 | positions only: Series.argsort | 1.43 s | 34.3 ms | 41.6× | sort 34.9 ms |
| 16,777,216 | rows by position: df.iloc[...] | 550.5 ms | 58.8 ms | 9.4× | gather 41.6 ms |
| 16,777,216 | Boolean filter: df[amount > 100] | 72.0 ms | 24.4 ms | 3.0× | gather 6.8 ms |
| 16,777,216 | drop_duplicates(customer_id) | 102.7 ms | 92.7 ms | 1.1× | gather 3.2 ms |
| 16,777,216 | merge(customers), left | 630.3 ms | 44.8 ms | 14.1× | gather 7.2 ms, match 34.3 ms |
| 16,777,216 | merge(customers), inner | 409.1 ms | 74.2 ms | 5.5× | gather 26.4 ms, match 37.6 ms |
| 16,777,216 | groupby(customer_id).size() | 434.3 ms | 48.6 ms | 8.9× | keys 11.2 ms |
| 16,777,216 | groupby(customer_id): sum, mean | 793.6 ms | 405.0 ms | 2.0× | keys 11.1 ms |
| 16,777,216 | groupby(store).amount.sum() | 59.7 ms | 39.1 ms | 1.5× | keys 5.0 ms |
| 16,777,216 | groupby([store, customer_id]).sum() | 3.19 s | 2.78 s | 1.1× | keys 16.1 ms |
| 16,777,216 | customer_id.value_counts() | 245.8 ms | 154.3 ms | 1.6× | sort 4.8 ms |

The last column is the time per run inside the routed steps: the native sort
(converting the key, sorting on the GPU, returning positions), the threaded
gather of the columns, the native key matching of a merge, and the counting of
group keys. [Raw report (JSON)](m4-max-2026-11-23-default-frame.json)

The frame has one customer id for every eight rows and 50 stores. The customer
table holds nine customers in ten, one row each, so a left merge fills in the
rest and an inner merge drops them.

## What is and is not faster

- **Sorts.** pandas sorts on one thread and then gathers every column on one
  thread. Accelerator mode sorts on the GPU and gathers on the performance
  cores. Two keys gain the most because pandas orders several keys through
  per-key categories, which is slow when a key has many distinct values (the
  float `amount` here).
- **Row selection.** `iloc`, `take`, Boolean filters and anything else that
  reorders or selects rows goes through the same gather.
- **Merges with a lookup table.** pandas matches the keys through a hash table
  on one thread and then gathers both sides. Accelerator mode matches them
  with the native GPU lookup and gathers in threads. The inner merge gains
  less because it gathers both sides, and the left merge only the right.
- **Group keys.** pandas hashes the key and sorts what it found. For integer
  keys in a narrow range accelerator mode counts instead, so
  `groupby(customer_id).size()` is nearly all gain.
- **Group-by aggregation** is pandas' own, on one thread. With a sum and a
  mean it is nearly all of the remaining 405 ms. With 50 stores the key step
  was small to begin with.
- **Two group keys** gain almost nothing. Each key's codes are counted, but
  pandas then combines the codes through a hash table and a sort of what it
  found. At 4,194,304 rows that step took 439 of 531 ms.
- **`Series.sort_values`** gains from the sort only. pandas reorders a single
  column with NumPy indexing, which accelerator mode does not route.
- **`drop_duplicates`** is unchanged. Its time is in finding the duplicates.
- **At 1,048,576 rows the group-by with sum and mean measured no gain** (29.6
  to 28.5 ms), although its key step fell from about 16 ms to 1.4 ms. A
  profile showed pandas' two aggregations taking 25 ms after the counted keys
  and 12 ms after its own. The cause was not found. The same aggregation
  timed by itself took 5 ms on either set of codes, and on a two-column frame
  of the same size the whole group-by did gain, 39 to 25 ms. Idle helper
  threads and page faults were ruled out.

## Method

Each case runs stock pandas and accelerator mode in alternation in one
process, five rounds, with the thresholds recorded for the M4 Max: 131,072
rows for a single-key sort, 65,536 for several keys, 524,288 gathered
elements, 1,048,576 rows on both sides of a merge together and 524,288 rows
for group keys. Before timing, the accelerated result is compared exactly with
stock pandas on the same frame, using its stable sort for single-key sorts.

Because the two routes alternate, the GPU has been idle for the length of a
stock pandas run before every accelerated run. The key matching of the
16,777,216-row merges took 34 to 38 ms here and about 7 ms when repeated
without a pause.

The run used an Apple M4 Max, macOS 26.6.2, Python 3.13.3, pandas 3.0.5 and
NumPy 2.5.2. The machine was in ordinary desktop use.

## Reproduce

```sh
cmake --preset metal && cmake --build --preset metal
PYTHONPATH=python python -B -m bench.pandas_dropin.default_frame --out .build/default-frame.json
```

To re-measure the thresholds on another chip:

```sh
PYTHONPATH=python python -B -m bench.pandas_dropin.sweep \
  --operations numpy_argsort numpy_lexsort numpy_take numpy_join numpy_factorize --busy-ms 200 --write
```

`--busy-ms` keeps the main thread computing before every timed call, so the
GPU and the helper threads have gone idle while pandas' own path is warm. The
merge and group-key cases use the inputs pandas handles fastest: sorted merge
keys and a group key with 50 distinct values.
