# When Metal overtakes stock Polars for revenue by region

On the M4 Max, both queries needed around 16 million fact rows to overcome
first-use startup. A warmed MetalEngine paid off much earlier, even when
both the orders and the customers changed. The table gives the smallest
tested size where the median favored Metal and stayed ahead at larger
tested sizes, using the finer seven-pair run around each crossover.

| Query | First use | Repeat on fresh frames |
| --- | --- | --- |
| Revenue | 15,728,640 rows · 1.02× · 4/7 wins | 65,536 rows · 1.08× · 4/7 wins |
| Order count and revenue | 16,777,216 rows · 1.06× · 7/7 wins | 98,304 rows · 1.19× · 6/7 wins |

The early revenue-only wins were close. At 16,777,216 rows on first use,
Metal won 11 of 12 pairs for revenue and all 12 for order count and revenue
across the two runs. At 262,144 rows on fresh repeats, both queries won all
12 pairs each.

## Full sweep

At 12,582,912 rows, first use still favored stock Polars in all five pairs
for both queries. At 16,777,216 rows Metal won all five pairs for each
query, with a 1.05× median paired speedup in both cases. By 33,554,432
rows the first-use speedup reached 1.78× for both.

After a warm-up on separate frames, the first median win for revenue came
at 65,536 rows (1.03×, 3/5 pairs). For order count and revenue it came at
131,072 rows (1.27×, 5/5). From 262,144 rows through 33,554,432, Metal
won every fresh-frame pair for both queries. At the largest size the
fresh-frame speedups reached 5.62× for revenue and 5.95× with order count.

![Two charts comparing Metal speedup over stock. Both first-use curves cross parity near 16 million rows. After warm-up, both curves move above parity much earlier.](revenue-size-sweep.png)

Each point is a median of five paired stock/Metal time ratios. The dotted
line marks equal elapsed time. The horizontal scale uses 1,024 rows per K
and 1,048,576 rows per M. [All 600 trials (compressed JSON)](m4-max-2026-11-23-revenue-size-sweep.json.gz)

<details>
<summary>Median timings and win counts at every size</summary>

### Revenue by region

| Fact rows | First use, stock / Metal (ms) | Paired speedup | Metal wins | Fresh repeat, stock / Metal (ms) | Paired speedup | Metal wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3.27 / 50.00 | 0.07× | 0/5 | 1.48 / 1.82 | 0.84× | 0/5 |
| 32,768 | 2.70 / 50.16 | 0.06× | 0/5 | 1.74 / 1.82 | 0.95× | 2/5 |
| 65,536 | 3.20 / 49.52 | 0.07× | 0/5 | 1.73 / 1.94 | 1.03× | 3/5 |
| 131,072 | 3.57 / 49.34 | 0.07× | 0/5 | 2.00 / 1.99 | 1.05× | 4/5 |
| 262,144 | 4.24 / 49.53 | 0.08× | 0/5 | 2.72 / 1.95 | 1.40× | 5/5 |
| 524,288 | 5.26 / 49.76 | 0.10× | 0/5 | 4.13 / 2.14 | 1.87× | 5/5 |
| 1,048,576 | 7.98 / 50.74 | 0.16× | 0/5 | 6.30 / 2.54 | 2.39× | 5/5 |
| 2,097,152 | 10.37 / 51.85 | 0.20× | 0/5 | 8.33 / 3.25 | 2.57× | 5/5 |
| 4,194,304 | 17.88 / 54.99 | 0.33× | 0/5 | 14.81 / 4.31 | 3.42× | 5/5 |
| 8,388,608 | 33.87 / 58.76 | 0.58× | 0/5 | 34.23 / 8.37 | 4.09× | 5/5 |
| 12,582,912 | 51.03 / 64.34 | 0.79× | 0/5 | 50.95 / 12.42 | 4.05× | 5/5 |
| 16,777,216 | 73.15 / 70.21 | 1.05× | 5/5 | 72.24 / 16.03 | 4.63× | 5/5 |
| 20,971,520 | 90.64 / 75.01 | 1.21× | 5/5 | 88.30 / 18.19 | 4.81× | 5/5 |
| 25,165,824 | 109.81 / 81.77 | 1.34× | 5/5 | 104.86 / 21.32 | 4.87× | 5/5 |
| 33,554,432 | 153.94 / 86.71 | 1.78× | 5/5 | 153.23 / 27.00 | 5.62× | 5/5 |

### Order count and revenue by region

| Fact rows | First use, stock / Metal (ms) | Paired speedup | Metal wins | Fresh repeat, stock / Metal (ms) | Paired speedup | Metal wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3.19 / 49.28 | 0.07× | 0/5 | 1.59 / 1.86 | 0.89× | 2/5 |
| 32,768 | 2.88 / 50.13 | 0.06× | 0/5 | 1.64 / 1.78 | 0.89× | 2/5 |
| 65,536 | 3.21 / 50.25 | 0.06× | 0/5 | 1.86 / 1.80 | 0.92× | 2/5 |
| 131,072 | 3.83 / 50.10 | 0.08× | 0/5 | 2.36 / 1.87 | 1.27× | 5/5 |
| 262,144 | 4.35 / 49.49 | 0.09× | 0/5 | 2.86 / 2.06 | 1.34× | 5/5 |
| 524,288 | 5.27 / 50.46 | 0.10× | 0/5 | 4.04 / 1.97 | 1.94× | 5/5 |
| 1,048,576 | 8.19 / 50.97 | 0.16× | 0/5 | 6.44 / 2.56 | 2.51× | 5/5 |
| 2,097,152 | 10.91 / 51.96 | 0.21× | 0/5 | 8.68 / 3.14 | 2.88× | 5/5 |
| 4,194,304 | 17.56 / 55.32 | 0.31× | 0/5 | 16.81 / 4.33 | 4.00× | 5/5 |
| 8,388,608 | 33.85 / 59.01 | 0.57× | 0/5 | 34.63 / 7.45 | 4.68× | 5/5 |
| 12,582,912 | 51.04 / 64.62 | 0.78× | 0/5 | 51.02 / 11.45 | 4.48× | 5/5 |
| 16,777,216 | 72.29 / 67.98 | 1.05× | 5/5 | 73.32 / 15.36 | 4.73× | 5/5 |
| 20,971,520 | 90.42 / 73.78 | 1.24× | 5/5 | 90.57 / 18.70 | 4.86× | 5/5 |
| 25,165,824 | 111.34 / 80.35 | 1.35× | 5/5 | 104.19 / 21.60 | 4.82× | 5/5 |
| 33,554,432 | 157.96 / 88.50 | 1.78× | 5/5 | 160.70 / 27.27 | 5.95× | 5/5 |

</details>

## Crossover check

The first sweep found a 3/5 revenue win near the fresh-frame boundary and
a four-million-row gap between first-use observations around parity. We ran
seven new pairs at eight sizes, adding 98,304 rows for fresh frames and
14,680,064 and 15,728,640 for first use. This run uses new inputs and a new
schedule seed. The table shows paired speedup with Metal wins in parentheses.
[All 448 follow-up trials (compressed JSON)](m4-max-2026-11-23-revenue-crossover-check.json.gz)

| Fact rows | Revenue, first use | With order count, first use | Revenue, fresh repeat | With order count, fresh repeat |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0.06× (0/7) | 0.06× (0/7) | 0.84× (1/7) | 0.85× (1/7) |
| 65,536 | 0.07× (0/7) | 0.07× (0/7) | 1.08× (4/7) | 0.98× (3/7) |
| 98,304 | 0.07× (0/7) | 0.07× (0/7) | 1.07× (6/7) | 1.19× (6/7) |
| 131,072 | 0.07× (0/7) | 0.07× (0/7) | 1.30× (7/7) | 1.06× (4/7) |
| 262,144 | 0.08× (0/7) | 0.08× (0/7) | 1.46× (7/7) | 1.39× (7/7) |
| 14,680,064 | 0.88× (0/7) | 0.90× (0/7) | 4.25× (7/7) | 4.37× (7/7) |
| 15,728,640 | 1.02× (4/7) | 0.97× (3/7) | 4.25× (7/7) | 4.86× (7/7) |
| 16,777,216 | 1.04× (6/7) | 1.06× (7/7) | 4.63× (7/7) | 4.70× (7/7) |

## Method

Both engines execute the same lazy Polars query. It filters positive order
amounts, left-joins each order to a customer, groups by region, and returns
sorted totals with the null region last. The second query also returns
`pl.len()` as the number of orders. The inputs are in-memory Int64 columns
in four chunks. There are eight fact rows per dimension row, up to 128
matched regions, and a null amount every 31 rows.

Both runs used a 40-core M4 Max, macOS 26.6.2, Polars 1.44.2, and 16
Polars threads. Each size, query and timing regime has five paired trials
in the full sweep and seven in the follow-up. Within each block, the
harness shuffles the size/query/regime combinations and runs stock and Metal
in randomized order in adjacent fresh processes. A pair receives the same
inputs. Each block uses a different seed.

- **First use** starts with materialized fact and dimension frames and times
  query construction through the sorted Polars DataFrame. The Metal trial
  includes importing the adapter and initializing Metal. Each worker starts
  a new process with ordinary system and driver caches.
- **Repeat on fresh frames** warms the engine once on a different fact table
  and customer dimension of the same size. The timed query reuses the engine
  with newly generated inputs. Both sets of frames stay alive so the harness
  can check that their value and validity buffers occupy separate storage.
  Input construction and result verification are outside both timers.

All 1,048 timed results and 524 warm-ups matched an independent NumPy
reference in schema, values and row order, including the null-region group.
Each of the 524 timed MetalEngine collections recorded two physical GPU
dispatches. The raw reports identify the measured commit (`2489f6d`), the
engine and benchmark sources, native library, extension and pipeline archive.

The tables give the median elapsed time for each engine. Speedup is
calculated from matched trials first and then summarized by their median.
For example, the five fresh revenue speedups at 65,536 rows ranged from
0.61× to 1.13× with a median of 1.03×. Dividing the two elapsed-time
medians in that cell gives 0.89×. A paired speedup above 1× favors Metal.
The reported crossover is the smallest tested size where that median exceeds
1× and continues to exceed 1× at every larger tested size. The result
applies to these queries, data distribution, software versions, and hardware.

## Reproduce

From the repository root, use Python with the project's `polars-engine`
extra, NumPy and PyArrow, and build the native library with the Metal preset.
The default sweep uses the published sizes, seeds, thread count, and five
blocks. On the M4 Max it runs 600 timed collections.

```sh
cmake --preset metal
cmake --build --preset metal
python -B -m bench.polars_relational.revenue_sweep \
  --library .build/s1/libmetalarrow.dylib --out .build/revenue-size-sweep.json.gz
python -B -m bench.polars_relational.verify_revenue_sweep \
  .build/revenue-size-sweep.json.gz > .build/revenue-size-sweep-summary.json
```

Repeat the boundary check with the second set of seeds and seven blocks.

```sh
python -B -m bench.polars_relational.revenue_sweep \
  --sizes 32768 65536 98304 131072 262144 14680064 15728640 16777216 \
  --blocks 7 --input-seed 20261206 --seed 20261124 \
  --library .build/s1/libmetalarrow.dylib --out .build/revenue-crossover-check.json.gz
python -B -m bench.polars_relational.verify_revenue_sweep .build/revenue-crossover-check.json.gz
```

To recreate the chart with Matplotlib, run

```sh
python -B -m bench.polars_relational.plot_revenue_sweep \
  .build/revenue-size-sweep-summary.json .build/revenue-size-sweep.png
```
