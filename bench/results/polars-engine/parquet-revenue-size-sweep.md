# When Metal overtakes stock Polars for local Parquet revenue queries

On the M4 Max, both queries first favored Metal at **32,505,856 orders on
first use**. With an engine warmed on different files, revenue alone first
favored Metal at **262,144 orders**, and revenue with order count at
**294,912**. These are the smallest tested sizes where the median paired
speedup exceeded 1× and stayed above it at every larger tested size.
Both engines used a primed OS file cache.

The full sweep used five pairs at each of 13 sizes. A second run used
seven pairs, independent files, and a different randomized schedule at
16 sizes around the two crossover regions. The table shows the neighboring
sizes in the finer run, with times and wins at the upper end of each bracket.
File sizes below are median compressed bytes for the two timed files combined.

| Query | Collection | Previous tested size | First sustained win | Stock / Metal at that size | Paired speedup | Metal wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Revenue | First use | 31,457,280 | **32,505,856** | 179.87 / 175.46 ms | 1.023× | 7/7 |
| Revenue | Fresh-file repeat | 229,376 | **262,144** | 3.52 / 3.57 ms | 1.015× | 4/7 |
| Order count and revenue | First use | 31,457,280 | **32,505,856** | 181.06 / 176.43 ms | 1.026× | 7/7 |
| Order count and revenue | Fresh-file repeat | 262,144 | **294,912** | 3.73 / 3.59 ms | 1.022× | 5/7 |

On first use at 31,457,280 rows, Metal won three of seven pairs for each
query. The median ratios were 0.997× for revenue and 0.999× with order
count. At the next size, 32,505,856 rows, Metal won all seven pairs for
both queries. The timed orders and customer files at that size occupied
about 286 MiB combined.

The first fresh-file wins were smaller. At 262,144 rows, revenue won four
of seven finer-grid pairs and four of five full-sweep pairs. Its seven
individual ratios ranged from 0.863× to 1.220×. The median paired ratio
was 1.015× even though the two separately calculated elapsed-time medians
were 3.52 ms for stock and 3.57 ms for Metal. Adding order count moved the
first median win to 294,912 rows, with five of seven wins. The timed file
pairs at these boundaries occupied about 1.93 and 2.16 MiB, respectively.
At 524,288 rows, both queries won all 12 repeat pairs across the two runs.
[Finer grid, 896 timed collections (compressed JSON)](m4-max-2026-11-23-parquet-crossover-check.json.gz)

## Full size sweep

Stock won all five first-use pairs for each query at 16,777,216 orders.
At 33,554,432, Metal won all five for both, with paired speedups of 1.044×
for revenue and 1.051× with order count. At 67,108,864, the largest
input, those first-use gains grew to 1.48× and 1.51×.

On fresh-file repeats, stock won all five pairs for both queries at
131,072 rows. At 262,144, Metal won four of five revenue pairs but only two
of five with order count. Both queries won all five pairs at every larger
size in the full sweep. At 67,108,864 orders, the repeat speedups reached
3.29× and 3.12×, respectively.

![Two panels showing paired speedups over stock Polars. First use crosses parity near 32 million fact rows. With a separate warm-up file pair, the crossover is in the hundreds of thousands of rows.](parquet-revenue-size-sweep.png)

Each point is the median of five paired stock/Metal timings, and the dotted
line marks parity. Axis labels use 1,024 rows per K and 1,048,576 per M.
[Full sweep, 520 timed collections (compressed JSON)](m4-max-2026-11-23-parquet-size-sweep.json.gz)

<details>
<summary>Median times and wins at all 13 full-sweep sizes</summary>

#### Revenue

| Fact rows | First use, stock / Metal (ms) | Paired speedup | Metal wins | Fresh-file repeat, stock / Metal (ms) | Paired speedup | Metal wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4.32 / 107.42 | 0.039× | 0/5 | 1.77 / 2.77 | 0.638× | 0/5 |
| 32,768 | 4.04 / 109.27 | 0.037× | 0/5 | 1.83 / 3.06 | 0.603× | 0/5 |
| 131,072 | 4.79 / 109.80 | 0.044× | 0/5 | 2.67 / 3.26 | 0.817× | 0/5 |
| 262,144 | 5.70 / 110.83 | 0.052× | 0/5 | 3.59 / 3.63 | 1.159× | 4/5 |
| 524,288 | 7.41 / 111.42 | 0.066× | 0/5 | 5.07 / 4.35 | 1.244× | 5/5 |
| 1,048,576 | 10.87 / 112.10 | 0.096× | 0/5 | 8.37 / 6.24 | 1.337× | 5/5 |
| 2,097,152 | 17.44 / 116.52 | 0.133× | 0/5 | 14.22 / 9.40 | 1.466× | 5/5 |
| 4,194,304 | 24.66 / 120.30 | 0.205× | 0/5 | 21.80 / 12.23 | 1.824× | 5/5 |
| 8,388,608 | 44.18 / 131.41 | 0.342× | 0/5 | 40.27 / 20.52 | 2.026× | 5/5 |
| 16,777,216 | 87.30 / 147.25 | 0.595× | 0/5 | 81.30 / 34.50 | 2.356× | 5/5 |
| 33,554,432 | 191.19 / 183.10 | 1.044× | 5/5 | 185.94 / 63.43 | 2.951× | 5/5 |
| 50,331,648 | 294.45 / 222.79 | 1.330× | 5/5 | 276.73 / 92.37 | 3.028× | 5/5 |
| 67,108,864 | 387.63 / 262.58 | 1.477× | 5/5 | 378.06 / 114.82 | 3.289× | 5/5 |

#### Order count and revenue

| Fact rows | First use, stock / Metal (ms) | Paired speedup | Metal wins | Fresh-file repeat, stock / Metal (ms) | Paired speedup | Metal wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4.32 / 111.85 | 0.039× | 0/5 | 1.81 / 2.76 | 0.695× | 0/5 |
| 32,768 | 4.18 / 108.12 | 0.038× | 0/5 | 1.76 / 2.99 | 0.619× | 0/5 |
| 131,072 | 4.89 / 109.10 | 0.045× | 0/5 | 2.73 / 3.29 | 0.865× | 0/5 |
| 262,144 | 5.66 / 112.62 | 0.051× | 0/5 | 3.56 / 3.62 | 0.987× | 2/5 |
| 524,288 | 7.47 / 108.29 | 0.069× | 0/5 | 5.19 / 4.31 | 1.179× | 5/5 |
| 1,048,576 | 10.78 / 112.21 | 0.096× | 0/5 | 8.66 / 6.32 | 1.355× | 5/5 |
| 2,097,152 | 16.98 / 115.01 | 0.147× | 0/5 | 14.55 / 9.76 | 1.467× | 5/5 |
| 4,194,304 | 25.07 / 120.41 | 0.208× | 0/5 | 21.69 / 11.84 | 1.788× | 5/5 |
| 8,388,608 | 44.41 / 132.29 | 0.336× | 0/5 | 41.83 / 20.73 | 2.014× | 5/5 |
| 16,777,216 | 87.12 / 149.65 | 0.582× | 0/5 | 82.74 / 36.64 | 2.288× | 5/5 |
| 33,554,432 | 191.37 / 182.50 | 1.051× | 5/5 | 185.24 / 63.36 | 2.833× | 5/5 |
| 50,331,648 | 288.72 / 214.77 | 1.317× | 5/5 | 286.22 / 91.46 | 3.056× | 5/5 |
| 67,108,864 | 385.11 / 258.29 | 1.511× | 5/5 | 382.31 / 119.36 | 3.122× | 5/5 |

</details>

<details>
<summary>Median times and wins at all 16 finer-grid sizes</summary>

#### Revenue

| Fact rows | First use, stock / Metal (ms) | Paired speedup | Metal wins | Fresh-file repeat, stock / Metal (ms) | Paired speedup | Metal wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 4.80 / 106.63 | 0.045× | 0/7 | 2.90 / 3.26 | 0.950× | 0/7 |
| 163,840 | 5.06 / 105.84 | 0.048× | 0/7 | 2.97 / 3.41 | 0.870× | 0/7 |
| 196,608 | 5.37 / 107.70 | 0.050× | 0/7 | 3.16 / 3.43 | 0.967× | 2/7 |
| 229,376 | 5.48 / 106.68 | 0.051× | 0/7 | 3.21 / 3.51 | 0.950× | 2/7 |
| 262,144 | 5.71 / 107.36 | 0.053× | 0/7 | 3.52 / 3.57 | 1.015× | 4/7 |
| 294,912 | 5.66 / 107.87 | 0.052× | 0/7 | 3.62 / 3.34 | 1.082× | 5/7 |
| 327,680 | 6.07 / 107.50 | 0.056× | 0/7 | 3.87 / 3.59 | 1.080× | 5/7 |
| 393,216 | 6.31 / 107.25 | 0.058× | 0/7 | 4.27 / 3.95 | 1.087× | 7/7 |
| 524,288 | 7.22 / 107.35 | 0.067× | 0/7 | 5.10 / 4.19 | 1.189× | 7/7 |
| 25,165,824 | 135.36 / 163.92 | 0.837× | 0/7 | 126.17 / 46.99 | 2.723× | 7/7 |
| 29,360,128 | 161.27 / 170.50 | 0.950× | 0/7 | 151.61 / 53.94 | 2.782× | 7/7 |
| 30,408,704 | 168.20 / 171.66 | 0.971× | 0/7 | 159.11 / 55.92 | 2.860× | 7/7 |
| 31,457,280 | 174.25 / 174.44 | 0.997× | 3/7 | 163.78 / 56.08 | 2.892× | 7/7 |
| 32,505,856 | 179.87 / 175.46 | 1.023× | 7/7 | 170.08 / 58.91 | 2.907× | 7/7 |
| 33,554,432 | 187.16 / 179.42 | 1.040× | 7/7 | 178.47 / 59.87 | 2.993× | 7/7 |
| 35,651,584 | 198.85 / 182.97 | 1.087× | 7/7 | 188.88 / 62.61 | 3.019× | 7/7 |

#### Order count and revenue

| Fact rows | First use, stock / Metal (ms) | Paired speedup | Metal wins | Fresh-file repeat, stock / Metal (ms) | Paired speedup | Metal wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 4.99 / 106.65 | 0.047× | 0/7 | 2.74 / 3.15 | 0.899× | 1/7 |
| 163,840 | 5.23 / 105.75 | 0.049× | 0/7 | 3.04 / 3.42 | 0.927× | 0/7 |
| 196,608 | 5.32 / 107.25 | 0.050× | 0/7 | 3.26 / 3.42 | 0.947× | 0/7 |
| 229,376 | 5.50 / 106.62 | 0.052× | 0/7 | 3.31 / 3.46 | 0.936× | 1/7 |
| 262,144 | 5.73 / 106.82 | 0.054× | 0/7 | 3.43 / 3.55 | 0.973× | 2/7 |
| 294,912 | 6.00 / 107.64 | 0.056× | 0/7 | 3.73 / 3.59 | 1.022× | 5/7 |
| 327,680 | 5.92 / 108.10 | 0.056× | 0/7 | 3.80 / 3.69 | 1.016× | 5/7 |
| 393,216 | 6.54 / 107.46 | 0.059× | 0/7 | 4.19 / 3.93 | 1.124× | 5/7 |
| 524,288 | 7.00 / 108.33 | 0.065× | 0/7 | 5.06 / 4.31 | 1.149× | 7/7 |
| 25,165,824 | 136.53 / 160.57 | 0.850× | 0/7 | 129.21 / 46.38 | 2.744× | 7/7 |
| 29,360,128 | 163.69 / 170.42 | 0.958× | 1/7 | 153.11 / 54.49 | 2.809× | 7/7 |
| 30,408,704 | 168.61 / 172.82 | 0.972× | 0/7 | 159.65 / 55.78 | 2.868× | 7/7 |
| 31,457,280 | 174.79 / 175.75 | 0.999× | 3/7 | 164.94 / 56.43 | 2.901× | 7/7 |
| 32,505,856 | 181.06 / 176.43 | 1.026× | 7/7 | 170.75 / 58.53 | 2.935× | 7/7 |
| 33,554,432 | 187.53 / 179.18 | 1.052× | 7/7 | 179.87 / 60.23 | 2.989× | 7/7 |
| 35,651,584 | 200.24 / 183.23 | 1.094× | 7/7 | 188.15 / 64.38 | 2.953× | 7/7 |

</details>

## How the comparisons were measured

Each query constructs two local `pl.scan_parquet` scans, filters for positive
order amounts, left-joins customers, groups by region, and returns a sorted
Polars DataFrame. The second query includes an order count with `pl.len()`.
The timer starts before construction of either scan. It includes Parquet
reading and decoding, the join, aggregation, sorting, and result
materialization. First use also includes importing the adapter and
initializing Metal. Polars is already imported in each fresh worker.

On a repeat, the worker runs the same query once on a different pair of
same-sized files, then constructs new scans for the timed collection.
Stock and Metal read byte-identical files within each pair. Before each
worker starts, the parent reads and hashes the warm-up files first, if used,
and the timed files last. This primes the shared OS page cache for both
engines. File generation, process startup, hashing and result checks take
place outside the timer.

Both tables have four columns, of which each scan needs two. There is one
customer for every eight fact rows. The files use Zstandard compression and
Parquet statistics. Each row group holds the smaller of 262,144 rows and
one eighth of the fact size. Small fact files therefore have eight groups.
Every fourth fact row group contains only null or nonpositive amounts and
can be skipped. Remaining groups contain qualifying and excluded rows.
The data include unmatched customer IDs and a null-region result.

Separate verbose collections confirmed both engines projected two of four
columns per scan for both queries. The fact reader read 6 of 8 groups at
4,096 and 262,144 rows, 96 of 128 at 33,554,432, and 192 of 256 at
67,108,864. Both engines returned the same ordered results.

Within each block, the runner randomizes the order of sizes, query shapes and
regimes, then runs each stock/Metal pair consecutively in randomized order.
Each block gets different generated orders and customers. The speedup is
the median of the within-block stock time divided by Metal time. Above 1×
favors Metal. Elapsed times in the tables are each engine's median.

All 1,416 timed collections and 708 warm-ups matched a separate PyArrow and
NumPy calculation on their input files, including group order and column
types. Every Metal collection recorded two physical GPU dispatches, both in
the 708 timed trials and in the 354 Metal warm-ups.

The M4 Max has 16 CPU cores, 40 GPU cores and 128 GiB of unified memory.
Both runs used macOS 26.6.2, Python 3.13.3, Polars 1.44.2 with 16 threads,
PyArrow 20.0.0 and NumPy 2.5.2. The raw reports record input hashes,
worker PIDs, output schemas and digests, native dispatch counts, and
fingerprints for the engine, native library and pipeline archive.
[Measured source commit](https://github.com/tabulai/metal-arrow/commit/fb130fd529e5b3a758bda9398678ce6fe35e147f)

## Reproduce the measurements

From the repository root on a Metal-capable Mac, use Python with the
`polars-engine` extra. The commands below use the published environment
versions and produce fresh reports in the ignored build directory. The
generated files occupy about 15.8 GiB for the full sweep and 26.5 GiB for
the finer grid.

```sh
python -m pip install '.[polars-engine]' 'numpy==2.5.2' 'pyarrow==20.0.0'
cmake --preset metal
cmake --build --preset metal

python -B -m bench.polars_relational.parquet_revenue_sweep \
  --prepare --directory .build/parquet-coarse
python -B -m bench.polars_relational.parquet_revenue_sweep \
  --directory .build/parquet-coarse --library .build/s1/libmetalarrow.dylib \
  --out .build/parquet-size-sweep.json.gz
python -B -m bench.polars_relational.verify_parquet_revenue_sweep \
  .build/parquet-size-sweep.json.gz > .build/parquet-size-sweep-summary.json
```

Repeat with the finer grid and independent seeds. These are shell array
arguments for Bash or Zsh.

```sh
boundary=(--directory .build/parquet-fine --blocks 7 --input-seed 20261206 --seed 20261124
  --sizes 131072 163840 196608 229376 262144 294912 327680 393216 524288
  25165824 29360128 30408704 31457280 32505856 33554432 35651584)
python -B -m bench.polars_relational.parquet_revenue_sweep --prepare "${boundary[@]}"
python -B -m bench.polars_relational.parquet_revenue_sweep "${boundary[@]}" \
  --library .build/s1/libmetalarrow.dylib --out .build/parquet-crossover-check.json.gz
python -B -m bench.polars_relational.verify_parquet_revenue_sweep .build/parquet-crossover-check.json.gz
```

The same verifier accepts either published raw report directly. To recreate
the plot from the full sweep summary with Matplotlib installed, run

```sh
python -B -m bench.polars_relational.plot_revenue_sweep --parquet \
  .build/parquet-size-sweep-summary.json .build/parquet-revenue-size-sweep.png
```
