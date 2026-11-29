# Fused counts with a separate first-use IPC input for each engine

Each row reports 16,777,216 nullable Int64 keys, split into four 4M-row chunks. Metal and Polars each received their own newly allocated, byte-identical frame for every trial. Owners stayed live through each cell. The 180 key ranges (15 iterations × 3 engines × 4 chunks) were verified distinct. No other benchmark route saw a given input before its measurement.

Three fresh processes shuffled predicate counts and route order using different seeds. Each cell used two warm-ups and 13 measurements per process. Creating the input Polars frame is common setup, outside the timed interval. Metal starts from that frame and pays for import, a single fused dispatch, output counts and key release. Polars runs one eager select with the same predicates and extracts the result row. All counts matched PyArrow. Strict Metal borrowed all 136,314,880 key bytes; the experimental Metal snapshot copied them all within the timer. Native counters verified one command and dispatch per Metal result.

| Predicates | Polars ms | Strict Metal ms | Strict speedup range | Strict wins / 39 | Experimental copy ms | Copy speedup range | Copy wins / 39 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4.304 | 3.645 | 1.17–1.29× | 33 | 3.005 | 1.41–1.55× | 34 |
| 3 | 4.211 | 3.434 | 1.22–1.23× | 30 | 3.055 | 1.33–1.39× | 30 |
| 4 | 4.331 | 3.279 | 1.24–1.44× | 31 | 3.027 | 1.41–1.57× | 30 |
| 5 | 4.459 | 3.670 | 1.19–1.35× | 30 | 3.030 | 1.40–1.55× | 32 |
| 6 | 4.458 | 3.187 | 1.30–1.54× | 28 | 3.139 | 1.38–1.47× | 29 |
| 7 | 4.596 | 3.493 | 1.27–1.48× | 32 | 3.139 | 1.42–1.55× | 33 |
| 8 | 4.697 | 3.351 | 1.35–1.43× | 28 | 2.899 | 1.54–1.70× | 31 |

Latency is the median across all 39 measurements. Speedup is Polars divided by Metal using each process’s own medians, so values above 1 favor Metal. A win compares the two wall times from the same iteration.

The [same-frame control](m4-max-2026-11-06-fresh-read-distinct.json.gz) helps explain the crossover. Replaying its recorded shuffle seeds, Polars took a median 4.495 ms when it ran first on the frame (77 optimized-build measurements pooled across the seven counts). Its median fell to 2.614 ms when another route had already used the frame (238 measurements). Strict Metal took 3.311 ms first and 3.481 ms later. This order effect is consistent with prior input access contributing to Polars' faster same-frame timings.

The copy prototype changes only the synchronous large payload copy into the existing Metal snapshot buffers. It splits each copy of at least 8 MiB across eight CPU workers. The measured strict import bypasses the copy path. The original serial library used to build this experiment matched the production-candidate library byte for byte. The benchmark assumes a warmed native context and excludes opening IPC files and compilation.

[Raw data, exact source patches and benchmark script](m4-max-2026-11-06-fresh-read-independent.json.gz) · [Serial versus parallel copy pilot](m4-max-2026-11-06-fresh-read-copy-pilot.json.gz)
