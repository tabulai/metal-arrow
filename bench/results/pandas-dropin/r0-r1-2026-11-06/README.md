# P2 baseline and cache-correctness measurements on the M4 Max

The benchmark starts with ordinary fact and dimension frames and returns a
materialized pandas Series. Out of 16,777,216 fact rows, the filter kept
8,116,520. The left join matched 7,214,068 to the dimension. The final
128 group sums, their order and dtypes, every intermediate row and input
hashes matched the frozen oracle on both dtype variants.

Median end-to-end milliseconds over **two paired trials** per cell on the M4
Max. Each fresh-process trial includes adapter import and enablement after
frame preparation. A resident trial warms up on the same ordinary frames,
then repeats the complete pipeline. These are descriptive R0/R1 measurements.
P2's proposed filter, join and groupby routes belong to later stages.

| pandas | Inputs | Regime | Stock | Pinned adapter | R1 cache fix |
|---|---|---|---:|---:|---:|
| 3.0.5 | Arrow | Fresh | 619.2 | 655.1 | 639.9 |
| 3.0.5 | Arrow | Resident | 587.3 | 523.1 | 527.3 |
| 3.0.5 | Default | Fresh | 441.9 | 433.4 | 443.9 |
| 3.0.5 | Default | Resident | 399.3 | 396.9 | 398.6 |
| 3.1.1 | Arrow | Fresh | 530.7 | — | — |
| 3.1.1 | Arrow | Resident | 489.2 | — | — |
| 3.1.1 | Default | Fresh | 172.9 | — | — |
| 3.1.1 | Default | Resident | 151.9 | — | — |

On the resident Arrow case, each R1 call reported three unregistered input
imports and 287,309,826 copied bytes in the residency counters. The inputs
have writable NumPy owners. Keeping the original frames alive across calls
therefore cannot justify reusing their contents. The shipped and R1 adapters
both retain the pandas <3.1 package bound. The 3.1.1 rows measure stock only.

## Reproduction

Use an isolated checkout of `3eb13c4ff2f2a02b1b101ccc595ec685948c988e`
for the existing adapter. Build its native library with the `metal` preset
and the `macore` target. The candidate used that same native binary and a
copy of the pinned source with only the R1 Python changes applied. The raw
records identify each Python package, native library and measurement source
by hash. Both environments used Python 3.13.3, NumPy 2.5.2 and PyArrow 20.0.0.

From the checkout containing the new runner, point `P2_BASELINE` and
`P2_CANDIDATE` at the respective source directories, then run in each pinned
pandas environment.

```sh
python3 -B -m bench.pandas_dropin.p2 --sizes 16M --variants arrow,default \
  --regimes fresh,resident --arms stock,baseline,candidate --repeat 2 \
  --baseline-root "$P2_BASELINE" --candidate-root "$P2_CANDIDATE" \
  --candidate-library "$P2_BASELINE/.build/s1/libmetalarrow.dylib" --out p2.json
```

The [3.0.5 raw report](m4-max-3.0.5.json.gz) contains 24 trials. The
[3.1.1 raw report](m4-max-3.1.1.json.gz) contains eight. Each includes the
actual randomized run order, counter snapshots, input provenance, stage
replays, memory observations and exact result digest. All 32 trials stayed
within the frozen budgets. Full release qualification requires at least
20 paired repetitions per binding cell and the new routes.

[ADR 0008](../../../../docs/adr/0008-pandas-p2-relational-pilot.md) was frozen at
SHA-256 `8f6c2cbb668f0f1d67d07632070def97ffc0a784a245422ae191f387f99674f8`.
The 3.0.5 run began before a filename change made the ADR discoverable by
the runner. Both records used [P2 revision 1](../../../workloads/pandas-p2.json),
SHA-256 `339fcdf18c7dd1d833591f3b3a7194467559bcc4464629a67d152c1a37ca2b48`.
