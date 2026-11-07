# Join optimization diagnostics

These development measurements informed the implementation. The primary comparison is the uninstrumented, four-arm, full-size suite in [the parent report](../README.md).

The stage profiles used the original join library and the first fused implementation, later committed as `f796344`. Each arm had one warm-up, two stage-instrumented samples, and a separate cProfile sample. All four complete results per arm were checked. Medians below are for the two stage-instrumented samples, in milliseconds.

| 10M case | Original end-to-end | First fused end-to-end |
|---|---:|---:|
| J1 | 155.51 | 26.92 |
| J4 | 291.02 | 40.91 |
| J5 | 663.72 | 149.27 |

Original J5 spent about 592 ms gathering payloads, including roughly 519 ms in six NumPy `take` calls in its separate profile. Fusing GPU lookup and gathering removed those CPU indexed reads. These profiles include instrumentation and few samples; they are diagnostic evidence, not the final speedup estimates. Raw stage profiles are the six `j{1,4,5}-10m-{before,candidate}.json` files here.

A separate [J5 packing experiment](j5-10m-native-packed-pair.json) held the Python package fixed at `f796344` and compared two separately loaded native libraries. One warm-up each followed by four alternating AB/BA rounds produced ten fully checked outputs. The original fused dylib SHA-256 was `0ec4b126e9b645a32407361b9ec4657508c36416de983b7815598f976d6b4e46`; the packed candidate was `0d992ac1c2ae533bb42b8885750a5a056680ea7f477c41af55fb56e0658505c6`.

| 10M J5 metric | Fused columns | Packed RHS records |
|---|---:|---:|
| End-to-end median, ms | 144.63 | 121.14 |
| End-to-end range, ms | 120.87–170.76 | 80.62–170.31 |
| Median GPU time, ms | 70.30 | 44.31 |
| GPU time range, ms | 68.66–70.99 | 42.67–45.43 |
| Dispatches / command buffers | 6 / 3 | 7 / 3 |

Packing reduced GPU time in all four rounds. Its end-to-end median was 16.2% lower, but it won only two of four paired wall-clock comparisons; host waits varied substantially. This supports the memory-layout change without establishing a stable 16.2% end-to-end effect. Packing adds 240 MB of scratch for this fixture and has a tested optional-allocation fallback. All timed calls imported 14 fresh buffers totaling 540,000,000 bytes and reported no residency hits.

The [native-pair harness](../../../h2o_join_native_pair.py) records separate native identities and exact counters. Its [replay helper snapshot](native-pair-replay.py) preserves the precise helper digest used by this diagnostic; the final helper additionally records the already-checked native symbol binding paths and Metal-context flag. The candidate native source was still uncommitted during the diagnostic; the same dylib was retained for both the interrupted `daaf77a` run and the final `df86a29` run.

A later strict import check exposed an additional pandas 3 accessor cost: `Series.cat.codes` constructs a copied Series. The final implementation and both peer adapters instead use the read-only `Series.array.codes` view; Metal still takes fresh native snapshots. The [interrupted first-pass matrix](../../h2o-fused-joins-first-pass-m1-ultra-2026-11-07/README.md) preserves all eight completed cases and the J4 guard failure. None of those samples enter the final tables. All ten cases are rerun on `df86a29` with the categorical-view change applied to the three current implementations. To reproduce the earlier packing-only diagnostic, use the harness and Python package from `daaf77a`, which retain the fixed Python digest required by that experiment.
