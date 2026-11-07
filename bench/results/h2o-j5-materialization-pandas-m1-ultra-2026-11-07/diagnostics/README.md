# Before-change J5/100M diagnostic

This diagnostic profiles previous implementation `7100577b8c96fe8e15b22ea84e7747619bde7c18` on the canonical 100M J5 inputs. The stage wrappers and additional cProfile call are instrumented, and each output receives the complete independent payload/dtype/category validation. These timings are evidence for choosing an optimization; they are not the uninstrumented before/after benchmark.

| cProfile item | Calls | Inclusive milliseconds |
|---|---:|---:|
| Complete public join call | 1 | 1,824.60 |
| NumPy ndarray copy | 14 | 622.06 |
| Native import_chunked wrapper | 14 | 132.39 |
| Categorical.from_codes | 6 | 59.78 |

The copy item includes the sequential copies from native output columns into writable NumPy storage. The source/schema-derived output size is 4,860,000,000 bytes per J5/100M call. The new ownership handoff removes those per-column copies while preserving fresh imports and categorical validation. Inclusive function timings can overlap and must not be summed as an exclusive breakdown.

[Raw diagnostic receipt](before-100m.json) · [Saved cProfile data](before-100m.prof) · [Uninstrumented paired comparison](../../h2o-j5-materialization-pandas-m1-ultra-2026-11-07-paired/README.md)

The raw receipt preserves the original external profile path and source/library hashes; the adjacent profile file is copied unchanged and matches its recorded SHA-256.
