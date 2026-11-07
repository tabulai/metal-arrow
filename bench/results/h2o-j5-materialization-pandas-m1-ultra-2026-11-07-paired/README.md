# J5 paired pandas materialization comparison

Previous implementation: `7100577b8c96fe8e15b22ea84e7747619bde7c18`. Current implementation: `9e0664b98c05d586acd242930b5f5f5cc931d716`. Both versions run on the same prepared pandas frames in separate Python namespaces and native contexts. Both contexts have a 48 GiB native budget. One warmup plus eight balanced AB/BA timed rounds per size produced **36 fully validated outputs** in total.

| J5 size | Previous Metal, ms | Current Metal, ms | Previous / current median | Current paired wins | Previous range, ms | Current range, ms |
|---|---:|---:|---:|---:|---:|---:|
| 10M | 92.40 | 80.73 | 1.14× | 7/8 | 72.18–111.07 | 60.07–84.76 |
| 100M | 2,087.22 | 1,684.08 | 1.24× | 8/8 | 1,750.62–6,278.65 | 1,390.53–1,750.69 |

| J5 size | Median paired previous/current ratio | Paired-ratio range | Output copy avoided per call |
|---|---:|---:|---:|
| 10M | 1.15× | 0.85–1.85× | 450,000,000 bytes |
| 100M | 1.24× | 1.03–4.02× | 4,860,000,000 bytes |

Times and ranges are wall-clock milliseconds. Each size has four AB and four BA rounds. Ratios above 1 favor the current version. The median of paired ratios differs from the ratio of medians, so both are shown. Every sample is retained. The current path avoids copying completed native outputs into new NumPy allocations, retains fresh input snapshots and categorical code validation, and keeps each live output allocation inside the native context budget.

These two-arm results quantify the before/after comparison. The separate three-engine suite uses a different interleaving and one Metal context; comparing absolute current-version times across the two runs does not isolate the implementation change.

[10M raw receipt](j5-10m.json) · [100M raw receipt](j5-100m.json) · [Independent audit](audit.json) · [Runner and host snapshots](run.json) · [Full suite, implementation, qualification and replay](../h2o-j5-materialization-pandas-m1-ultra-2026-11-07/README.md)
