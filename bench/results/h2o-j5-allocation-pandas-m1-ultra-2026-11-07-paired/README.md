# Paired J5 allocation comparison on M1 Ultra

Current implementation `2036ba24fccc1c998a20a1fb73322fccbc2e7c3e` versus merged baseline `ad62b1549b498a5221629045035189865dd78062`. One warmup and eight balanced AB/BA timed rounds per arm at each size give **36 fully validated outputs**. Times are end-to-end wall-clock milliseconds, including fresh pandas snapshots and complete pandas output.

| J5 size | Previous Metal, ms | Current Metal, ms | Previous / current median | Current paired wins | Previous range, ms | Current range, ms |
|---|---:|---:|---:|---:|---:|---:|
| 10M | 80.17 | 80.63 | 0.99× | 4/8 | 76.53–81.81 | 61.66–94.84 |
| 100M | 4,470.66 | 1,742.31 | 2.57× | 6/8 | 1,450.90–7,193.80 | 1,246.46–4,242.07 |

| J5 size / version | Native allocations / call | Cache reuses / call | GPU time range, ms | Host wait range, ms | Idle cache after output release, GB |
|---|---:|---:|---:|---:|---:|
| 10M / Previous Metal | 0 | 51 | 41.80–46.18 | 59.23–64.09 | 1.317 |
| 10M / Metal Arrow | 0 | 51 | 42.33–45.98 | 44.01–78.64 | 1.317 |
| 100M / Previous Metal | 3 | 48 | 577.29–592.50 | 1,022.00–6,626.53 | 11.498 |
| 100M / Metal Arrow | 0 | 51 | 578.54–588.85 | 913.55–2,846.05 | 14.723 |

Every sample is retained. Ratio-of-median summaries above differ from the median per-round ratios stored in the receipts. Separate native contexts and module namespaces keep both implementations isolated. Each context has its own 48 GiB budget. Their combined retained memory and interleaving differ from the three-engine suite, so absolute times across reports are not interchangeable.

[10M receipt](j5-10m.json) · [100M receipt](j5-100m.json) · [Audit](audit.json) · [Audit code](audit_results.py) · [Run/host snapshots](run.json) · [Qualification](qualification/README.md) · [Complete methodology and full suite](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07/README.md)
