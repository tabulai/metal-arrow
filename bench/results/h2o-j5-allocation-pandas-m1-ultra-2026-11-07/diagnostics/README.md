# J5/100M cache-cap intervention

This diagnostic ran the unchanged merged baseline `ad62b1549b498a5221629045035189865dd78062` and native library `c11a35227822666291e0754b12b78083b398c073a53352d1203d85a4922ce16c`. Its four consecutive phases set explicit cache limits of 12, 20, 12 and 20 GiB in one context; each phase made three complete joins. All **12 outputs** passed the canonical full-column oracle. The script and raw profile are archived unchanged.

| Phase | Explicit cache limit | All three diagnostic calls, ms | Native allocations / call | Cache reuses / call | Retained idle storage after output release, GB |
|---|---:|---|---|---|---:|
| 1 | 12 GiB | 3,818.43, 1,517.41, 1,436.28 | 49, 3, 3 | 2, 48, 48 | 11.498 |
| 2 | 20 GiB | 1,417.59, 1,304.20, 1,284.76 | 3, 0, 0 | 48, 51, 51 | 14.723 |
| 3 | 12 GiB | 1,399.93, 1,392.23, 1,394.33 | 3, 3, 3 | 48, 48, 48 | 11.498 |
| 4 | 20 GiB | 1,419.35, 1,328.17, 1,301.40 | 3, 0, 0 | 48, 51, 51 | 14.723 |

The first call is cold. Subsequent 12 GiB calls ranged **1,392.23–1,517.41 ms** and made three native allocations and 48 cache reuses each. Settled 20 GiB calls with zero new allocations ranged **1,284.76–1,328.17 ms**, with 51 reuses. The first call after raising the cap may need allocations to repopulate storage; every such sample is retained above. Lowering the cap restores the three-allocation pattern.

After output release, the 12 GiB phases retained **11,498,078,208 bytes**, while settled 20 GiB phases retained **14,723,121,152 bytes**: **3,225,042,944 bytes (3.00 GiB)** more idle native storage. These are allocator cache charges, not measured RSS. Whole-buffer eviction explains why the retained cache can be below its configured cap.

This intervention supports cache-capacity churn as a repeatable cost and shows how retaining the full recurring working set removes fresh allocations. It does **not** by itself explain the roughly five-second tails in the earlier interleaved three-engine run: those tails were not reproduced by the serial warm diagnostic. GPU time, host wait, stage wrappers and process resource-usage deltas are preserved in the raw profile; resource-usage deltas cover the instrumented call only. Python input/output stages remain separate from native call timing. No diagnostic timings enter the final benchmark medians.

[Raw profile](cache-probe.json) · [Diagnostic script](cache_probe.py) · [Console log](cache-probe.log) · [Evidence checks](evidence.json)

To repeat, use the baseline checkout and binary, the same canonical inputs/reference files and a fresh output path in the script. Its original absolute paths identify the measured environment. Run `python -B` without Metal validation or poison instrumentation; the Python stage wrappers are intentional. The script records the selected library hash and mapped bindings. The baseline is separate from the optimized implementation measured in the [main report](../README.md).
