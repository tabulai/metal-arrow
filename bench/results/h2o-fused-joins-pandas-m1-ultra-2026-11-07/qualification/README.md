# Qualification of the measured join implementation

Native CTest ran against `daaf77a3d6713ea39e11db166bbf9f19d74d1999`; the native library and sources are unchanged in the final version. All Python suites were rerun against clean final commit `df86a295adb8316ecfec45a7b2395176434916f9`, before the final benchmark. The [original native summary](native/summary.json) and [final Python summary](final-metal/summary.json) records commands, environments, binary hashes, skipped test names/reasons and elapsed times. Test processes exited before benchmark processes started.

| Suite | Metal passed | Metal skipped | CPU passed | CPU skipped |
|---|---:|---:|---:|---:|
| Native CTest | 43 | 0 | 22 | 0 |
| Python S1 | 320 | 2 | 270 | 49 |
| pandas integration | 33 | 32 | 32 | 33 |
| Polars integration | 33 | 0 | 33 | 0 |

The initial Metal CTest run inherited global shader instrumentation, which changes the static threadgroup-memory sizes inspected by the kernel inventory tests. Two inventory checks failed in that configuration; the other 41 passed. The three inventory checks then passed with shader instrumentation unset and Metal API validation retained. The original failure log and corrected run are both preserved. No kernel or implementation change was needed. Python S1 ran with Metal API/shader validation and poisoned allocation checks.

The new tests cover stable inner outputs, independent chunk boundaries, mixed fixed widths, exact floating-point bits, categorical metadata, null keys, duplicates, sparse/fallback paths, fresh inputs, result lifetime, optional packing and a memory budget that forces packing fallback. The inventory checks cover all 240 Metal kernels. Existing opt-in/inapplicable tests remain skipped as listed in the summary; this is not a run of the external pandas project's entire test suite.

The [replay checks](replay-checks.json) separately verify regeneration of a missing tiny reference file and rejection of dtype/category-representation changes. Those checks did not modify the published fixtures or reference files. Full-size benchmark correctness is accounted for separately in the main report.

The final categorical-view regression verifies exact int32 categorical-key import deduplication, full result equality and independent writable output. The peer-helper regression rejects copying `Series.cat.codes` access and verifies all five DuckDB/PyArrow query outputs. The final library preflights explicitly required Metal for the GPU build and CPU storage for the CPU-only build.
