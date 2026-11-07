# Qualification for bounded allocation-cache growth

These checks ran on implementation `2036ba24fccc1c998a20a1fb73322fccbc2e7c3e` before benchmark timing. Skipped tests are not counted as passes.

| Check | Passed | Skipped | Log |
|---|---:|---:|---|
| Native Metal CTest | 43 | 0 | [ctest.log](ctest.log) |
| Native CPU CTest | 22 | 0 | [cpu/ctest.log](cpu/ctest.log) |
| Python S1, Metal | 331 | 2 | [python-s1-metal.log](python-s1-metal.log) |
| Python S1, CPU | 271 | 59 | [cpu/python-s1-cpu.log](cpu/python-s1-cpu.log) |
| pandas, Metal | 33 | 32 | [python-pandas-metal.log](python-pandas-metal.log) |
| Polars, Metal | 33 | 0 | [python-polars-metal.log](python-polars-metal.log) |
| Public joins with previous native library | 18 | 0 | [python-old-library-compat.log](python-old-library-compat.log) |

The native cache tests cover recurring multiphase working sets, exclusion of reservations and foreign storage, failed admission, the half-budget ceiling, external headroom, explicit limits including zero, trimming and live exports. Existing ownership tests cover retained pandas/NumPy views, independent columns, context closure and cleanup on failure. Positive backend/library checks ensure the Metal and CPU tests used their respective builds. Metal validation and poison instrumentation are separate from the performance runs.

[Build/source identity](build-source.json) · [Metal configure](configure.log) · [Metal build](build.log) · [CPU configure](cpu/configure.log) · [CPU build](cpu/build.log) · [Schema-derived contracts](contracts.log)
