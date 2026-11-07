# Qualification for the merged-version rerun

These checks were run again on the freshly built merged revision `013f32478a5f002c0b9b259798a3b7d4227543f3` before performance measurement. Skipped tests are not counted as passes.

| Fresh check | Passed | Skipped | Log |
|---|---:|---:|---|
| Native Metal CTest | 43 | 0 | [ctest.log](ctest.log) |
| Python S1, Metal | 331 | 2 | [python-s1-metal.log](python-s1-metal.log) |

The S1 suite ran 333 tests with a positively verified Metal context and the selected new native library. It includes writable-output lifetime, mutation, independent-column ownership, context closure, failure cleanup, ABI and prior-library fallback coverage. Native cache checks cover bounded automatic growth, multiphase reuse, explicit limits, trimming, budget admission and live exports. Instrumented qualification is separate from the uninstrumented benchmark processes.

[Build/source identity](build-source.json) · [Configure](configure.log) · [Build](build.log)

The broader prior qualification is preserved under [prior-implementation/](prior-implementation/README.md). Those CPU, pandas, Polars and old-library checks were run on implementation `2036ba24fccc1c998a20a1fb73322fccbc2e7c3e` before the previous benchmark, and were **not repeated for this rerun**. [Inheritance and source-equivalence evidence](inheritance.json) identifies their origin and verifies that the 281 relevant source files are unchanged in the merged revision. The audit hashes fresh and inherited evidence separately.

| Inherited check from the identical implementation | Passed | Skipped | Original log |
|---|---:|---:|---|
| Native CPU CTest | 22 | 0 | [cpu/ctest.log](prior-implementation/cpu/ctest.log) |
| Python S1, CPU | 271 | 59 | [cpu/python-s1-cpu.log](prior-implementation/cpu/python-s1-cpu.log) |
| pandas, Metal | 33 | 32 | [python-pandas-metal.log](prior-implementation/python-pandas-metal.log) |
| Polars, Metal | 33 | 0 | [python-polars-metal.log](prior-implementation/python-polars-metal.log) |
| Previous native library compatibility | 18 | 0 | [python-old-library-compat.log](prior-implementation/python-old-library-compat.log) |
