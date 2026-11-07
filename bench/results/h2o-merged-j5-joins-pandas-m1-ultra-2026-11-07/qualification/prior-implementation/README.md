# Qualification for pandas output ownership

These checks ran before performance measurement on implementation `9e0664b98c05d586acd242930b5f5f5cc931d716`. Counts distinguish tests run from tests skipped; no skipped test is counted as passed.

| Check | Passed | Skipped | Log |
|---|---:|---:|---|
| Native Metal CTest | 43 | 0 | [ctest.log](ctest.log) |
| Native CPU CTest | 22 | 0 | [cpu/ctest.log](cpu/ctest.log) |
| Python S1, Metal | 331 | 2 | [python-s1-metal.log](python-s1-metal.log) |
| Python S1, CPU | 271 | 59 | [cpu/python-s1-cpu.log](cpu/python-s1-cpu.log) |
| pandas, Metal | 33 | 32 | [python-pandas-metal.log](python-pandas-metal.log) |
| Polars, Metal | 33 | 0 | [python-polars-metal.log](python-polars-metal.log) |
| Public joins with previous native library | 18 | 0 | [python-old-library-compat.log](python-old-library-compat.log) |

The Metal S1 total is 333 tests run (331 passed, two skipped); the CPU S1 total is 330 (271 passed, 59 skipped). The pandas total is 65 (33 passed, 32 skipped). The Metal S1 suite includes all eight writable-pandas-output tests plus direct native ownership, transactional error/OOM, immutability and ABI coverage checks. The Polars suite is run separately from S1. Positive context checks ensure GPU tests used the selected Metal library; the CPU suite uses the separate CPU build.

[Build/source identity](build-source.json) · [Metal configure](configure.log) · [Metal build](build.log) · [CPU configure](cpu/configure.log) · [CPU build](cpu/build.log) · [Schema-derived contracts](contracts.log)

All saved qualification logs are hashed by the independent benchmark audit. Test instrumentation is separate from the uninstrumented performance processes. The native implementation preserves the existing immutable Arrow API and CPU behavior; the old-library public join tests verify the copied-output compatibility path.
