# Qualification for the merged-version rerun

These checks were run again on the freshly built merged revision `3b1588e35e7ad13ce32fb2833b69a5622f4dee52` before performance measurement. Skipped tests are not counted as passes.

| Fresh check | Passed | Skipped | Log |
|---|---:|---:|---|
| Native Metal CTest | 43 | 0 | [ctest.log](ctest.log) |
| Python S1, Metal | 331 | 2 | [python-s1-metal.log](python-s1-metal.log) |

The S1 suite ran 333 tests with a positively verified Metal context and the selected new native library. It includes writable-output lifetime, mutation, independent-column ownership, context closure, failure cleanup, ABI and prior-library fallback coverage. Instrumented qualification is separate from the uninstrumented benchmark processes.

[Build/source identity](build-source.json) · [Configure](configure.log) · [Build](build.log)

The broader prior qualification is preserved under [prior-implementation/](prior-implementation/README.md). Those CPU, pandas, Polars and old-library checks were run on implementation `9e0664b98c05d586acd242930b5f5f5cc931d716` before the previous benchmark, and were **not repeated for this rerun**. [Inheritance and source-equivalence evidence](inheritance.json) identifies their origin and verifies that the 280 relevant source files are unchanged in the merged revision. The audit hashes fresh and inherited evidence separately.
