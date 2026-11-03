# S1 foundation validation

The **first shared storage/native CPU increment passes** on both reference Macs.
**S1 remains in progress.** This record validates correctness and ownership;
it does not establish GPU acceleration, production adapters or performance.

| Check | M4 Max, 128 GiB, macOS 26.6.2 | M1 Ultra, 128 GiB, macOS 26.5.1 |
|---|---|---|
| Metal-enabled native CTest | 7 passed | 7 passed |
| CPU-only native CTest | 6 passed | 6 passed |
| PyArrow/native differential and ownership tests | 5 passed | 5 passed |
| S0 Python regressions | 89 passed | 89 passed |
| CPU ASan + UBSan CTest | 6 passed | Not rerun |

The native tests cover retained slices and independent exports; concurrent
admission and alias accounting; callback reentrancy; zeroed padding; source plus
output snapshot budgets; CPU-to-Metal import policies; failure rollback;
post-fork rejection; exact fixed-width/null movement; and checked scan overflow.
The Python tests call the shared C library and compare against independent
PyArrow/integer references, including a real Arrow consumer that outlives the
original native handles and context. No Python tests were skipped.

Both builds target macOS 15.0. The local Mach-O deployment fields were checked;
macOS 15 runtime behavior is still unqualified. The CPU core has no Metal,
Python, libarrow or MLX linkage. A Metal build adds Apple framework linkage;
its take and scan still execute on the CPU. Forced GPU requests reject.

Both hosts used the same **52 declared implementation/test input files**:
`c3771fb644177a6980f9ea03ca15e418a702ca5e950839c828d96d707365290f`. File hashes stayed unchanged during each final matrix and
match the current source. The [machine-readable record](validation.json)
contains those hashes and evidence checksums. Full commands, environment,
binary identity and logs are in the [M4 receipt](m4/validation.json) and
[M1 receipt](m1-ultra/validation.json). The remote tests used a fresh temporary
checkout and the existing isolated S0 dependencies; S0's checkout and evidence
were preserved. The M1 preflight records a CMake-only staging mismatch that
stopped before testing and was resolved before the passing runs.

See the [implemented contract](../../../docs/s1/storage-cpu-foundation.md) and
[ADR 0001](../../../docs/adr/0001-s1-storage-foundation.md). Native Arrow columns,
the remaining primitive inventory, GPU submission, bounded allocation reuse and
cross-library memory coordination remain S1 work. Production pandas,
metal-graph and mlx-geospatial adapters remain S2.

The frozen S0 report and scope-document hashes were checked and remain intact.
Their historical source identity is separate from this new S1 identity.
