# S1 Arrow representation validation

The Arrow column/chunk/schema and native C ownership increment **passes on both
reference Macs**. **S1 remains in progress.** These are correctness and resource
checks, not consumer-adapter, GPU execution or performance qualification.

| Validation | M4 Max / 128 GiB / macOS 26.6.2 | M1 Ultra / 128 GiB / macOS 26.5.1 |
|---|---|---|
| Metal-enabled native CTest | 12 passed | 12 passed |
| CPU-only native CTest | 10 passed | 10 passed |
| S1 Python tests using CPU storage | 26 passed | 26 passed |
| Arrow Python tests using shared Metal storage | 21 passed | 21 passed |
| S0 Python regressions | 89 passed | 89 passed |
| CPU ASan + UBSan CTest | 10 passed | Not rerun |

Counts are per configuration: the 21 Arrow tests are also part of the 26-test
S1 suite. No Python tests were skipped. Both builds target macOS 15.0; runtime
qualification on that OS remains open. Linkage checks confirm no Python,
libarrow or MLX dependency in the core, and no Metal/Foundation dependency in
the CPU-only core.

Ownership tests cover exact producer release counts, unchanged inputs/outputs on
failure, independent exports, moved roots/children/dictionaries, release on
another thread, surviving context/producer deletion and fork guards. Resource
tests cover whole-tree reservation, rollback after partial stream consumption,
checked cumulative overflow and a hard empty-chunk control-allocation limit.

Real PyArrow/pandas tests cover binary field/schema metadata, time zones,
ordered dictionaries, index/category metadata, exact fp64 movement, null bitmaps,
independent parent/child offsets and nested GeoArrow storage. A valid struct
with nulls in a non-nullable child hidden by a null parent has dedicated coverage.
Leading/interior/trailing empty slices round-trip through C arrays and streams
and pass PyArrow 20 concatenation/take after native normalization. Chunk dictionary
contents remain independent; no hidden concatenate/unification occurs.

Both final runs used **64 identical declared source/test input files**:
`8fd7a8f8ba9094f5305b2bfd1decf5e5d8716a8734da5b86075c92223f419040`. Hashes were checked before/after execution and against the
current source. The [machine-readable record](validation.json) contains file and
evidence hashes. Commands, environments, binary identity and logs are recorded
in the [M4 receipt](m4/validation.json) and [M1 receipt](m1-ultra/validation.json).
The M1 build used a fresh temporary source directory and existing isolated S0
dependencies/provenance. The previous S0 and first-S1 evidence hashes remain intact.

See the [implementation contract](../../../docs/s1/arrow-columns.md) and
[ADR 0002](../../../docs/adr/0002-arrow-snapshot-ownership.md). Imports currently
snapshot under AUTO/ALWAYS; NEVER rejects. Exports share retained native payloads.
Unknown source heaps require external headroom, and bounded schema/control
allocations are outside payload counters. Full column compute, independently
chunked table alignment, remaining primitives/GPU runtime, reuse and cross-library
memory coordination remain S1 work; production consumer adapters remain S2.
