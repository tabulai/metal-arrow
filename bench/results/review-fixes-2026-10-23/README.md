# Review follow-up validation — M4 Max, 2026-10-23

This record closes the two outstanding issues in the
[pandas review](../../../docs/s1/pandas-review-2026-10-23.md): pipeline cache
exception safety and stale graph build provenance. It also fixes the graph
boundary probe issue exposed once the blocked tests could run.

## Changes

The Metal runtime immediately adopts a newly created pipeline into a releasing
owner. The cache takes ownership only after successful insertion. Validation,
locking or insertion exceptions release the candidate; a duplicate insertion
releases the losing candidate while preserving the cached winner.

The new `pipeline_cache` native test runs in both CPU and Metal builds. It
injects failures into each allocation performed by the actual map, verifies
recovery and preservation of existing entries, and forces eight candidates to
race for the same key. The test uses fake retained pipelines through the same
cache helper as production. Real Metal pipeline creation and concurrency run
in `gpu_primitives`, including Metal API/shader validation. Mutex-lock failures
are covered by ownership structure rather than injected exceptions.

The supported graph builder generated fresh provenance for sibling commit
`64a5ecf6688526a1e588a8b335bf4d6200e23a81`, verified source, headers, tools,
configuration, package and binary, and published `.build/s0-graph/provenance.json`.
The builder and sibling source were unchanged. The first rerun then exposed an
outdated probe: `_src_ext` and `_dst_ext` now materialize temporary int64 arrays.
The corrected probe measures retained `_src_idx` and `_dst_idx` uint32 arrays,
checks their values and independence, and still records **40 copied bytes**.
Its regression makes lazy external-ID getters raise if accessed. See the
[boundary details](s0-graph-native-boundary.json).

The S1 graph oracle was also rebuilt against that sibling revision. Its
[provenance](s1-oracle-provenance.txt) matches the current construction sources.

## Results

| Check | Result | Evidence |
|---|---|---|
| Metal-enabled native suite | 33/33 passed, including API/shader validation | [Log](metal-native.log) |
| CPU-only native suite | 20/20 passed | [Log](cpu-native.log), [commands](cpu-validation.json) |
| S1 Python suite | 137/137 passed, no skips, including 15 pandas tests | [Log](s1-python.log), [source/library hashes and commands](s1-validation.json) |
| Graph-focused S0 suite | 13/13 passed, no skips | [Log](s0-graph-python.log), [summary](s0-graph-python-summary.json) |
| Full S0 Python suite | 89/89 passed, no skips; all seven formerly blocked graph tests passed | [Log](s0-python.log), [summary](s0-python-summary.json) |
| ASan/UBSan pipeline cache and GPU primitives | 2/2 passed | [Log](sanitize-native.log), [commands](sanitize-validation.json) |

The [graph build summary](s0-graph-build-summary.json) and
[full provenance](s0-graph-build-provenance.json) record the refreshed dependency.
The [initial failed rerun](s0-python-before-endpoint-fix.log) is preserved: 88 of
89 tests passed before correcting the endpoint-storage probe. No verifier or
test expectation was relaxed to obtain the passing result.

[Combined validation metadata](validation.json) records final source, binary
and evidence hashes. The S1 source manifest was unchanged throughout its build
and test run; graph provenance was reverified after the S0 runs.

These are local M4 Max correctness results, not new performance measurements or
second-machine qualification. Historical closure and showcase reports remain
unchanged. Full graph internal-copy accounting remains explicitly incomplete.
