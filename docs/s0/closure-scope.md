# S0 closure scope and evidence checklist

This document reconciles the original [stage definition and six probes](../implementation-plan-v0.1.md#13-delivery-stages-and-de-scoping-rules)
with the current implementation. **S0 is complete for the two named reference
environments.** The [final gate record](../../bench/results/s0-closure.json)
verifies the frozen sources, six full reports, six process profiles, build
provenance and cross-host output checksums. S1 has not started.

The original S0 exit requires reference contract fixtures, source/version
provenance, frozen representative baselines, estimates and explicit go/no-go
decisions. S1 implements shared storage, native primitives and production
admission. S2 implements the three production adapters. The earlier
[progress entry](../PROGRESS.md) grouped several future-stage implementations
with genuine missing S0 evidence. Its list should be read historically, not as
a requirement to implement S1/S2 before completing S0.

## Original requirements and present disposition

| Original S0 requirement | Required evidence before closure | Implemented scope and decision |
| --- | --- | --- |
| 1. Arrow/Metal and Metal/MLX representation, slices, offsets, metadata, lifetime and dtype/shape combinations; legal wrapping/copy fallback | Native C tests plus `arrow_metal_slice_owner`, `metal_mlx_dtype_matrix`, `metal_mlx_shapes_lifetime`, `metal_mlx_immutable_copy_policy`, `foreign_vm_regions_copy_fallback` and queue/event records | Controlled real producers, retained descriptors/capsules and copy policies exist. Conditional go for legal owned allocations and explicit copies. An aliasing import is not an immutable compute boundary. |
| 2. Native graph ingress/result descriptor proof against existing CPU behavior; identify offset-aware bindings | Verified source-to-build provenance, `graph.native_descriptor_cpu_boundary`, identity/order/limit tests and source audit | A real retained descriptor reaches the existing CPU constructor through Arrow/NumPy; results are checked and copy-accounted. Direct borrowed buffers inside the graph runtime remain S1/S2 work. |
| 3. Native geometry round trip and domain conversion preserving fp64, null/empty, multipart offsets, CRS and origin | `geoarrow_native_ready_buffer_geometry`, layout/selection, Z/M, empty-chunk compatibility and precision/exact-boundary records | Point/MultiPolygon descriptor prototypes and existing domain conversion are implemented. Canonical storage survives separately from lossy local fp32 compute views. Production native geometry adapter remains S2. |
| 4. Native CPU/GPU capability map, checked output sizes and shared reservation protocol | C checked arithmetic; the [capability inventory](../../bench/workloads/s0-capabilities.json); `memory_reservation_protocol` and `memory_real_shared_allocation_aliases` | A model implements reserve/commit/release, rollback, checked totals and alias charging. Real Arrow/MLX/native aliases demonstrate owner retention and counter gaps. Production allocation interception is S1. |
| 5. Optional captured-reference hook/state/resolver/merge/lifecycle/fallback investigation | Explicit go/no-go, with prerequisites retained if excluded | **No-go/excluded.** No shim, captured-callback test, safe callback mutation or unchanged-code acceleration has been implemented. The stage definition explicitly permits the core to proceed without this optional mechanism. |
| 6. Physical allocation/wrapping, first touch, warm/idle submission and CPU bandwidth; modest-memory hardware when available | Final `physical` records on the bounded reference matrix, with measurement limits disclosed | Physical records pass on both named hosts. Both have 128 GiB; physically lower-RAM hardware is unavailable. A small model budget is not that measurement. |

Two additional exit requirements apply across those six probes:

- Freeze all three incumbent pipelines, real application fixtures, stress sizes,
  output schemas, semantic options, independent oracles, timing boundaries,
  memory budgets and source/build identities before tuning. The aviation
  [real-data fixture](application-workloads.md) supplements the unchanged
  synthetic P1/G1/GEO1 manifests; it does not replace larger stress cases.
- Record boundary decisions and detailed engineering ranges in
  [decisions.md](decisions.md). Estimates describe future S1/S2/S3 work and
  remain estimates, not a fixed delivery promise.

This disposition does not waive an original mandatory requirement. S0 requires
prototype/contract evidence where the plan asks for feasibility; it does not
require a production adapter or allocator prematurely. Optional hooks have an
explicit negative decision. Smaller hardware was conditional on availability.
Unmeasured deployment-floor/runtime configurations are excluded from the S0
reference scope and retained as later qualification work.

## Exact closure checklist

The final closure record must name actual JSON/Markdown files under
`bench/results/` and satisfy all of the following:

1. Native C/C++ structural/overflow/ownership tests and the Python contract
   suites pass. Required `unavailable` is not pass. No new test gets credit
   merely because an old smoke/medium report exists.
2. All required records listed by `s0_exit_gates` in
   [s0-capabilities.json](../../bench/workloads/s0-capabilities.json) pass for
   every environment included in the final advertised reference matrix.
   A recorded no-go closes an optional decision, not the experiment itself.
3. The graph extension is tied to the actual source/build inputs and loaded
   binary. Module paths, versions, dirty state, hashes and source identity
   before/after execution agree with the report. A binary hash alone does not
   establish source correspondence.
4. P1/G1/GEO1 and P1_REAL/G1_REAL/GEO1_REAL fully materialize outputs and match
   independent/frozen oracles. P1 uses timing revision 2; verification is
   outside pipeline timing. Historical checksum-inclusive results are retained
   but are not compared as application performance.
5. Sequential incumbent measurements and isolated-process profile records
   disclose preparation, cold-process overhead, repeated/idle behavior, actual
   sample count, output checksums and resource observations. Physical records
   disclose first touch/wrapping and the probe's limited idle interval; they
   do not imply long-idle or production contention qualification.
6. Every profile uses the frozen
   [process observation policy](../../bench/workloads/s0-profile-policy.json).
   RSS limits, sampled/high-water measurements, allocator observations and
   unknowns are visible. Breaching a budget or missing measurement fails its
   profile. Polling detects an exceedance after allocation; it is not a hard
   production admission guarantee.
7. The ownership, compatibility, CPU capability and numerical policies below
   are recorded before S1 kernel work. Remaining fine-grained numerical
   constants/tree choices are entry requirements for their individual S1
   kernels, as the plan explicitly allows operation-specific freezing in S0/S1.
8. The final decision says either **S0 complete for the named reference scope;
   conditional go to S1** or identifies the remaining failed/unavailable
   required gate. Neither statement means S2 adapters or release gates passed.

The consolidated gate is `bench/results/s0-closure.json`, recording
hashes of the final evidence. Its required inputs are:

- Local: `s0-closure-m4-smoke.json`, `s0-closure-m4-medium.json`,
  `s0-closure-m4-large.json`, `s0-profile-m4-medium.json` and
  `s0-profile-m4-large.json` under `bench/results/`.
- Remote: `s0-closure-m1-smoke.json`, `s0-closure-m1-medium.json`,
  `s0-closure-m1-large.json` and `s0-profile-m1-medium.json` under
  `bench/results/m1-ultra/`.

The gate verifies their contents and hashes. Additional forced-CPU graph
profiles on both hosts and a one-process large profile on M1 also pass.
Generated Markdown companions provide the readable summaries.

The capability manifest retains its pre-run `pending_final_reports` fields to
preserve the frozen input hashes. The consolidated record resolves those
decisions after validation. Existing
[smoke](../../bench/results/s0-2026-10-20-smoke.json) and
[medium](../../bench/results/s0-2026-10-20-medium.json) files describe earlier
sources and preserve the earlier raw empty-chunk failure. Their presence does
not certify the new compatibility route or newly added contracts.

## Binding and memory decisions entering S1

The [graph prototype](graph-contract.md#retained-descriptor-boundary-prototype)
uses real `ma_buffer_view` owners and nonzero offsets. Its current constructor
still snapshots CPU endpoints; output staging for MLX is explicitly copied.
The source audit names every known offset-aware binding change. This closes
the narrow feasibility question once the matching record passes; it does not
implement direct graph buffer adoption.

The [geometry prototype](geospatial-contract.md#native-descriptor-ownership-proof)
retains native coordinate/offset owners through Arrow exchange and producer
destruction. Canonical fp64 coordinates, full ring/part topology, validity and
metadata remain separate from the current domain's allocated local fp32 view.
Origin subtraction precedes narrowing. Exact-boundary evaluation keeps original
points and polygons available; a device-only local view does not satisfy it.

Foreign CPU data may wrap only when alignment, rounded extent, single-region
bounds, permissions, lifetime and device limits meet the native API contract.
Otherwise use a reported, reserved copy; `copy=False` rejects. Import copies
descriptor fields, retains the owner and completion dependency, applies byte
offset once and validates resource/device identity separately from structural
validation. The mandatory cross-library route exports completed data. Optional
native events carry an explicit target value; no generic Arrow/DLPack async
interoperability is inferred.

Canonical immutable data must not be donated by downstream MLX computation.
The current version can mutate storage through temporary no-copy DLPack or
NumPy aliases, including a NumPy view marked read-only by Arrow. The initial
policy therefore requires an owned MLX copy (`copy=True` where verified) or a
separate owned snapshot before arbitrary compute. Charge that allocation and
copy; an owner reference, ready event or read-only flag alone is insufficient.
The existing no-copy tests remain useful alias/lifetime evidence only.

The [memory model](../../bench/s0/memory_probe.py) is now executable and includes
a physical allocation registered across native, Arrow and MLX views. A single
allocation identity is charged once, aliases retain it, reservations are atomic,
overflow/budget failures leave state intact, and unused reservations are released.
Observed Arrow/MLX counters can omit adopted allocations. Unregistered heaps,
internal graph allocations and cache peaks remain explicit gaps, covered only
by declared conservative headroom and process observations at S0.

Do not sum overlapping RSS/Arrow/MLX metrics or call model totals measured
production peak memory. Production coordinator integration, allocator
instrumentation, all failure/concurrency paths, GPU-derived expansion admission
and real pressure tests remain S1 requirements. Production consumer memory
gates and the 24-hour soak remain S2/S3 acceptance work.

## Arrow compatibility decision

Raw PyArrow 20 empty sliced chunks imported through C streams can retain a
nonzero offset with zero-sized buffers, then fail later `take`/concatenation.
The raw diagnostic remains recorded. The explicit
[compatibility helper](../../bench/s0/arrow_compat.py) rebuilds only empty chunks
at offset zero, preserving imported chunk count/order/lengths, exact types and
metadata; nonempty buffers and dictionary payloads remain retained. Reports
distinguish zero payload-copy bytes from small empty-offset allocations.

Admission is conditional on this named path and its adversarial tests.
Union/map/run-end/list-view normalization is unsupported and must fail clearly.
This is a local explicit boundary, not a global PyArrow patch, hidden chunk
removal or claim that the original upstream behavior is fixed.

## Primitive and numerical freeze

The machine-readable [inventory](../../bench/workloads/s0-capabilities.json)
retains every mandatory family from plan §7: selection/movement;
comparison/Kleene logic; stable sorting/permutation inversion; factorization,
dictionary and membership operations; histogram/scan; segment operations;
stable CSR/CSC/transpose/scatter; literal strings; native nested geometry
movement; and selected integer/qualified fp32 arithmetic.

Every advertised required operation needs a native CPU implementation before
its S1 exit. Unsupported forced-GPU requests fail before output publication;
`auto` selects a declared route with the same semantics. Calling pandas/Arrow
from Python is an incumbent fallback, not the missing native CPU implementation.
The existing consumers' CPU/GPU implementations do not count as new core
primitive implementations.

Integer identities/counts/offsets and lossless movement are exact. Checked and
wrapping arithmetic are separate modes. Sort/hash/factorization comparators,
NaN and signed-zero handling are pinned per operation and consumer. Canonical
fp64 movement preserves defined payload bits; fp64 arithmetic stays on CPU.
Floating segmented reductions use a named deterministic structure with
cancellation-aware error bounded against higher-precision input sums, not one
relative epsilon. A balanced-tree normal finite sum may use the explicit
`gamma_k * sum(abs(x))` bound in the inventory only under its stated assumptions.
The exact tree, mean division/count conversion, exceptional values and concrete
test tolerances must be fixed before that kernel begins.

Subnormal operands are detected from stored bits. Normal operands can produce
subnormal results; observing zero after FTZ cannot establish exactness. Strict
GPU arithmetic needs a proven conservative guard or native CPU replay.
An approximate FTZ mode would require separate opt-in and qualification.
No float arithmetic or hook correctness is inferred from successful DLPack
dtype exchange.

## Platform scope and later gates

The available reference machines are an Apple M4 Max with 128 GiB on macOS
26.6.2 and an Apple M1 Ultra with 128 GiB on macOS 26.5.1. Readiness or a successful
remote connection is not test evidence; only the final report can qualify the
remote environment. Each report must pin its actual compiler, packages and
consumer sources. A two-generation result cannot qualify every Apple Silicon
device or every build with the same package version.

Neither macOS 15 runtime hardware nor physically lower-RAM hardware is available.
The deployment floor remains unqualified. Constrained reservation tests and
1 GiB process observation budgets on 128 GiB hosts demonstrate protocol behavior,
not real low-memory compression, swapping, eviction or pressure behavior.
Those gaps restrict claims and remain in the future environment matrix.

The 1.25× end-to-end benefit, ≤10% automatic-routing regression, complete
memory accounting, contention/long-idle behavior, clean installation and soak
requirements are unchanged. They are S2/S3 release gates, not facts established
by S0. Once the bounded S0 checklist passes, the next implementation step is
S1 storage/native CPU foundations and the first qualified primitive; it is not
activation of hooks or a claim that all three production adapters are complete.
