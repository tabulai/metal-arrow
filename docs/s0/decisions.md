# S0 decisions and remaining gates

Updated 2026-10-20. **S0 is complete for the M4 Max and M1 Ultra reference environments.**
It includes contracts, frozen real/synthetic incumbent baselines, controlled
native interchange and memory experiments, and fresh-process profiling.
The [final closure record](../../bench/results/s0-closure.json) verifies all
required records and profiles; S1 has not started. The
versioned descriptor and probe producers are experimental. No stable engine ABI,
production downstream adapter or production allocator is released.
The [closure scope](closure-scope.md) maps each original S0 requirement to its
required evidence and separates later implementation and qualification gates.

## Decisions

| Boundary | Decision | Evidence and consequence |
|---|---|---|
| Explicit pandas backend | Conditional go to S1 | Synthetic and real P1 pipelines fix default/Arrow/mixed dtypes, index preservation, literal/null filtering, first-occurrence factorization and stable sorting against independent oracles. These are incumbent CPU pipelines, not accelerated implementations. |
| Arrow shared Metal storage | Controlled owned-allocation route | mmap-backed shared buffers preserve addresses and sliced offsets through actual C capsule imports. Native `BufferView` descriptors retain resources independently of producer Python objects. |
| Foreign wrapping | Conservative copy policy | The probe splits readable pages into distinct VM regions, rejects the single-region proof and verifies an explicit exact copy. A production `copy=False` importer is not implemented; its required behavior is rejection without a proven legal allocation. |
| Metal to MLX | Copy immutable inputs by default | MLX 0.32.2 can alias supported Metal DLPack handles/offsets, but computation can donate and mutate borrowed storage. The strict immutable-input route is `mx.from_dlpack(producer, copy=True)`; aliasing is only an exchange capability. |
| fp64/negative strides | Reject strict Metal tensor handoff | Tested MLX errors. Canonical fp64 remains in Arrow/CPU storage; explicit domain recentering/conversion is separately accounted. |
| Graph build identity | Verified isolated local build | The builder records source/header/tool/configuration identities before/after compilation and verifies the copied package and extension. Existing unverified binaries never acquire a verified-source label merely from their hash. |
| Graph ingress/results | Actual S0 compatibility prototype | Retained native descriptors at nonzero offsets become Arrow/CPU views consumed by existing `Graph.from_edges`. Exact graph results and ownership are checked; current snapshot and result-staging copies are disclosed. Direct native graph adoption and new constructors remain S1/S2 work. |
| Geometry canonical storage | Actual S0 compatibility prototype | Retained descriptor-backed Point/MultiPolygon arrays preserve fp64, nested offsets, validity and metadata. Existing domain ingestion creates separate local fp32 compute views; canonical storage remains unchanged. |
| Empty sliced Arrow stream chunks | Explicit normalization boundary | Empty arrays are rebuilt recursively at offset zero with exact types/metadata. The raw PyArrow 20 failure remains diagnostic; the admitted contract requires normalized import/selection to succeed. Unsupported empty layouts reject explicitly. |
| Real application fixtures | Frozen offline aviation baseline | Published airport/route/country subsets feed all three consumers, with source/license records, independent oracles, output hashes and bounded fixture sizes. Small semantic relevance does not establish scale or speedup. |
| Memory accounting | Executable specification and observations | The admission reference model and controlled native alias fixture test the declared protocol. Separate fresh-process RSS profiles observe consumer runs; neither mechanism implements a production cross-allocator coordinator. |
| Generic async exchange | Defer | A negotiated two-queue Metal event with target value 7 works. Ordinary Arrow/DLPack export remains producer-complete; there is no inferred universal event protocol. |
| Arrow kernel interception | **No-go for initial delivery** | No shim is built or installed. The explicit backend can proceed without this optional mechanism. State/resolver, aggregate merge, lifecycle and recursion experiments remain prerequisites. |
| Release/platform matrix | Still open | Closure reports identify each tested host separately. A deployment-target compile or successful second-host run does not qualify macOS 15 runtime behavior, low-memory devices or untested MLX/Arrow builds. |

## Descriptor v1 contract

`include/ma.h` defines a C-compatible, size/version-tagged buffer view and pure
host validation. It includes CPU/native kind, allocation/device identity,
mapping and native handle, capacity/range, access/immutability flags, owner
retain/release callbacks, and event plus counter value. Logical byte offset is
applied exactly once. Checked addition/multiplication never alter the output
on overflow. Tests include ranges above 32 bits without allocating them, C
linkage, missing ownership, alignment, unsupported versions, and incomplete
producer state.

Validation checks structure, not arbitrary foreign object validity. It does not
dereference pointers, call ownership callbacks, create Metal state or wait.
Import must subsequently validate device/resource identity, actual capacity,
storage mode, permissions, and immutable snapshot policy; copy descriptor fields,
retain the owner, and release only after final CPU/GPU use. Owners keep backing
resources **and** completion objects alive. Callbacks must be thread-safe and
GIL-independent; production Python adapters need a native owner rather than an
arbitrary Python callback. Larger structs with the same version may add trailing
fields; unknown version/flags/reserved fields are rejected. Tensor interpretation
is a separate descriptor/API to be specified before production binding.

The S0 `BufferView` helper exercises this contract with actual Metal resources:
it copies the descriptor, checks the logical range/alignment, and uses native
retain/release callbacks that do not depend on a Python owner or the GIL.
Clones share the native owner; Arrow views can outlive the original producer.
The graph and geometry probes test nonzero offsets, exact outputs and final
owner release. These controlled ready-buffer paths do not implement arbitrary
foreign-resource validation or downstream runtime borrowing.

Synchronous ready-data exchange is mandatory. Optional asynchronous imports
require a negotiated event type/device/target and a retained completion object.
The physical probe exercises distinct queues and source/destination byte offsets,
has a bounded wait, and publishes no result after command failure/timeout.
Fault injection and pending-producer destruction remain S1 resource tests.

## Frozen MLX exchange and immutability policy

For the tested shared-storage Metal producer, contiguous slices pass for int8,
int16, int32, int64, uint8, uint16, uint32, uint64, float16, float32, unpacked bool
and complex64. Alias checks compare both native handle and byte offset. A
positive-stride two-dimensional int32 view and empty tensor pass. fp64 and
negative strides are rejected. Producer-side bounds, alignment and dimensions
above `INT_MAX` are rejected before a capsule can expose invalid memory.

This is an **exchange** matrix, not permission to run arbitrary MLX operations on
immutable shared inputs. In the pinned environment, temporary MLX inputs were
donated to an output operation and the producer's bytes changed. A NumPy
`writeable=False` view did not prevent the mutation. Retaining an allocation
proves lifetime; matching pointers proves aliasing; neither enforces read-only
semantics.

The initial strict DLPack policy therefore uses
`mx.from_dlpack(producer, copy=True)` for immutable canonical inputs. The contract
checks a different native allocation and unchanged source bytes through the same
donation opportunity, reporting the copied payload. `copy=False` remains limited
to controlled read/exchange probes or an explicitly mutable, exclusive
allocation. The raw mutation observation is diagnostic, so a version that stops
reproducing it does not automatically relax the conservative policy.

The aviation geometry pipeline uses an owned NumPy label snapshot and retains an
explicit MLX array before feature computation. Its known 1,852-byte label copy is
inside the timed ingress and reported separately. General read-only foreign
buffer support is not inferred from that workaround.

No arithmetic/GPU-kernel matrix or bfloat16 support is established. Nullable
columns need explicit validity; Arrow bitmaps require unpacking; strings and
dictionaries need structured components. Chunk concatenation, geometry
conversion and CPU-to-Metal adoption are separate operations with explicit copy
boundaries. Unconsumed capsules release their owner; consumed capsules transfer
exactly one deleter obligation. Ordinary module import does not create the
native device.

## Native CPU/GPU capability scope

The S0 C ABI implements descriptor validation and checked arithmetic. The native
Metal module adds controlled producers, retained descriptor views and blit/event
experiments. Python helpers implement explicit empty-chunk compatibility and the
admission reference model. Existing pandas/graph/spatial baseline routes remain
incumbent operations, not new Metal Arrow CPU/GPU primitives.

The complete [capability inventory](../../bench/workloads/s0-capabilities.json)
freezes required families, numerical policies, routing rules and S0 gate records.
The S1 mandatory native CPU/GPU work includes:

| Family | Minimum semantics and consumer |
|---|---|
| Fixed-width movement | Offset/null-aware filter, take, slice, gather/scatter and permutation inversion for all three consumers; lossless fp64 payload movement |
| Boolean/comparison | Packed Arrow validity, explicit Kleene/null policy, checked selected cardinality |
| Ordering and identity | Stable key/value sort, first-occurrence and sorted factorization; exact IDs and deterministic graph edge order |
| Construction | Histogram, exclusive scan, segment boundaries, compaction and stable CSR/CSC fill |
| Segments | Integer reductions with explicit overflow policy; deterministic fp32 tree with independent cancellation-aware accuracy bounds |
| Narrow strings | UTF-8 length and literal predicates needed by P1; unsupported regex/Unicode semantics return capability errors |
| Nested geometry | Coordinate/validity gathers, checked offset rebasing and multipart/list movement with full metadata |

fp64 arithmetic is CPU-only. `execution=gpu` must reject unsupported operations;
`auto` may select a declared CPU implementation. Capability keys include type,
layout, options, sizes and memory budget. Python fallbacks remain explicitly
labeled incumbent operations. Freeze each arithmetic error/tolerance contract
with its independent tests before writing that kernel; no universal fp32 epsilon
is inferred from S0 exchange success.

## Shared memory admission protocol

The production design calls for one coordinator per physical device/context.
Each allocation registers
`(device identity, allocation identity, capacity, owner, allocator, storage kind)`.
Views retain references to that entry; overlapping slices are not charged again.
The owning allocation is charged until its last external view and pending GPU
submission release it. Graph, MLX and Arrow cache lifetimes are separate from
the reference lifetime and must be visible to the coordinator.

An invocation supplies a checked upper bound for output, temporary, retained and
external bytes. Under one admission lock the coordinator charges the unique live
allocations and reserves the upper bound before allocation/submission. It then
commits reservations to allocations as they materialize. Error/replay releases
unused reservations; completed work releases scratch after its completion token.
GPU-derived counts require a bounded first pass, checked count readback and a
second reservation before output allocation. Unbounded candidate expansion or
overflow returns a controlled error or an explicitly budgeted incumbent fallback.

`bench/s0/memory_probe.py` now makes the reservation/registration part executable
as a reference state machine. Tests cover unique-allocation charging across
aliases, atomic over-budget rejection, commit/cancel/release, uint64 overflow
and competing reservations. A separate physical fixture manually registers
native, Arrow and MLX views of one real allocation, verifies native owner
lifetimes and compares allocator observations. These are declared allocations;
the helper does not intercept downstream heaps or GPU command submission.

`bench/s0/profile.py` launches independent fresh processes under the
[frozen observation policy](../../bench/workloads/s0-profile-policy.json).
It records sampled RSS, worker RSS high-water and separate Arrow/MLX counters,
with timeouts and termination after observed budget overruns. Missing values
remain unknown; overlapping counters are never summed. The default smoke/medium
RSS budget is 1 GiB per worker, and large is 4 GiB. These observation budgets
cannot prevent every allocation or establish a complete GPU peak.

Third-party memory not registered by allocation identity remains a gap, never
zero. Production admission must enforce conservative headroom, device limits,
checked upper bounds and supported cache trimming across actual consumers.
That coordinator, real pending-GPU lifetime accounting and production fault/
concurrency tests remain S1 work. The reference model and isolated profiles do
not qualify a production allocator.

## Optional hook experiment checklist

Before reconsidering even a tiny allowlist:

1. Build an isolated shim against the exact Arrow source/binary identity; save
   original callbacks and compare wrappers captured before and after activation.
2. Preserve original state or adapt every resolver/state consumer. Cast output
   resolution cannot receive an incompatible wrapper state.
3. Trace per-span aggregate initialization, mixed-route merge and finalize;
   replay requires owning arrays/options and a bounded memory reservation.
4. Install only at startup; use atomic disable for future execution. Restore
   callback memory only after proven quiescence of workers and delayed states.
5. Prove fallback bypass cannot recurse, under errors and concurrent operations.

No integer-only stateless smoke can qualify cast/aggregate hooks. These are
explicitly deferred experiments; this step makes no captured-reference or
unchanged-code acceleration claim.

## Workload freeze and closure evidence

The JSON manifests freeze seeds, distributions, small/medium/large sizes,
semantic oracles and timing boundaries before engine tuning. Synthetic P1/G1/GEO1
remain stress fixtures. The separate
[aviation-v1 manifest](../../bench/data/aviation/manifest.json) freezes actual
published records for `P1_REAL`, `G1_REAL` and `GEO1_REAL`: 871 airports, 6,554
route records and nine country geometries. Source hashes, licensing, exact
selection rules and frozen output hashes accompany the checked-in data.
The real dataset is a small semantic fixture; the synthetic cases supply larger
stress sizes.

The three real pipelines exercise Arrow/pandas filtering and factorization,
graph construction and incoming reachability, and native geometry selection,
spatial queries, MLX feature gathering and completed host output. Their
independent oracles check complete records and row identity, original route
identity, and fp64 GEOS geometry results plus exact feature outputs. The
[application contract](application-workloads.md) records historical-data,
geometry and memory limits. Its 256 MiB per-workload declaration is a planning
reservation; runtime/JIT/cache overhead is separate and downstream allocators
do not enforce it.

P1 timings sum three complete dtype variants through eager frame/dictionary/
count materialization. G1/GEO1 and the real pipelines also include the declared
output materialization boundary. Fixture decoding/preparation and independent
oracle verification are excluded from pipeline timings and identified in the
manifests. One-process repetitions create fresh objects but retain process,
library and JIT state. Fresh-process wall time additionally includes interpreter
startup, worker imports/preparation, verification and RSS polling. Report both;
do not subtract overhead or compare differently bounded pipeline numbers.

P1 timing revision 2 supersedes the preliminary revision 1. Initial medium
measurements revealed that Python row serialization/checksumming consumed over
90% of the timed interval, obscuring the actual application work. The correction
moves verification outside the pipeline timer without changing data, output
schema, operations, seed or checksum. A simulated ten-second verification delay
tests that it cannot contaminate pipeline timing. Preliminary JSON/Markdown are
retained under `bench/results/preliminary/`; those timings must not be compared
directly with revision 2. This methodology correction precedes engine tuning.

Older reports remain historical observations of their exact source/dependency/
timing configuration. They do not establish closure of the newly added
normalization, native descriptor, build provenance, real-data, immutability or
memory gates.

The following reports passed validation and the consolidated evidence audit:

| Evidence | Planned report |
|---|---|
| M4 Max contracts and incumbent pipelines | [smoke](../../bench/results/s0-closure-m4-smoke.json), [medium](../../bench/results/s0-closure-m4-medium.json), [large](../../bench/results/s0-closure-m4-large.json) |
| M4 Max isolated process/memory observations | [medium](../../bench/results/s0-profile-m4-medium.json), [large](../../bench/results/s0-profile-m4-large.json) |
| Additional M1 Ultra host | [smoke](../../bench/results/m1-ultra/s0-closure-m1-smoke.json), [medium](../../bench/results/m1-ultra/s0-closure-m1-medium.json), [large](../../bench/results/m1-ultra/s0-closure-m1-large.json), [profile](../../bench/results/m1-ultra/s0-profile-m1-medium.json) |
| Consolidated statuses and evidence hashes | [S0 closure record](../../bench/results/s0-closure.json) |

The final record verifies six full reports and six isolated process profiles,
including both hosts and forced graph CPU baselines. Each full report passes
32 contracts and six workloads. Every profile passes its observation budget;
source identities and output checksums agree across hosts. The remote large
profile uses one fresh process per suite; other profiles use three. macOS 15
runtime, low-memory machines and other dependency versions remain release
qualification gaps.

The >=1.25x median end-to-end benefit and <=10% regression targets remain
proposed release gates. None is achieved or forecast by S0. Real fixtures,
declared observation budgets and a verifiable graph build are now implemented;
production admission, native consumer adapters and accelerated primitives are
still later work.

## Engineering estimates after S0

Planning ranges below are engineering estimates, not benchmark-derived promises.
They assume one experienced systems engineer plus access to both consumer
repositories; some work can overlap with additional owners.

| Work | Effort range | Exit |
|---|---:|---|
| S1 storage/runtime/admission | 2–4 weeks | Native CPU import, retained offsets, completion, exact allocation accounting, errors and pressure |
| S1 CPU primitives/semantic oracles | 3–5 weeks | Required operations with checked limits, independent property/adversarial tests |
| S1 GPU primitives and calibration | 4–7 weeks | Real GPU routes, deterministic/precision checks, bounded scratch and measured routing |
| S2 pandas | 2–3 weeks | Explicit adapter and complete P1 semantics/performance |
| S2 metal-graph | 2–4 weeks | Offset-aware borrowing, exact identities, stable construction and result export |
| S2 mlx-geospatial | 2–4 weeks | Canonical geometry retention, local views, selections/index composition and GEO1 |
| S3 packaging and release evidence | 3–5 weeks | Supported version/platform matrix, memory/contended/24-hour soak and consumer gates |

The S1–S3 entries total approximately 18–32 engineer-weeks. This excludes
the completed S0 work and any extra effort needed for platform qualification.
It is an initial planning range, not a remaining-work forecast derived from the
current probes. Optional Arrow hooks are outside that estimate.
Re-estimate after the first integrated S1 primitive and actual consumer profiles;
do not replace a failed consumer gate with unrelated microbenchmark wins.
