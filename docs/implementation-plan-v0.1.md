# metal-arrow — v0.1 Implementation Plan (rev C.1)

**Build a shared Arrow-compatible Metal backend for pandas, metal-graph, and mlx-geospatial, with explicit data exchange, reusable parallel primitives, and demonstrated end-to-end benefits on Apple Silicon.**

*Revised 2026-10-19 following the feasibility review and the user's confirmation that the graph target is the local `metal-graph` project; S0 findings and S1 foundation status incorporated 2026-10-20. This document specifies the intended engine. Implemented work and validation are tracked separately.*

Rev C supersedes rev B.1 throughout. The explicit Python and C APIs are the foundation. pandas integration, graph construction/result exchange, and native geometry/MLX exchange are first-release consumers. Global pyarrow interception is an experimental, narrowly allowlisted adapter. The Polars engine, general query-plan IR, broad Acero overrides, and a comprehensive pandas proxy are deferred. Polars and DuckDB remain comparison engines.

**Evidence status (updated 2026-10-23).** S0 includes runnable contract probes, frozen synthetic and real application baselines, native descriptor consumer prototypes, physical Metal/MLX interchange experiments, verified graph build provenance and isolated process memory profiles. PyArrow 20 empty sliced chunks have an explicit normalization policy. MLX input donation requires an owned copy before arbitrary computation on canonical immutable inputs. S1 now includes [retained CPU/Metal storage, native admission and CPU take/scan](s1/storage-cpu-foundation.md) plus [Arrow columns, chunks, schema preservation and native C import/export](s1/arrow-columns.md), [schema-preserving take/filter](s1/selection.md), [tables over independently chunked columns](s1/tables.md), [stable sorting with permutation inversion](s1/sorting.md), [factorization with dictionary encode/decode](s1/factorization.md) and a [Metal compute runtime with forced-GPU routes for the raw take, scan, sort and inversion primitives](s1/gpu-execution.md), checked against the native CPU routes, a [per-context Metal buffer cache](s1/buffer-cache.md) that reuses released storage, [forced-GPU column, chunk and table routes for selection, sorting and inversion](s1/gpu-columns.md) over null, Boolean, fixed-width, struct and dictionary layouts, and [construction and segment primitives](s1/construction.md) (histogram, stable descending positions, gather, COO symmetrization, stable COO→CSR, segment boundaries, integer and CPU float segment reductions) whose composition reproduces metal-graph's `Graph::build` byte for byte on both routes. The remaining primitive inventory, runtime scope, GPU routes for variable-width and list layouts and for factorization, and measured AUTO routing remain open. See [PROGRESS.md](PROGRESS.md), [S0 decisions](s0/decisions.md) and the [closure scope](s0/closure-scope.md) for actual validation and remaining release qualifications. Earlier revisions' claimed measurements remain unverified. Local M4 Max measurements of the [forced-GPU raw primitives](../bench/results/s1-gpu/m4/gpu-primitives.md), the [column routes](../bench/results/s1-columns/m4/gpu-columns.md), the [rewritten native CPU selection](../bench/results/s1-cpu-selection/m4/comparison.md) and the [CSR construction composition](../bench/results/s1-construction/m4/csr-build.md) exist. The [pandas showcase](../bench/results/pandas-showcase/README.md) now measures explicit synthetic pandas round trips, with a sort benefit and selection conversion costs; a production accelerated backend, measured AUTO route and general application speedups remain unestablished. Speedup thresholds below are acceptance criteria, not achieved or predicted results.

**Names.** Project/PyPI `metal-arrow`; import `metal_arrow` (`ma`); C ABI prefix `ma_`; C++ namespace `ma`; Metal entry points `ma_`; environment prefix `MA_`; core `macore` / `libmetalarrow.dylib`; bindings `metal_arrow._core`; experimental adapter `metal_arrow.accelerate`. `metal_arrow.polars` and `ma.Plan` are reserved future surfaces, not v0.1 APIs.

## 0. Orientation and invariants

Sections 1–2 define scope and architecture; 3–7 define proposed interfaces, representations, ownership, and algorithms; 8–10 define the three consumer integrations; 11–12 define execution and interchange; 13–15 define stages, tests, and release evidence. Sections 16–19 record risks, deferred work, sources, and revision decisions. API examples and repository layouts are proposals. They must not be mistaken for existing code.

Implementation proceeds through S0–S3 in §13. Maintain `docs/PROGRESS.md` when implementation begins, and write ADRs for substantive changes to these contracts. Previous ADR numbers in rev B.1 were planned filenames, not evidence that the decisions had already been implemented. Correctness and consumer contracts take precedence over performance targets.

| ID | Invariant |
|---|---|
| I1 | CPU access follows completion of the producing GPU work. Shared storage removes some copies, not ordering. Cross-queue dependencies require explicit synchronization. |
| I2 | Routing preserves the declared operation semantics, including dtype, null policy, ordering, and errors. Float reductions use an explicitly documented numerical contract. No implicit fp64 downcast. |
| I3 | Lengths, byte arithmetic, cardinalities, and allocation products are checked in 64 bits on the host and GPU. A 32-bit fast path is used only after bounds are proved. |
| I4 | No mandatory algorithm requires 64-bit atomic add/CAS or inter-threadgroup spin waiting. Optional device features have runtime gates and tested fallbacks. |
| I5 | Arrow exports obey Arrow's physical layouts and preserve schema/extension metadata. Domain compute views are separate from canonical storage. |
| I6 | Every imported or exported view retains its owner through the last CPU/GPU use. The completion object and allocation have explicit, independent lifetimes. |
| I7 | `execution="gpu"` fails on unsupported execution instead of silently substituting the CPU. GPU tests assert the path; `auto` may use a documented fallback. |
| I8 | Public performance claims require reproducible, checked-in JSON and Markdown reports from physical hardware, with fully consumed results and exact source revisions. |
| I9 | The core depends on the Arrow C ABI, not libarrow or Python. Optional pyarrow shims may link their matching libarrow build. |
| I10 | Kernels with barriers keep all participating threads alive through those barriers. GPU-produced indirect arguments are consumed only after an explicit producer/consumer ordering boundary. |
| I11 | Strict kernels use safe floating-point compilation with contraction disabled where exact operation ordering is required. FTZ/underflow handling is validated per operation, not inferred from compiler flags. |
| I12 | A hooked Arrow kernel preserves the original observable contract or uses the original implementation. Undefined null payload bytes and padding are not universal equality requirements. |
| I13 | Ordinary pyarrow exchange exposes completed CPU-accessible Arrow arrays. Generic asynchronous Metal Arrow exchange is not assumed interoperable without negotiated event semantics. |
| I14 | Allocation admission includes inputs, outputs, scratch, retained consumer data, and concurrent work. Failed or oversized requests produce a controlled error/fallback, not partial results. |
| I15 | Graph IDs/order and geospatial CRS, precision, topology metadata, nulls, and empty values survive adapters according to §§9–10. |
| I16 | Importing `metal_arrow` or its accelerator module does not mutate global Arrow state or install a process-wide allocator. Activation is explicit. |

**Definition of done.** The mandatory operation/adapter matrix is implemented and tested; all three §15 consumer gates pass; supported native CPU fallbacks are real implementations; any shipped hook passes its own compatibility gates; release artifacts and consumer compatibility revisions are recorded. Deferred features and unsupported cases remain explicit. A fast primitive alone does not satisfy a consumer gate.

## 1. Thesis, priorities, and scope

metal-arrow provides immutable column/geometry storage compatible with Arrow, a Metal runtime, a small set of shared data-parallel operations, and adapters to existing libraries. pandas supplies DataFrame/index semantics; metal-graph retains graph algorithms and graph identity rules; mlx-geospatial retains spatial predicates, spatial-index policy, precision decisions, and GEOS refinement. The shared engine accelerates movement and construction where measured workloads justify it.

| Priority | Consumer | Initial useful boundary | Required evidence |
|---|---|---|---|
| P0 | pandas | Arrow-backed ingestion, explicit filtering/sorting/factorization/string predicates, semantics-preserving return; narrow opt-in hooks where proven | Default, Arrow-backed, and mixed-frame pipelines; covered versus uncovered time |
| P0 | metal-graph | Arrow edge/property input, stable ID mapping and CSR construction, native result exchange | Ingest → build → existing graph algorithm → Arrow/MLX output |
| P0 | mlx-geospatial | Native GeoArrow buffers/attributes, derived local-frame compute views, spatial-index construction primitives | Ingest → filter → build/query → attribute gather → MLX features |
| P1 | Shared infrastructure | Ownership, offsets, synchronization, native CPU fallback, bounded memory, telemetry | Cross-library lifetime, correctness, and resource tests |
| Deferred | Additional engines | Polars engine, DuckDB/DataFusion execution adapters, generic plan compiler | Only after the three initial consumers demonstrate benefit |

**Mandatory v0.1 scope:** Arrow C array/stream import/export; chunk-aware fixed-width and string columns; metadata-preserving native geometry exchange for Point/Polygon/MultiPolygon; safe native Metal buffer exchange; a precise MLX conversion matrix; stable filter/take/slice; compare/null/boolean operations and selected integer arithmetic; selected string length/literal predicates; stable key/value sort; factorization with first-occurrence and sorted policies; histogram, exclusive scan, segment boundaries, compaction, gather/scatter, permutation inversion, deterministic segmented reduction, and stable CSR/CSC construction. Include narrow nested movement required by geometry, not a general nested-expression engine.

**Conditional v0.1 scope:** a small allowlist of pyarrow hooks; additional strings/casts/reductions; hash-backed acceleration of factorization/membership; native relational joins/grouping only if S0 profiles show a material consumer need and the mandatory work remains on track. The Python explicit API may use unhooked pyarrow/Acero for unsupported table operations; that is labeled CPU execution.

**Deferred:** process-wide Arrow pool replacement; whole-operation Acero monkeypatches; general pandas merge/groupby/rolling proxies; Polars `MetalEngine`; JSON physical-plan IR; GPU Parquet decode; broad regex/Unicode/datetime/decimal coverage; a general geometry engine; general fp64 GPU arithmetic; JIT/fusion framework; disk spilling; multi-GPU, Linux, and x86 execution. Import/export of an unsupported compute type may be lossless passthrough when safe, without claiming GPU support.

ArrowMetal and other engines remain evaluation candidates. S0 assesses reusable kernels or contribution opportunities using pinned code and semantic tests; competitor feature counts and release cadence are not architectural requirements. The value proposition is demonstrated integration with the three consumers.

## 2. Architecture and initial decisions

| Area | Decision | Validation or limitation |
|---|---|---|
| Core | C++20, metal-cpp, MSL, C ABI independent of libarrow | Reuse reviewed runtime patterns from metal-graph; do not mechanically fork its allocator/queue ownership model |
| Platform | Initial macOS 15+ arm64 support; Metal 3 command API | Pin deployment target and metallib target; test the oldest supported OS and relevant GPU families |
| Runtime | Explicit context owns/borrows device resources, queue, allocator, and pipeline cache | S0 defines whether an existing graph context can be borrowed; separate queues use explicit dependencies |
| Storage | Arrow-compatible layouts, chunk collections, retained native views | Offset-aware bindings and full schema metadata are mandatory |
| Allocations | Shared-storage arena, tracked resources, bounded scratch/cache | Runtime page size, `maxBufferLength`, working-set constraints, memory pressure, and owner lifetime checked |
| Foreign memory | Existing registered Metal resource or documented-contract `bytesNoCopy`; otherwise copy | Multiple readable VM regions do not satisfy Apple's single-region requirement |
| Numeric policy | Native integer/fp32 primitives; exact fp64 movement and operation-specific ordering; fp64 arithmetic on CPU | Domain precision conversions require an explicit adapter policy |
| Algorithms | Multi-pass scan/radix/compaction with explicit inter-dispatch ordering | No decoupled look-back in the initial implementation |
| CPU support | Native CPU implementations for the required shared primitive subset | Python-only Arrow fallbacks are separate and do not satisfy the native ABI contract |
| Bindings | nanobind for the core; optional version-matched C++/Cython pyarrow shim | Dependency upgrades do not disable the independent core |
| Hook support | Initially one validated pyarrow ABI, a second only after the first passes | S0 selects exact versions; unknown versions disable only the experimental adapter |
| Packaging | Start with the Python versions used by the three consumer test environments | Expand the wheel matrix after integration gates; do not promise cp310–cp314 plus five shims immediately |
| Execution | Eager calls complete before ordinary CPU export; bounded batches may retain pending work | Data-dependent materialization can require multiple submissions and waits |
| Optimization | Capability and measured cost routing; no mandatory JIT | Keep unsupported operations correct and observable |

Planned ADR topics: scope and consumer boundaries; native buffer/completion ABI; legal foreign-memory wrapping; fp64/geometry precision; native CPU capability set; process-global hook lifecycle; shared memory accounting; downstream semantic compatibility; evidence and release gates. Decide support versions from tested combinations rather than inheriting rev B.1's version promises.

## 3. Proposed public surfaces

All examples below are design sketches. S0 freezes names, ownership, and return types before implementing them. No global enablement occurs on import.

```python
import metal_arrow as ma

ctx = ma.Context(execution="auto", memory_limit_bytes=budget)
ctx.capabilities()                    # per op/type/options: native CPU, GPU, Python fallback
ctx.device_info()                     # physical limits and measured/runtime capabilities
ctx.memory_info()                     # live/retained/cached/scratch/external bytes, alias-aware
ctx.explain("take", table, indices)    # capability, costs, estimated peak, conversions

t = ma.from_arrow(obj, context=ctx, copy=None)
# copy=False: fail if physical data copying is required; copy=True: make an owned snapshot.
# copy=None: choose a safe path and report each copied/wrapped/adopted buffer.
c = t["id"]
t2 = ma.take(t, indices)
t3 = ma.filter(t2, predicate, null_selection_behavior="drop")
t3.to_arrow()                         # wait as needed; CPU-compatible Arrow export

codes, dictionary = ma.factorize(c, order="sorted", null_policy="mask")
# Arrow dictionary encoding uses its own first-occurrence contract.
counts = ma.histogram(codes, num_bins=n)
offsets = ma.exclusive_scan(counts, output_dtype="uint64", checked=True,
                            include_total=True)  # n counts -> n+1 offsets, including terminal total
segments = ma.segment_boundaries(sorted_keys)
out = ma.segment_reduce(values, offsets, op="sum", deterministic=True)
csr = ma.coo_to_csr(rows, cols, values=None, num_rows=n,
                   stable=True, duplicates="preserve")
# CSR returns offsets, indices, optional values and input-edge permutation.

pt = ma.from_pandas(df, preserve_index=True, context=ctx)
result = ma.take(pt, row_selection).to_pandas()
# pandas metadata is an adapter contract; arbitrary operations do not silently preserve it.

tensor = c.to_mlx(copy=None)           # only supported null-free tensor-compatible types
nullable = c.to_mlx_nullable(mask="bitmap")
# nullable carries values, bitmap, validity_bit_offset, and logical length.
back = ma.from_dlpack(mx_array, context=ctx, copy=None)

geometry = ma.from_geoarrow(arrow_geometry, context=ctx)
# Canonical geometry and its coordinate/offset views; no spatial predicate API here.
selection = ma.take(geometry, row_selection, materialize=False)
selected_geometry = selection.materialize()

with ctx.batch(max_scratch_bytes=scratch_budget):
    selected = ma.take(t, indices)
    ordered = ma.sort_indices(selected, keys=[("id", "ascending")])
# Export or a required size read may flush the current phase before context exit.

import metal_arrow.accelerate as accel
accel.enable(functions=["match_substring", "is_in"])  # proposed allowlist; requires validated shim
accel.status()                         # coverage, fallback/replay reasons, versions
accel.disable()                        # atomic routing change; installed trampolines remain
```

**Result and option contracts.** Operation names that mirror Arrow use Arrow options and semantics. Shared construction primitives specify their own options rather than pretending to be Arrow kernels. Geometry selections and pandas metadata wrappers have explicit materialization/export rules. `copy=False` governs physical copying, not metadata object allocation; transformations such as fp64→local-fp32 necessarily allocate and cannot satisfy a no-copy conversion request.

**C ABI proposal.** Export versioned, size-tagged POD descriptors and opaque retained handles. Provide context creation/release, capability query, array/chunked-table import/export, native buffer import/export, completion wait/query, memory accounting, and typed entry points for the mandatory primitives. Return status plus a context-local error string. Include `MA_ENOTSUP`, `MA_EOVERFLOW`, `MA_EOOM`, `MA_ETIMEOUT`, and backend failure; never write partial public results on error. ABI changes require a version negotiation rule. No Arrow C++ type, Python object, `std::shared_ptr`, or C++ exception crosses the C boundary.

`ma_call`-style dynamic dispatch may exist for supported operations, but capability queries must distinguish `native_cpu`, `metal`, and `python_arrow`. A C caller cannot select a Python-only fallback. Required native primitives implement both CPU and GPU behavior; optional operations return `MA_ENOTSUP` when no native route exists. A future caller-supplied fallback callback needs a separately versioned ABI and is not assumed in v0.1.

## 4. Planned repository and downstream changes

Only this planning document exists at revision time. Paths below describe future work, not files created by this revision.

```text
include/ma.h                          # versioned C ABI and descriptor declarations
src/runtime/                          # context, allocator, resource registry, completion, planner
src/column/                           # schemas, chunks, layouts, Arrow C ownership
src/kernels/                          # Metal primitives and shared host/kernel POD contract
src/primitives/                       # scan, sort, factorize, gather, segments, CSR host drivers
src/cpu/                              # real native CPU counterparts for required primitives
src/c_api/                            # validation, status/error and ABI translation
src/python/                           # nanobind bindings
python/metal_arrow/                   # explicit Python API and adapter policy
python/metal_arrow/adapters/          # pandas metadata and GeoArrow interchange
accel/                               # isolated optional pyarrow shims and hook descriptors
tests/{native,property,interop}/       # primitive, layout, lifetime, synchronization tests
tests/integration/                    # pinned pandas, metal-graph, mlx-geospatial consumers
tests/accelerate/                     # only the admitted experimental hook inventory
bench/{workloads,baselines,results}/   # manifests, complete pipelines, machine evidence
docs/{limits,determinism,interop}.md
docs/{pandas,metal-graph,mlx-geospatial}.md
docs/adr/                            # decision records written during implementation
```

Proposed consumer-owned adapter work must be tracked as coordinated changes in `../metal-graph` and `../mlx-spatial`; importing metal-arrow alone cannot change their current interfaces. Pin tested consumer commits in the compatibility manifest. Keep graph/spatial algorithms in their owning repositories. Prefer a shared descriptor contract over three incompatible allocator abstractions; extracting a standalone runtime package is optional and requires evidence that its maintenance cost is worthwhile.

## 5. Data model and semantic metadata

**Buffer view.** Store native resource handle if present, byte offset/length, permitted access, device identity, allocation identity, retained owner, and completion dependency. Distinguish allocation capacity from the logical Arrow buffer extent. Alias accounting uses allocation identity, not pointer values alone. A borrowed view cannot outlive the retained producer, and a mutable producer must promise no conflicting mutation or supply a snapshot.

**Column and chunks.** A Column represents one Arrow array with dtype, signed 64-bit length/offset/null count, buffers, children, dictionary, full field metadata, and ownership. A ChunkedColumn holds ordered chunks and checked cumulative row offsets. A Table holds a schema, chunked columns, and a common logical row count; column chunk boundaries need not match. Kernels either process aligned logical ranges, build a chunk lookup, or explicitly coalesce with reported copying. `combine_chunks()` is never hidden in a claimed no-copy path. First-occurrence order is global across chunks.

**Types and v0.1 treatment:**

| Type/layout | Mandatory treatment | Restrictions |
|---|---|---|
| Signed/unsigned integers through 64 bits | Movement, comparisons, sort, factorization, count/scan and selected arithmetic | Explicit checked/wrapping semantics; narrowing checked |
| fp32 | Movement, compare/sort, deterministic segmented sum/min/max | Numeric tolerances and FTZ policy in §11; hooks require stronger equivalence |
| fp64 | Lossless movement, operation-specific compare/sort; CPU arithmetic | No implicit downcast; local-frame geometry conversion is separate |
| Arrow bool and validity | Packed bitmaps with arbitrary logical bit offset | Tensor booleans require unpacking; no reading unspecified padding |
| string/large_string, binary/large_binary | Movement, factorization/membership, selected literal/ASCII predicates | Respect 32/64-bit offsets and UTF-8 semantics; unsupported text uses CPU |
| Dictionary | Preserve dictionary metadata; encode/decode as admitted | Unify chunk dictionaries explicitly; codes from different dictionaries are not comparable |
| Struct/fixed-size-list/list/large-list | Metadata-preserving exchange and narrow nested gather/filter for geometry | Full nested expression compute deferred |
| Native GeoArrow Point/Polygon/MultiPolygon | Canonical float64 coordinates, full offsets, validity and extension metadata | Domain conversions and supported edge semantics in §10 |
| Temporal values | Lossless movement and integer-key ordering when valid | Calendar/time-zone extraction deferred unless workload-driven |
| Other extension/storage types | Safe lossless passthrough where defined; otherwise clear rejection | No silent metadata loss or GPU-coverage claim |

Arrow slices retain the base owner and respect both parent and child offsets. String offsets may start above zero. Null and empty are distinct for strings and geometry. For imported bitmaps, load only valid bytes; use bounded head/tail handling or padded temporary copies when vector kernels require it. Page readability alone does not authorize overreading unrelated live objects.

**Schema preservation.** Preserve field names, field nullability, field/schema metadata, extension name and metadata, dictionary ordering, time zones, and nested children through identity and row-selection operations. pandas index descriptors and GeoArrow CRS/edge metadata live in adapter-aware metadata, with explicit rules for transformations that invalidate them. Unknown extension types may pass through unchanged, but kernels must not reinterpret their physical storage as equivalent logical values without authorization from a registered adapter.

**Ordering.** Stable sort retains input order among equal keys. `factorize(order="first")` and `factorize(order="sorted")` are distinct contracts; null policy is explicit. CSR construction preserves edge order within rows when requested and returns permutations needed to align weights/properties. Any optional coalescing of duplicate edges requires an explicit reduction policy. Geometry row selection preserves all nesting levels and validity even when a consumer uses a simplified compute view.

## 6. Ownership, memory, and synchronization

### 6.1 Native buffer and completion contract

Before implementing consumer adapters, freeze a versioned borrowed-buffer descriptor containing:

- `struct_size`, ABI version, allocation identity, device identity and storage/access flags;
- a tagged CPU-range or Metal-buffer representation: host allocation base address and access permissions for CPU memory, or a retained `MTLBuffer` and an explicitly available host mapping for CPU-accessible Metal storage;
- byte offset, byte length and allocation capacity; the logical address is the chosen allocation/mapping base plus the byte offset exactly once;
- dtype/element width and tensor shape/stride fields in a separate tensor-view descriptor;
- owner context plus retain/release callbacks that remain valid until the final use;
- a completion token, with explicit event object **and target counter value** for the Metal implementation.

Define whether descriptor import borrows or consumes each reference; no ambiguous ownership transfer. A CPU-range descriptor and native CPU execution must work without creating Metal state; an unavailable host mapping is an explicit capability limitation. Release callbacks must be callable safely from the specified threads, including language-runtime/GIL requirements. Command submissions retain every referenced resource and owner until completion or failure. Python object destruction cannot free memory still used by GPU work.

The synchronous adapter is mandatory: finish the producer, retain the buffer view, then submit the consumer. An optional asynchronous adapter negotiates compatible device/event handling and encodes a wait before access. Hazard tracking on one queue is not a cross-queue protocol. Unknown producer event conventions are rejected or require producer-side synchronization; never assume every foreign event is ready at value 1.

### 6.2 Arena and foreign-memory import

Use shared-storage, hazard-tracked buffers. Start with bounded arena slabs and a distinct scratch pool; slab sizes and export alignment are tunable after S0 measurements, not fixed to a 128 GB machine. Query host page size and device `maxBufferLength`; validate all rounded lengths and products before allocation. Maintain the Arrow alignment/padding guarantees for owned buffers. Suballocations bind at their actual byte offsets.

`mmap`-backed, page-aligned slabs wrapped with `bytesNoCopy` remain an option, subject to the documented single-VM-region contract and S0 measurement against normal shared Metal allocations. They do not establish a general safe-fork guarantee. Do not make every allocation strategy depend on an unverified fork property.

Import policy, in order:

1. Reuse a known retained native resource with checked range/device/access metadata.
2. For foreign CPU memory, wrap only when page alignment, rounded bounds, single VM region, permitted access, lifetime, and device size limits satisfy Apple's documented contract.
3. Otherwise copy into an owned buffer and record why. A future segmented import may wrap each qualifying range independently, but it must use a segmented kernel descriptor and cannot masquerade as one contiguous `MTLBuffer`.

Walking multiple mapped regions and observing readable pages is not a substitute for step 2. Reading imported data does not make it immutable: NumPy aliases and external producers can mutate shared storage. State the borrow/no-concurrent-write contract and offer snapshot copying. `copy=False` fails when it cannot be met safely.

A wrap cache retains/validates producer identity as well as address/range and device. Address reuse must never return a stale wrapper. Page-map checks are a precondition, not a lifetime pin. Small-buffer wrapping versus copying is costed from measurements.

### 6.3 Memory admission and pressure

Before dispatch, estimate and reserve the peak live footprint: owned inputs, borrowed inputs accounted once, outputs, scratch, sort ping-pong buffers, retained selections, graph CSR/transpose/edge lists, geometry/index buffers, and concurrent submissions. Account for other MLX/graph allocations using reported counters or configured external reservations; do not claim complete visibility when the adapter cannot provide it.

Expose distinct live, cached, reserved, scratch, wrapped, and external bytes, with an `external_accounting_complete` flag. Do not add process footprint and Metal allocation counters as if they were disjoint. Use process physical-footprint/memory-pressure observations alongside allocator counters; mmap-backed and adopted memory can be represented differently by different counters.

Checked output cardinality is mandatory for joins, candidate-pair expansion, CSR expansion, nested gather, and all-match spatial output. Count before allocating; reject overflow and enforce output limits. On pressure, trim caches, reduce bounded batch sizes, then select an eligible CPU/streaming path or return `MA_EOOM`. CPU execution is not a memory escape hatch when it needs the same oversized result. Materialized outputs must fit the declared budget; chunked result APIs must genuinely bound in-flight state. Disk spilling is deferred, not considered unnecessary.

### 6.4 Residency, dispatch, and process lifecycle

Measure first allocation, first GPU touch, warm reuse, idle gaps, memory pressure and concurrent MLX work independently. Any pre-touch cost belongs in cold/end-to-end results. Keep-alive/residency refresh is initially off by default; enable only after measuring latency benefit, memory pressure, and energy on supported machines. It must be bounded, stoppable, and governed by the same budget.

Eager CPU-visible results are completed before return. A batch records dependencies and can defer waits until CPU observation, export, scratch pressure or a data-dependent allocation boundary. Exact-size filter/gather/join materialization may require count → wait → allocation → fill → wait. Do not promise one command buffer for every operation. Alternative over-allocation or capacity/result-length views require explicit bounds and consumer support.

Tracked resource declarations include every resource reached through indirect address tables. Use explicit inter-encoder dependencies where required by the chosen Metal API and target; validate rather than assuming arbitrary dispatch order supplies every barrier. GPU-generated indirect arguments use a separate ordered phase. On submission failure, poison affected results, retain resources until safe, and do not export partially initialized data.

Support `spawn` multiprocessing first. A post-fork child must not use inherited Metal runtime state; the child guard fails clearly for native GPU access. CPU-only continuation is supported only where tested owners, locks and fallback initialization are safe. Do not promise arbitrary fork-after-threading safety from an `atfork` flag. If a global Arrow pool is later introduced, its allocator service must outlive outstanding buffers, while free ranges remain reclaimable; singleton lifetime is not a license to leak all allocations.

## 7. Shared primitive inventory and algorithm contracts

The implementation should expose useful primitives directly rather than only through table operations. Each required primitive has native CPU and GPU implementations and an explicit semantic test oracle.

| Family | Required operation | Principal consumers | Initial contract |
|---|---|---|---|
| Selection | compare, null/Kleene boolean, filter, compact, gather/take | All three | Stable row order; explicit null selection; bitmap-safe |
| Sorting | stable key/value radix sort, permutation inversion | All three | 32/64-bit keys and indices with checked limits; lexicographic composition |
| Encoding | factorize, dictionary encode/decode, membership | pandas, graph | First/sorted order explicit; dictionary and null policy preserved |
| Counting | histogram/`bincount`, exclusive scan | graph, spatial | 64-bit output counts/offsets where required; overflow checked |
| Segments | boundaries/run lengths; sum/count/min/max and derived mean | graph, spatial, selected tabular work | Empty segments, tie/null policy, deterministic reduction defined |
| Sparse structure | stable COO→CSR/CSC, transpose, gather/scatter | graph, spatial indexes | Edge permutation returned; duplicates preserved by default |
| Geometry movement | coordinate/offset views, nested gather/filter, selection materialization | spatial | Full geometry nesting and metadata preserved |
| Strings | UTF-8 length, literal contains/prefix/suffix; optional ASCII case map | pandas, graph IDs | Exact text semantics or original CPU path |
| Arithmetic | selected checked/wrapping integer operations; bounded fp32 subset | pandas, preprocessing | No change of dtype/overflow policy through routing |

**Scan.** Use hierarchical reduce → scan partials → scan tiles, without cross-threadgroup spinning. Provide uint32 and uint64 accumulation/output variants; 64-bit totals are necessary even when input flags are 32-bit. Ordinary exclusive scan returns n prefixes for n inputs; `include_total=True` returns n+1 offsets ending in the checked total, including `[0]` for empty input. CSR and segment construction use the terminal-offset form. Validate prefix overflow and empty input. All levels are bounded by the scratch reservation; report actual traffic separately from useful input/output bytes.

**Compaction and bitmaps.** Count selections, scan counts, and scatter stably. A source SIMD ballot does not imply exclusive ownership of a destination bitmap word after compaction: adjacent source groups can share that word. Use destination-word ownership, a second packing pass, or an explicitly correct atomic scheme. Test partial words, sliced masks, `emit_null`, and independently chunked inputs. Gather validity from logical source indices; never inherit unrelated padding bits.

**Stable radix sort.** Start with a conventional multi-pass implementation: compute per-tile histograms from the current input ordering for each digit pass, scan those counts, compute local stable ranks, and scatter key/payload pairs. Global digit totals may be computed up front, but per-tile populations change after permutation. A global histogram does not remove the per-pass tile-histogram work in this design. Recalculate bytes, scratch, and launch costs from the actual implementation; discard rev B.1's fixed 45–65 ms forecast. Onesweep-style chained scans and decoupled fallback are deferred until forward-progress and algorithmic contracts are independently validated.

Use operation-specific transforms for signed integers and floating keys. Pin NaN payload, ±0, null placement and tie rules separately for Arrow sort, Arrow hashing, graph factorization, and consumer comparators. Do not apply one total-order transform to every operation. Multi-key sorting uses stable composition. String sorting beyond what graph IDs need may use the CPU initially; record this explicitly.

**Factorization and hash options.** A sorted construction path can serve graph IDs and avoid making a particular hash-table limit universal. If the proposed 32-bit fingerprint/index slots are adopted, the build representation is limited to at most `2^28 - 1` input rows for its stated fingerprint budget. Enforce that cap on accumulated chunk input, not only distinct keys. A different larger-input route must be named and tested; 64-bit Arrow lengths alone do not extend hash capacity. First-occurrence output requires deterministic canonicalization after insertion. Dictionary unification and null encoding are separate operations with explicit ownership and memory costs.

**Histogram/scatter.** Histogram bins use checked bounds and enough count width; avoid mandatory 64-bit atomics by partitioned partial counts and deterministic merges when necessary. Define scatter collisions: plain scatter requires unique destinations, while duplicate updates require a named reduction. No unsynchronized last-writer-wins contract in the mandatory set.

**Segments and CSR.** Segment offsets are monotone, start within the values range, and include a checked terminal offset. Define identities/validity for empty segments. Stable CSR construction validates dense endpoints, counts degrees, scans offsets, and fills rows in declared edge order; transpose returns a new permutation. Use stable sort/rank construction or another proven stable fill, not unordered atomic cursors when the consumer requires repeatability. Weights and property rows follow the same permutation.

**Nested movement.** Point selection gathers coordinate tuples/children and top-level validity; native Points have no variable-length geometry-offset hierarchy. Polygon/MultiPolygon selection gathers each required offset level, scans resulting lengths, gathers coordinates and validity, then rebases offsets without changing multipart structure. A selection view may defer this work, but Arrow export materializes when required and accounts for retained original buffers and peak output memory. Implement the narrow geometry layouts before general nested operations.

**Strings and numerical guards.** Select literal-search kernels from real string-length and pattern distributions. ASCII fast paths detect unsupported text and replay without changing output shape/errors. Unicode character length is not generally an offsets difference. A flushed fp32 result cannot be detected by asking whether that result is subnormal: conservative input-bit/underflow checks or replay around suspicious zero/boundary results are required for exact hooks. Cover normal operands producing subnormals and cancellation. Optional float kernels remain unhooked until their guard is proven.

**Metal conventions.** Keep host/kernel parameter layouts versioned and alignment-checked, use offset-aware buffer binding, validate pipeline execution width/threadgroup limits, and gate optional atomics by runtime capability. The 31 buffer-slot limit requires bounded binding sets or a declared indirect resource table. Every indirect resource remains retained and declared to the encoder. Optional 64-bit min/max atomics may accelerate compatible hardware; the fallback must preserve results. Performance specializations are introduced only after the conservative paths pass tests.

## 8. pandas integration and experimental pyarrow acceleration

The pandas adapter is a consumer of the explicit Arrow/Metal core. Its first purpose is to make supported operations and conversions useful in real pandas pipelines while preserving pandas semantics. Optional kernel hooks are a separate experimental integration; their presence, breadth or maintenance schedule must not block the shared core or the metal-graph and mlx-geospatial adapters.

### 8.1 Scope and activation

The supported starting point is Arrow-backed columns: pandas `ArrowDtype`, explicitly Arrow-backed reader output, and the pandas 3 default string dtype when pyarrow is installed. Normal pandas numeric columns remain NumPy-backed. Loading metal-arrow does not change dtypes, reader defaults, the Arrow allocator or any global compute function.

All APIs in this section are **proposed planning interfaces**, to be finalized after S0. An experimental session could look like:

```python
import metal_arrow as ma
import metal_arrow.accelerate as accel   # importing does not install or enable hooks

# Explicit operations remain available without modifying pyarrow.
table = ma.from_pandas(df)

# Optional startup activation, before any concurrent Arrow execution.
accel.enable(functions=["utf8_upper", "match_substring"])
report = accel.status()
accel.disable()                         # disables GPU routing; see §8.4
```

The default allowlist is empty until a release supplies a small, validated list. Unknown functions, types, options or pyarrow builds retain the original path. A launcher, if later justified, is explicit opt-in and applies the same allowlist. It must not silently set `dtype_backend="pyarrow"` or activate on import.

Changing readers to Arrow-backed dtypes is a separate user choice because it can change missing-value behavior, result dtypes and downstream compatibility. Documentation must distinguish acceleration of existing code from a deliberate dtype migration.

### 8.2 What pandas can reach

Maintain this coverage table against each supported pandas/pyarrow pair, using source inspection and executed path assertions rather than counting matching function names.

| pandas surface | Expected integration | Initial policy |
|---|---|---|
| Arrow-backed `.str.upper/lower`, literal contains and length | Arrow compute can reach a validated hook | Candidate allowlist; ASCII guards where required |
| Default pandas 3 string predicates and integer results | Arrow compute, then conversion to NumPy or nullable pandas arrays | Include conversion cost in pipeline timing |
| Arrow-backed integer compare, filter and take | Selected Arrow kernels or explicit adapter operations | Expand only after primitive correctness gates |
| Arrow-backed sorting, unique and factorization | Vector/stateful Arrow execution | Later candidates after lifecycle and chunking validation |
| NumPy-backed numeric columns | NumPy/pandas execution | No transparent acceleration claim |
| Numeric groupby aggregations, rolling, resample and pivot | Frequently pandas/Cython or masked NumPy paths | Original pandas execution |
| pandas merge/groupby on Arrow-backed keys | Some key factorization can call Arrow | Partial reach; no whole-operation speedup claim |
| float64 arithmetic, nonliteral regex, unsupported Unicode or timezone semantics | Original implementation | Exact CPU fallback |
| Readers and serialization | Existing pandas/pyarrow readers | No GPU decode or allocator acceleration claim |

Default string storage is conditional on pyarrow being installed; it does not imply that pandas uses Arrow for every column or every operation. Default string predicate/length outputs can leave Arrow storage, creating additional CPU work and materialization boundaries. The reference behavior is documented in the [pandas string migration guide](https://pandas.pydata.org/docs/user_guide/migration-3-strings.html) and [Arrow integration guide](https://pandas.pydata.org/pandas-docs/stable/user_guide/pyarrow.html).

An explicit adapter must preserve index values/names, duplicate labels, column ordering, extension dtypes, categorical metadata, null/NaN distinctions and relevant schema metadata. Index alignment remains a pandas responsibility unless a later adapter explicitly implements it. A table conversion must not advertise a lossless pandas round trip until these cases pass.

Do not replace pandas `merge` or `groupby` with an Arrow/Acero operation on the assumption that their contracts match. Null-key matching, categorical groups, sorting, duplicate expansion, index construction and reduction options require a separate compatibility specification. Full method interception is outside the mandatory MVP.

### 8.3 Hook architecture and compatibility boundary

Hooks remain a shim over the standalone core; the core links no libarrow. A shim may mutate supported kernel entries only after S0 establishes that the exact installed build has the expected API/layout. This is an experimental use of Arrow internals, not an Arrow-supported plugin contract.

Start with one pinned pyarrow version and, if needed for the actual consumers, a second pinned version. Record the tested patch versions, CPython versions, build provenance and shim identity in a checked-in compatibility manifest. Matching an SO number is necessary but is not alone evidence that an arbitrary custom build is compatible. Unknown builds fail closed to the original execution path with a clear status reason.

The initial candidates are stateless, fixed-signature operations with observable benefit in the selected pandas workloads. Generated Python wrappers can retain Arrow `Function` objects, so module-attribute rebinding is not equivalent to intercepting all callers. Tests must cover references captured before startup activation and accurately report any remaining CPU paths.

Global Arrow memory-pool replacement, Acero private-function patches, aggregate hooks, cast hooks and broad registry replacement are **not mandatory MVP components**. Each requires an independent correctness and maintenance case before inclusion. Arena allocation remains available through explicit metal-arrow operations; it does not become a process-wide pandas prerequisite.

Every hook descriptor declares its signature, options, null handling, output allocation/chunking behavior, original callbacks, state behavior, supported build identity and reason for replay. Unsupported configurations are rejected before GPU execution where possible. Runtime telemetry identifies the selected path, copies, synchronization, replay and fallback reasons.

### 8.4 Installation, concurrency and shutdown

Install trampolines once, at explicit startup, before concurrent Arrow or native callers begin execution. A Python GIL does not establish this safety because Arrow calls can release it and native consumers may never acquire it.

After installation, enable/disable changes an atomic routing control; it does not rewrite kernel function pointers or `std::function` objects while callers may access them. Each invocation snapshots a consistent routing decision, and disabling waits only when the API explicitly promises to drain work.

Physical restoration or unloading is permitted only at proven process-wide quiescence. A zero count of tagged states is insufficient: a caller may already be entering initialization without having registered its state. The initial implementation should retain installed trampolines for the process lifetime and make disabled execution pass through to saved originals.

Define nesting and repeated enable/disable behavior, shutdown lifetime, interaction with other accelerators and fork/spawn behavior before enabling hooks in supported releases. Conflicting third-party patches disable the affected integration unless composition has been tested. Lifecycle tests must include GIL-released calls, delayed Acero states, concurrent fallback and teardown.

The relevant upstream structures are the non-atomic callback fields in [Arrow's kernel API](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/kernel.h); their mutation is subject to the [C++ data-race rules](https://eel.is/c++draft/intro.races#17).

### 8.5 State, replay and fallback contracts

Original Arrow callbacks must see the original state type. Prefer preserving that state and keeping hook metadata in a sidecar with explicit ownership and destruction. If tagged wrapper states are used, enumerate and adapt **every** state consumer, including output-type resolvers, execution callbacks, merge/finalize and CPU fallback. Passing a wrapper to an unmodified resolver is unsafe.

Parameterized casts are a mandatory probe before any cast hook expands the allowlist: Arrow resolves output types before execution, and timestamp/time/duration and decimal casts can read `CastState` from the context. See [output resolution](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/exec.cc#L667-L672) and [cast-state access](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/kernels/scalar_cast_internal.cc#L220-L234).

Stateful aggregation requires an invocation-level protocol, not merely “one path per state.” Arrow 20 creates per-span aggregate states and merges them into an overall state, so unequal chunks can produce CPU and GPU states in one invocation. Define a shared routing decision or an exact normalization/merge protocol covering CPU→GPU, GPU→CPU, empty states and late replay before exposing aggregate hooks. See [ScalarAggExecutor](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/exec.cc#L1077-L1091).

Replay retains owning buffers, scalars, options and types for every input needed to reconstruct original execution; copying `ExecSpan` alone retains no ownership. An input stream whose earlier buffers cannot safely be retained must stay on the original path or use a separately specified bounded materialization strategy. Replay memory contributes to peak-memory reporting and dispatch decisions.

CPU fallback must bypass installed hooks. Calling `pyarrow.compute` or an adapter entry point from metal-arrow without a bypass mechanism can recursively re-enter the same GPU planner. Use saved originals or a scoped, exception-safe bypass guard that covers nested fallback and state restoration. Verify the bypass under threads and reentrant operations.

Preserve Arrow-visible values, validity, type, relevant ordering, chunking and errors for each hooked operation. Undefined padding and bytes beneath nulls are compared only where Arrow specifies them; do not turn allocator contents into an impossible compatibility promise. Never publish partial GPU output before replay is complete.

For float32, subnormal operands must be detected from stored bit patterns. A post-compute “is subnormal” check cannot discover a result already flushed to zero. Define conservative operand/exponent or suspicious-result guards and replay when exactness is uncertain; test normal operands whose product or difference becomes subnormal, minimum-normal boundaries, signed zero and NaNs. Float hooks remain off the initial allowlist until these guards are verified.

### 8.6 Staged acceptance

The stages below refine the shared S0–S3 sequence; they introduce no fixed-duration delivery promise. Performance reporting and release decisions follow §15.

| Stage | pandas work | Exit evidence |
|---|---|---|
| S0 — Contracts | Trace actual pipelines; validate conversion semantics, shim feasibility and lifecycle; choose pinned versions | Coverage matrix, recorded CPU paths, state/resolver and concurrency design, representative datasets |
| S1 — Primitives | Exercise the explicit API against pandas/Arrow references | Correctness and memory accounting for supported primitive operations, including safe CPU fallback |
| S2 — Three adapters | Deliver the pandas conversion/explicit-operation adapter alongside graph and geospatial adapters; optionally trial a tiny hook allowlist | End-to-end consumer tests, documented dtype/index behavior, no dependence on global pool or broad hooks |
| S3 — Measured expansion | Add only hooks or adapter operations shown to dominate user workloads | Per-operation semantic coverage, reproducible end-to-end benefit and acceptable maintenance cost |

The workload set includes default pandas dtypes, explicit Arrow-backed dtypes and mixed frames; chunked Parquet inputs; nullable data; float64 numerics; multilingual text; literal and real regex patterns; small interactive frames and memory-sized datasets. Include at least one realistic pipeline dominated by unhooked groupby/merge work to expose the acceleration ceiling.

Measure complete pandas operations and pipelines, including conversion, allocation, fallback, synchronization and return to NumPy. Report cold, warm and idle cases and peak live memory. Hook call counts supplement CPU-time attribution; they do not establish accelerated runtime share. Hook benchmarks use identical user code before/after activation. Explicit-adapter benchmarks use equivalent pipelines with identical inputs, semantics and outputs, including conversion costs; dtype migration is reported separately.

Run relevant pandas extension/string suites and focused adapter tests against an unhooked baseline. Add path assertions for intended GPU cases so silent fallback cannot satisfy acceleration gates. Cover unequal chunk orders, pre-captured references, parameterized options, repeated enable/disable, replay after earlier work, output resolver state and fallback recursion. Broad upstream suites complement these integration-specific tests.

The release claim must name the operations, dtypes, versions and dataset sizes that improved. No universal pandas speedup or threshold is promised; expansion proceeds when measured user workloads justify it.

## 9. metal-graph integration

**Target and boundary.** The graph consumer is the local `metal-graph` project (`/Users/tunguz/Programming/metal-graph`, Python import `metal_graph`). metal-arrow supplies columnar ingestion, ID mapping, construction primitives, edge properties and buffer exchange. PageRank/PPR, HITS, BFS, k-hop and WCC remain graph algorithms owned by metal-graph. This section specifies planned, co-versioned changes to both projects; none of the proposed adapters is already implemented.

### 9.1 Existing behavior and the integration gap

The current Python constructor converts endpoints with `np.asarray`, materializes contiguous uint32 indices, and retains defensive copies of endpoints and weights. External-ID factorization concatenates both endpoint arrays and calls sorted `np.unique(..., return_inverse=True)`. Its C++ binding accepts CPU ndarrays and exports newly allocated NumPy results. See:

- [Python graph construction](/Users/tunguz/Programming/metal-graph/python/metal_graph/__init__.py:109).
- [External-ID factorization](/Users/tunguz/Programming/metal-graph/python/metal_graph/_ids.py:9).
- [CPU input and result bindings](/Users/tunguz/Programming/metal-graph/src/python/bindings.cpp:35).

The native graph is an immutable snapshot with out-CSR, a lazily built in-CSR, degree worklists and user↔canonical permutations. Canonical vertex order is a stable sort by descending out-degree. CSR fill preserves stored-edge order; algorithms depend on that deterministic order. Construction currently uses CPU histograms, prefix sums and a sequential fill. See [graph representation](/Users/tunguz/Programming/metal-graph/src/graph/graph.hpp:33) and [construction](/Users/tunguz/Programming/metal-graph/src/graph/build.cpp:40).

Consequently, adding `Column.to_mlx()` does not integrate this graph library. The first integration must remove avoidable conversions at its own construction and result boundaries and measure the complete pipeline.

### 9.2 Proposed downstream adapters

The following signatures describe the intended surface; S0 settles exact names, options and ownership rules in a joint ADR before implementation.

```python
G = metal_graph.Graph.from_arrow(
    edges, source="src", target="dst", weight=None,
    vertices=None, directed=True,
)
G = metal_graph.Graph.from_csr(
    row_offsets, col_indices, weights=None,
    external_ids=None, edge_ids=None, directed=True,
)
ranks = metal_graph.pagerank(G, result_format="arrow")
```

- `from_arrow` accepts an Arrow table/record-batch stream or metal-arrow table through the standard capsule boundary. Endpoint columns may contain supported integer or string IDs; reject null endpoints explicitly. Decide nullable/nonfinite weight behavior before conversion and preserve the existing finite, nonnegative weight requirement.
- `vertices` supplies an explicit external-ID universe so isolated vertices survive. Reject endpoints absent from that universe; define duplicate vertex declarations deterministically. Without a universe, infer vertices from the endpoint union using the existing sorted-ID policy.
- `from_csr` accepts supported Arrow numeric arrays or the §6 native buffer descriptor. Validate offsets, final edge count, index bounds, weight length and ownership before accepting buffers. Its inputs describe USER vertex space; canonicalization and any necessary permutation are explicit construction steps, with their allocations reported.
- For the initial `from_csr`, `external_ids`, when supplied, must be unique and sorted in the existing USER-order policy, with one entry per row. Reject arbitrary dictionary order rather than silently relabeling endpoints. A future explicit remapping option must permute rows and column indices together and return the mapping.
- `from_csr(directed=False)` consumes already symmetric stored adjacency and never symmetrizes it again. Validate reciprocal multiplicity and weights. Directed CSR defaults original edge IDs to flat input slots. Undirected CSR initially requires `edge_ids` identifying each reciprocal pair as one logical edge, with one stored entry for each logical self-loop; validate those identities. Use `from_arrow` for one-direction logical undirected edge lists. Automatic reciprocal pairing can be added later under a separately specified stable policy.
- A validated CSR can be borrowed when its representation and ordering satisfy the graph contract. Arbitrary input does not receive a zero-copy guarantee merely because it is a CSR. An advanced canonical import, if later needed, must carry and validate both permutations and required metadata.
- Result options preserve the existing default NumPy behavior. The Arrow/native result path owns retained result buffers, translates to USER order on the selected processor, and exports through the appropriate synchronized boundary. MLX export uses the §12 capability matrix.
- Dense vectors, sparse vertex/edge IDs and top-k pairs need separate result schemas. Specify sentinel values, shapes and ID spaces per algorithm; never expose canonical indices as if they were user indices.

These adapters are optional downstream integration dependencies. Installing or using metal-arrow alone must not import metal-graph or change its default APIs.

### 9.3 Graph semantics that construction must preserve

| Concern | Required contract |
|---|---|
| External identity | Integer and string IDs remain exact; signed/unsigned mixtures that cannot share a lossless integer type are rejected. No float64 intermediate for integer IDs. |
| Factorization order | metal-graph uses sorted unique external IDs. Arrow `dictionary_encode` uses first occurrence. Expose the order explicitly in the reusable factorization API and return dictionary, codes and required remapping permutations. |
| Isolated vertices | An explicit vertex universe or dense `num_vertices` equivalent preserves vertices absent from all edges, including an entirely edgeless graph. |
| Duplicate edges | Preserve parallel edges by default, including their weights and original edge IDs. Deduplication/coalescing is a separate, explicit preprocessing operation. |
| Self-loops | Preserve them. Undirected construction stores each non-self edge in both directions and each self-loop once, matching existing behavior. |
| Edge order | Stable row grouping retains original stored-edge order within each CSR row; transpose construction preserves the corresponding deterministic order. Unordered atomic cursor fill is insufficient. |
| Vertex renumbering | Descending out-degree canonicalization remains stable on ties, with complete USER↔CANONICAL maps. Public algorithm inputs and outputs remain in USER space. |
| Snapshot ownership | Imported inputs are immutable for the snapshot lifetime. Retain an enforceable immutable owner or copy; merely retaining a mutable array does not protect the snapshot. |
| Nulls and weights | Reject null endpoints; define null-weight policy explicitly. Preserve finite/nonnegative checks and the existing float32 weight conversion policy, with conversion cost visible. |

Sorted factorization is a graph adapter policy, not a change to Arrow-compatible `unique` or `dictionary_encode`. Golden tests compare external dictionaries, codes, permutations, CSR offsets/indices/weights and original-edge IDs, not only algorithm results.

### 9.4 Reusable primitives and their ownership

The initial reusable set is degree histogram/`bincount`, exclusive scan, stable radix ordering, run boundaries, gather, permutation inversion and stable COO→CSR/CSC construction. Stable grouping plus scan/gather can compose construction; prefer composition until profiling justifies a specialized builder.

Expose checked output-size computation and caller-visible scratch requirements. A construction operation must account for symmetrization, the transpose, permutations and temporary edge orderings before allocating. Avoid retaining redundant edge lists solely because an adapter introduced another representation.

The baseline segmented reductions are part of the shared primitive set. Additional reduction variants, reusable factorization state and edge-property filtering are expansion work when a measured graph workflow needs them. Sparse linear algebra and traversal kernels stay in metal-graph; do not grow a second graph engine inside metal-arrow.

### 9.5 Native buffers, synchronization and runtime reuse

Use the versioned native buffer ownership/offset/completion contract in §6. Both producer and consumer retain the owner and backing Metal resource until all uses finish; the descriptor includes byte range, dtype/device, mutability and completion event **plus its value**. Validate the descriptor version and capabilities before interpreting it.

The first adapter is synchronous: finish producing work before graph construction or result consumption, then borrow compatible buffers. This establishes correctness and measures copy elimination without introducing an untested cross-queue scheduling dependency. Separate queue hazard tracking is not a substitute for explicit producer completion.

A later asynchronous adapter may encode event waits/signals or use an agreed execution context. It requires lifetime tests with pending work, consumer destruction and producer destruction, and a measured end-to-end benefit. It is not a prerequisite for the first supported graph pipeline.

The current graph `Buffer` has no suballocation offset, while metal-arrow slabs do ([runtime interface](/Users/tunguz/Programming/metal-graph/src/runtime/runtime.hpp:31)). Add an offset-aware borrowed view at the integration boundary. Do not reinterpret a slab base as the first element or wrap the same underlying allocation repeatedly as unrelated resources.

Choose shared runtime components or a narrow interoperability ABI deliberately in the S0 ADR. Do not copy the runtime into a third adapter library. Each library may retain its existing execution context initially, with explicit synchronization and memory accounting.

### 9.6 Limits, fallback and memory accounting

The current graph implementation uses uint32 CSR offsets and indices, with an enforced maximum of 2³¹−1 vertices and stored edges ([checked limits](/Users/tunguz/Programming/metal-graph/src/graph/build.cpp:21)). metal-arrow's int64 rows and external IDs do not lift this downstream limit.

Check input counts, symmetrized stored-edge counts, every narrowing conversion and allocation arithmetic before construction. Preserve exact external IDs independently of internal dense-index width. Oversized graphs return a clear capability error until a separately tested wider graph representation exists.

CPU fallback is a capability decision at the adapter boundary. Python may use documented Arrow/NumPy and existing graph CPU implementations. The standalone C ABI must advertise which construction operations have CPU implementations; unsupported operations return `MA_ENOTSUP` rather than assuming Python or libarrow is available.

Report live and peak bytes across Arrow arena allocations, graph buffers, retained external inputs, transpose state and MLX when present. Count shared backing allocations once; report logical views separately. Coordinate cache limits and expose an explicit budget before multi-representation construction exhausts unified memory.

### 9.7 Staged acceptance gates

| Stage | Required evidence before advancing |
|---|---|
| **S0 — Contracts and profile** | Joint ADR fixes schemas, ID/order/null policy, buffer descriptor version, ownership, downstream limits and supported version pair. Profile the current real graph pipeline, separating ingest, factorization, CSR build, transpose, algorithm, boundary conversion and peak memory. Select its fixed input fixture and correctness oracle. |
| **S1 — Primitives** | Stable factorization and construction components match current graph semantics on duplicates, self-loops, isolated vertices, empty graphs, large exact external IDs, skewed degrees and boundary sizes. Verify checked failure before narrowing or excessive allocation. Measure construction time and scratch/peak bytes; force and assert the intended execution path. |
| **S2 — Integration** | Co-versioned `from_arrow`/`from_csr` and Arrow/native result adapters pass ownership, slice-offset, destruction-order and repeated-use tests. One mandatory real graph pipeline in §15 passes end-to-end correctness, performance and memory gates against the existing complete pipeline, including cold construction and repeated graph reuse. |
| **S3 — Expansion** | Add asynchronous exchange, further segmented-operation variants or edge-property filtering only after profiles show the remaining bottleneck and a new end-to-end gate demonstrates improvement. Broaden graph width only with matching kernel, representation and downstream API work. |

The §15 graph pipeline is a release requirement for the claimed backend integration. A fast sort microbenchmark or a successful DLPack round trip cannot substitute for it. Publish the exact metal-arrow/metal-graph versions, workload and buffer/copy/synchronization accounting with the measured result.

## 10. mlx-geospatial integration

**Purpose.** Make Metal Arrow the columnar storage and primitive backend for
`mlx-geospatial`, whose current source is `/Users/tunguz/Programming/mlx-spatial`.
The integration covers ingestion, row selection, index construction primitives,
attribute gathering and MLX handoff. `mlx-geospatial` continues to own point-in-polygon,
haversine, spatial-index policy, coordinate precision and GEOS refinement.
This section plans downstream changes; none of the proposed adapter APIs exists yet.
The common ownership/synchronization rules are in §6, interop contracts in §12,
and release-wide performance criteria in §15.

### 10.1 Canonical geometry and the compute view

The first native types are Point, Polygon and MultiPolygon. Accept both separated
`Struct<x: double, y: double, ...>` and interleaved `FixedSizeList<double>` coordinates,
with `List` or `LargeList` nesting for Polygon/MultiPolygon. Native Points have no
variable-length geometry offsets. Canonical import/export and row selection preserve
the original geometry type. Polygon-to-MultiPolygon promotion is an explicit cast or
a derived compute-view conversion, with its cost and changed type reported.
GeometryCollection, general mixed-type unions and new spatial predicates are expansion work.

Canonical storage preserves original float64 coordinates, geometry validity, every
ring/part/geometry offset level, Arrow field/schema metadata and GeoArrow extension metadata.
It also preserves dimensionality and Z/M values during selection or interchange.
Missing geometry and empty geometry remain distinct, even though neither matches a point.
The current `PolygonSet` replaces missing geometry with empty polygons and collapses
MultiPolygon part offsets for containment; those are derived-view transformations,
not permitted changes to canonical Arrow storage [G1].

The adapter validates geometry kind, offset bounds, coordinate layout and supported
dimensions before constructing the domain view. It preserves CRS and edge interpretation;
planar containment must reject unsupported spherical/ellipsoidal edge semantics rather
than silently applying planar predicates. CRS/origin checks remain domain-library checks.
Metadata preservation alone does not implement reprojection or geodesic geometry.

The optional cached compute view contains local float32 XY coordinates, domain offsets,
bounds and the original float64 origin. Recenter in float64 before casting to float32,
matching the existing precision contract [G2]. Keep original buffers available for
round trips and exact-boundary requests. The float32 local view is a derived tensor
representation; do not export it as canonical GeoArrow coordinates with the original CRS.
Dropping Z/M for a 2-D predicate is explicit and affects only that compute view.
The cache key includes source ownership/version, row selection, layout and origin.
External mutation cannot leave a cached view silently stale; use the §6 ownership policy.

Current domain kernels use int32 offsets and polygon identifiers. Validate every
narrowing conversion and reject or partition oversized inputs before dispatch.
Metal Arrow's int64 storage contract does not imply that downstream kernels accept
2^31 vertices or arbitrary int64 identifiers. Document both layers' limits [G1].

### 10.2 Ingestion, selection and attribute output

Use native GeoArrow/PyCapsule input to avoid rebuilding Shapely objects when buffers
already exist. GeoPandas supports `to_arrow(geometry_encoding="geoarrow")`; its default
encoding is WKB [G3]. WKB/GeoParquet input remains supported through an explicit CPU
decode stage, whose time and allocated bytes appear in pipeline measurements.
Reading a WKB binary column without copying its bytes does not eliminate geometry decoding.

Record each boundary as buffer reuse, format conversion, precision conversion or copy.
Float64-to-local-float32 conversion allocates; separated-to-interleaved conversion may
allocate because current domain kernels consume `(N, 2)` coordinates. Neither is
advertised as zero-copy. Start with one supported compute layout and measure alternatives.

Provide narrow nested `take`/`filter` and offset rebasing for the supported geometry
types, or retain an immutable geometry column plus a row-selection view until materialization.
Selection views must carry validity, metadata, source ownership and original row positions.
Define materialization at the adapter boundary; no kernel may interpret logical selected
rows as contiguous original rows. Preserve attributes and geometries under the same selection.
This is not a requirement to implement all nested Arrow compute in the initial release.

Spatial output exposes first-match labels or all-match positional pairs for attribute
gathering. Preserve the domain's first-match policy and deterministic pair order.
Left joins preserve unmatched rows once; duplicate pandas index labels must not create
additional matches. Keep nullable, dictionary/categorical and temporal attribute dtypes
through gathering, with pandas conversion at the requested output boundary [G4].

**Proposed adapter sketch — names and signatures require S0 validation:**

```python
zones = ma.from_arrow(zone_frame.to_arrow(geometry_encoding="geoarrow"))
polyset = ms.PolygonSet.from_arrow(zones["geometry"], retain_original=True)
local = polyset.to_local_arrow(point_table["geometry"])
index = ms.GridIndex(polyset)
zone_ids = index.query(local)  # existing domain query, MLX result
```
The sketch does not imply that these methods are implemented or that all stages avoid copies.
An exact-boundary route must pass retained original float64 coordinates to the domain
refinement path. Current `exact_boundary=True` rejects device-only `LocalPoints`; preserving
original data is a prerequisite for a new adapter contract, not an existing capability [G5].

### 10.3 Shared primitives and delivery stages

Source-visible candidates are stable key/value sort, histogram/count-by-key, exclusive
scan, compaction, gather, segmented reductions and count→scan→fill CSR construction.
Current grid construction uses NumPy repeat/sort/bincount/cumsum; the edge index has
similar work [G6]. These are profiling candidates, not measured bottlenecks in this plan.
Prefer the same primitives used by the graph adapter. Do not move spatial-index heuristics
or duplicate the existing PIP/haversine kernels into Metal Arrow.

| Stage | Spatial deliverable | Acceptance evidence |
|---|---|---|
| S0 — contracts and profile | Pin supported GeoArrow layouts, metadata, precision, ownership, selection semantics and downstream limits; profile representative current pipelines. | Round-trip fixtures and documented baseline boundaries; separate decode, recenter, index build, query, refine and gather costs. |
| S1 — shared primitives | Expose the measured useful sort/scan/compact/gather/CSR operations through the common backend API. | Match existing domain intermediates and outputs; quantify setup cost and crossover without requiring every primitive to use the GPU. |
| S2 — all three adapters | Deliver the spatial adapter alongside the pandas and metal-graph adapters; native geometry ingestion, one supported compute layout and correct attribute output. | Complete spatial pipelines pass semantic and performance gates; native buffers and retained originals have tested lifetimes. |
| S3 — expansion | Add further nested layouts, index-building acceleration, partitioned large inputs or additional domain integrations only when profiling justifies them. | New coverage has its own correctness oracle, workload and measured end-to-end benefit. |

### 10.4 Spatial acceptance workloads

Add a native/GeoParquet point table → attribute filter → local conversion → zone query
→ zone attribute gather → MLX feature/training pipeline, compared with the current
`mlx-geospatial` pipeline on identical inputs and precision semantics [G7].
Add an all-match inner/left spatial join with full attributes, compared against the
existing implementation and GeoPandas when exact GEOS semantics are requested [G4].
Measure first index construction, first query and repeated queries separately; include
CPU decoding, allocations, synchronization, materialization and peak live memory.
An index-build speedup must not be reported as a repeated-query speedup.

Correctness fixtures cover holes, Polygon/MultiPolygon promotion, null versus empty,
sliced and chunked arrays, nonzero child offsets, both coordinate layouts, Z/M retention,
CRS/origin mismatch, int32 overflow rejection, duplicate indexes and boundary adversaries.
Retain the existing no-host-materialization and no-extra-sync device-query tests [G8].
Compare approximate predicates under their documented boundary tolerance; exact-boundary
tests use retained original coordinates and GEOS, and report refinement cost separately.

**Source anchors:**

- [G1] [`_ingest.py:334`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_ingest.py:334); [GeoArrow layout specification](https://geoarrow.org/format.html); [GeoArrow metadata](https://geoarrow.org/extension-types.html).
- [G2] [`_ingest.py:611`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_ingest.py:611), [`_ingest.py:689`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_ingest.py:689), [`_precision.py:103`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_precision.py:103).
- [G3] [GeoPandas `to_arrow`](https://geopandas.org/en/stable/docs/reference/api/geopandas.GeoDataFrame.to_arrow.html); [Shapely ragged-array conversion](https://shapely.readthedocs.io/en/stable/reference/shapely.to_ragged_array.html).
- [G4] [`join.py:1557`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/join.py:1557), [`test_sjoin_all_matches.py:55`](/Users/tunguz/Programming/mlx-spatial/tests/test_sjoin_all_matches.py:55).
- [G5] [`join.py:864`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/join.py:864), [`join.py:1320`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/join.py:1320).
- [G6] [`join.py:224`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/join.py:224), [`_edge_index.py:111`](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_edge_index.py:111).
- [G7] [`mlx_feature_pipeline.py:51`](/Users/tunguz/Programming/mlx-spatial/examples/mlx_feature_pipeline.py:51).
- [G8] [`test_device_path.py:326`](/Users/tunguz/Programming/mlx-spatial/tests/test_device_path.py:326), [`test_device_path.py:356`](/Users/tunguz/Programming/mlx-spatial/tests/test_device_path.py:356).

## 11. Dispatch, fallback, and determinism

**Capability first.** Query the full tuple `(operation, input layouts/types, options, semantic policy, device, sizes, memory budget)`. A function name alone is not a capability. `execution="gpu"` requires the advertised GPU route and otherwise fails clearly; `cpu` never initializes Metal; `auto` uses the measured route that satisfies the contract. Adapter host preprocessing is disclosed even when the central primitive runs on the GPU. CPU-only installations may inspect metadata and use native CPU primitives without a Metal device.

**Cost model.** Model preparation/conversion, allocation, wrapping or copying, first touch, pipeline creation, launch regime, work, count readback, synchronization, export and fallback risk. Use per-device calibrated parameters and current chunk/layout information. Cost depends on bytes, chunk count, null density, string-length distribution, selectivity, cardinality/skew, scratch, and reuse. Compare against the CPU path actually available to that API. Do not use single-threaded Arrow throughput to select execution for an optimized native graph builder.

Imported-buffer reuse and retained derived geometry views can amortize preparation, but the first use is charged to cold execution. A per-op planner cannot assume an entire pandas expression will be fused. Profiles and counters expose time outside metal-arrow as well as inside it. Routing constants are versioned benchmark outputs, not hard-coded universal thresholds inherited from the M4 Max.

**Fallback boundaries.** Native required operations have native CPU implementations. Optional native operations with no CPU support return `MA_ENOTSUP`; Python can then invoke an explicitly labeled unhooked Arrow/pandas/domain fallback. The Python route uses original callbacks or a reentrant bypass guard so it cannot recursively enter the accelerator. Fallback after a GPU guard must retain all inputs and produce the original result/error before publication. Partial GPU result buffers remain private and are safely released.

| Operation class | Determinism and comparison contract |
|---|---|
| Arrow-compatible integer, boolean, string movement/selection | Same logical values, dtype, validity, options and documented order; byte equality only for defined payload regions |
| Stable sort | Exact permutation under the chosen comparator and tie policy; test NaNs, ±0 and null placement against the pinned reference |
| Factorization/CSR | Exact dictionaries, codes, permutations, offsets and edge order for the requested policy |
| Geometry storage | Exact canonical coordinate payload, validity, offset topology and metadata for lossless operations |
| Geometry compute view | Existing mlx-geospatial origin/tolerance policy; exact-boundary refinement uses original fp64 geometry |
| Native fp32 segmented sums | Fixed reduction structure and run-to-run repeatability on the supported configuration; numerical accuracy checked independently |
| fp64 arithmetic | CPU unless a future separately reviewed implementation exists; strict conversion never downcasts |
| Experimental Arrow hooks | Original observable Arrow contract, including supported output type/order/chunking and errors; otherwise original execution |

Fixed-tree float sums need not equal a differently ordered CPU sum bit for bit. Test them against a higher-precision reference, with cancellation-aware bounds scaled to `sum(abs(x))`, segment length, and conditioning, rather than a single relative tolerance near zero. Freeze operation-specific tolerances in S0/S1; test adversarial magnitudes, overflow, infinities, NaNs, signed zero, and subnormal input/output. Exact hook compatibility is a stronger separate requirement. A source-level FP32 configuration that permits FTZ must either reject/replay affected strict operations or expose a distinct explicitly opted-in approximate policy; it may not silently change `auto` results.

**Telemetry.** Each invocation exposes operation, consumer context, path and reason; logical rows/bytes/chunks; preparation, encode, GPU, wait and materialization time; cold/warm/idle state; copied/wrapped/adopted bytes; dispatch/submission/wait counts; peak reserved/live/scratch bytes; input/output cardinality; replay; and precision/layout conversions. Use invocation handles/context-local records under concurrency; a process-global `last_run_info` cannot be the correctness oracle for multiple simultaneous callers. Sensitive data values are not logged.

## 12. Interchange and MLX capability matrix

### 12.1 Arrow, pandas, and other table producers

Implement Arrow C array/schema and stream ownership/release rules with independent exports for repeated consumers. Honor requested schemas by returning the exact requested logical type or raising; any conversion is explicit and copy-accounted. Preserve chunking when the selected API promises it. A stream is consumed in bounded batches unless the requested algorithm explicitly requires and budgets full materialization. Do not assume a stream can be rewound for replay.

Ordinary PyCapsule exchange with pyarrow uses completed CPU-accessible arrays. If device capsules are exposed to pyarrow, they report CPU with null synchronization state after producer completion. An explicit Arrow Metal export may be supported for validated consumers, with the correct device identifier and `sync_event=NULL` after completion. Do not publish the old fresh-event/ready-at-1 convention as a generic Arrow guarantee: Arrow specifies an event type but does not negotiate the counter target. Non-null foreign events require an explicitly supported producer contract. The native §6 descriptor is the initial place for event-plus-value asynchronous exchange.

For pinned PyArrow 20, normalize imported zero-length sliced chunks to offset zero recursively before downstream `take`/concatenation. Preserve imported chunk boundaries, schema/extension metadata and nonempty borrowed buffers; report new empty offset buffers separately from payload copying. Unsupported nested layouts fail explicitly. The S0 reference adapter and adversarial tests establish this policy; production integration remains S1/S2.

Polars, DuckDB, and other Arrow producers may exchange data through these protocols without receiving dedicated GPU execution adapters. Test buffer alignment and import costs per producer instead of assuming an allocator or alignment from its library name. GeoPandas/native GeoArrow and WKB conversion follow §10. Parquet decoding remains a CPU stage using the existing reader, with projection/predicate pushdown where supported; decoding into a particular allocator is an optional measured optimization.

### 12.2 MLX tensor exchange

Pin and test the MLX conversion implementation used by each supported environment. The reviewed MLX 0.32.2 code accepts appropriate Metal-buffer DLPack views and byte offsets, evaluates its own array when exporting, rejects negative strides, and checks each shape dimension against `INT_MAX`. Treat these as version-specific facts, not an eternal interface guarantee. Validate the actual imported/exported dtype and shape, rather than relying on a blanket no-copy claim.

| Source/view | Initial route | Required behavior |
|---|---|---|
| Null-free, contiguous numeric column with supported MLX dtype | Owned MLX copy for arbitrary compute; retained Metal view only under a qualified borrowing contract | Check device, dtype width, byte offset, shape and storage mode; preserve canonical input and report copied bytes |
| fp64 Arrow values | Keep canonical CPU/Arrow storage | Strict Metal handoff rejects unsupported fp64; an explicit CPU conversion or domain local-frame conversion reports its dtype/cost |
| Arrow bool values | Unpack to MLX bool tensor | Report allocation; a packed bitmap is not an elementwise boolean tensor |
| Nullable numeric values | Structured values+validity export, or explicit fill | Carry logical length and validity bit offset; document bit order; fill is a transformation |
| Sliced columns/bitmaps | Offset-aware view or repack | Data byte offset and validity bit offset are separate; test slices starting inside a byte |
| Strings/dictionaries | Explicit codes/offsets/chars tensor components where useful | No generic string tensor; retain dictionary interpretation and null policy in the adapter |
| Nested geometry | Typed coordinate/offset views and a domain conversion | Preserve canonical geometry; local fp32 conversion is not a lossless tensor view |
| Multiple chunks | Per-chunk tensor views or explicit concatenation | No hidden concatenate/copy in `copy=False`; total Arrow length does not lift MLX dimension limits |
| Noncontiguous tensor input | Validate supported strides or make a reported contiguous copy | Negative strides rejected initially; multidimensional flattening/geometry interpretation requires an explicit API |
| Empty/oversized/unsupported input | Defined empty result or capability error | Check bounds without narrowing or accidental huge allocation |

Ordinary DLPack does not supply a universally supported Metal queue/event exchange protocol. Before export to an uncoordinated consumer, ensure producer completion; for MLX-owned input, use its exporter evaluation behavior and verify completion rather than requiring a redundant manual `mx.eval()` ritual. Raw capsules or other producers must satisfy their own ready-data contract. Asynchronous exchange is optional through negotiated native adapters, not inferred from unified memory.

For the Metal DLPack route, use the producer/consumer's documented Metal buffer handle representation and byte offset, not a CPU pointer disguised as a device buffer. Keep Arrow Metal device IDs and DLPack device ordinals separate. Validate supported storage modes; retain the capsule/owner through the consumer's final use and call deleters exactly once. Exporting a tensor does not create differentiation rules, and no autograd support is implied by data exchange.

Adopted external buffers may not appear in MLX allocator counters. Register them in the shared accounting layer where possible, publish accounting gaps otherwise, and coordinate cache budgets. A no-copy claim requires tested aliasing, correct lifetime, and measured copied bytes; it does not imply zero latency or zero allocation for metadata.

S0 reproduces input donation in MLX 0.32.2: an operation on a temporary imported array can overwrite native/Arrow storage even when its NumPy view is read-only. Aliasing and owner retention do not enforce immutability. The initial route uses `mx.from_dlpack(..., copy=True)` for native tensors or an owned snapshot for NumPy-mediated domain results. Assert the original remains unchanged after evaluation and account for copying inside the pipeline timer. General no-copy arithmetic on canonical immutable data is excluded until a consumer can enforce a tested non-donation contract.

## 13. Delivery stages and de-scoping rules

Replace the previous fixed 16-week schedule with gated stages. Estimate dates after S0 establishes workload scope and integration risks. A failed optional hook experiment does not block the explicit backend; a failed consumer gate does block claims that its backend integration is complete. Narrow or revise scope with an ADR rather than silently changing a frozen workload after seeing results.

| Stage | Work | Required exit evidence |
|---|---|---|
| S0 — Contracts and feasibility | Profile all three current pipelines; freeze representative fixtures and baseline manifests; specify native ABI/ownership, legal wrapping, MLX matrix, GeoArrow metadata/precision, graph identity/limits, CPU capability set and optional shim design | Contract fixtures pass with existing producers/reference paths; source/version manifest; detailed stage estimates; documented go/no-go for each risky boundary and optional hook experiment |
| S1 — Shared storage and primitives | Implement core CPU/GPU paths, chunk/metadata handling, memory admission, scan/sort/factorization/compaction/gather/segments/CSR, narrow strings and nested movement | Differential/property tests; real native CPU fallback; forced-GPU assertions; overflow/pressure behavior; reproducible primitive measurements and truthful conversion accounting |
| S2 — Three consumer adapters | Coordinate pandas explicit adapter, graph ingress/results, and geometry/domain views; optionally admit tiny hook allowlist; integrate one fixed end-to-end workload per consumer | P1/G1/GEO1 workloads in §15 pass correctness, performance and memory gates; compatibility commits pinned; no-host-materialization requirements preserved where applicable |
| S3 — Measured expansion and release | Optimize remaining measured bottlenecks; broaden only justified operations; package supported environments; run soak, contention and release evidence | All mandatory §15 gates; complete limits/interop docs; supported version matrix; optional features either separately qualified or excluded |

**Current S1 increments.** Shared storage and native CPU foundations are
implemented behind the experimental C ABI. The subsequent [Arrow layer](s1/arrow-columns.md)
adds columns, exact schemas, ordered chunks and independently retained C exports.
Native CPU [take/filter](s1/selection.md) on those columns and chunks preserves
schemas exactly and retains dictionaries. [Tables](s1/tables.md) keep column
chunk boundaries independent, align them by range lookup and zero-copy offset
batches, and coalesce only explicitly. [Stable sorting](s1/sorting.md) pins
PyArrow 20's comparator for columns, chunks and multi-key tables, and adds raw
key/value radix sorting and exact permutation inversion. [Factorization](s1/factorization.md)
groups by sorting rather than hashing, with explicit first/sorted order, null policy
and per-consumer float equivalence, and implements Arrow dictionary encode/decode.
Arrow imports explicitly snapshot
under AUTO/ALWAYS; foreign no-copy adoption remains open. Dedicated allocations precede arena reuse, and completed buffers
precede command submission. The [current validation record](../bench/results/s1-arrow/validation.md)
identifies the tested subset for the Arrow layer; selection, tables, sorting and
factorization have local results only. The remaining primitive/runtime inventory and GPU routes do not yet
satisfy the full S1 exit gate above.

**S0 probes before committing to implementation architecture:**

1. Arrow/Metal and Metal/MLX round trips for slices, offsets, dictionaries, metadata, lifetime and supported dtype/shape combinations. Include legal wrapping and copy fallback across foreign VM regions.
2. Native graph ingress/result descriptor proof with existing CPU behavior as oracle; identify every required offset-aware binding in metal-graph.
3. Native geometry round trip plus domain-view conversion preserving original fp64 geometry, null/empty distinction, full multipart offsets, CRS and origin.
4. Native CPU/GPU capability map, checked output sizes and memory-reservation protocol across all three allocators.
5. Optional hooks: stateless captured-reference test; state/resolver design; per-span aggregate merge analysis; startup installation and atomic disable; recursion-free fallback. No aggregate/cast hook proceeds on an integer-only smoke test.
6. Physical measurements of allocation/wrapping, first touch, warm/idle submission and CPU bandwidth; measure modest-memory hardware as well as the main development machine when available.

**De-scope order:** broad hook inventory and extra ABI versions; optional hash joins/grouping; additional string/datetime/decimal operations; asynchronous scheduling; aggressive residency policies; specialized index builders beyond composition. Polars/Acero/query-plan work is already deferred. Do not de-scope ownership correctness, checked limits, truthful memory/copy reporting, mandatory primitive CPU fallback, graph identity, geometry precision/metadata, or the three consumer integration tests.

If a required primitive cannot achieve a useful GPU route on a particular device, retain native CPU routing and revise the advertised capability table. If an entire consumer pipeline shows no material benefit, publish the result and re-scope before claiming a release for that consumer. Do not compensate by adding unrelated microbenchmark wins.

## 14. Correctness, integration testing, and CI

### 14.1 Primitive and representation tests

Use pinned Arrow/pandas operations for Arrow semantics, the existing graph constructor for graph representation, and mlx-geospatial/GEOS for the appropriate approximate/exact spatial contract. Native scalar/reference implementations are independent enough to expose GPU algorithm errors. Test properties that reflect user-visible contracts rather than mirroring implementation steps.

Cover zero and singleton input; all-null/zero-null inputs; arbitrary slice and bitmap offsets; misaligned-but-valid logical buffers; chunk boundaries independent across columns; empty chunks; nonzero string/child offsets; valid UTF-8 and unsupported fast paths; signed/unsigned boundaries; NaN payloads, ±0, infinity, subnormals, cancellation and overflow. Sort tests include duplicates and multiple key widths. Scan/count/index tests cross 32-bit boundaries using feasible large cases or checked arithmetic unit cases without fabricating giant allocations.

Nested tests preserve metadata and all offsets/children through selection and materialization. Validate Arrow outputs fully, but do not equate validation with numerical/semantic correctness. Compare defined payload bytes and logical results; undefined null bytes and padding are masked unless a stronger operation-specific contract exists.

### 14.2 Resource and concurrency tests

Test retained ownership after producer deletion; deletion while GPU work is pending; aliasing/suballocation offsets; address reuse; cache invalidation; release callbacks and interpreter shutdown; repeated independent capsule exports; partial import failures; event target values; device mismatch; timeout; command failure; and failed materialization. Verify that copied bytes and allocation counts match actual behavior.

Exercise native descriptors with independent producer/consumer queues. Synchronous mode is required; optional async mode has distinct tests. Test `copy=False` rejection and safe copying for memory that cannot be legally wrapped. Import checks must not read beyond logical buffer bounds. CPU-only mode must work without creating a Metal device.

Allocation tests cover output-count overflow, skewed candidate expansion, sort scratch reservation, retained selections, concurrent calls, cache trimming, low budgets and partial-output cleanup. Include external memory-accounting gaps and shared allocations without double counting. Test spawn workers and guarded post-fork failure; add CPU-only post-fork continuation only where it is explicitly supported.

### 14.3 Consumer regressions

**pandas:** preserve duplicate/nontrivial indexes, names, column order, extension and categorical dtypes, missing values, mixed numeric/string columns and Arrow chunking. Compare default versus Arrow-backed conversion modes separately. For admitted hooks run differential cases against saved originals plus relevant pandas extension/string suites. Cover captured wrappers, parameterized cast resolvers if admitted, mixed aggregate states if admitted, delayed state lifetimes, atomic disable, replay and fallback recursion. An unimplemented optional hook has no release coverage claim.

**metal-graph:** compare dictionaries, dense codes, USER/CANONICAL permutations, CSR/CSC offsets/indices/weights, edge IDs and results. Include isolated vertices, edgeless graphs, self-loops, parallel edges, skew, directed/undirected construction, string and exact large integer IDs, nullable endpoints, checked narrowing, repeated reuse and lazy transpose. Keep the existing public default behavior unchanged while adding explicit adapter entry points.

**mlx-geospatial:** test both coordinate layouts; native Point tuple/validity gathering with slices, nulls and empty-point representation; Polygon/MultiPolygon and holes; null versus empty; Z/M retention; child slices/chunks; CRS/origin mismatch; overflow; boundary adversaries; and duplicate pandas indexes. Preserve original geometry types except during explicit conversions. Preserve existing settled-query no-host-materialization/no-extra-sync properties. Approximate and exact-boundary tests have distinct oracles and include refinement cost.

### 14.4 CI and supported environments

S0 records a small supported matrix based on the consumer environments: CPython, pyarrow/pandas, MLX, GeoArrow/GeoPandas/Shapely, metal-graph and mlx-geospatial commits, macOS, Xcode and GPU family. Expand that matrix only with green compatibility tests. Optional shims are tested against their exact supported builds; core interoperability is tested independently of hook availability.

Use native C/C++ ABI tests and ASan/UBSan for CPU paths, Python property/integration tests, Metal validation where useful, and physical-hardware GPU tests. Hosted GPU runners are correctness-only until their capabilities are verified; they are not performance evidence. A missing GPU cannot silently pass GPU-required jobs. Test the macOS deployment floor separately from a newer development machine.

Release checks include clean wheel installation, explicit CPU and GPU paths, native library export/ABI checks, consumer integration fixtures, and a 24-hour bounded repeated-workload soak that includes construction/destruction and memory pressure. Test fixed inputs repeatedly for deterministic outputs. Record platform differences rather than assuming one GPU generation represents all supported systems.

## 15. Benchmarks and release gates

[ADR 0008](adr/0008-pandas-p2-relational-pilot.md) amends the pandas rows below
for the relational pilot. P2 is its binding performance workload. P1 and
P1_REAL continue as correctness and small-input regression controls. The
original tables retain the criteria used for the historical S0 records.

### 15.1 Evidence and workload selection

During S0 choose and freeze input manifests, distributions, sizes, output schemas, semantic options, source versions and baseline scripts. Include real user-relevant fixtures and seeded stress distributions. Freeze them before tuning; an ADR that changes a workload requires rerunning all compared paths. A tiny smoke case, a realistic medium case and a large memory-budgeted case are needed for each consumer.

Reports contain machine/OS/compiler versions, library and downstream commits, dirty status, harness and binary hashes, thread counts, environment/options, workload hash and memory budget. Store JSON plus generated Markdown. Fully consume outputs and include checksums/semantic comparisons. Separate first-process/first-use, warm repeated, and idle-separated runs; include all setup costs in the cold pipeline. GPU timestamps supplement wall-clock time, never replace it.

Measure at least 20 warm repetitions after disclosed warm-up where practical; use repeated isolated cold runs with their count disclosed. Report median, p95, variability and confidence intervals for speedup. Investigate unstable results and disclose reruns; do not discard slow runs selectively. Attribute ingest/decode, conversion, allocation/wrapping/first touch, construction, compute, synchronization, refinement, gather and output separately without subtracting them from end-to-end time.

### 15.2 Mandatory consumer workloads

| ID | Pipeline and output | Binding comparison | What must be separately visible |
|---|---|---|---|
| P1 | Parquet/table → selected string predicate → row selection → factorization/counts or stable sort → pandas result with index/dtypes preserved | Same pandas pipeline/data/semantics without metal-arrow; explicit API edits versus unchanged-code hook runs reported separately | Default, Arrow-backed and mixed dtypes; import/return conversions; uncovered pandas time |
| G1 | Arrow/Parquet edges and optional properties/vertices → exact ID mapping → stable CSR → existing PageRank or k-hop → Arrow/MLX result | Existing metal-graph pipeline, including its current construction and boundary conversions | Cold build, lazy transpose, algorithm, permutations/export, repeated graph reuse and peak memory |
| GEO1 | Native GeoArrow or decoded GeoParquet points/zones → attribute selection → local-frame conversion → spatial index build/query → attribute gather → MLX features | Existing mlx-geospatial pipeline at identical precision/refinement semantics | WKB decode if present, recentering, first index build/query, cached query, exact refinement and output |

Add diagnostic cases that expose limits: pandas dominated by unhooked groupby/real regex; all-match spatial left/inner joins with full attributes; graph property filtering and repeated algorithms; nullable/chunked inputs; low-memory operation; skewed graph/spatial candidate counts. GeoPandas/GEOS is an additional spatial reference, not a substitute for comparing against the existing accelerated mlx-geospatial implementation.

Microbenchmarks cover the shared primitives and observed bottlenecks. Compare idiomatic pyarrow, NumPy, MLX, Polars and DuckDB where they implement the same result and semantics; pin the formulation and materialize results. Use both fastest-maintained alternatives and each consumer's actual incumbent path. An engine-only result is labeled separately from interchange/materialization. Optional ArrowMetal comparison is useful for overlapping pandas workloads, not a gate based on claimed function counts.

### 15.3 Proposed acceptance thresholds

These are performance acceptance targets to confirm in S0, not forecasts. Any revision occurs before kernel tuning and is recorded with rationale.

1. **Useful benefit for every consumer:** one preselected representative P1, G1 and GEO1 workload achieves at least **1.25× median end-to-end speedup** against its actual incumbent pipeline, with uncertainty that excludes parity. G1 includes cold construction; GEO1 includes construction/conversion for the one-shot workload. A repeated-query win is reported separately and cannot conceal slower setup.
2. **No material regression under `auto`:** on the frozen small and representative regression cases, median and p95 latency stay within **10%** of the incumbent, or the adapter routes to the incumbent path. Already settled graph/spatial repeated work must preserve its existing no-copy/no-extra-sync properties. Any excluded workload is named in the support limits.
3. **Memory is a gate:** each pipeline stays within its declared admission budget; measured peak live/scratch/external bytes and accounting gaps are reported. Pressure, oversized output and unsupported narrowing produce controlled outcomes. No speedup is accepted by silently dropping attributes, canonical geometry, graph identity maps or correctness checks.
4. **Correctness is mandatory:** differential/property/consumer tests pass on every advertised environment, intended GPU paths are asserted, deterministic cases repeat correctly, native CPU paths are usable, and the release soak is clean. Exact hook errors/types/chunking remain compatible for the shipped inventory.
5. **Cold/idle and contention are reported:** disclose setup/pre-touch, idle wake-up and concurrent MLX/graph/spatial interference. No universal contention percentage is promised before measurement; if concurrency exceeds the documented budgets or invalidates routing, restrict that configuration until fixed.
6. **Packaging and documentation:** publish only combinations tested in §14; document operation/layout/size limits, precision policies, actual copied bytes, optional hook status, consumer commit compatibility and how to reproduce reports.

The old requirement for 2× on eight of twelve unrelated flagship cells, a universal 3× pandas pipeline, and fixed 65/75 ms sort timings is withdrawn. Primitive targets can guide optimization after S0, but they cannot replace the three consumer gates. If a pipeline fails its benefit gate, retain the benchmark result and resolve the scope before calling that integration complete.

## 16. Principal risks and decision triggers

| Risk | Consequence | Mitigation / decision trigger |
|---|---|---|
| Too much scope across three repositories | A broad engine ships before useful adapters | S0 freeze; shared primitives first; S2 requires all three complete pipelines; defer unrelated engines |
| Unsupported global Arrow mutation | Crashes, version treadmill, surprising process effects | Explicit opt-in, tiny allowlist, one/two pinned builds, startup-only installation, atomic disable; optional feature can be excluded |
| Incorrect state/resolver/merge integration | Wrong types, wrong chunked aggregates, unsafe replay | Original-state sidecar or complete consumer wrapping; invocation-level merge design; admit hooks individually |
| Foreign wrapping outside API contract | Platform-specific failures despite successful probes | Single-region/legal allocation policy and measured copy fallback |
| Copies or waits simply move between libraries | Fast kernels fail end-to-end | Native descriptors, conversion accounting, complete incumbent pipelines |
| Geometry semantic or precision loss | Incorrect spatial results or broken round trips | Canonical fp64+metadata retention; derived local view; exact-boundary originals; no silent edge-model changes |
| Graph identity/order changes | Wrong external IDs, altered deterministic results | Sorted mapping and stable CSR/permutation golden tests |
| Large joins/expansion or duplicated caches | Exhausted unified memory | Admission/counting/overflow checks, bounded batches, explicit external reservations |
| fp64/unsupported operations dominate | Limited pandas/spatial benefit | Keep exact CPU routes; profile coverage and precision conversion before optimizing |
| Sort/scan performance estimates omit passes | Missed targets and wasted tuning | Conservative correct algorithm, measured traffic, target recalibration from artifacts |
| Small devices or idle use differ from M4 Max | Unhelpful routing or pressure | Calibrate on supported device classes; report cold/idle; conservative fallback |
| CPU fallback accidentally depends on Python | Native consumers cannot use the backend | Mandatory native CPU capability matrix and standalone C tests |
| Mutable aliases, shutdown or post-fork use | Stale views or use-after-free | Explicit snapshot/borrow contract, retained completion ownership, tested lifecycle and guarded unsupported cases |

## 17. Expansion after the initial integration

Choose expansion from profiles, not calendar labels. Candidate work includes cached factorization/index state, partitioned sorting/hash operations beyond initial memory/row limits, additional strings and casts, workload-specific integer joins/grouping, richer nested selection, and asynchronous native exchange. Every addition needs a consumer, semantic contract, budget and benchmark.

Polars execution, a general physical-plan IR, Acero execution adapters, DuckDB/DataFusion integration, GPU Parquet decoding, broader pandas method interception, JIT/fusion and disk spilling are separate projects after the initial gates. Keep their interfaces out of the v0.1 support promise. Metal 4 submission or untracked resources require measured advantage and their own dependency/synchronization tests.

Consider upstream work for supported Arrow kernel substitution and explicit Metal event-value interchange. Until such contracts exist and consumers adopt them, a private convention remains private. A general differentiable MLX graph backend would require MLX primitive/autodiff integration and is outside this metal-graph analytics scope.

## 18. Reference and evidence map

Source links are evidence for interface behavior, not performance proof. Where upstream `main` or stable documentation is used, S0 records a concrete revision in the compatibility manifest. Local links identify the reviewed consumer code; line numbers are review-time anchors and must be rechecked before implementation.

**Consumer sources:**

- [metal-graph input API](/Users/tunguz/Programming/metal-graph/python/metal_graph/__init__.py:109), [ID policy](/Users/tunguz/Programming/metal-graph/python/metal_graph/_ids.py:9), [CSR construction](/Users/tunguz/Programming/metal-graph/src/graph/build.cpp:40), [runtime](/Users/tunguz/Programming/metal-graph/src/runtime/runtime.hpp:31).
- [mlx-geospatial ingestion](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_ingest.py:334), [local-frame conversion](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_ingest.py:414), [grid construction](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/join.py:224), [precision](/Users/tunguz/Programming/mlx-spatial/mlx_geospatial/_precision.py:103), [feature pipeline](/Users/tunguz/Programming/mlx-spatial/examples/mlx_feature_pipeline.py:51).
- [pandas Arrow guide](https://pandas.pydata.org/pandas-docs/stable/user_guide/pyarrow.html), [pandas 3.0.5 Arrow array implementation](https://github.com/pandas-dev/pandas/blob/v3.0.5/pandas/core/arrays/arrow/array.py), [string result conversion](https://github.com/pandas-dev/pandas/blob/v3.0.5/pandas/core/arrays/string_arrow.py).

**Storage and exchange:**

- [Arrow columnar layout](https://arrow.apache.org/docs/format/Columnar.html), [C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html), [C Device Data Interface](https://arrow.apache.org/docs/format/CDeviceDataInterface.html), [PyCapsule protocol](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html).
- [nanoarrow Metal implementation](https://github.com/apache/arrow-nanoarrow/blob/main/src/nanoarrow/device/metal.cc), including its non-null synchronization-event limitation.
- [MLX 0.32.2 conversion source](https://github.com/ml-explore/mlx/blob/v0.32.2/python/src/convert.cpp), [MLX extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html).
- [GeoArrow layouts](https://geoarrow.org/format.html), [extension metadata](https://geoarrow.org/extension-types.html), [GeoPandas Arrow export](https://geopandas.org/en/stable/docs/reference/api/geopandas.GeoDataFrame.to_arrow.html), [Shapely ragged arrays](https://shapely.readthedocs.io/en/stable/reference/shapely.to_ragged_array.html).

**Execution and correctness:**

- [Apple no-copy buffer contract](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29), [CPU/GPU synchronization](https://developer.apple.com/documentation/metal/synchronizing-cpu-and-gpu-work), [feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf), [MSL specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
- [Arrow 20 aggregate executor](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/exec.cc#L1077-L1091), [cast output resolver](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/kernels/scalar_cast_internal.cc#L220-L234), [kernel callback structures](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/compute/kernel.h).
- [Python multiprocessing platform/start-method guidance](https://docs.python.org/3.14/library/multiprocessing.html), [C++ data races](https://eel.is/c++draft/intro.races#17).
- [Onesweep paper](https://arxiv.org/abs/2206.01784), [Decoupled Fallback](https://escholarship.org/uc/item/0bk9z4bt), [Apple Silicon data-processing study](https://doi.org/10.1145/3789237.3809127). Algorithm/device measurements in those works are not substitute measurements for this implementation.

**Comparisons to evaluate:** [ArrowMetal](https://github.com/singhpratech/ArrowMetal), [cuDF pandas](https://docs.rapids.ai/api/cudf/stable/cudf_pandas/), idiomatic Polars/DuckDB/NumPy/MLX implementations of matching workloads. Pin exact versions and verify overlap before reporting a comparison.

## 19. Revision record and disposition of earlier assumptions

Rev B and B.1 explored a broad Arrow/Polars accelerator and reported local measurements/prototypes. Rev C retains useful Arrow layout, CPU visibility, deterministic primitive and differential-testing ideas, while changing product scope and correcting implementation gaps. Earlier measurements and version claims must be re-established from source artifacts; no new performance measurements were made for this revision.

| Earlier assumption or priority | Rev C disposition |
|---|---|
| Drop-in acceleration of pyarrow and its pandas/Polars callers is the headline | Shared backend for pandas, metal-graph and mlx-geospatial; explicit APIs first, hooks experimental |
| Polars engine and general plan IR in v0.1 | Deferred; Polars retained as a baseline and Arrow interchange producer |
| Broad joins/grouping, string/datetime breadth and global pool cannot be de-scoped | Workload-dependent expansion; required shared primitives and consumer semantics take priority |
| Nested types are CPU passthrough until a later release | Narrow GeoArrow storage/selection and coordinate/offset views are first-release requirements |
| A generic MLX DLPack handoff proves integration | Per-dtype/layout/shape/stride/ownership matrix and actual graph/spatial adapters required |
| A common factorization order is enough | First-occurrence Arrow policy and sorted graph-ID policy are explicit and separately tested |
| Readable pages across VM regions can be wrapped as one buffer | Follow Apple's single-region contract; otherwise segmented design or reported copy |
| Per-state routing prevents mixed aggregate paths | Per-span state creation/merge requires an invocation-level or normalized merge protocol |
| Replacing KernelState affects only execution callbacks | Original-state sidecar or complete resolver/callback adaptation required |
| Zero tagged states makes physical hook restoration safe | Startup installation; atomic routing disable; no runtime restoration without full quiescence |
| Post-compute subnormal testing guarantees exact fp32 replay | Underflow/operand-bit guard needed because FTZ can erase the evidence |
| All radix histograms can be reused across passes | Only global digit totals are invariant; conservative per-pass tile counts and measured traffic |
| 128 GB unified memory makes spilling/pressure irrelevant | Admission, checked cardinalities and bounded processing mandatory; disk spilling deferred |
| mmap plus atfork flag guarantees safe CPU work in every fork child | Spawn supported first; inherited GPU state rejected; narrower CPU continuation only if tested |
| 16 weeks and eight of twelve microbenchmark wins define release | S0–S3 gates, three consumer pipelines, supported environments and reproducible evidence |

S0 feasibility code, its bounded closure evidence and the S1 native foundation and Arrow representation increments are tracked in [PROGRESS.md](PROGRESS.md). S1 remains in progress. Rev C.1 incorporates the empty-chunk normalization, immutable MLX copy policy and explicit distinction between S0 prototypes and later production/release requirements; the original three consumer priorities are unchanged.
