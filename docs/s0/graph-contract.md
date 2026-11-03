# S0 graph contract and incumbent baseline

The confirmed consumer is `metal-graph`, Python import `metal_graph`. This probe implements contract checks, an incumbent baseline, an isolated consumer build, and a small retained-descriptor boundary experiment. It does not implement a Metal Arrow engine, a new graph constructor, a downstream native-buffer importer, or a GPU graph builder.

## Running and provenance

`bench/s0/graph_probe.py` exposes `contracts()` and `workload(size, repeat=3)` to the common S0 runner. The frozen generator and semantic choices are in `bench/workloads/graph-g1.json`. Persisted evidence covers smoke and 20 medium repetitions, plus a fresh CPU-only smoke process. Large cases remain unmeasured. Do not run performance workloads alongside one another.

Create a verified reference build without modifying or installing the consumer:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m bench.s0.build_graph
PYTHONDONTWRITEBYTECODE=1 python3 -B -m bench.s0.run --suite graph --contracts-only
```

The builder creates a fresh directory under `.build/s0-graph/runs/` for each invocation and publishes `.build/s0-graph/provenance.json` only after validation. `SKBUILD=ON` disables the consumer's normal development-build copy into its source checkout. CMake compiles the existing `_core` target; the script copies its resulting extension and matching Python source files into the run's `python/metal_graph` package. It does not install packages, fetch dependencies, or edit downstream source. Existing successful build records survive a failed rebuild.

The evidence records source and Python-package hashes, bundled metal-cpp headers, installed nanobind sources/headers, Python headers, compiler/linker/Metal/CMake/make executables and builder-script hashes, SDK identity, commands, and generated build configuration. Inputs are hashed before and after compilation; the configuration is hashed before and after the build. This establishes the source-to-binary provenance of this local build, not bit-for-bit reproducibility across toolchains or a supported-platform qualification.

When the default evidence file exists, the probe selects its copied package. `MA_S0_GRAPH_PROVENANCE=/absolute/path/to/provenance.json` selects another evidence record; `MA_S0_GRAPH_SOURCE` selects the source checkout it must match. The probe revalidates current source, headers/tools, configuration, package, original linker output and loaded extension hashes. A mismatch fails closed, including an explicit missing evidence file; it never silently substitutes an unrelated extension. Set source/build selection before starting a fresh Python process.

Without a build record, the probe can still use an installed package or existing sibling extension to inspect incumbent behavior. Such a binary always reports `binary_source_match_verified=false`, and the separate build-provenance contract is unavailable. The verified build reports true only after all comparisons succeed. Source anchors remain inspection evidence rather than a substitute for build provenance.

Every runnable workload records the actual imported module/extension paths, their SHA-256 hashes, package version, NumPy/PyArrow versions, `MG_*` environment, manifest hash, and build-evidence path/hash where present. Python module provenance and native extension provenance must both match.

Missing NumPy, PyArrow or native extension produces `status="unavailable"`, not a passing workload. Correctness mismatches produce `status="fail"`. Unit tests use explicit skips for missing optional integration dependencies. Set `PYTHONDONTWRITEBYTECODE=1` or use `python3 -B` to avoid creating bytecode caches in the sibling package.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests/s0 -p 'test_graph_probe.py' -v
```

A fresh process with `MG_FORCE_CPU=1` exercises the existing graph's heap-buffer/CPU implementation. The native boundary contract separately creates controlled Metal producers even when graph execution is forced to CPU. The probe does not change process-wide graph execution mode; every algorithm timing records the actual `last_run_info()` path. This validates the incumbent graph CPU path, not the planned Metal Arrow standalone C ABI.

## Contracts checked now

| Contract | Evidence | Limit of the evidence |
|---|---|---|
| Sorted USER IDs | Exact int64 IDs above 2^53, string IDs, and `index_of` checked through public APIs | Supported fixture types, not a complete dtype matrix |
| Parallel edges and self-loops | Directed and undirected stored counts plus ascending induced original edge IDs | Internal CSR payload arrays are not exposed publicly |
| Stable canonical order | Test-only `_debug_orientation` confirms descending degree order and stable ties | Private accessor is contract-test-only; baseline does not depend on it |
| Lazy transpose | Incoming-degree snapshot checked, and incoming-neighborhood query checked independently | First query timing includes transpose; no fabricated standalone transpose duration |
| Isolated/edgeless vertices | Dense explicit `num_vertices` retains isolated seeds and edgeless universes | A public explicit external-ID universe is still proposed downstream work |
| Immutable snapshot | Mutating original endpoint arrays does not alter the built graph's induced edge identities | Does not prove a future borrowed-buffer implementation |
| Safe rejection | Vertex ceiling, out-of-range endpoints, invalid weights, mixed signed/unsigned external IDs | Billion-edge limit comes from source inspection; no enormous allocation attempted |
| Current adapter gap | Public `Graph.from_arrow` and `Graph.from_csr` absent | A passing gap check means the absence was verified, not that an adapter works |
| CPU ingress and offsets | Hashed source anchors identify CPU ndarray binding, stable fill, zero-offset binding and edge ceiling | Static evidence, explicitly separate from runtime proof |
| Consumer build provenance | Fresh out-of-tree compiler output, copied package and current inputs verified by hashes | Local build identity; not platform qualification or a reproducible-build claim |
| Native descriptor boundary | Real retained `ma_buffer_view` instances at offsets 16/64 become Arrow-owned CPU views consumed by existing `Graph.from_edges`; exact khop oracle and owner cleanup | Graph still snapshots/copies input and returns host arrays; no new native graph API |

The original six behavior records passed against the existing sibling extension. The extended checks now also cover verified local build provenance and the native boundary prototype. Persisted runner JSON and Markdown records identify the exact build and current statuses; green unit tests alone do not qualify all optional capabilities.

## Retained descriptor boundary prototype

The shared S0 native producer allocates one mmap-backed Metal buffer. It exports two `BufferView` objects containing validated, copied `ma_buffer_view` descriptors with the same allocation/device identity, ready-producer state, and nonzero byte offsets 16 and 64. Each native owner retains the Metal resource with GIL-independent callbacks. The probe checks descriptor fields and uses `pa.foreign_buffer(view.cpu_address, view.byte_length, base=view)`: the exported CPU address already includes the offset, so Arrow receives offset zero and never applies it twice.

Arrow's read-only NumPy views alias those exact addresses. The original producer and direct descriptor references are deleted before construction; retained views must still contain the exact endpoint values. The current `Graph.from_edges(..., num_vertices=5)` consumes those CPU views. Its existing Python endpoint snapshots are checked to be independent and account for **40 copied bytes**. Internal CSR/build and host-result materialization copies remain unknown. This is a working compatibility path through the current CPU ingress, not a borrowed native graph buffer.

Incoming two-hop results are checked against an independent oracle with duplicate edges, a self-loop and an isolated seed. Existing host result arrays export to Arrow with **0 additional copied bytes**, verified by addresses and survival after graph deletion. For MLX, the experiment explicitly copies **32 bytes** of host results into a separate controlled shared Metal allocation, then imports offset DLPack views with `copy=False`. Native handle/offset checks prove that final MLX import aliases the staging allocation; they do not make the preceding graph result copy disappear.

After deleting graph, producer and intermediate views, Arrow/MLX results must remain correct. Final destruction restores native Buffer, DLPack-export and descriptor-owner counts, and releases both descriptor owners exactly once. The native boundary contract is unavailable if the native producer or MLX is missing. `copy_accounting_complete=false` remains deliberate because current graph internals are not instrumented.

## G1 baseline and timing boundaries

The initial fixture is a **synthetic contract baseline**, not the required real-user release workload. It freezes a PCG64 seed, smoke/medium/large sizes, a covering directed ring, random extra edges, duplicates and a self-loop. Endpoints are exact int64 external IDs above 2^53 in chunked Arrow columns. The ring makes the inferred external-ID universe complete; isolated vertices are tested separately.

The timed complete pipeline starts with the already-created Arrow edge table:

1. Convert both chunked endpoint columns to NumPy using the incumbent route.
2. Call public `Graph.from_edges`, including sorted external-ID mapping, stable construction and defensive snapshot copies.
3. Call public incoming `k_hop` with the frozen seeds and hop count, including lazy transpose and synchronous NumPy results.
4. Materialize Arrow tables of USER vertex indices/external IDs and original input edge IDs.

Fixture generation, independent validation and hashing are outside the timed interval. The caller must not relabel this as Parquet end-to-end time. The first query contains lazy-transpose cost. Factorization, CSR construction and snapshot-copy time remain one phase because the public constructor exposes no separate timers; this probe does not monkeypatch it. A separately timed second query on the same graph exposes reuse and is excluded from the one-shot total.

An independent NumPy boolean-reachability oracle expands incoming edges for the frozen number of hops, then selects original edges whose two endpoints were reached. Vertex indices and original edge IDs must match exactly, including duplicate edges. Output external IDs are checked against the original exact integer mapping. Both result tables undergo Arrow validation and canonical little-endian content hashing; all repetitions and repeated queries must agree.

The probe reports known Arrow-to-NumPy copied bytes using alias checks against every Arrow input chunk. Internal graph copy bytes and total peak memory remain unknown and are emitted as null with `memory_accounting_complete=false`. The benchmark must not claim zero-copy or a passed memory gate from this evidence. Conversion allocations, source-retained edge arrays and future shared-buffer accounting still need explicit instrumentation.

## Required offset-aware downstream work

These are future adapter changes; no downstream implementation was changed by this S0 step. Line numbers are review-time anchors; the source probe also records matching line numbers and file hashes.

| Location | Existing behavior | Future requirement |
|---|---|---|
| `../metal-graph/src/runtime/runtime.hpp:31` (`Buffer`) | CPU pointer, byte size, native `mtl()` only | Retained borrowed owner, allocation identity, logical byte offset/range, access flags and CPU/native tagged representation |
| `../metal-graph/src/runtime/runtime.cpp:49` (`MetalBuffer`) | `data()` returns allocation-base `contents()`; destructor owns/release buffer | Borrowed subviews return `contents()+offset`; release the correct owner/resource exactly once |
| `../metal-graph/src/runtime/runtime.cpp:268` (`bind_common`) | Every ordinary resource is bound at byte offset zero | Bind each buffer view's actual logical byte offset for direct and indirect dispatch input bindings |
| `../metal-graph/src/runtime/runtime.cpp:318` (`dispatch_indirect`) | Indirect argument offset is relative to the resource base | Checked addition of borrowed view offset plus caller argument offset, with alignment/range validation |
| `../metal-graph/src/python/bindings.cpp:35` | CPU-contiguous ndarray-only input and new host-owned result arrays | Explicit Arrow/native ingress and retained result export without changing default NumPy APIs |
| `../metal-graph/src/graph/build.cpp:40` | Stable host CSR fill and independent graph allocations | Adapter accepts validated stable input or builds with shared primitives, preserving weights/properties and edge permutations |
| `../metal-graph/src/graph/graph.hpp:36` | uint32 CSR fields, USER/canonical maps and retained edge lists | Enforce current limits before narrowing; budget aliases, canonical copies and lazy transpose |

Adopt §6's versioned descriptor, explicit retain/release obligations, host address representation, byte offsets, device identity, and event-plus-counter completion. First implement a synchronous ready-buffer exchange; do not infer cross-queue ordering from tracked storage. The S0 descriptor-to-current-CPU compatibility path is proven by the narrow experiment above. Direct descriptor adoption by the graph runtime and native graph result export remain unimplemented S1/S2 work. Do not copy the runtime into a third library.

`from_arrow` must preserve sorted graph IDs, original edge identities, duplicates/self-loops, and an explicit isolated-vertex universe. `from_csr` must validate monotone offsets, bounds, weights and sorted unique external IDs. Undirected CSR is already symmetric and must not be symmetrized twice; its reciprocal entries need explicit logical edge identities. These contracts are recorded in the main implementation plan and are not claimed by the present API.

## S0 decision

**Conditional go:** the current graph can be built from verified local inputs without source edits, exact graph identity can be checked independently, and a real retained descriptor can reach the existing constructor through an explicitly copy-accounted CPU boundary. The needed direct offset-aware graph binding sites are identified.

**Still separate gates:** direct native graph import/export, shared allocator/peak-memory accounting, complete standalone C CPU capabilities, GPU construction benefit, and the real-user G1 end-to-end release gate. The synthetic G1 baseline remains distinct from a real application fixture. The successful local build and descriptor compatibility experiment close those narrow S0 feasibility gaps; they do not establish a production adapter or speedup.
