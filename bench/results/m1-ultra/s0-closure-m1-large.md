# Metal Arrow S0 evidence

Generated: 2026-10-20T15:04:15.999080+00:00. Size: **large**. Overall: **pass**.

Reference pipelines and feasibility probes only. No accelerated backend or speedup is claimed. Timing includes the materialization boundaries described in each manifest.

## Contracts

| Suite | Contract | Status |
|---|---|---|
| harness | source_identity_unchanged | pass |
| native | native_descriptor_contract | pass |
| pandas | pandas.dtype_variants | pass |
| pandas | pandas.metadata_roundtrip | pass |
| pandas | pandas.chunked_factorization | pass |
| pandas | pandas.arrow_capsule_lifetime | pass |
| pandas | pandas.numpy_slice_lifetime | pass |
| graph | graph.source_ingress_and_offset_gaps | pass |
| graph | graph.build_provenance | pass |
| graph | graph.sorted_exact_ids | pass |
| graph | graph.edges_snapshot_isolates | pass |
| graph | graph.checked_limits | pass |
| graph | graph.canonical_order_transpose | pass |
| graph | graph.proposed_adapter_gap | pass |
| graph | graph.native_descriptor_cpu_boundary | pass |
| geo | geoarrow_native_layouts_and_selection | pass |
| geo | geoarrow_empty_chunk_c_stream_take | pass |
| geo | geoarrow_point_z_m_retention | pass |
| geo | geospatial_fp64_local_view_and_exact_boundary | pass |
| geo | geoarrow_native_ready_buffer_geometry | pass |
| interop | metal_independent_queues_offsets_event_value | pass |
| interop | foreign_vm_regions_copy_fallback | pass |
| interop | arrow_metal_slice_owner | pass |
| interop | metal_mlx_dtype_matrix | pass |
| interop | metal_mlx_shapes_lifetime | pass |
| interop | metal_mlx_immutable_copy_policy | pass |
| memory | memory_reservation_protocol | pass |
| memory | memory_real_shared_allocation_aliases | pass |
| applications | application.fixture_integrity | pass |
| applications | application.P1_REAL.oracle | pass |
| applications | application.G1_REAL.oracle | pass |
| applications | application.GEO1_REAL.oracle | pass |

## Incumbent baselines

| Workload | Status | Rows | Iterations | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|
| P1 | pass | 1000000 | 3 | 346.761 | 371.816 |
| G1 | pass | 4194304 | 3 | 919.223 | 1009.054 |
| GEO1 | pass | 1048576 | 3 | 219.284 | 242.859 |
| P1_REAL | pass | 871 | 3 | 5.044 | 5.439 |
| G1_REAL | pass | 6554 | 3 | 1.173 | 1.444 |
| GEO1_REAL | pass | 871 | 3 | 8.383 | 8.762 |

P1 timings sum its three dtype variants; they are not a single-frame latency. G1 and GEO1 include the current consumer's construction and first query; reused queries are separate in JSON. Samples are sequential in one process, with no performance qualification or confidence interval for a speedup.

- P1 output SHA-256: `665a49b3f5bfdf9bff84aaaca0d921da274f9b0fdd0c8924ab9446b54ed27b24`.
- G1 output SHA-256: `0af3dab6f14172b556945012df114c9d376ec41ec83ec7872eaf60ed09d5288f`.
- GEO1 output SHA-256: `1dfca88480a6f10626e7ae2576b62667960460dae83729e54ddb812c8ff45b67`.
- P1_REAL output SHA-256: `38487504d4b2e5fdf4e9f254c5c22bc95a871118f02262a27a2daadd51496384`.
- G1_REAL output SHA-256: `3f7e1a4e07d20f35d28cc9c59dd55d8fa5f308196b690008559037f28dff23e3`.
- GEO1_REAL output SHA-256: `360d1f1424d1a622e1efdbfe7c46d9a54007170f101ea06176ae9d02ad74df60`.

## Physical calibration

Status: **pass**.

- owned_allocate_ms: median 0.044 ms (3 samples).
- mmap_and_wrap_ms: median 0.019 ms (3 samples).
- first_cpu_write_ms: median 1.474 ms (3 samples).
- cpu_copy_ms: median 1.785 ms (3 samples).
- warm_blit_submit_wait_ms: median 0.322 ms (3 samples).
- idle_blit_submit_wait_ms: median 1.493 ms (3 samples).

## Scope and remaining gates

- Exact dependency, source, workload and native binary hashes are in the JSON companion.
- The all-suite run includes frozen synthetic fixtures and pinned real aviation data. Independent cold-process/RSS observations are recorded separately by bench.s0.profile.
- Native descriptor consumer prototypes and a reservation reference model are exercised; production adapters, cross-allocator admission and CPU/GPU algorithms belong to S1/S2. Optional Arrow hooks are excluded pending their safety experiments.
- Older supported macOS and physically modest-memory hardware remain unqualified. Constrained-budget tests do not replace testing those environments.
- Canonical immutable data requires a reported owned copy before arbitrary MLX compute: aliasing/lifetime success does not prove protection against MLX input donation.
- Process RSS is a cumulative high-water observation, not per-consumer GPU or cross-allocator live memory. See the decisions document for admission requirements.
