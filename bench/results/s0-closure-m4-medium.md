# Metal Arrow S0 evidence

Generated: 2026-10-20T15:01:45.078880+00:00. Size: **medium**. Overall: **pass**.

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
| P1 | pass | 100000 | 20 | 33.573 | 44.832 |
| G1 | pass | 262144 | 20 | 33.787 | 41.991 |
| GEO1 | pass | 65536 | 20 | 14.339 | 15.722 |
| P1_REAL | pass | 871 | 20 | 4.004 | 10.220 |
| G1_REAL | pass | 6554 | 20 | 0.891 | 1.031 |
| GEO1_REAL | pass | 871 | 20 | 4.098 | 8.317 |

P1 timings sum its three dtype variants; they are not a single-frame latency. G1 and GEO1 include the current consumer's construction and first query; reused queries are separate in JSON. Samples are sequential in one process, with no performance qualification or confidence interval for a speedup.

- P1 output SHA-256: `4f15b87264092387f628b97feb4d132a5e7973be5d540f078fcee0db41aeb973`.
- G1 output SHA-256: `7c1cbeeea6c4922a61a5e29ef89f4695dc9b5eaae0368660d0b5d5897591ebb1`.
- GEO1 output SHA-256: `4a5a0e729fff8e583e04ffecf06bd0d3f945b5967aa1fd15a9449d93e3c20eab`.
- P1_REAL output SHA-256: `38487504d4b2e5fdf4e9f254c5c22bc95a871118f02262a27a2daadd51496384`.
- G1_REAL output SHA-256: `3f7e1a4e07d20f35d28cc9c59dd55d8fa5f308196b690008559037f28dff23e3`.
- GEO1_REAL output SHA-256: `360d1f1424d1a622e1efdbfe7c46d9a54007170f101ea06176ae9d02ad74df60`.

## Physical calibration

Status: **pass**.

- owned_allocate_ms: median 0.008 ms (20 samples).
- mmap_and_wrap_ms: median 0.007 ms (20 samples).
- first_cpu_write_ms: median 0.696 ms (20 samples).
- cpu_copy_ms: median 0.761 ms (20 samples).
- warm_blit_submit_wait_ms: median 0.265 ms (20 samples).
- idle_blit_submit_wait_ms: median 0.627 ms (3 samples).

## Scope and remaining gates

- Exact dependency, source, workload and native binary hashes are in the JSON companion.
- The all-suite run includes frozen synthetic fixtures and pinned real aviation data. Independent cold-process/RSS observations are recorded separately by bench.s0.profile.
- Native descriptor consumer prototypes and a reservation reference model are exercised; production adapters, cross-allocator admission and CPU/GPU algorithms belong to S1/S2. Optional Arrow hooks are excluded pending their safety experiments.
- Older supported macOS and physically modest-memory hardware remain unqualified. Constrained-budget tests do not replace testing those environments.
- Canonical immutable data requires a reported owned copy before arbitrary MLX compute: aliasing/lifetime success does not prove protection against MLX input donation.
- Process RSS is a cumulative high-water observation, not per-consumer GPU or cross-allocator live memory. See the decisions document for admission requirements.
