# Metal Arrow S0 evidence

Generated: 2026-10-20T13:27:49.223112+00:00. Size: **medium**. Overall: **fail**.

Reference pipelines and feasibility probes only. No accelerated backend or speedup is claimed. Timing includes the materialization boundaries described in each manifest.

## Contracts

| Suite | Contract | Status |
|---|---|---|
| native | native_descriptor_contract | pass |
| pandas | pandas.dtype_variants | pass |
| pandas | pandas.metadata_roundtrip | pass |
| pandas | pandas.chunked_factorization | pass |
| pandas | pandas.arrow_capsule_lifetime | pass |
| pandas | pandas.numpy_slice_lifetime | pass |
| graph | graph.source_ingress_and_offset_gaps | pass |
| graph | graph.sorted_exact_ids | pass |
| graph | graph.edges_snapshot_isolates | pass |
| graph | graph.checked_limits | pass |
| graph | graph.canonical_order_transpose | pass |
| graph | graph.proposed_adapter_gap | pass |
| geo | geoarrow_native_layouts_and_selection | pass |
| geo | geoarrow_empty_chunk_c_stream_take | fail |
| geo | geoarrow_point_z_m_retention | pass |
| geo | geospatial_fp64_local_view_and_exact_boundary | pass |
| interop | metal_independent_queues_offsets_event_value | pass |
| interop | foreign_vm_regions_copy_fallback | pass |
| interop | arrow_metal_slice_owner | pass |
| interop | metal_mlx_dtype_matrix | pass |
| interop | metal_mlx_shapes_lifetime | pass |

## Incumbent baselines

| Workload | Status | Rows | Iterations | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|
| P1 | pass | 100000 | 20 | 269.435 | 272.498 |
| G1 | pass | 262144 | 20 | 30.622 | 31.183 |
| GEO1 | pass | 65536 | 20 | 12.194 | 13.436 |

P1 timings sum its three dtype variants; they are not a single-frame latency. G1 and GEO1 include the current consumer's construction and first query; reused queries are separate in JSON. Samples are sequential in one process, with no performance qualification or confidence interval for a speedup.

- P1 output SHA-256: `4f15b87264092387f628b97feb4d132a5e7973be5d540f078fcee0db41aeb973`.
- G1 output SHA-256: `7c1cbeeea6c4922a61a5e29ef89f4695dc9b5eaae0368660d0b5d5897591ebb1`.
- GEO1 output SHA-256: `4a5a0e729fff8e583e04ffecf06bd0d3f945b5967aa1fd15a9449d93e3c20eab`.

## Physical calibration

Status: **pass**.

- owned_allocate_ms: median 0.006 ms (20 samples).
- mmap_and_wrap_ms: median 0.005 ms (20 samples).
- first_cpu_write_ms: median 0.637 ms (20 samples).
- cpu_copy_ms: median 0.809 ms (20 samples).
- warm_blit_submit_wait_ms: median 0.323 ms (20 samples).
- idle_blit_submit_wait_ms: median 1.410 ms (3 samples).

## Scope and remaining gates

- Exact dependency, source, workload and native binary hashes are in the JSON companion.
- These are frozen synthetic fixtures; real application data, independent cold processes, older supported macOS and modest-memory hardware remain unqualified.
- Native adapters, full allocation accounting/admission, and CPU/GPU algorithms belong to S1/S2. Optional Arrow hooks are excluded pending their safety experiments.
- Process RSS is a cumulative high-water observation, not per-consumer GPU or cross-allocator live memory. See the decisions document for admission requirements.

## Unpassed checks

- geo/geoarrow_empty_chunk_c_stream_take: {"error_type": "ArrowIndexError", "error": "buffer slice would exceed buffer length"}