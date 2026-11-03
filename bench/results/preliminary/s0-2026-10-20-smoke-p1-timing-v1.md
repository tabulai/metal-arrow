# Metal Arrow S0 evidence

Generated: 2026-10-20T13:27:35.678737+00:00. Size: **smoke**. Overall: **fail**.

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
| P1 | pass | 257 | 3 | 3.104 | 3.600 |
| G1 | pass | 4096 | 3 | 0.454 | 0.629 |
| GEO1 | pass | 512 | 3 | 2.617 | 4.292 |

P1 timings sum its three dtype variants; they are not a single-frame latency. G1 and GEO1 include the current consumer's construction and first query; reused queries are separate in JSON. Samples are sequential in one process, with no performance qualification or confidence interval for a speedup.

- P1 output SHA-256: `717be3d7be79e1caf16973af5178be10e3fa8d87fddd0dae1e32f580b3333981`.
- G1 output SHA-256: `b07ae45fb0c98d3ea405bad833ead9cc8c52e243830baf262dc567eccf456493`.
- GEO1 output SHA-256: `9b5a891845b8eb16fb5814d2f40105a1889ed83578b44f7880b456e10fd7edc1`.

## Physical calibration

Status: **pass**.

- owned_allocate_ms: median 0.010 ms (3 samples).
- mmap_and_wrap_ms: median 0.007 ms (3 samples).
- first_cpu_write_ms: median 0.631 ms (3 samples).
- cpu_copy_ms: median 0.768 ms (3 samples).
- warm_blit_submit_wait_ms: median 0.469 ms (3 samples).
- idle_blit_submit_wait_ms: median 0.981 ms (3 samples).

## Scope and remaining gates

- Exact dependency, source, workload and native binary hashes are in the JSON companion.
- These are frozen synthetic fixtures; real application data, independent cold processes, older supported macOS and modest-memory hardware remain unqualified.
- Native adapters, full allocation accounting/admission, and CPU/GPU algorithms belong to S1/S2. Optional Arrow hooks are excluded pending their safety experiments.
- Process RSS is a cumulative high-water observation, not per-consumer GPU or cross-allocator live memory. See the decisions document for admission requirements.

## Unpassed checks

- geo/geoarrow_empty_chunk_c_stream_take: {"error_type": "ArrowIndexError", "error": "buffer slice would exceed buffer length"}