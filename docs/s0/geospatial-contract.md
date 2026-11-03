# S0 geospatial contract and incumbent baseline

This probe validates existing Arrow and `mlx-geospatial` behavior. It does not
implement production Metal Arrow storage, a native geometry adapter, new spatial kernels,
or a speedup. Its result is a feasibility record for S1/S2.

## Running and provenance

The shared S0 harness calls `bench.s0.geo_probe.contracts()` and
`workload("smoke", repeat=3)`. Contract results use `pass`, `fail` or `unavailable`;
dependency/source/GPU absence is unavailable, while failed assertions, broken
imports and runtime errors fail. The test suite uses stdlib `unittest`:

```sh
python3 -m unittest discover -s tests/s0 -p 'test_geo_probe.py' -v
```

Set `MA_S0_GEOSPATIAL_SOURCE` to the `mlx-spatial` checkout root. The default is
the sibling checkout, resolved from this probe's own location. The imported
`mlx_geospatial.__file__` must match that source; a different package already
loaded in the process fails rather than silently testing another version.
Reports record module paths/versions and SHA-256 hashes of the relevant domain
source files, including ingestion, precision, query and dispatch code.
No dependency is installed and no downstream source is modified by these probes.

## Canonical representation fixtures

Native XY Point, Polygon and MultiPolygon fixtures cover interleaved
`FixedSizeList<double>` and separated `Struct<x: double, y: double>` coordinates.
Polygon and MultiPolygon retain two and three variable-length offset levels,
respectively; Point has no variable-length geometry offsets. Holes and multiple
parts are explicit fixtures. Native source data is produced with GeoPandas
`to_arrow(geometry_encoding="geoarrow")` and consumed through the public Arrow
C stream protocol. Tests check schema metadata, field metadata, coordinate
payloads, full offsets and retained buffer addresses across that exchange.

Row-selection checks include nonzero parent slices, duplicate/out-of-order
indices, filter masks, selection across chunks and LargeList
offset variants. These are incumbent pyarrow operations, not new GPU operations.
Canonical validity distinguishes a null geometry from an empty geometry. Valid
empty Points contain NaN coordinates; empty polygons have empty outer lists.
Logical comparisons treat valid Point NaNs consistently and never conflate them
with null rows. Separate Arrow-only Point fixtures preserve XYZ, XYM and XYZM
payloads through slicing/gathering in both coordinate layouts, with dimension
names on the coordinate child fields. This does not claim current domain
predicates consume Z/M or that GeoPandas exports every dimensional variant.

CRS and opaque metadata survive exchange and row selection. An `edges=spherical`
fixture checks metadata retention only; it is never sent to planar containment.
S1/S2 must explicitly reject unsupported edge models at the domain boundary.
Canonical import/selection must preserve Polygon versus MultiPolygon type;
compute-view promotion cannot silently rewrite the stored extension type.

The separate `geoarrow_empty_chunk_c_stream_take` probe includes chunks of lengths
`[1, 0, 3]`, with the empty chunk sliced at offset 1. On the reviewed pyarrow
20.0.0, direct `take` passes and C-stream import preserves rows, but `take` after
import raises `ArrowIndexError: buffer slice would exceed buffer length`. The same
issue reproduces with an int64-only column. The raw failure remains in the report
as `raw_diagnostic`; the contract passes only when the explicit compatibility
route successfully imports, takes and validates identical values and metadata.

The cause is visible in Arrow 20's [C importer](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/c/bridge.cc#L1717):
it gives empty fixed-width arrays zero-sized buffers while retaining their
nonzero array offset. The [concatenation path](https://github.com/apache/arrow/blob/apache-arrow-20.0.0/cpp/src/arrow/array/concatenate.cc#L773)
then requests a safe buffer slice at `offset * byte_width`, which exceeds that
zero-sized buffer even though the requested slice length is zero.

[`bench/s0/arrow_compat.py`](../../bench/s0/arrow_compat.py) implements a narrow,
explicit S0 compatibility boundary using public PyArrow APIs:

```python
from bench.s0.arrow_compat import import_arrow_table, normalize_empty_chunks
table, report = import_arrow_table(c_stream_producer)
# Or normalize an already imported pyarrow.Table explicitly:
table, report = normalize_empty_chunks(table)
```

Every empty chunk is rebuilt recursively at offset zero with its exact type.
Chunk counts/order/lengths are preserved relative to the imported table;
nonempty chunks and dictionary payloads retain their existing owners/buffers.
Schema/field/extension metadata remain intact. The report records each changed
offset, new logical buffer bytes for empty offset arrays, and zero payload bytes
copied by normalization. It does not claim visibility into producer-side copies
or original per-column chunk boundaries: Arrow C streams may align those before
the compatibility function receives them. No empty chunk is silently discarded,
no global monkeypatch is installed and no dependency is changed.

Adversarial tests cover leading/middle/trailing/all-empty chunks, empty chunk
collections, independently chunked columns, sliced Point/Polygon/MultiPolygon
in both layouts with List/LargeList, dictionaries including nested dictionaries,
opaque metadata, null versus empty and producer deletion/repeated export.
Union/map/run-end/list-view empty normalization is explicitly unsupported in
this S0 helper. This is a compatibility proof, not an S1 engine or spatial adapter.

## Native descriptor ownership proof

`geoarrow_native_ready_buffer_geometry` uses the S0 `BufferView` helper to
construct Point and MultiPolygon coordinate/offset arrays on retained shared
Metal allocations. Every numeric view begins at a nonzero byte offset. Public
`pyarrow.foreign_buffer(..., base=view)` and Arrow C streams preserve the native
payload addresses, fp64 coordinates, all three MultiPolygon offset levels,
validity and GeoArrow metadata. Native producer wrappers are deleted before the
geometry is used; the GIL-independent C owner keeps the actual resource alive.
Counters verify each descriptor owner is released exactly once.

The coordinate-only NumPy view is read-only. Existing `PolygonSet` ingestion
through GeoPandas/Shapely and `to_local` then produce a separately allocated fp32
view, checked against fp64 subtraction with the returned domain origin. Original
canonical tables remain retained and unchanged, including null versus empty
geometry. This does not make raw coordinate arrays nullable: the proof retains
the Arrow validity separately and does not claim a new domain adapter.

The report charges the initial fixture-to-native copies and distinguishes them
from zero payload copies at the descriptor-to-Arrow boundary. Validity masks and
Arrow wrapper objects may allocate. Current domain ingestion and precision
conversion allocate; neither is described as zero-copy. This proves completed,
ready-buffer exchange only, not asynchronous GPU handoff or a new spatial API.

## Precision and original-source retention

The existing domain source recenters float64 XY on the MLX CPU stream before
casting to float32. The precision fixture compares that result exactly with
NumPy `(points - origin).astype(float32)` and verifies original float64 points
remain unchanged. It deliberately contains longitudes where casting to float32
before subtraction produces different local coordinates. The local result is
a derived compute view, not canonical GeoArrow geometry.

A small edge/interior/exterior fixture compares `exact_boundary=True` for
`within` and `intersects` with Shapely/GEOS using original float64 points.
Current `GridIndex.query` rejects exact-boundary requests for device-only
`LocalPoints`; the probe verifies that restriction rather than claiming a new
source-retaining adapter. Future adapters must retain original points as well
as original polygon coordinates and all multipart offsets for refinement.

Source anchors, to be rechecked against the hashes in each result:

- `../mlx-spatial/mlx_geospatial/_ingest.py`: `PolygonSet.__init__`,
  `PolygonSet.to_local`, `_local_from_f64`; current ingestion replaces null
  polygon objects with empties and collapses MultiPolygon part offsets for
  compute. Canonical storage must retain information lost by those shortcuts.
- `../mlx-spatial/mlx_geospatial/_precision.py`: `recenter` and
  `boundary_tolerance`; shared origin and the documented tolerance remain
  domain-library responsibilities.
- `../mlx-spatial/mlx_geospatial/join.py`: `GridIndex.query`,
  `_refine_boundary`, grid CSR builders and positional attribute-gather policy.

## GEO1 fixture and timing boundary

[`geospatial-geo1.json`](../../bench/workloads/geospatial-geo1.json) fixes the seed,
smoke/medium/large sizes, native input layout, precision, selection, outputs and
oracle. Native input tables are constructed outside timing. Each timed iteration
starts at those same immutable tables and performs attribute filtering, native
geometry materialization through GeoPandas, existing PolygonSet ingestion,
local-coordinate conversion, GridIndex construction, first GPU query, attribute
gathering and MLX feature computation. Final NumPy output materialization is
included, with full evaluation before every MLX phase endpoint.

The analytic oracle derives polygon IDs from independently generated cell
coordinates and invalid-row masks. Query positions are quarter/half/three-quarter
cell locations, safely outside the floating-point boundary band. NumPy constructs
the exact expected float32 feature matrix. Original selected row IDs, zone labels
and features contribute to a stable little-endian SHA-256 checksum. Every repeat
must match the oracle and checksum. Query options force the existing GPU route;
a missing GPU is unavailable, not a successful CPU benchmark.

Cached queries are timed after the one-shot iteration and reported separately.
The first query includes any lazy index upload/setup performed by the existing
library. New domain objects are constructed each repeat, but process/JIT/allocator
caches are not reset: these are **fresh-object** iterations, not isolated cold
process timings. Fixture generation and correctness checks/hashing are outside
the measured one-shot interval. No warmup or phase time is subtracted.

This fixture starts from native geometry, so WKB decoding is absent. Native-to-
Shapely materialization remains charged in `native_ingest`. A later GeoParquet/WKB
fixture must include decoding, and a later exact-boundary benchmark must charge
refinement. Current smoke evidence cannot establish either cost or a performance
gain. Medium/large workloads are opt-in; unit tests execute only small contracts
and a 512-row, two-iteration smoke run. This probe does not measure allocator
admission or peak memory, which remain separate S0/S1 work.

## S1/S2 decisions this evidence informs

S1 needs canonical geometry buffers and narrow nested movement with checked
offsets, metadata and ownership, including a direct Point coordinate/validity
gather. Selection views may defer materialization but must retain original row
mapping. Canonical fp64 and derived local fp32 storage need separate lifetimes
and allocation accounting; neither a cast nor layout repacking is zero-copy.

S2 needs an explicit native GeoArrow consumer adapter in `mlx-geospatial`.
Current code accepts Shapely/GeoPandas/NumPy or existing MLX compute views; the
baseline therefore includes its present conversion boundary. Keep PIP, haversine,
grid policy and GEOS refinement there. Stable sort/histogram/scan/compaction for
grid or edge indexes remain profiling candidates, not demonstrated bottlenecks.
Do not infer a repeated-query improvement from faster ingestion or index building.

The upstream contracts are the [GeoArrow format](https://geoarrow.org/format.html),
[GeoArrow metadata](https://geoarrow.org/extension-types.html),
[GeoPandas Arrow export](https://geopandas.org/en/stable/docs/reference/api/geopandas.GeoDataFrame.to_arrow.html)
and [Shapely ragged arrays](https://shapely.readthedocs.io/en/stable/reference/shapely.to_ragged_array.html).
These links describe representation behavior; run reports pin actual installed
versions and downstream source hashes rather than claiming upstream pages are frozen.
