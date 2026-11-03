"""S0 geometry contracts and an incumbent GEO1 baseline, not an adapter.

Dependencies are imported only when a probe is called. Missing dependencies are
reported as unavailable; failed imports, assertions and runtime errors fail.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time


MANIFEST_PATH = Path(__file__).resolve().parents[1] / "workloads/geospatial-geo1.json"
SOURCE_ENV = "MA_S0_GEOSPATIAL_SOURCE"


class DependencyUnavailable(RuntimeError):
    """An optional dependency, source checkout or physical GPU is absent."""


def _imports(*names):
    modules = []
    for name in names:
        try:
            modules.append(importlib.import_module(name))
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            dependencies = {"numpy", "pyarrow", "pandas", "geopandas", "shapely", "mlx", "pyproj", "packaging"}
            if name == missing or name.startswith(missing + ".") or missing.split(".")[0] in dependencies:
                raise DependencyUnavailable(f"missing dependency: {missing}") from exc
            # A missing internal module in an installed package is a broken
            # import, not evidence that the optional dependency is absent.
            raise
    return modules


def _source_path():
    default = Path(__file__).resolve().parents[3] / "mlx-spatial"
    return Path(os.environ.get(SOURCE_ENV, default)).expanduser().resolve()


def _domain():
    source = _source_path()
    package = source / "mlx_geospatial"
    if not (package / "__init__.py").is_file():
        raise DependencyUnavailable(f"mlx-geospatial source not found: {source}")
    sys.path.insert(0, str(source))
    try:
        (module,) = _imports("mlx_geospatial")
    finally:
        sys.path.pop(0)
    actual = Path(module.__file__).resolve()
    if actual.parent != package:
        raise RuntimeError(f"loaded mlx_geospatial from {actual}, expected {package}")
    return module


def _provenance(*modules):
    result = {}
    for module in modules:
        path = getattr(module, "__file__", None)
        result[module.__name__] = {
            "version": str(getattr(module, "__version__", "unknown")),
            "path": str(Path(path).resolve()) if path else None,
        }
    return result


def _domain_provenance(module):
    source = Path(module.__file__).resolve().parent
    files = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(source.rglob("*.py"))}
    return {"source_root": str(source.parent), "files_sha256": files,
            "module": _provenance(module)}


def _require_gpu(mx):
    if not mx.metal.is_available():
        raise DependencyUnavailable("MLX Metal device unavailable")


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _normalized(value):
    """Compare logical Arrow payloads including valid empty-Point NaNs."""
    if isinstance(value, float) and math.isnan(value):
        return {"float": "nan"}
    if isinstance(value, list):
        return [_normalized(x) for x in value]
    if isinstance(value, dict):
        return {k: _normalized(v) for k, v in value.items()}
    return value


def _logical_equal(left, right):
    return _normalized(left) == _normalized(right)


def _list_offsets(array, pa):
    offsets = []
    while pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
        offsets.append(array.offsets.to_pylist())
        array = array.values
    return offsets


def _large_lists(array, pa):
    if not pa.types.is_list(array.type):
        return array
    values = _large_lists(array.values, pa)
    dtype = pa.large_list(array.type.value_field.with_type(values.type))
    return pa.LargeListArray.from_arrays(
        pa.array(array.offsets.to_pylist(), type=pa.int64()), values,
        type=dtype, mask=array.is_null(),
    )


class _StreamProducer:
    def __init__(self, table):
        self.table = table

    def __arrow_c_stream__(self, requested_schema=None):
        return self.table.__arrow_c_stream__(requested_schema)


def _geometry_fixtures(shapely):
    hole = shapely.Polygon(
        [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)],
        holes=[[(1, 1), (1, 2), (2, 2), (2, 1), (1, 1)]],
    )
    return {
        "point": [shapely.Point(-74.00000001, 40.0), None,
                  shapely.Point(), shapely.Point(-73.99, 40.01)],
        "polygon": [hole, None, shapely.Polygon(), shapely.box(5, 5, 6, 6)],
        "multipolygon": [shapely.MultiPolygon([hole, shapely.box(5, 5, 6, 6)]),
                         None, shapely.MultiPolygon([]),
                         shapely.MultiPolygon([shapely.box(7, 7, 8, 8)])],
    }


def _native_contract():
    pa, pc, gpd, shapely = _imports("pyarrow", "pyarrow.compute", "geopandas", "shapely")
    cases = []
    for interleaved in (True, False):
        for kind, geometries in _geometry_fixtures(shapely).items():
            frame = gpd.GeoDataFrame({"row_id": range(4)}, geometry=geometries, crs="EPSG:4326")
            table = pa.table(frame.to_arrow(geometry_encoding="geoarrow", interleaved=interleaved, include_z=False))
            field = table.schema.field("geometry")
            metadata = dict(field.metadata)
            extension = json.loads(metadata[b"ARROW:extension:metadata"])
            _check("crs" in extension, "CRS missing from producer metadata")
            # Test preservation, not execution, of nonplanar edge metadata.
            extension["edges"] = "spherical"
            metadata[b"ARROW:extension:metadata"] = json.dumps(extension, sort_keys=True).encode()
            metadata[b"s0:opaque"] = b"preserve-exactly"
            table = table.set_column(1, field.with_metadata(metadata), table.column(1))
            table = table.replace_schema_metadata({b"s0:schema": b"canonical"})
            array = table["geometry"].chunk(0)
            expected_depth = {"point": 0, "polygon": 2, "multipolygon": 3}[kind]
            _check(len(_list_offsets(array, pa)) == expected_depth, "incorrect offset nesting")
            _check(array.is_valid().to_pylist() == [True, False, True, True], "null and empty conflated")
            imported = pa.table(_StreamProducer(table))
            _check(imported.schema.equals(table.schema, check_metadata=True), "C stream schema changed")
            _check(_logical_equal(imported.to_pylist(), table.to_pylist()), "C stream payload changed")
            original_buffers = [b.address for b in array.buffers() if b is not None]
            imported_buffers = [b.address for b in imported["geometry"].chunk(0).buffers() if b is not None]
            _check(original_buffers == imported_buffers, "C stream copied canonical buffers")
            _check(_list_offsets(imported["geometry"].chunk(0), pa) == _list_offsets(array, pa), "multipart offsets changed")

            sliced = imported.slice(1, 3)
            _check(sliced["geometry"].chunk(0).offset == 1, "slice offset was lost")
            selected = sliced.take(pa.array([2, 0, 1, 2], type=pa.int64()))
            expected = [table.to_pylist()[i] for i in (3, 1, 2, 3)]
            _check(_logical_equal(selected.to_pylist(), expected), "nested take row alignment changed")
            filtered = sliced.filter(pa.array([True, False, True]))
            _check(_logical_equal(filtered.to_pylist(), [table.to_pylist()[i] for i in (1, 3)]), "nested filter changed")
            _check(selected.schema.equals(table.schema, check_metadata=True), "take metadata changed")
            _check(filtered.schema.equals(table.schema, check_metadata=True), "filter metadata changed")
            chunked = pa.Table.from_arrays([
                pa.chunked_array([column.chunk(0).slice(0, 1), column.chunk(0).slice(1, 3)])
                for column in table.columns
            ], schema=table.schema)
            chunked_take = pa.table(_StreamProducer(chunked)).take(pa.array([3, 1, 2, 3]))
            _check(_logical_equal(chunked_take.to_pylist(), expected), "chunked nested take changed")
            _check(chunked_take.schema.equals(table.schema, check_metadata=True), "chunked schema changed")
            for result in (imported, selected, filtered):
                result.validate(full=True)
            if kind != "point":
                large = _large_lists(array, pa)
                large.validate(full=True)
                taken = pc.take(large.slice(1), pa.array([2, 0, 1]))
                _check(_logical_equal(taken.to_pylist(), [array.to_pylist()[i] for i in (3, 1, 2)]), "LargeList gather changed")
                _check(len(_list_offsets(large, pa)) == expected_depth, "LargeList nesting changed")
            cases.append({"kind": kind, "interleaved": interleaved,
                          "arrow_type": str(array.type), "offset_levels": expected_depth,
                          "c_stream_buffer_aliasing": True})
    return {"cases": cases, "metadata_includes": ["CRS", "edges", "field", "schema"],
            "execution_of_spherical_edges_tested": False, "modules": _provenance(pa, gpd, shapely)}


def _empty_chunk_contract():
    """Verify the explicit S0 fix while retaining the raw upstream diagnostic."""
    pa, gpd, shapely = _imports("pyarrow", "geopandas", "shapely")
    from bench.s0.arrow_compat import import_arrow_table

    frame = gpd.GeoDataFrame({"row_id": range(4)},
                            geometry=_geometry_fixtures(shapely)["point"], crs="EPSG:4326")
    table = pa.table(frame.to_arrow(geometry_encoding="geoarrow", include_z=False))
    chunked = pa.Table.from_arrays([
        pa.chunked_array([column.chunk(0).slice(0, 1), column.chunk(0).slice(1, 0),
                          column.chunk(0).slice(1, 3)])
        for column in table.columns
    ], schema=table.schema)
    expected = chunked.take(pa.array([3, 1, 2, 3]))
    imported = pa.table(_StreamProducer(chunked))
    _check(_logical_equal(imported.to_pylist(), table.to_pylist()), "empty-chunk import changed rows")
    try:
        raw = imported.take(pa.array([3, 1, 2, 3]))
        _check(_logical_equal(raw.to_pylist(), expected.to_pylist()), "raw empty-chunk take changed rows")
        raw_diagnostic = {"status": "pass"}
    except pa.ArrowIndexError as exc:
        if str(exc) != "buffer slice would exceed buffer length":
            raise
        raw_diagnostic = {"status": "fail", "error_type": type(exc).__name__, "error": str(exc)}
    raw_diagnostic["empty_chunk"] = {
        "offset": imported["row_id"].chunk(1).offset,
        "buffer_sizes": [b.size if b is not None else None for b in imported["row_id"].chunk(1).buffers()],
    }
    # The only successful contract is a working explicit import route. The raw
    # diagnostic above never satisfies the post-import take/metadata checks.
    fixed, normalization = import_arrow_table(_StreamProducer(chunked))
    actual = fixed.take(pa.array([3, 1, 2, 3]))
    actual.validate(full=True)
    _check(_logical_equal(actual.to_pylist(), expected.to_pylist()), "adapted empty-chunk take changed rows")
    _check(actual.schema.equals(expected.schema, check_metadata=True), "adapted metadata changed")
    _check(fixed["geometry"].is_valid().to_pylist() == [True, False, True, True], "adapted null and empty conflated")
    _check(normalization["normalization_payload_copied_bytes"] == 0, "normalization copied payload")
    return {"chunk_lengths": [1, 0, 3], "slice_offsets": [0, 1, 1],
            "post_c_stream_take": True, "explicit_compatibility_route": True,
            "raw_diagnostic": raw_diagnostic, "normalization": normalization,
            "modules": _provenance(pa, gpd, shapely)}


def _dimensions_contract():
    pa, pc = _imports("pyarrow", "pyarrow.compute")
    cases = []
    for dimensions in ("xyz", "xym", "xyzm"):
        width = len(dimensions)
        values = [float(i) + 0.125 for i in range(4 * width)]
        interleaved = pa.FixedSizeListArray.from_arrays(
            pa.array(values, type=pa.float64()),
            type=pa.list_(pa.field(dimensions, pa.float64(), nullable=False), width),
            mask=pa.array([False, True, False, False]),
        )
        separated = pa.StructArray.from_arrays(
            [pa.array(values[axis::width], type=pa.float64()) for axis in range(width)],
            fields=[pa.field(axis, pa.float64(), nullable=False) for axis in dimensions],
            mask=pa.array([False, True, False, False]),
        )
        for array in (interleaved, separated):
            field = pa.field("geometry", array.type, metadata={
                b"ARROW:extension:name": b"geoarrow.point",
                b"ARROW:extension:metadata": b'{"crs":"EPSG:4326"}',
            })
            table = pa.Table.from_arrays([array], schema=pa.schema([field]))
            selected = pa.table(_StreamProducer(table)).slice(1).take(pa.array([2, 0, 1]))
            _check(_logical_equal(selected[0].to_pylist(), [array.to_pylist()[i] for i in (3, 1, 2)]), "Z/M coordinate values changed")
            _check(selected.schema.equals(table.schema, check_metadata=True), "Z/M metadata changed")
            selected.validate(full=True)
            cases.append({"dimensions": dimensions, "layout": str(array.type)})
    return {"cases": cases, "domain_2d_conversion_not_claimed": True, "modules": _provenance(pa, pc)}


def _precision_contract():
    np, mx, shapely = _imports("numpy", "mlx.core", "shapely")
    _require_gpu(mx)
    ms = _domain()
    geometries = [shapely.box(-74.01, 40.0, -73.99, 40.02)]
    points = np.array([[-74.00000001, 40.01000001], [-73.995, 40.005]], dtype=np.float64)
    original = points.copy()
    polygons = ms.PolygonSet(geometries)
    local = polygons.to_local(points)
    mx.eval(local.coords, polygons.coords)
    expected = (points - polygons.origin).astype(np.float32)
    actual = np.asarray(local.coords)
    _check(np.array_equal(actual, expected), "local conversion differs from fp64 subtract then cast")
    _check(np.array_equal(points, original), "original float64 points were mutated")
    prematurely_cast = (points.astype(np.float32).astype(np.float64) - polygons.origin).astype(np.float32)
    _check(not np.array_equal(expected, prematurely_cast), "fixture does not expose premature fp32 loss")
    index = ms.GridIndex(polygons)
    boundary = np.array([[-74.01, 40.01], [-74.0, 40.01], [-74.02, 40.01]], dtype=np.float64)
    for predicate in ("within", "intersects"):
        actual_exact = np.asarray(index.query(boundary, predicate=predicate, exact_boundary=True, backend="gpu"))
        oracle = getattr(shapely, predicate)(shapely.points(boundary), geometries[0])
        expected_exact = np.where(oracle, 0, -1).astype(np.int32)
        _check(np.array_equal(actual_exact, expected_exact), f"exact boundary differs for {predicate}")
    try:
        index.query(local, exact_boundary=True, backend="gpu")
    except ValueError as exc:
        _check("host coordinates" in str(exc), "unexpected device-only boundary error")
    else:
        raise AssertionError("device-only exact-boundary contract unexpectedly changed")
    return {"original_dtype": str(points.dtype), "compute_dtype": str(actual.dtype),
            "origin": polygons.origin.tolist(), "boundary_tolerance": polygons.boundary_tolerance,
            "premature_fp32_cast_detected": True, "exact_boundary_originals_verified": True,
            "device_only_exact_boundary_rejected": True,
            "native_geometry_adapter_implemented": False,
            "modules": _provenance(np, mx, shapely), "domain": _domain_provenance(ms)}


def _ready_buffer_contract():
    """Prototype ready native descriptors; not a downstream GeoArrow adapter."""
    import ctypes
    import gc
    from .mlx_probe import native

    np, pa, gpd, shapely, mx = _imports("numpy", "pyarrow", "geopandas", "shapely", "mlx.core")
    _require_gpu(mx)
    ms = _domain()
    try:
        bridge = native()
    except ModuleNotFoundError as exc:
        if exc.name == "_ma_s0_native":
            raise DependencyUnavailable("build the S0 native descriptor helper") from exc
        raise
    if not hasattr(bridge, "BufferView"):
        raise DependencyUnavailable("rebuild the S0 native helper with BufferView support")
    gc.collect()
    before = dict(bridge.counters())
    descriptors = []
    fixture_copied_bytes = 0

    def wrap_numeric(array):
        nonlocal fixture_copied_bytes
        reference = array.to_numpy(zero_copy_only=True)
        size = reference.nbytes
        offset = 16  # Distinguishes allocation address from descriptor view address.
        backing = bridge.Buffer(offset + size)
        raw = np.ctypeslib.as_array((ctypes.c_uint8 * (offset + size)).from_address(backing.cpu_address))
        raw.fill(0xFF)
        raw[offset:] = reference.view(np.uint8)
        fixture_copied_bytes += size
        view = bridge.BufferView(backing, offset, size, reference.dtype.itemsize)
        info = dict(view.descriptor_info())
        _check(info["status"] == 0 and info["producer_complete"] and
               info["native_owner_gil_independent"], "native descriptor is not a valid ready view")
        _check(view.cpu_address == backing.cpu_address + offset, "native view offset was applied incorrectly")
        descriptors.append(info)
        wrapped = pa.Array.from_buffers(array.type, len(array), [
            None, pa.foreign_buffer(view.cpu_address, view.byte_length, base=view)])
        _check(wrapped.buffers()[1].address == view.cpu_address, "canonical payload was copied into Arrow")
        # Only the foreign buffer's view base retains the native resource.
        del raw, backing, view
        return wrapped

    def wrap_geometry(array):
        if pa.types.is_fixed_size_list(array.type):
            return pa.FixedSizeListArray.from_arrays(wrap_numeric(array.values),
                                                     type=array.type, mask=array.is_null())
        if pa.types.is_list(array.type):
            offsets = wrap_numeric(array.offsets)
            result = pa.ListArray.from_arrays(offsets, wrap_geometry(array.values),
                                              type=array.type, mask=array.is_null())
            _check(result.offsets.buffers()[1].address == offsets.buffers()[1].address,
                   "native geometry offsets were copied")
            return result
        raise AssertionError(f"unexpected fixture geometry type: {array.type}")

    fixtures = _geometry_fixtures(shapely)
    retained = {}
    for kind in ("point", "multipolygon"):
        original = pa.table(gpd.GeoDataFrame(
            geometry=fixtures[kind], crs="EPSG:4326").to_arrow(
                geometry_encoding="geoarrow", interleaved=True, include_z=False))
        original = original.replace_schema_metadata({b"s0:canonical": b"retained-fp64"})
        wrapped = wrap_geometry(original["geometry"].chunk(0))
        table = pa.Table.from_arrays([wrapped], schema=original.schema)
        restored = pa.table(_StreamProducer(table))
        _check(restored.schema.equals(original.schema, check_metadata=True), "native geometry metadata changed")
        _check(_logical_equal(restored.to_pylist(), original.to_pylist()), "native geometry payload changed")
        _check(_list_offsets(restored["geometry"].chunk(0), pa) ==
               _list_offsets(original["geometry"].chunk(0), pa), "native multipart offsets changed")
        _check([b.address for b in restored["geometry"].chunk(0).buffers() if b is not None] ==
               [b.address for b in wrapped.buffers() if b is not None], "C stream copied native geometry buffers")
        restored.validate(full=True)
        retained[kind] = restored
        del original, wrapped, table, restored
    gc.collect()
    # Native Buffer wrappers have died. The real C owner survives behind Arrow.
    _check(bridge.counters()["live_buffers"] == before["live_buffers"], "producer Buffer wrapper was retained")
    _check(bridge.counters()["live_view_owners"] == before["live_view_owners"] + len(descriptors),
           "native geometry owner did not survive producer deletion")
    points = retained["point"]["geometry"].chunk(0).values.to_numpy(zero_copy_only=True).reshape(-1, 2)
    _check(not points.flags.writeable, "borrowed canonical coordinates must be immutable")
    original_points = points.copy()
    polygons = ms.PolygonSet(gpd.GeoDataFrame.from_arrow(retained["multipolygon"]))
    local = polygons.to_local(points)
    mx.eval(local.coords, polygons.coords)
    actual = np.asarray(local.coords)
    expected = (points - polygons.origin).astype(np.float32)
    _check(np.array_equal(actual, expected, equal_nan=True), "native canonical-to-local conversion changed")
    _check(np.array_equal(points, original_points, equal_nan=True), "borrowed fp64 source was mutated")
    for table in retained.values():
        _check(table["geometry"].is_valid().to_pylist() == [True, False, True, True],
               "native canonical null and empty geometry conflated")
        _check(table.schema.metadata[b"s0:canonical"] == b"retained-fp64", "canonical source metadata lost")
    origin = polygons.origin.tolist()
    del points, local, polygons, table, retained
    gc.collect()
    after = dict(bridge.counters())
    _check(after["live_view_owners"] == before["live_view_owners"], "native geometry owner leaked")
    _check(after["deleted_view_owners"] - before["deleted_view_owners"] == len(descriptors),
           "native geometry owners were not released exactly once")
    return {"scope": "S0 ready descriptors -> native GeoArrow -> existing domain conversion",
            "geometry_types": ["Point", "MultiPolygon"], "native_descriptors": descriptors,
            "producer_deleted_before_use": True, "canonical_immutable": True,
            "canonical_metadata_and_full_offsets_retained": True, "owner_released_exactly_once": True,
            "canonical_dtype": "float64", "compute_dtype": str(actual.dtype), "origin": origin,
            "fixture_initialization_copied_bytes": fixture_copied_bytes,
            "native_descriptor_to_arrow_payload_copied_bytes": 0,
            "domain_conversion": "current GeoPandas/Shapely polygon ingestion and fp64-to-local-fp32 conversion allocate",
            "null_policy": "canonical validity retained; raw coordinate view is not a nullable domain adapter",
            "native_geometry_adapter_implemented": False, "asynchronous_exchange_tested": False,
            "modules": _provenance(np, pa, gpd, shapely, mx, bridge), "domain": _domain_provenance(ms)}


def _run_contract(name, function):
    try:
        return {"name": name, "status": "pass", "details": function()}
    except DependencyUnavailable as exc:
        return {"name": name, "status": "unavailable", "details": {"reason": str(exc)}}
    except Exception as exc:
        return {"name": name, "status": "fail", "details": {
            "error_type": type(exc).__name__, "error": str(exc)}}


def contracts():
    """Run small incumbent representation and precision contracts only."""
    return [_run_contract(name, function) for name, function in (
        ("geoarrow_native_layouts_and_selection", _native_contract),
        ("geoarrow_empty_chunk_c_stream_take", _empty_chunk_contract),
        ("geoarrow_point_z_m_retention", _dimensions_contract),
        ("geospatial_fp64_local_view_and_exact_boundary", _precision_contract),
        ("geoarrow_native_ready_buffer_geometry", _ready_buffer_contract),
    )]


def _manifest():
    return json.loads(MANIFEST_PATH.read_text())


def _fixture(config, size, np, pa, gpd, shapely):
    rows, side = config["sizes"][size]["rows"], config["sizes"][size]["grid_side"]
    rng = np.random.default_rng(config["seed"])
    cell_x = rng.integers(-1, side + 1, rows)
    cell_y = rng.integers(-1, side + 1, rows)
    fractions = rng.integers(1, 4, size=(rows, 2)) / 4.0
    origin = np.array(config["coordinates"]["origin_xy"], dtype=np.float64)
    width = config["coordinates"]["cell_width"]
    xy = origin + (np.column_stack((cell_x, cell_y)) + fractions) * width
    point_geoms = shapely.points(xy)
    null_rows = np.arange(rows) % 193 == 0
    empty_rows = (np.arange(rows) % 97 == 0) & ~null_rows
    point_geoms[null_rows] = None
    point_geoms[empty_rows] = shapely.Point()
    amount = (rng.integers(1, 4097, rows) / 16.0).astype(np.float32)
    frame = gpd.GeoDataFrame({"row_id": np.arange(rows, dtype=np.int64),
                             "score": np.arange(rows) % 3, "amount": amount},
                            geometry=point_geoms, crs=config["coordinates"]["crs"])
    zones = [shapely.box(origin[0] + x * width, origin[1] + y * width,
                         origin[0] + (x + 1) * width, origin[1] + (y + 1) * width)
             for y in range(side) for x in range(side)]
    zone_values = ((np.arange(side * side) % 17 + 1) / 8.0).astype(np.float32)
    zone_frame = gpd.GeoDataFrame({"zone_value": zone_values}, geometry=zones,
                                 crs=config["coordinates"]["crs"])
    points_table = pa.table(frame.to_arrow(geometry_encoding="geoarrow", include_z=False))
    zones_table = pa.table(zone_frame.to_arrow(geometry_encoding="geoarrow", include_z=False))
    valid = (cell_x >= 0) & (cell_x < side) & (cell_y >= 0) & (cell_y < side) & ~null_rows & ~empty_rows
    expected_labels = np.where(valid, cell_y * side + cell_x, -1).astype(np.int32)
    selected = np.flatnonzero(np.arange(rows) % 3 > 0)
    expected_labels = expected_labels[selected]
    expected_value = np.where(expected_labels >= 0, zone_values[np.maximum(expected_labels, 0)], 0).astype(np.float32)
    expected_features = np.column_stack((amount[selected], expected_value, amount[selected] * expected_value)).astype(np.float32)
    return points_table, zones_table, selected, expected_labels, expected_features


def _digest_arrays(np, *arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        dtype = array.dtype.newbyteorder("<")
        digest.update(json.dumps({"shape": list(array.shape), "dtype": dtype.str}, sort_keys=True).encode())
        digest.update(array.astype(dtype, copy=False).tobytes())
    return digest.hexdigest()


def workload(size: str, repeat: int = 3):
    """Time fresh-object incumbent pipelines; cached query is diagnostic only."""
    config = _manifest()
    if size not in config["sizes"]:
        raise ValueError(f"unknown size {size!r}; choose {sorted(config['sizes'])}")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    phases = {name: [] for name in config["timed_phases"] + config["diagnostic_phases"]}
    report = {"id": "GEO1", "status": "unavailable", "rows": config["sizes"][size]["rows"],
              "seed": config["seed"], "iterations_ms": [], "phases_ms": phases,
              "output_sha256": None, "checks": {}, "details": {"size": size, "repeat": repeat,
              "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
              "native_geometry_adapter_implemented": False, "speedup_claimed": False,
              "timing_contract": config["timing_contract"], "decode_contract": config["decode_contract"]}}
    try:
        np, pa, pc, gpd, shapely, mx = _imports("numpy", "pyarrow", "pyarrow.compute", "geopandas", "shapely", "mlx.core")
        report["details"]["modules"] = _provenance(np, pa, gpd, shapely, mx)
        _require_gpu(mx)
        ms = _domain()
        report["details"].update({"domain": _domain_provenance(ms), "query": config["query"]})
        points, zones, expected_rows, expected_labels, expected_features = _fixture(config, size, np, pa, gpd, shapely)
        from_coords = importlib.import_module("mlx_geospatial._ingest").as_point_array
        digests = []
        for _ in range(repeat):
            start = phase_start = time.perf_counter()
            selected = points.filter(pc.greater(points["score"], 0))
            phases["attribute_filter"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            point_frame = gpd.GeoDataFrame.from_arrow(selected)
            zone_frame = gpd.GeoDataFrame.from_arrow(zones)
            point_xy = from_coords(point_frame)
            phases["native_ingest"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            polygons = ms.PolygonSet(zone_frame)
            mx.eval(polygons.coords, polygons.ring_offsets, polygons.geom_ring_offsets, polygons.bboxes_local)
            phases["polygon_ingest"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            local = polygons.to_local(point_xy)
            mx.eval(local.coords)
            phases["local_conversion"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            index = ms.GridIndex(polygons)
            phases["index_build"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            labels = index.query(local, **config["query"])
            mx.eval(labels)
            phases["first_query"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            values = mx.array(zone_frame["zone_value"].to_numpy(), dtype=mx.float32)
            zone_value = mx.where(labels >= 0, mx.take(values, mx.maximum(labels, 0)), 0)
            amount = mx.array(point_frame["amount"].to_numpy(), dtype=mx.float32)
            mx.eval(zone_value, amount)
            phases["attribute_gather"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            features = mx.stack((amount, zone_value, amount * zone_value), axis=1)
            mx.eval(features)
            phases["mlx_features"].append((time.perf_counter() - phase_start) * 1000)
            phase_start = time.perf_counter()
            actual_rows = point_frame["row_id"].to_numpy(dtype=np.int64, copy=True)
            actual_labels = np.array(labels, dtype=np.int32)
            actual_features = np.array(features, dtype=np.float32)
            phases["output_materialize"].append((time.perf_counter() - phase_start) * 1000)
            report["iterations_ms"].append((time.perf_counter() - start) * 1000)
            _check(np.array_equal(actual_rows, expected_rows), "GEO1 selected row alignment differs")
            _check(np.array_equal(actual_labels, expected_labels), "GEO1 labels differ from analytic oracle")
            _check(np.array_equal(actual_features, expected_features), "GEO1 features differ from float32 oracle")
            digests.append(_digest_arrays(np, actual_rows, actual_labels, actual_features))
            phase_start = time.perf_counter()
            repeated = index.query(local, **config["query"])
            mx.eval(repeated)
            phases["cached_query"].append((time.perf_counter() - phase_start) * 1000)
            _check(np.array_equal(np.asarray(repeated), expected_labels), "cached query changed labels")
        _check(len(set(digests)) == 1, "GEO1 outputs differ across repetitions")
        report.update({"status": "pass", "output_sha256": digests[0], "checks": {
            "row_alignment": True, "analytic_zone_labels": True, "float32_features": True,
            "cached_query_equal": True, "repeat_determinism": True, "fully_evaluated": True}})
        report["details"].update({"selected_rows": len(expected_rows), "zone_count": len(zones),
                                   "wkb_decode_performed": False, "exact_refinement_performed": False})
    except DependencyUnavailable as exc:
        report["details"]["reason"] = str(exc)
    except Exception as exc:
        report["status"] = "fail"
        report["details"].update({"error_type": type(exc).__name__, "error": str(exc)})
    return report
