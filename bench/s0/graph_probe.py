"""S0 evidence against the existing metal-graph API; no proposed adapters here."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "bench/workloads/graph-g1.json"


class Unavailable(RuntimeError):
    """An optional dependency or the existing graph extension is absent."""


def _source_root():
    return Path(os.environ.get("MA_S0_GRAPH_SOURCE", ROOT.parent / "metal-graph")).expanduser().resolve()


def _build_evidence_path():
    explicit = os.environ.get("MA_S0_GRAPH_PROVENANCE")
    default = ROOT / ".build/s0-graph/provenance.json"
    return Path(explicit).expanduser().resolve() if explicit else (default if default.is_file() else None)


def _load_graph():
    explicit = os.environ.get("MA_S0_GRAPH_SOURCE")
    source = _source_root()
    python_dir = source / "python" if (source / "python/metal_graph").is_dir() else source
    evidence_path = _build_evidence_path()
    if evidence_path is not None:
        from .build_graph import verify_evidence
        evidence = verify_evidence(evidence_path, source)
        python_dir = Path(evidence["python_dir"])
        explicit = True
    loaded = sys.modules.get("metal_graph")
    if explicit and loaded is not None:
        if Path(loaded.__file__).resolve().parent != python_dir / "metal_graph":
            raise Unavailable("metal_graph already loaded from another path; select graph source/build in a fresh process")
    try:
        if not explicit:
            try:
                return importlib.import_module("metal_graph")
            except ModuleNotFoundError as exc:
                if exc.name != "metal_graph":
                    raise
        if not (python_dir / "metal_graph/__init__.py").is_file():
            raise Unavailable(f"No installed metal_graph or source package at {python_dir}")
        sys.path.insert(0, str(python_dir))
        try:
            return importlib.import_module("metal_graph")
        finally:
            sys.path.remove(str(python_dir))
    except (ImportError, OSError) as exc:
        raise Unavailable(f"Existing metal_graph import failed: {type(exc).__name__}: {exc}") from exc


def _dependencies():
    try:
        np = importlib.import_module("numpy")
        pa = importlib.import_module("pyarrow")
    except ImportError as exc:
        raise Unavailable(str(exc)) from exc
    return np, pa, _load_graph()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _provenance(mg):
    result = {"module_path": str(Path(mg.__file__).resolve()),
              "extension_path": str(Path(mg._core.__file__).resolve()),
              "version": mg.__version__, "source_requested": str(_source_root()),
              "extension_sha256": _sha(mg._core.__file__),
              "module_sha256": _sha(mg.__file__),
              "environment": {k: v for k, v in os.environ.items() if k.startswith("MG_")}}
    source = Path(mg.__file__).resolve().parents[2]
    if (source / "src/runtime/runtime.cpp").is_file():
        result["source_root"] = str(source)
        for cmd, key in [(["git", "rev-parse", "HEAD"], "source_revision"),
                         (["git", "status", "--porcelain", "--", "."], "source_worktree_status")]:
            proc = subprocess.run(cmd, cwd=source, capture_output=True, text=True, timeout=5)
            result[key] = proc.stdout.strip() if proc.returncode == 0 else None
    result["binary_source_match_verified"] = False
    evidence_path = _build_evidence_path()
    if evidence_path is not None:
        from .build_graph import verify_evidence
        evidence = verify_evidence(evidence_path, _source_root(), mg.__file__, mg._core.__file__)
        result.update(binary_source_match_verified=True, build_evidence_path=str(evidence_path),
                      build_evidence_sha256=_sha(evidence_path), source_root=evidence["source_root"],
                      build_dir=evidence["build_dir"],
                      build_verification_scope="fresh local build; matching source/header/tool/config/package/binary hashes")
    return result


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _record(name, function):
    try:
        return {"name": name, "status": "pass", "details": function()}
    except Unavailable as exc:
        return {"name": name, "status": "unavailable", "details": {"reason": str(exc)}}
    except Exception as exc:
        return {"name": name, "status": "fail", "details": {"error": f"{type(exc).__name__}: {exc}"}}


def _source_contract():
    source = _source_root()
    anchors = {
        "cpu_ndarray_ingress": ("src/python/bindings.cpp", "nb::device::cpu"),
        "buffer_without_offset": ("src/runtime/runtime.hpp", "virtual MTL::Buffer* mtl()"),
        "zero_offset_binding": ("src/runtime/runtime.cpp", "enc->setBuffer(b->mtl(), 0, idx++)"),
        "indirect_offset_binding": ("src/runtime/runtime.cpp", "enc->dispatchThreadgroups(args->mtl(), args_byte_offset"),
        "stable_csr_fill": ("src/graph/build.cpp", "const uint32_t slot = cursor[key[i]]++"),
        "stored_edge_limit": ("src/graph/build.cpp", "k_max_stored_edges = (1ull << 31) - 1"),
    }
    evidence = {}
    for name, (relative, needle) in anchors.items():
        path = source / relative
        if not path.is_file():
            raise Unavailable(f"Source audit needs {path}")
        lines = path.read_text().splitlines()
        matches = [i + 1 for i, line in enumerate(lines) if needle in line]
        _require(bool(matches), f"Source changed; re-review {name} in {path}")
        evidence[name] = {"path": str(path), "lines": matches, "sha256": _sha(path)}
    return {"evidence_kind": "source inspection only; not a native descriptor proof",
            "anchors": evidence, "native_adapter_implemented": False}


def contracts():
    """Run small incumbent behavior checks; unavailable dependencies never pass."""
    results = [_record("graph.source_ingress_and_offset_gaps", _source_contract)]
    try:
        np, _, mg = _dependencies()
        provenance = _provenance(mg)
    except Unavailable as exc:
        results.append({"name": "graph.runtime_contracts", "status": "unavailable", "details": {"reason": str(exc)}})
        return results
    except Exception as exc:
        results.append({"name": "graph.build_provenance", "status": "fail",
                        "details": {"error": f"{type(exc).__name__}: {exc}"}})
        return results

    def build_provenance():
        if not provenance["binary_source_match_verified"]:
            raise Unavailable("Run python3 -B -m bench.s0.build_graph to establish matching source/build evidence")
        return provenance

    def ids():
        base = 2**53
        g = mg.Graph.from_edges(np.array([base+8, base+1, base+8]), np.array([base+4, base+8, base+1]))
        _require(np.array_equal(g.external_ids, [base+1, base+4, base+8]), "ID sorting or precision changed")
        _require(np.array_equal(g.index_of([base+8, base+1]), [2, 0]), "ID mapping mismatch")
        strings = mg.Graph.from_edges(["z", "a"], ["m", "z"])
        _require(strings.external_ids.tolist() == ["a", "m", "z"], "String order mismatch")
        return {"exact_int64_above_2pow53": True, "string_order": "sorted", **provenance}

    def edges():
        src = np.array([0, 0, 1, 1], dtype=np.int64)
        dst = np.array([1, 1, 1, 2], dtype=np.int64)
        counts = {}
        for directed in (True, False):
            g = mg.Graph.from_edges(src, dst, directed=directed, num_vertices=5)
            vs, es = mg.k_hop(g, [0], k=2, direction="out")
            _require(np.array_equal(vs, [0, 1, 2]) and np.array_equal(es, [0, 1, 2, 3]), "Duplicate/self-loop edge identity changed")
            count = int(g._g.stored_edges)
            _require(count == (4 if directed else 7), "Symmetrization changed")
            counts[str(directed)] = count
        g = mg.Graph.from_edges(src, dst, num_vertices=5)
        src[:] = 4
        dst[:] = 4
        vs, es = mg.k_hop(g, [0], k=2, direction="out")
        _require(np.array_equal(es, [0, 1, 2, 3]), "Snapshot changed after input mutation")
        isolated, isolated_edges = mg.k_hop(g, [4], k=2, direction="in")
        _require(np.array_equal(isolated, [4]) and len(isolated_edges) == 0, "Isolated vertex lost")
        empty = mg.Graph.from_edges(np.array([], np.int64), np.array([], np.int64), num_vertices=3)
        ev, ee = mg.k_hop(empty, [2], k=2, direction="out")
        _require(np.array_equal(ev, [2]) and len(ee) == 0, "Edgeless universe lost")
        return {"stored_edge_counts_directed_undirected": counts, "snapshot": True, "isolated_and_edgeless": True}

    def limits():
        cases = [lambda: mg.Graph.from_edges([], [], num_vertices=2**31),
                 lambda: mg.Graph.from_edges([0], [2], num_vertices=2),
                 lambda: mg.Graph.from_edges([0], [1], weights=[-1]),
                 lambda: mg.Graph.from_edges([0], [1], weights=[float("nan")]),
                 lambda: mg.Graph.from_edges(np.array([1], np.int64), np.array([2**63], np.uint64))]
        errors = []
        for call in cases:
            try:
                call()
            except ValueError as exc:
                errors.append(str(exc))
            else:
                raise AssertionError("Invalid/oversized input was accepted")
        return {"rejections": errors, "huge_allocation_attempted": False,
                "stored_edge_ceiling_evidence": "source inspection; no billion-edge allocation"}

    def canonical():
        if not hasattr(mg._core, "_debug_orientation"):
            raise Unavailable("Installed graph lacks test-only canonical-order accessor")
        g = mg.Graph.from_edges([0, 0, 1, 1, 3], [1, 2, 2, 1, 0], num_vertices=5)
        out = mg._core._debug_orientation(g._g, 0)
        inc = mg._core._debug_orientation(g._g, 1)
        _require(np.array_equal(out["user_of_canon"], [0, 1, 3, 2, 4]), "Stable degree order changed")
        _require(np.array_equal(inc["degrees"], [1, 2, 0, 2, 0]), "Transpose degrees mismatch")
        return {"user_of_canon": out["user_of_canon"].tolist(),
                "uses_private_debug_api": True, "csr_row_payload_not_exposed": True}

    def adapters():
        present = {name: hasattr(mg.Graph, name) for name in ("from_arrow", "from_csr")}
        _require(not any(present.values()), "Downstream API changed; refresh S0 baseline")
        return {"proposed_adapters_present": present, "evidence_kind": "capability-gap check", **provenance}

    results.extend(_record(name, fn) for name, fn in [
        ("graph.build_provenance", build_provenance),
        ("graph.sorted_exact_ids", ids), ("graph.edges_snapshot_isolates", edges),
        ("graph.checked_limits", limits), ("graph.canonical_order_transpose", canonical),
        ("graph.proposed_adapter_gap", adapters),
        ("graph.native_descriptor_cpu_boundary", _native_boundary)])
    return results


def _native_boundary():
    """A real retained descriptor crossed through the current CPU constructor.

    This intentionally exposes the existing snapshot and result-copy boundaries.
    It is not a new downstream constructor or a borrowed graph runtime buffer.
    """
    import ctypes
    import gc
    try:
        import mlx.core as mx
        from .mlx_probe import native, Producer, _export_info
        bridge = native()
    except ImportError as exc:
        raise Unavailable(f"Native graph boundary requires native probe and MLX: {exc}") from exc
    if not hasattr(bridge, "BufferView"):
        raise Unavailable("Rebuild the S0 native probe with BufferView descriptor support")
    np, pa, mg = _dependencies()
    gc.collect()
    before = dict(bridge.counters())
    src_ref = np.array([0, 0, 1, 1, 3], dtype=np.uint32)
    dst_ref = np.array([1, 1, 1, 2, 0], dtype=np.uint32)
    expected_v, expected_e = _oracle(np, src_ref, dst_ref, 5, [2, 4], 2)
    backing = bridge.Buffer(128, "mmap")
    base_address, handle = backing.cpu_address, backing.metal_handle
    raw = np.ctypeslib.as_array((ctypes.c_uint32 * 32).from_address(base_address))
    raw.fill(0xFFFFFFFF)  # Sentinels make a doubled/omitted offset observable.
    raw[4:9], raw[16:21] = src_ref, dst_ref
    src_view = bridge.BufferView(backing, 16, src_ref.nbytes, 4)
    dst_view = bridge.BufferView(backing, 64, dst_ref.nbytes, 4)
    src_info, dst_info = dict(src_view.descriptor_info()), dict(dst_view.descriptor_info())
    _require(src_info["status"] == 0 and dst_info["status"] == 0, "Descriptor validation failed")
    _require(src_info["allocation_id"] == dst_info["allocation_id"] == backing.allocation_id
             and src_info["device_id"] == dst_info["device_id"] != 0,
             "Descriptor allocation/device identity mismatch")
    for info, offset in ((src_info, 16), (dst_info, 64)):
        _require(info["abi_version"] == 1 and info["byte_offset"] == offset
                 and info["byte_length"] == 20 and info["capacity"] == backing.capacity
                 and info["producer_complete"] and info["native_owner_gil_independent"],
                 "Native descriptor fields differ from the exported ready view")
    _require(src_view.cpu_address == base_address + 16 and dst_view.cpu_address == base_address + 64,
             "Native descriptor byte offset was not applied exactly once")
    _require(src_view.metal_handle == handle and dst_view.metal_handle == handle,
             "Native views changed allocation identity")
    src = pa.Array.from_buffers(pa.uint32(), 5, [
        None, pa.foreign_buffer(src_view.cpu_address, src_view.byte_length, base=src_view)])
    dst = pa.Array.from_buffers(pa.uint32(), 5, [
        None, pa.foreign_buffer(dst_view.cpu_address, dst_view.byte_length, base=dst_view)])
    src_cpu, dst_cpu = src.to_numpy(zero_copy_only=True), dst.to_numpy(zero_copy_only=True)
    _require(src_cpu.ctypes.data == base_address + 16 and dst_cpu.ctypes.data == base_address + 64,
             "CPU graph ingress unexpectedly copied the shared input views")
    del raw, backing, src_view, dst_view, src, dst
    gc.collect()
    # BufferView owns the actual resource; the original Buffer wrapper may die.
    _require(np.array_equal(src_cpu, src_ref) and np.array_equal(dst_cpu, dst_ref),
             "Descriptor owner did not survive producer deletion")
    graph = mg.Graph.from_edges(src_cpu, dst_cpu, num_vertices=5, directed=True)
    # The current consumer retains USER-index endpoints. Its _src_ext/_dst_ext
    # properties materialize temporary int64 arrays, not stored snapshots.
    # Inspect instance fields so a future lazy-property change fails closed.
    snapshot_fields = {}
    for name, original in (("_src_idx", src_cpu), ("_dst_idx", dst_cpu)):
        snapshot = vars(graph).get(name)
        _require(isinstance(snapshot, np.ndarray) and snapshot.dtype == np.dtype("uint32")
                 and np.array_equal(snapshot, original), "Current graph endpoint storage changed")
        _require(not np.shares_memory(snapshot, original), "Current graph snapshot behavior changed")
        snapshot_fields[name] = {"dtype": str(snapshot.dtype), "elements": int(snapshot.size),
                                 "copied_bytes": int(snapshot.nbytes)}
    snapshot_bytes = sum(field["copied_bytes"] for field in snapshot_fields.values())
    del snapshot, original
    del src_cpu, dst_cpu
    gc.collect()
    vs, es = mg.k_hop(graph, [2, 4], k=2, direction="in")
    _require(np.array_equal(vs, expected_v) and np.array_equal(es, expected_e),
             "Descriptor-to-existing-graph result differs from independent oracle")
    arrow_v, arrow_e = pa.array(vs), pa.array(es)
    _require(arrow_v.buffers()[1].address == vs.ctypes.data and
             arrow_e.buffers()[1].address == es.ctypes.data, "Graph result to Arrow unexpectedly copied")
    result_buffer = bridge.Buffer(128)
    result_bytes = vs.nbytes + es.nbytes
    output_raw = np.ctypeslib.as_array((ctypes.c_uint32 * 32).from_address(result_buffer.cpu_address))
    output_raw.fill(0xFFFFFFFF)
    output_raw[4:4+len(vs)] = vs
    output_raw[16:16+len(es)] = es
    # Current graph returns new host arrays. This explicit copy enables a controlled
    # Metal producer; it must not be represented as native graph result export.
    mlx_v = mx.from_dlpack(Producer(result_buffer, 1, 32, 16, [len(vs)]), copy=False)
    mlx_e = mx.from_dlpack(Producer(result_buffer, 1, 32, 64, [len(es)]), copy=False)
    exported_v, exported_e = _export_info(mlx_v), _export_info(mlx_e)
    _require(exported_v["handle"] == result_buffer.metal_handle and exported_v["byte_offset"] == 16
             and exported_e["handle"] == result_buffer.metal_handle and exported_e["byte_offset"] == 64,
             "MLX did not retain the copied-result native allocation/offsets")
    del output_raw, result_buffer, vs, es, graph
    gc.collect()
    _require(arrow_v.to_pylist() == expected_v.tolist() and arrow_e.to_pylist() == expected_e.tolist(),
             "Arrow output owner did not survive graph destruction")
    _require(np.array_equal(np.asarray(mlx_v), expected_v) and np.array_equal(np.asarray(mlx_e), expected_e),
             "MLX result owner did not survive producer destruction")
    del arrow_v, arrow_e, mlx_v, mlx_e
    gc.collect()
    after = dict(bridge.counters())
    _require(after["live_buffers"] == before["live_buffers"] and
             after["live_exports"] == before["live_exports"], "Boundary producer/exports leaked")
    if "live_view_owners" in before:
        _require(after["live_view_owners"] == before["live_view_owners"], "Descriptor owner leaked")
        _require(after["deleted_view_owners"] - before["deleted_view_owners"] == 2,
                 "Descriptor owners were not released exactly once")
    return {
        "scope": "S0 retained native descriptor -> CPU view -> existing Graph.from_edges -> host results",
        "src_descriptor": src_info, "dst_descriptor": dst_info, "input_offsets": [16, 64],
        "input_alias": True, "input_owner_survives_producer": True,
        "independent_khop_oracle": True, "isolated_seed_and_duplicate_edges": True,
        "arrow_output_alias": True, "mlx_staging_buffer_alias": True,
        "output_owners_survive_graph_and_producer": True, "owner_counts_restored": True,
        "python_endpoint_snapshots": snapshot_fields,
        "copy_bytes": {"input_fixture_write": int(src_ref.nbytes + dst_ref.nbytes),
                       "descriptor_to_cpu_view": 0, "known_python_graph_snapshot": int(snapshot_bytes),
                       "internal_graph_build_and_result_materialization": None,
                       "host_result_to_arrow": 0, "host_result_to_shared_metal": int(result_bytes),
                       "shared_metal_to_mlx": 0},
        "copy_accounting_complete": False, "native_graph_importer_implemented": False,
        "new_graph_constructor_implemented": False, "algorithm_execution": dict(mg.last_run_info()),
    }


def _fixture(np, pa, manifest, size):
    spec = manifest["sizes"][size]
    n, v = spec["edges"], spec["vertices"]
    rng = np.random.Generator(np.random.PCG64(manifest["seed"]))
    src = rng.integers(0, v, size=n, dtype=np.int64)
    dst = rng.integers(0, v, size=n, dtype=np.int64)
    src[:v], dst[:v] = np.arange(v), (np.arange(v)+1) % v
    src[v:v+2], dst[v:v+2] = src[0], dst[0]
    src[v+2] = dst[v+2] = 7
    base, stride = manifest["external_id_base"], manifest["external_id_stride"]
    columns = {}
    for name, arr in (("src", src), ("dst", dst)):
        external = base + stride * arr
        columns[name] = pa.chunked_array([pa.array(external[i:i+spec["chunk_rows"]])
                                         for i in range(0, n, spec["chunk_rows"])])
    return pa.table(columns), src, dst


def _oracle(np, src, dst, vertices, seeds, k):
    reached = np.zeros(vertices, dtype=bool)
    reached[seeds] = True
    for _ in range(k):
        incoming = src[reached[dst]]
        reached[incoming] = True
    return np.flatnonzero(reached).astype(np.uint32), np.flatnonzero(reached[src] & reached[dst]).astype(np.uint32)


def _output(np, pa, graph, vs, es):
    return {"vertices": pa.table({"user_index": pa.array(vs), "external_id": pa.array(graph.external_ids[vs])}),
            "edges": pa.table({"input_edge_id": pa.array(es)})}


def _hash_output(np, output):
    digest = hashlib.sha256()
    for name in sorted(output):
        table = output[name]
        table.validate(full=True)
        digest.update(name.encode())
        digest.update(str(table.schema).encode())
        digest.update(str(table.num_rows).encode())
        for column in table.columns:
            arr = column.to_numpy(zero_copy_only=False)
            digest.update(np.asarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes())
    return digest.hexdigest()


def workload(size: str, repeat: int = 3):
    manifest = json.loads(MANIFEST.read_text())
    if size not in manifest["sizes"]:
        raise ValueError(f"Unknown G1 size {size!r}; choose {tuple(manifest['sizes'])}")
    if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    result = {"id": "G1", "status": "unavailable", "rows": manifest["sizes"][size]["edges"],
              "seed": manifest["seed"], "iterations_ms": [], "phases_ms": {},
              "output_sha256": None, "checks": {},
              "details": {"size": size, "manifest_sha256": _sha(MANIFEST),
                          "fixture_status": manifest["fixture_status"]}}
    try:
        np, pa, mg = _dependencies()
        result["details"].update(_provenance(mg))
        result["details"].update({"numpy_version": np.__version__, "pyarrow_version": pa.__version__,
                                  "timing_contract": manifest["timing"]})
        table, src_ref, dst_ref = _fixture(np, pa, manifest, size)
        spec, semantics = manifest["sizes"][size], manifest["semantics"]
        expected_v, expected_e = _oracle(np, src_ref, dst_ref, spec["vertices"], semantics["seed_user_indices"], semantics["k"])
        phases = {name: [] for name in ("arrow_to_numpy", "id_mapping_build_snapshot", "first_query_including_lazy_transpose", "arrow_output", "repeated_query")}
        hashes, telemetry, conversion_bytes = [], [], []
        for _ in range(repeat):
            start = mark = time.perf_counter_ns()
            src, dst = (table[name].to_numpy(zero_copy_only=False) for name in ("src", "dst"))
            now = time.perf_counter_ns(); phases["arrow_to_numpy"].append((now-mark)/1e6); mark = now
            graph = mg.Graph.from_edges(src, dst, directed=True)
            now = time.perf_counter_ns(); phases["id_mapping_build_snapshot"].append((now-mark)/1e6); mark = now
            vs, es = mg.k_hop(graph, semantics["seed_user_indices"], k=semantics["k"], direction=semantics["direction"])
            now = time.perf_counter_ns(); phases["first_query_including_lazy_transpose"].append((now-mark)/1e6); mark = now
            output = _output(np, pa, graph, vs, es)
            now = time.perf_counter_ns(); phases["arrow_output"].append((now-mark)/1e6)
            result["iterations_ms"].append((now-start)/1e6)
            first_info = dict(mg.last_run_info())
            _require(np.array_equal(vs, expected_v), "G1 reached vertices differ from independent oracle")
            _require(np.array_equal(es, expected_e), "G1 original induced edge IDs differ from independent oracle")
            expected_external = manifest["external_id_base"] + manifest["external_id_stride"] * expected_v.astype(np.int64)
            _require(np.array_equal(output["vertices"]["external_id"].to_numpy(), expected_external), "G1 external-ID materialization mismatch")
            mark = time.perf_counter_ns()
            warm_v, warm_e = mg.k_hop(graph, semantics["seed_user_indices"], k=semantics["k"], direction=semantics["direction"])
            phases["repeated_query"].append((time.perf_counter_ns()-mark)/1e6)
            _require(np.array_equal(warm_v, vs) and np.array_equal(warm_e, es), "G1 repeated query changed")
            hashes.append(_hash_output(np, output))
            telemetry.append({"first": first_info, "repeated": dict(mg.last_run_info())})
            copied = 0
            for name, arr in (("src", src), ("dst", dst)):
                if not any(np.shares_memory(arr, chunk.to_numpy(zero_copy_only=True)) for chunk in table[name].chunks):
                    copied += arr.nbytes
            conversion_bytes.append(copied)
            del graph, output, src, dst
        _require(len(set(hashes)) == 1, "G1 output hash changed between repetitions")
        result.update(status="pass", phases_ms=phases, output_sha256=hashes[0],
                      checks={"independent_khop_oracle": True, "external_ids_exact": True,
                              "repeated_query_exact": True, "output_hash_repeatable": True})
        result["details"].update({"telemetry": telemetry, "known_arrow_conversion_copied_bytes": conversion_bytes,
                                  "internal_graph_copy_bytes": None, "peak_memory_bytes": None,
                                  "memory_accounting_complete": False,
                                  "output_vertex_rows": len(expected_v), "output_edge_rows": len(expected_e),
                                  "input_chunks_per_column": table["src"].num_chunks})
    except Unavailable as exc:
        result["details"]["reason"] = str(exc)
    except Exception as exc:
        result["status"] = "fail"
        result["details"]["error"] = f"{type(exc).__name__}: {exc}"
    return result
