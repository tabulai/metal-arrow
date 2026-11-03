"""metal-graph's Graph::build composed from metal-arrow primitives (ADR 0006),
and a client for the out-of-process metal-graph oracle.

Shared by tests/s1/test_metal_graph_csr.py and bench/s1/csr_build.py. The
composition is the S1 stand-in for the S2 Arrow edge adapter: steps A0-A2
(limits, weight checks, out-weight sums) run on the host, every other step is
one primitive call on the requested route.
"""
import contextlib
import ctypes as c
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from test_native_cpu import LIBRARY, Options, View
from test_native_gpu import ExecutionInfo, MemoryInfo

ROOT = Path(__file__).resolve().parents[2]
ORACLE = Path(os.environ.get("MA_MG_ORACLE", ROOT / ".build/mg-oracle/mg_build_oracle"))
CPU, GPU = 1, 2
EINVAL, EOVERFLOW = 1, 3
LIMIT = (1 << 31) - 1
ENDPOINT = "edge endpoint index out of range (>= num_vertices)"
WEIGHT = "edge weights must be finite and >= 0"
STORED = "stored edge count exceeds 2^31-1 (v0.1 int32 id limit)"
WEIGHT_SUM = "outgoing edge weights must have a finite float32 sum per vertex"
FLT_MAX = float(np.finfo(np.float32).max)
# Timed steps of Composer.build, in order.
STEPS = ("checks", "symmetrize", "histogram", "order", "invert", "gather", "out csr", "weight sums", "edge ids",
         "in csr")


def first_failure(src, dst, weights, vertices):
    """A1 when some weight is bad: metal-graph checks each edge's endpoints
    before its weight and, in one parallel chunk (fewer than 65,536 edges, or
    MG_THREADS=1), reports the kind of the first failing edge. Several chunks
    can report an endpoint after a weight; that case is not reproduced."""
    first = int(np.argmax(~(np.isfinite(weights) & (weights >= 0))))
    bad = (src[:first + 1] >= vertices) | (dst[:first + 1] >= vertices)
    return ENDPOINT if bad.any() else WEIGHT


def sums_finite(offsets, weights):
    """A2: whether every row's sequential float32 sum from 0.0f, in slot order
    as metal-graph adds it, is finite. Adding nonnegative float32 values rounds
    each partial up by at most a factor 1 + 2^-24, so a row whose exact sum
    times (1 + 2^-24)^degree stays below FLT_MAX cannot overflow; only the
    other rows are summed exactly, in float32 and in order."""
    if not len(weights):
        return True
    degree = np.diff(offsets.astype(np.int64))
    growth = lambda count: np.exp(count * 2.0 ** -24 * 1.001) * (1 + 2.0 ** -20)  # noqa: E731
    widest = int(degree.max())
    if float(weights.max()) * widest * growth(widest) < FLT_MAX:
        return True
    starts = offsets[:-1].astype(np.int64)
    rows = np.flatnonzero(degree)
    sums = np.add.reduceat(weights.astype(np.float64), starts[rows])
    for row in rows[sums * growth(degree[rows]) >= FLT_MAX]:
        with np.errstate(over="ignore"):
            partial = np.add.accumulate(weights[starts[row]:starts[row] + degree[row]], dtype=np.float32)
        if not np.isfinite(partial[-1]):
            return False
    return True


class CooResult(c.Structure):
    _fields_ = [("rows", c.c_void_p), ("columns", c.c_void_p), ("values", c.c_void_p), ("ids", c.c_void_p),
                ("entries", c.c_uint64)]


class CsrOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("num_rows", c.c_uint64),
                ("num_columns", c.c_uint64), ("offset_width", c.c_uint32), ("position_width", c.c_uint32),
                ("flags", c.c_uint32), ("reserved0", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class CsrResult(c.Structure):
    _fields_ = [("offsets", c.c_void_p), ("columns", c.c_void_p), ("values", c.c_void_p),
                ("positions", c.c_void_p), ("entries", c.c_uint64)]


class BuildError(Exception):
    """A rejected build, with metal-graph's message."""


class Primitive(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def load():
    lib = c.CDLL(str(LIBRARY))
    p, v = c.POINTER, c.c_void_p
    for name, arguments in {
        "ma_context_create": [p(Options), p(v)],
        "ma_context_error_copy": [v, c.c_char_p, c.c_uint64],
        "ma_context_execution_info": [v, p(ExecutionInfo)],
        "ma_context_memory_info": [v, p(MemoryInfo)],
        "ma_context_set_cache_limit": [v, c.c_uint64],
        "ma_buffer_copy_from_host": [v, v, c.c_uint64, p(v)],
        "ma_buffer_zeros": [v, c.c_uint64, p(v)],
        "ma_buffer_data": [v, p(v), p(c.c_uint64)],
        "ma_cpu_histogram": [v, p(View), c.c_uint64, c.c_uint32, c.c_int, p(v)],
        "ma_cpu_sort_positions": [v, p(View), c.c_uint32, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_cpu_invert_permutation": [v, p(View), c.c_int, p(v)],
        "ma_cpu_gather": [v, p(View), p(View), c.c_int, p(v)],
        "ma_cpu_symmetrize_coo": [v, p(View), p(View), p(View), c.c_uint64, c.c_uint64, c.c_uint32, c.c_int,
                                  p(CooResult)],
        "ma_cpu_coo_to_csr": [v, p(View), p(View), p(View), p(CsrOptions), c.c_int, p(CsrResult)],
    }.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, c.c_int
    for name in ("ma_context_release", "ma_buffer_release"):
        function = getattr(lib, name)
        function.argtypes, function.restype = [v], None
    return lib


class Composer:
    """Runs the composition in one context; every intermediate buffer is
    released as soon as the next step no longer needs it."""

    def __init__(self, lib, context):
        self.lib, self.context = lib, context

    def check(self, status):
        if status:
            text = c.create_string_buffer(512)
            self.lib.ma_context_error_copy(self.context, text, len(text))
            raise Primitive(status, text.value.decode())

    def upload(self, array):
        payload = np.ascontiguousarray(array).tobytes()
        handle = c.c_void_p()
        self.check(self.lib.ma_buffer_copy_from_host(self.context, payload, len(payload), c.byref(handle)))
        return handle.value

    def read(self, handle):
        data, length = c.c_void_p(), c.c_uint64()
        self.check(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(length)))
        return c.string_at(data, length.value)

    def array(self, handle, dtype, count):
        """A NumPy view of a buffer, valid while the buffer is held."""
        if not count:
            return np.zeros(0, dtype)
        data, length = c.c_void_p(), c.c_uint64()
        self.check(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(length)))
        return np.ctypeslib.as_array((c.c_uint8 * length.value).from_address(data.value)).view(dtype)[:count]

    def release(self, *handles):
        for handle in handles:
            if handle:
                self.lib.ma_buffer_release(handle)

    @staticmethod
    def view(handle, length, width=4):
        return View(c.sizeof(View), 1, handle, None, 0, 0, length, width, 0)

    def build(self, src, dst, weights, vertices, directed, mode, uploaded=None, read=True, timer=None):
        """Returns metal-graph's construction arrays as bytes, keyed by the
        oracle's names, or raises BuildError with metal-graph's message.
        uploaded: the caller's (src, dst, weights) buffers, neither uploaded
        again nor released. read=False releases every output unread and
        returns None. timer.step(name) wraps each step named in STEPS."""
        lib, ctx = self.lib, self.context
        step = timer.step if timer else (lambda name: contextlib.nullcontext())
        src, dst = np.asarray(src, np.uint32), np.asarray(dst, np.uint32)
        edges = len(src)
        with step("checks"):  # A0, A1: adapter checks on the host
            if vertices > LIMIT:
                raise BuildError("num_vertices exceeds 2^31-1 (v0.1 int32 id limit)")
            if edges > LIMIT:
                raise BuildError("input edge count exceeds 2^31-1 (v0.1 int32 id limit)")
            if weights is not None:
                weights = np.asarray(weights, np.float32)
                if not (np.isfinite(weights).all() and (weights >= 0).all()):
                    raise BuildError(first_failure(src, dst, weights, vertices))
        held, inputs = [], set()

        def drop(*handles):  # releases intermediates, never the caller's inputs
            for handle in handles:
                if handle in held:
                    held.remove(handle)
                if handle and handle not in inputs:
                    self.release(handle)

        def expect(status):
            if status == EINVAL:
                raise BuildError(ENDPOINT)
            self.check(status)

        try:
            if uploaded:
                source, target, values = uploaded
                inputs = {handle for handle in uploaded if handle}
            else:  # each upload is held at once, so a failed later one releases it
                source = self.upload(src)
                held.append(source)
                target = self.upload(dst)
                held.append(target)
                values = self.upload(weights) if weights is not None else None
                held.append(values)
            # 1. The stored edge list.
            if directed:
                rows, columns, stored, ids = source, target, edges, None
            else:
                with step("symmetrize"):
                    out = CooResult()
                    status = lib.ma_cpu_symmetrize_coo(ctx, c.byref(self.view(source, edges)),
                                                       c.byref(self.view(target, edges)),
                                                       c.byref(self.view(values, edges)) if values else None,
                                                       vertices, LIMIT, 4, mode, c.byref(out))
                    if status == EOVERFLOW:
                        raise BuildError(STORED)
                    expect(status)
                    held += [out.rows, out.columns, out.values, out.ids]
                    drop(source, target, values)
                    rows, columns, values, ids, stored = out.rows, out.columns, out.values, out.ids, out.entries
            # 2. Degrees of the stored rows.
            with step("histogram"):
                degrees = c.c_void_p()
                expect(lib.ma_cpu_histogram(ctx, c.byref(self.view(rows, stored)), vertices, 4, mode,
                                            c.byref(degrees)))
                held.append(degrees.value)
            # 3, 4. Stable descending degree order and its inverse.
            with step("order"):
                user_of_canon = c.c_void_p()
                self.check(lib.ma_cpu_sort_positions(ctx, c.byref(self.view(degrees.value, vertices)), 32, 1, 4,
                                                     mode, c.byref(user_of_canon)))
                held.append(user_of_canon.value)
                drop(degrees.value)
            with step("invert"):
                canon_of_user = c.c_void_p()
                self.check(lib.ma_cpu_invert_permutation(ctx, c.byref(self.view(user_of_canon.value, vertices)),
                                                         mode, c.byref(canon_of_user)))
                held.append(canon_of_user.value)
            # 5. Endpoints in canonical ids.
            with step("gather"):
                canonical = []
                for endpoints in (rows, columns):
                    out = c.c_void_p()
                    expect(lib.ma_cpu_gather(ctx, c.byref(self.view(canon_of_user.value, vertices)),
                                             c.byref(self.view(endpoints, stored)), mode, c.byref(out)))
                    held.append(out.value)
                    canonical.append(out.value)
                src_c, dst_c = canonical
                drop(rows, columns)
            # 6. OUT orientation with slot positions.
            with step("out csr"):
                options = CsrOptions(c.sizeof(CsrOptions), 1, vertices, vertices, 4, 4)
                out_csr = CsrResult()
                value_view = c.byref(self.view(values, stored)) if values else None
                self.check(lib.ma_cpu_coo_to_csr(ctx, c.byref(self.view(src_c, stored)),
                                                 c.byref(self.view(dst_c, stored)), value_view, c.byref(options),
                                                 mode, c.byref(out_csr)))
                held += [out_csr.offsets, out_csr.columns, out_csr.values, out_csr.positions]
            if values:
                with step("weight sums"):  # A2, from the OUT CSR as metal-graph checks it
                    if not sums_finite(self.array(out_csr.offsets, np.uint32, vertices + 1),
                                       self.array(out_csr.values, np.float32, stored)):
                        raise BuildError(WEIGHT_SUM)
            edge_orig = out_csr.positions
            if not directed:
                with step("edge ids"):
                    orig = c.c_void_p()
                    self.check(lib.ma_cpu_gather(ctx, c.byref(self.view(ids, stored)),
                                                 c.byref(self.view(out_csr.positions, stored)), mode, c.byref(orig)))
                    held.append(orig.value)
                    edge_orig = orig.value
            # 7. A directed graph's IN orientation; undirected IN is OUT.
            if directed:
                with step("in csr"):
                    in_csr = CsrResult()
                    options.position_width = 0
                    self.check(lib.ma_cpu_coo_to_csr(ctx, c.byref(self.view(dst_c, stored)),
                                                     c.byref(self.view(src_c, stored)), value_view, c.byref(options),
                                                     mode, c.byref(in_csr)))
                    held += [in_csr.offsets, in_csr.columns, in_csr.values]
            if not read:
                return None
            result = {
                "V": struct.pack("<Q", vertices), "E_input": struct.pack("<Q", edges),
                "stored_edges": struct.pack("<Q", stored),
                "canon_of_user": self.read(canon_of_user.value), "user_of_canon": self.read(user_of_canon.value),
                "edges_src_canon": self.read(src_c), "edges_dst_canon": self.read(dst_c),
                "edges_orig_id": self.read(ids) if ids else np.arange(stored, dtype=np.uint32).tobytes(),
                "out_row_offsets": self.read(out_csr.offsets), "out_col_indices": self.read(out_csr.columns),
                "out_edge_orig": self.read(edge_orig),
            }
            if values:
                result["out_weights"] = self.read(out_csr.values)
            if directed:
                result["in_row_offsets"] = self.read(in_csr.offsets)
                result["in_col_indices"] = self.read(in_csr.columns)
                if values:
                    result["in_weights"] = self.read(in_csr.values)
            return result
        finally:
            drop(*list(held))


def oracle(src, dst, weights, vertices, directed, threads=None):
    """metal-graph's Graph::build: (arrays by name, None) or (None, message)."""
    src, dst = np.asarray(src, np.uint32), np.asarray(dst, np.uint32)
    payload = struct.pack("<QIII", len(src), vertices, int(directed), int(weights is not None)) + \
        src.tobytes() + dst.tobytes() + (b"" if weights is None else np.asarray(weights, np.float32).tobytes())
    environment = dict(os.environ)
    if threads is not None:
        environment["MG_THREADS"] = str(threads)
    output = subprocess.run([str(ORACLE)], input=payload, capture_output=True, check=True, env=environment).stdout
    return parse(output)


def parse(output):
    """The oracle's output: (arrays by name, None) or (None, message)."""
    status, = struct.unpack_from("<I", output)
    if status:
        length, = struct.unpack_from("<I", output, 4)
        return None, output[8:8 + length].decode()
    arrays, at = {}, 4
    while at < len(output):
        length, = struct.unpack_from("<I", output, at)
        name = output[at + 4:at + 4 + length].decode()
        count, size = struct.unpack_from("<QI", output, at + 4 + length)
        at += 16 + length
        arrays[name] = output[at:at + count * size]
        at += count * size
    return arrays, None
