"""Executable S0 admission specification, not a production allocator.

The model tracks declared allocations/reservations. The physical fixture explicitly
registers three views of one real allocation; it does not intercept consumer heaps.
"""
from __future__ import annotations

import ctypes
import gc
import threading

U64_MAX = (1 << 64) - 1


def checked(value):
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= U64_MAX:
        raise OverflowError("byte count must fit uint64")
    return value


def checked_sum(*values):
    return checked(sum(checked(value) for value in values))


class BudgetExceeded(MemoryError):
    pass


class AdmissionModel:
    """Reference state machine: atomic reserve, alias accounting, commit, release."""
    def __init__(self, limit, external_headroom=0):
        self.limit = checked(limit)
        self.external_headroom = checked(external_headroom)
        self.allocations = {}
        self.reservations = {}
        self.next_token = 1
        self.peak = 0
        self.lock = threading.RLock()
        self._admit(0)

    def _total(self):
        return checked_sum(self.external_headroom, *(v["capacity"] for v in self.allocations.values()),
                           *self.reservations.values())

    def _admit(self, additional):
        proposed = checked_sum(self._total(), additional)
        if proposed > self.limit:
            raise BudgetExceeded(f"{proposed} declared bytes exceed {self.limit} budget")
        self.peak = max(self.peak, proposed)

    @staticmethod
    def _key(device, allocation):
        device, allocation = checked(device), checked(allocation)
        if allocation == 0:
            raise ValueError("stable device/allocation identities required")
        return device, allocation

    def register(self, device, allocation, capacity, allocator):
        key, capacity = self._key(device, allocation), checked(capacity)
        with self.lock:
            if key in self.allocations:
                item = self.allocations[key]
                if item["capacity"] != capacity:
                    raise ValueError("same allocation identity has conflicting capacity")
                item["aliases"].append(allocator)
            else:
                self._admit(capacity)
                self.allocations[key] = {"capacity": capacity, "aliases": [allocator]}
        return key

    def reserve(self, *, output, scratch, retained=0):
        size = checked_sum(output, scratch, retained)
        with self.lock:
            self._admit(size)
            token = self.next_token
            self.next_token += 1
            self.reservations[token] = size
            return token

    def commit(self, token, device, allocation, capacity, allocator):
        key, capacity = self._key(device, allocation), checked(capacity)
        with self.lock:
            if key in self.allocations:
                raise ValueError("commit needs a new allocation; register aliases separately")
            reserved = self.reservations[token]
            if capacity > reserved:
                raise BudgetExceeded("allocation exceeds its reservation")
            self.reservations[token] -= capacity
            self.allocations[key] = {"capacity": capacity, "aliases": [allocator]}
        return key

    def cancel(self, token):
        with self.lock:
            del self.reservations[token]

    def release(self, key, allocator):
        with self.lock:
            aliases = self.allocations[key]["aliases"]
            aliases.remove(allocator)
            if not aliases:
                del self.allocations[key]

    def snapshot(self):
        with self.lock:
            return dict(live_bytes=sum(x["capacity"] for x in self.allocations.values()),
                        reserved_bytes=sum(self.reservations.values()),
                        external_headroom=self.external_headroom, total_bytes=self._total(),
                        peak_declared_bytes=self.peak, allocations=len(self.allocations),
                        aliases=sum(len(x["aliases"]) for x in self.allocations.values()))


def _model_contract():
    model = AdmissionModel(4096, external_headroom=512)
    first = model.register(1, 10, 1024, "arrow")
    model.register(1, 10, 1024, "mlx")
    model.register(1, 10, 1024, "graph")
    assert model.snapshot()["live_bytes"] == 1024
    token = model.reserve(output=1024, scratch=1024)
    snapshot = model.snapshot()
    try:
        model.reserve(output=513, scratch=0)
    except BudgetExceeded:
        pass
    else:
        raise AssertionError("over-budget reservation admitted")
    assert model.snapshot() == snapshot
    second = model.commit(token, 1, 11, 1024, "output")
    model.cancel(token)  # Releases unused scratch after failure/completion.
    for allocator in ("arrow", "mlx", "graph"):
        model.release(first, allocator)
    model.release(second, "output")
    assert model.snapshot()["total_bytes"] == 512
    for values in ((U64_MAX, 1), (-1,), (1 << 64,)):
        try:
            checked_sum(*values)
        except OverflowError:
            continue
        raise AssertionError("unchecked 64-bit arithmetic")
    return dict(alias_charged_once=True, atomic_failure=True, unused_reservation_released=True,
                overflow_checked=True, final=model.snapshot(),
                scope="executable protocol model; no production allocation interception")


def _physical_contract():
    import numpy as np
    import pyarrow as pa
    import mlx.core as mx
    from .mlx_probe import Producer, native
    bridge = native()
    mx.clear_cache()
    baseline = bridge.counters()["live_view_owners"]
    arrow_before, mlx_before = pa.total_allocated_bytes(), mx.get_active_memory()
    buffer = bridge.Buffer(4096)
    values = np.ctypeslib.as_array((ctypes.c_int32 * 1024).from_address(buffer.cpu_address))
    values[:] = np.arange(1024)
    view = bridge.BufferView(buffer, 32, 128, 4)
    copy = view.clone()
    assert view.descriptor_info()["owner_refs"] == 2
    info = view.descriptor_info()
    model = AdmissionModel(8192, external_headroom=1024)
    key = model.register(info["device_id"], info["allocation_id"], info["capacity"], "native")
    arrow = pa.Array.from_buffers(pa.int32(), 32, [
        None, pa.foreign_buffer(view.cpu_address, view.byte_length, base=view)])
    model.register(info["device_id"], info["allocation_id"], info["capacity"], "arrow")
    tensor = mx.from_dlpack(Producer(buffer, 0, 32, 32, [32]), copy=False)
    model.register(info["device_id"], info["allocation_id"], info["capacity"], "mlx")
    assert model.snapshot()["live_bytes"] == 4096 and model.snapshot()["aliases"] == 3
    observed = dict(arrow_pool_delta_bytes=pa.total_allocated_bytes()-arrow_before,
                    mlx_active_delta_bytes=mx.get_active_memory()-mlx_before)
    del values, buffer, view
    gc.collect()
    assert arrow.to_pylist() == list(range(8, 40))
    assert np.asarray(tensor).tolist() == list(range(8, 40))
    assert copy.descriptor_info()["owner_refs"] == 2
    del arrow
    gc.collect()
    assert copy.descriptor_info()["owner_refs"] == 1
    model.release(key, "arrow")
    del copy, tensor
    model.release(key, "native")
    model.release(key, "mlx")
    mx.clear_cache()
    gc.collect()
    assert bridge.counters()["live_view_owners"] == baseline
    assert model.snapshot()["live_bytes"] == 0
    return dict(registered_unique_bytes=4096, aliased_views=3, native_descriptor=info,
                counters_observed=observed, native_owner_survived_producer=True,
                owner_release_exact=True, final=model.snapshot(),
                accounting_scope="controlled allocations only; external graph/Arrow/MLX heaps not intercepted",
                policy="unregistered allocations require conservative declared headroom; counters are not complete")


def contracts():
    output = []
    for name, fn in (("memory_reservation_protocol", _model_contract),
                     ("memory_real_shared_allocation_aliases", _physical_contract)):
        try:
            output.append(dict(name=name, status="pass", details=fn()))
        except ImportError as exc:
            output.append(dict(name=name, status="unavailable", details={"error": str(exc)}))
        except Exception as exc:
            output.append(dict(name=name, status="fail", details={"error": f"{type(exc).__name__}: {exc}"}))
    return output
