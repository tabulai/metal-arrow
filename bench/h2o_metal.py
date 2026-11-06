"""H2O.ai's default, non-null groupby queries composed from Metal Arrow's C ABI.

Inputs are resident before timing, with string IDs stored as categories. Every
query rebuilds its sort order and segments, and returns a materialized Arrow
result. The GPU route explicitly uses the native CPU for float64 segment SUM.
NumPy packs composite keys, computes final group-sized arithmetic, and builds
Q8's gather indices. All such query-specific work belongs inside the timer.
"""
import ctypes as c

import numpy as np
import pyarrow as pa

from bench.s1 import gpu_primitives as abi


class SegmentOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("op", c.c_uint32), ("value_type", c.c_uint32),
                ("min_count", c.c_uint64), ("flags", c.c_uint32),
                ("reserved0", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class Buffer:
    """Own one native handle. Exported Arrow buffers keep this owner alive."""

    def __init__(self, lib, handle, dtype, length=None):
        self.lib, self.handle, self.dtype = lib, handle, np.dtype(dtype)
        ptr, size = c.c_void_p(), c.c_uint64()
        if lib.ma_buffer_data(handle, c.byref(ptr), c.byref(size)):
            raise RuntimeError("could not access native result buffer")
        self.length = size.value // self.dtype.itemsize if length is None else length
        self.address = ptr.value
        if self.length * self.dtype.itemsize != size.value:
            raise ValueError("native result has unexpected byte size")

    def view(self, length=None):
        count = self.length if length is None else length
        if not 0 <= count <= self.length:
            raise ValueError("invalid view length")
        return abi.View(c.sizeof(abi.View), 1, self.handle, None, 0, 0, count, self.dtype.itemsize, 0)

    def numpy(self):
        # The buffer's C++ storage stays alive even after a query or session ends.
        buffer = pa.foreign_buffer(self.address, self.length * self.dtype.itemsize, base=self)
        result = np.frombuffer(buffer, dtype=self.dtype)
        result.setflags(write=False)
        return result

    def __del__(self):
        self.lib.ma_buffer_release(self.handle)


def load():
    lib = abi.load()
    v, p = c.c_void_p, c.POINTER
    for name, args in {
        'ma_cpu_gather': [v, p(abi.View), p(abi.View), c.c_int, p(v)],
        'ma_cpu_sort_positions': [v, p(abi.View), c.c_uint32, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        'ma_cpu_segment_boundaries': [v, p(abi.View), c.c_int, p(v)],
        'ma_cpu_segment_reduce': [v, p(abi.View), p(abi.View), p(SegmentOptions), c.c_int, p(abi.Result)],
    }.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = args, c.c_int
    return lib


class MetalGroupby:
    KEYS = {'q1': ('id1',), 'q2': ('id1', 'id2'), 'q3': ('id3',), 'q4': ('id4',),
            'q5': ('id6',), 'q7': ('id3',), 'q8': ('id6',),
            'q10': ('id1', 'id2', 'id3', 'id4', 'id5', 'id6')}

    def __init__(self, table, execution='gpu'):
        self.mode = {'gpu': abi.GPU, 'cpu': abi.CPU}[execution]
        self.native = abi.Native(load(), abi.METAL_STORAGE if self.mode == abi.GPU else abi.CPU_STORAGE)
        self.lib, self.ctx = self.native.lib, self.native.context
        self.columns, self.dictionaries = {}, {}
        try:
            for name in ('id1', 'id2', 'id3', 'id4', 'id5', 'id6', 'v1', 'v2', 'v3'):
                chunks = table[name]
                column = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
                if column.null_count:
                    raise ValueError('this adapter requires the standard no-NA dataset')
                if name in ('id1', 'id2', 'id3'):
                    if not pa.types.is_dictionary(column.type):
                        column = column.dictionary_encode()
                    self.dictionaries[name] = column.dictionary
                    column = column.indices
                values = column.to_numpy(zero_copy_only=True)
                if name == 'v3':
                    if values.dtype != np.float64 or not np.isfinite(values).all() or np.signbit(values).any():
                        raise ValueError('H2O v3 must consist of finite, nonnegative doubles')
                else:
                    if values.dtype.kind not in 'iu' or values.min(initial=0) < 0 or values.max(initial=0) > 2**31-1:
                        raise ValueError(f'H2O {name} must contain nonnegative int32 values')
                    values = values.astype(np.int32, copy=False)
                self.columns[name] = self.upload(values)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.native is not None:
            self.columns.clear()
            self.dictionaries.clear()
            self.native.close()
            self.native = None

    def counters(self):
        info = self.native.counters()
        return {name: getattr(info, name) for name in ('gpu_operations', 'gpu_dispatches', 'gpu_time_ns')}

    def upload(self, array):
        array = np.ascontiguousarray(array)
        out = c.c_void_p()
        self.native.check(self.lib.ma_buffer_copy_from_host(self.ctx, array.ctypes.data, array.nbytes, c.byref(out)))
        return Buffer(self.lib, out.value, array.dtype, len(array))

    def sort(self, keys, values=None):
        out = abi.SortPairsResult()
        value_view = None if values is None else c.byref(values.view())
        self.native.check(self.lib.ma_cpu_sort_pairs(self.ctx, c.byref(keys.view()), value_view,
                                                     8 * keys.dtype.itemsize, self.mode, c.byref(out)))
        return (Buffer(self.lib, out.keys, keys.dtype, out.length),
                Buffer(self.lib, out.values, np.uint64 if values is None else values.dtype, out.length))

    def boundaries(self, keys):
        out = c.c_void_p()
        self.native.check(self.lib.ma_cpu_segment_boundaries(self.ctx, c.byref(keys.view()), self.mode, c.byref(out)))
        return Buffer(self.lib, out.value, np.uint64)

    def gather(self, values, indices, count=None):
        out = c.c_void_p()
        view = indices.view(count)
        self.native.check(self.lib.ma_cpu_gather(self.ctx, c.byref(values.view()), c.byref(view),
                                                 self.mode, c.byref(out)))
        return Buffer(self.lib, out.value, values.dtype, view.length)

    def reduce(self, offsets, values, op='sum'):
        value_type = {np.dtype('int32'): 1, np.dtype('float64'): 6}[values.dtype]
        options = SegmentOptions(c.sizeof(SegmentOptions), 1, {'sum': 0, 'min': 1, 'max': 2}[op], value_type)
        mode = abi.CPU if values.dtype == np.float64 else self.mode
        out = abi.Result()
        self.native.check(self.lib.ma_cpu_segment_reduce(self.ctx, c.byref(offsets.view()), c.byref(values.view()),
                                                         c.byref(options), mode, c.byref(out)))
        result = Buffer(self.lib, out.values, np.int64 if op == 'sum' and value_type == 1 else values.dtype,
                        offsets.length - 1)
        if out.validity:
            self.lib.ma_buffer_release(out.validity)
        if out.null_count:
            raise ValueError('nonempty groups of non-null inputs must produce non-null results')
        return result.numpy()

    def packed_keys(self, names):
        """Pack injectively in the query. Use two words when a single uint64 is insufficient."""
        if len(names) == 1:
            return [self.columns[names[0]]]
        parts, part, total_bits = [], [], 0
        for name in names:
            values = self.columns[name].numpy()
            width = max(1, int(values.max(initial=0)).bit_length())
            if total_bits + width > 64:
                parts.append(part)
                part, total_bits = [], 0
            part.append((values, width))
            total_bits += width
        parts.append(part)
        if len(parts) > 2:
            raise ValueError('benchmark key tuple requires more than two uint64s')
        words = []
        for part in parts:
            dtype = np.uint32 if sum(width for _, width in part) <= 32 else np.uint64
            word = np.array(part[0][0], dtype=dtype, copy=True)
            for values, width in part[1:]:
                np.left_shift(word, width, out=word)
                np.bitwise_or(word, values.astype(dtype, copy=False), out=word)
            words.append(self.upload(word))
        return words

    def grouping(self, names):
        words = self.packed_keys(names)
        if len(words) == 1:
            sorted_keys, order = self.sort(words[0])
        else:
            # A stable second sort by the high word preserves the low-word order.
            high, low = words
            _, low_order = self.sort(low)
            sorted_high, order = self.sort(self.gather(high, low_order), low_order)
            sorted_low = self.gather(low, order)
            records = np.empty((order.length, 2), dtype=np.uint64)
            records[:, 0], records[:, 1] = sorted_high.numpy(), sorted_low.numpy()
            sorted_keys = self.upload(records.view('V16').reshape(-1))
        offsets = self.boundaries(sorted_keys)
        return order, offsets

    def result_key(self, name, values):
        indices = pa.array(values.numpy())
        if name in self.dictionaries:
            return pa.DictionaryArray.from_arrays(indices, self.dictionaries[name])
        return indices

    def top_two(self):
        # Nonnegative finite IEEE doubles order identically to their unsigned bits.
        key, values = self.columns['id6'], self.columns['v3']
        out = c.c_void_p()
        self.native.check(self.lib.ma_cpu_sort_positions(self.ctx, c.byref(values.view()), 64, 1, 4,
                                                         self.mode, c.byref(out)))
        desc = Buffer(self.lib, out.value, np.uint32, values.length)
        groups, ordered_values = self.sort(self.gather(key, desc), self.gather(values, desc))
        offsets = self.boundaries(groups).numpy()
        first = offsets[:-1]
        # Groups with a singleton contribute only their first value; keep tied rows.
        indices = self.upload(np.concatenate((first, first[np.diff(offsets) > 1] + 1)))
        return pa.table({'id6': self.gather(groups, indices).numpy(),
                         'v3': self.gather(ordered_values, indices).numpy()})

    def run(self, query):
        names = self.KEYS[query]
        if query == 'q8':
            return self.top_two()
        if query == 'q1':
            # A single aggregate can move its payload directly in the radix sort.
            keys, sorted_v1 = self.sort(self.columns['id1'], self.columns['v1'])
            offsets = self.boundaries(keys)
            groups = self.gather(keys, offsets, offsets.length - 1)
            return pa.table({'id1': self.result_key('id1', groups), 'v1': self.reduce(offsets, sorted_v1)})

        order, offsets = self.grouping(names)
        representatives = self.gather(order, offsets, offsets.length - 1)
        result = {name: self.result_key(name, self.gather(self.columns[name], representatives)) for name in names}

        def reduce_column(name, op='sum'):
            return self.reduce(offsets, self.gather(self.columns[name], order), op)

        if query == 'q7':
            result['range_v1_v2'] = reduce_column('v1', 'max') - reduce_column('v2', 'min')
        elif query == 'q10':
            result['v3'] = reduce_column('v3')
            result['count'] = np.diff(offsets.numpy()).astype(np.int64, copy=False)
        else:
            measures = {'q2': ('v1',), 'q3': ('v1', 'v3'), 'q4': ('v1', 'v2', 'v3'), 'q5': ('v1', 'v2', 'v3')}
            counts = np.diff(offsets.numpy()) if query in ('q3', 'q4') else None
            for name in measures[query]:
                total = reduce_column(name)
                result[name] = total / counts if query == 'q4' or (query == 'q3' and name == 'v3') else total
        return pa.table(result)
