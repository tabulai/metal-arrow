// Fused group maximum-minus-minimum over independent signed int32 columns.
#include "ma_msl.h"
#include "group_range.h"

constant uint ma_range_sign = 0x80000000u;
constant uint ma_range_observed = 1u, ma_range_zero_max = 2u, ma_range_zero_min = 4u;

template<bool contiguous>
inline bool ma_range_read(device const MAChunk* chunks, uint count, uint row, thread int& value) {
    device const MAChunk& chunk = chunks[contiguous || count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong index = contiguous ? ulong(row) : ulong(row) - chunk.first;
    if (!contiguous && chunk.validity && !ma_bit(chunk.validity, index)) return false;
    value = ((device const int*)chunk.values)[index];
    return true;
}

inline void ma_range_raise(device atomic_uint* cell, uint rank) {
    // A stale load can cause an extra atomic maximum but can never suppress
    // an improvement: published ranks only increase.
    if (rank > atomic_load_explicit(cell, memory_order_relaxed))
        atomic_fetch_max_explicit(cell, rank, memory_order_relaxed);
}

template<bool contiguous>
inline void ma_range_update(constant MAGroupRangeParams& p, device const MAChunk* keys,
                            device const MAChunk* maxima, device const MAChunk* minima,
                            device MAGroupRangeSlot* slots, device atomic_uint* error, uint row) {
    if (row >= p.rows) return;
    int code = 0, a = 0, b = 0;
    if (!ma_range_read<contiguous>(keys, p.key_chunks, row, code)) return;
    if (uint(code) >= p.cardinality) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    device MAGroupRangeSlot& slot = slots[code];
    const bool valid_a = ma_range_read<contiguous>(maxima, p.max_chunks, row, a);
    const bool valid_b = ma_range_read<contiguous>(minima, p.min_chunks, row, b);
    uint flags = !valid_a && !valid_b ? ma_range_observed : 0u;
    if (valid_a) {
        const uint rank = as_type<uint>(a) ^ ma_range_sign;
        if (rank) ma_range_raise(&slot.maximum, rank);
        else flags |= ma_range_zero_max;
    }
    if (valid_b) {
        const uint rank = ~(as_type<uint>(b) ^ ma_range_sign);
        if (rank) ma_range_raise(&slot.minimum, rank);
        else flags |= ma_range_zero_min;
    }
    // Nonzero ranks imply both presence and validity, so ordinary values
    // require no separate flag updates. Boundary values need disambiguation.
    if (flags && (atomic_load_explicit(&slot.flags, memory_order_relaxed) & flags) != flags)
        atomic_fetch_or_explicit(&slot.flags, flags, memory_order_relaxed);
}

#define MA_RANGE_UPDATE(NAME, CONTIGUOUS)                                                                  \
kernel void NAME(constant MAGroupRangeParams& p [[buffer(0)]], device const MAChunk* keys [[buffer(1)]],     \
                 device const MAChunk* maxima [[buffer(2)]], device const MAChunk* minima [[buffer(3)]],    \
                 device MAGroupRangeSlot* slots [[buffer(4)]], device atomic_uint* error [[buffer(5)]],    \
                 uint row [[thread_position_in_grid]]) {                                                   \
    ma_range_update<CONTIGUOUS>(p, keys, maxima, minima, slots, error, row);                                \
}
MA_RANGE_UPDATE(ma_group_range_contiguous, true)
MA_RANGE_UPDATE(ma_group_range_chunked, false)

// Scan both counts together: cardinality <= 2^20, so observed counts in the
// low limb never carry into null counts in the high limb.
kernel void ma_group_range_counts(constant MAGroupRangeParams& p [[buffer(0)]],
                                  device MAGroupRangeSlot* slots [[buffer(1)]], device ulong* counts [[buffer(2)]],
                                  uint code [[thread_position_in_grid]]) {
    if (code >= p.cardinality) return;
    device MAGroupRangeSlot& slot = slots[code];
    const uint flags = atomic_load_explicit(&slot.flags, memory_order_relaxed);
    const bool has_a = atomic_load_explicit(&slot.maximum, memory_order_relaxed) != 0 || (flags & ma_range_zero_max);
    const bool has_b = atomic_load_explicit(&slot.minimum, memory_order_relaxed) != 0 || (flags & ma_range_zero_min);
    const bool observed = has_a || has_b || (flags & ma_range_observed);
    counts[code] = ulong(observed) | (ulong(observed && !(has_a && has_b)) << 32);
}

kernel void ma_group_range_emit(constant MAGroupRangeParams& p [[buffer(0)]],
                                device MAGroupRangeSlot* slots [[buffer(1)]], device const ulong* starts [[buffer(2)]],
                                device int* keys [[buffer(3)]], device long* diffs [[buffer(4)]],
                                uint code [[thread_position_in_grid]]) {
    if (code >= p.cardinality) return;
    const ulong start = starts[code];
    const ulong counts = starts[code + 1] - start;
    if (!counts) return;
    const uint output = uint(start);
    keys[output] = int(code);
    long diff = 0;
    if (counts == 1) {
        device MAGroupRangeSlot& slot = slots[code];
        const uint a = atomic_load_explicit(&slot.maximum, memory_order_relaxed);
        const uint b = atomic_load_explicit(&slot.minimum, memory_order_relaxed);
        diff = long(as_type<int>(a ^ ma_range_sign)) - long(as_type<int>(~b ^ ma_range_sign));
    }
    diffs[output] = diff;
}

kernel void ma_group_range_validity(constant MAGroupRangeParams& p [[buffer(0)]], device const int* keys [[buffer(1)]],
                                    device const ulong* starts [[buffer(2)]], device uchar* validity [[buffer(3)]],
                                    uint byte [[thread_position_in_grid]]) {
    const uint first = byte * 8u;
    if (first >= p.out_count) return;
    uint bits = 0;
    for (uint i = 0; i < min(p.out_count - first, 8u); ++i) {
        const uint code = uint(keys[first + i]);
        if (starts[code + 1] - starts[code] == 1) bits |= 1u << i;
    }
    validity[byte] = uchar(bits);
}
