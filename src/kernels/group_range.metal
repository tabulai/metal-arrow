// Grouped signed int32 maximum and/or minimum over bounded integer codes.
#include "ma_msl.h"
#include "group_range.h"

constant uint ma_range_sign = 0x80000000u;
constant uint ma_range_observed = 1u, ma_range_zero_max = 2u, ma_range_zero_min = 4u;
constant ulong ma_range_mask21 = (1ull << 21) - 1ull;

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
    const bool valid_a = p.want_max && ma_range_read<contiguous>(maxima, p.max_chunks, row, a);
    const bool valid_b = p.want_min && ma_range_read<contiguous>(minima, p.min_chunks, row, b);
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

// Scan all three counts together: cardinality <= 2^20 < 2^21, so the three
// 21-bit fields (observed, null_max, null_min) never carry into each other.
kernel void ma_group_range_counts(constant MAGroupRangeParams& p [[buffer(0)]],
                                  device MAGroupRangeSlot* slots [[buffer(1)]], device ulong* counts [[buffer(2)]],
                                  uint code [[thread_position_in_grid]]) {
    if (code >= p.cardinality) return;
    device MAGroupRangeSlot& slot = slots[code];
    const uint flags = atomic_load_explicit(&slot.flags, memory_order_relaxed);
    const bool has_a = p.want_max && (atomic_load_explicit(&slot.maximum, memory_order_relaxed) != 0 || (flags & ma_range_zero_max));
    const bool has_b = p.want_min && (atomic_load_explicit(&slot.minimum, memory_order_relaxed) != 0 || (flags & ma_range_zero_min));
    const bool observed = has_a || has_b || (flags & ma_range_observed);
    const ulong null_a = ulong(observed && p.want_max && !has_a);
    const ulong null_b = ulong(observed && p.want_min && !has_b);
    counts[code] = ulong(observed) | (null_a << 21) | (null_b << 42);
}

kernel void ma_group_range_emit(constant MAGroupRangeParams& p [[buffer(0)]],
                                device MAGroupRangeSlot* slots [[buffer(1)]], device const ulong* starts [[buffer(2)]],
                                device int* keys [[buffer(3)]], device int* out_max [[buffer(4)]],
                                device int* out_min [[buffer(5)]], uint code [[thread_position_in_grid]]) {
    if (code >= p.cardinality) return;
    const ulong start = starts[code];
    const ulong delta = starts[code + 1] - start;
    if ((delta & 1ull) == 0) return;
    const uint output = uint(start & ma_range_mask21);
    keys[output] = int(code);
    device MAGroupRangeSlot& slot = slots[code];
    if (p.want_max) {
        const bool null_a = ((delta >> 21) & 1ull) != 0;
        const uint a = null_a ? ma_range_sign : atomic_load_explicit(&slot.maximum, memory_order_relaxed);
        out_max[output] = as_type<int>(a ^ ma_range_sign);
    }
    if (p.want_min) {
        const bool null_b = ((delta >> 42) & 1ull) != 0;
        const uint b = null_b ? ~ma_range_sign : atomic_load_explicit(&slot.minimum, memory_order_relaxed);
        out_min[output] = as_type<int>(~b ^ ma_range_sign);
    }
}

kernel void ma_group_range_validity(constant MAGroupRangeParams& p [[buffer(0)]], device const int* keys [[buffer(1)]],
                                    device const ulong* starts [[buffer(2)]], device uchar* valid_max [[buffer(3)]],
                                    device uchar* valid_min [[buffer(4)]], uint byte [[thread_position_in_grid]]) {
    const uint first = byte * 8u;
    if (first >= p.out_count) return;
    uint bits_max = 0, bits_min = 0;
    for (uint i = 0; i < min(p.out_count - first, 8u); ++i) {
        const uint code = uint(keys[first + i]);
        const ulong delta = starts[code + 1] - starts[code];
        if (((delta >> 21) & 1ull) == 0) bits_max |= 1u << i;
        if (((delta >> 42) & 1ull) == 0) bits_min |= 1u << i;
    }
    if (p.want_max) valid_max[byte] = uchar(bits_max);
    if (p.want_min) valid_min[byte] = uchar(bits_min);
}
