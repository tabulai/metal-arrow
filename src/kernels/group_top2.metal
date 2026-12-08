// Exact grouped top two, using 32-bit atomics and immutable IEEE-754 payloads.
#include "ma_msl.h"
#include "group_top2.h"

template<bool contiguous>
inline device const MAChunk& ma_top2_chunk(device const MAChunk* chunks, uint count, uint row) {
    return chunks[contiguous || count == 1 ? 0 : ma_find(chunks, count, row)];
}

// Larger ranks are better. Signed zeros tie; NaN values are filtered before
// ranking. Every admitted number, including -infinity, has a positive high word.
inline ulong ma_top2_rank(ulong bits) {
    constexpr ulong sign = 1ul << 63;
    if ((bits & ~sign) == 0) bits = 0;
    return bits & sign ? ~bits : bits ^ sign;
}

inline void ma_top2_prefix(device MAGroupTop2Slot& slot, uint high) {
    // Atomic insertion network: the lower of the incoming word and the old
    // winner enters the second comparator. Two equal maxima therefore occupy
    // both places. After warm-up most rows just read the monotonic slots.
    if (high <= atomic_load_explicit(&slot.high1, memory_order_relaxed)) return;
    if (high > atomic_load_explicit(&slot.high0, memory_order_relaxed)) {
        const uint old = atomic_fetch_max_explicit(&slot.high0, high, memory_order_relaxed);
        high = min(old, high);
    }
    if (high > atomic_load_explicit(&slot.high1, memory_order_relaxed))
        atomic_fetch_max_explicit(&slot.high1, high, memory_order_relaxed);
}

template<bool contiguous>
inline ulong ma_top2_row_rank(device const MAChunk* values, uint count, uint row_id) {
    const uint row = row_id - 1u;
    device const MAChunk& chunk = ma_top2_chunk<contiguous>(values, count, row);
    const ulong index = contiguous ? ulong(row) : ulong(row) - chunk.first;
    return ma_top2_rank(((device const ulong*)chunk.values)[index]);
}

// Install a row if its (value, -position) pair wins. Return the losing row,
// which enters the next comparator. Once displaced, a row can never return
// to the first slot. CAS only publishes an index into immutable input.
template<bool contiguous>
inline uint ma_top2_insert(device atomic_uint* slot, device const MAChunk* values, uint count,
                           uint candidate, ulong rank) {
    uint previous = atomic_load_explicit(slot, memory_order_relaxed);
    for (;;) {
        if (previous) {
            const ulong other = ma_top2_row_rank<contiguous>(values, count, previous);
            if (other > rank || (other == rank && previous < candidate)) return candidate;
        }
        if (atomic_compare_exchange_weak_explicit(slot, &previous, candidate,
                                                  memory_order_relaxed, memory_order_relaxed)) return previous;
    }
}

template<bool contiguous, bool prefix, bool track_first>
inline void ma_top2_select(constant MAGroupTop2Params& p, device const MAChunk* keys,
                           device const MAChunk* values, device MAGroupTop2Slot* slots,
                           device atomic_uint* error, device atomic_uint* first_inv,
                           uint row) {
    if (row >= p.rows) return;
    device const MAChunk& kc = ma_top2_chunk<contiguous>(keys, p.key_chunks, row);
    const ulong ki = contiguous ? ulong(row) : ulong(row) - kc.first;
    if (!contiguous && kc.validity && !ma_bit(kc.validity, ki)) return;
    const uint code = uint(((device const int*)kc.values)[ki]);
    if (code >= p.cardinality) {
        if (prefix) atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    // CRITICAL for MA_FACTORIZE_FIRST: record earliest occurrence of `code`
    // in a separate uint32[cardinality] array BEFORE dropping null/NaN order
    // values, preserving exact group rank and 16-byte MAGroupTop2Slot alignment.
    if (prefix && track_first) {
        const uint inv = ~row;
        device atomic_uint* cell = &first_inv[code];
        if (inv > atomic_load_explicit(cell, memory_order_relaxed))
            atomic_fetch_max_explicit(cell, inv, memory_order_relaxed);
    }
    device const MAChunk& vc = ma_top2_chunk<contiguous>(values, p.value_chunks, row);
    const ulong vi = contiguous ? ulong(row) : ulong(row) - vc.first;
    if (!contiguous && vc.validity && !ma_bit(vc.validity, vi)) return;
    const ulong bits = ((device const ulong*)vc.values)[vi];
    if ((bits & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) return;
    const ulong rank = ma_top2_rank(bits);
    const uint high = uint(rank >> 32);
    device MAGroupTop2Slot& slot = slots[code];
    if (prefix) {
        ma_top2_prefix(slot, high);
    } else if (high >= atomic_load_explicit(&slot.high1, memory_order_relaxed)) {
        // Ignore rows below the exact second-best high word. Full-bit
        // comparisons remain necessary for every candidate tying the cutoff.
        const uint incoming = row + 1u;
        const uint loser = ma_top2_insert<contiguous>(&slot.row0, values, p.value_chunks, incoming, rank);
        if (loser) {
            const ulong loser_rank = loser == incoming ? rank : ma_top2_row_rank<contiguous>(values, p.value_chunks, loser);
            ma_top2_insert<contiguous>(&slot.row1, values, p.value_chunks, loser, loser_rank);
        }
    }
}

#define MA_TOP2_SELECT(NAME, CONTIGUOUS, PREFIX)                                                          \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                     \
kernel void NAME(constant MAGroupTop2Params& p [[buffer(0)]], device const MAChunk* keys [[buffer(1)]],   \
                 device const MAChunk* values [[buffer(2)]], device MAGroupTop2Slot* slots [[buffer(3)]], \
                 device atomic_uint* error [[buffer(4)]], uint row [[thread_position_in_grid]]) {         \
    ma_top2_select<CONTIGUOUS, PREFIX, false>(p, keys, values, slots, error, nullptr, row);               \
}
MA_TOP2_SELECT(ma_top2_prefix_contiguous, true, true)
MA_TOP2_SELECT(ma_top2_prefix_chunked, false, true)
MA_TOP2_SELECT(ma_top2_rows_contiguous, true, false)
MA_TOP2_SELECT(ma_top2_rows_chunked, false, false)

#define MA_TOP2_PREFIX_FIRST(NAME, CONTIGUOUS)                                                            \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                     \
kernel void NAME(constant MAGroupTop2Params& p [[buffer(0)]], device const MAChunk* keys [[buffer(1)]],   \
                 device const MAChunk* values [[buffer(2)]], device MAGroupTop2Slot* slots [[buffer(3)]], \
                 device atomic_uint* error [[buffer(4)]], device atomic_uint* first_inv [[buffer(5)]],    \
                 uint row [[thread_position_in_grid]]) {                                                  \
    ma_top2_select<CONTIGUOUS, true, true>(p, keys, values, slots, error, first_inv, row);                \
}
MA_TOP2_PREFIX_FIRST(ma_top2_prefix_first_contiguous, true)
MA_TOP2_PREFIX_FIRST(ma_top2_prefix_first_chunked, false)

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_top2_tile_counts(constant MAGroupTop2Params& p [[buffer(0)]],
                                device MAGroupTop2Slot* slots [[buffer(1)]], device ulong* totals [[buffer(2)]],
                                uint code [[thread_position_in_grid]], uint tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                                ushort group [[simdgroup_index_in_threadgroup]]) {
    uint count = 0;
    if (code < p.cardinality) {
        count = uint(atomic_load_explicit(&slots[code].row0, memory_order_relaxed) != 0) +
                uint(atomic_load_explicit(&slots[code].row1, memory_order_relaxed) != 0);
    }
    threadgroup uint parts[MA_GPU_SIMD_GROUPS];
    const uint sum = simd_sum(count);
    if (lane == 0) parts[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint i = 0; i < MA_GPU_SIMD_GROUPS; ++i) total += parts[i];
        totals[tile] = total;
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_top2_emit(constant MAGroupTop2Params& p [[buffer(0)]], device MAGroupTop2Slot* slots [[buffer(1)]],
                         device const ulong* starts [[buffer(2)]], device ulong* positions [[buffer(3)]],
                         uint code [[thread_position_in_grid]], uint tile [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    uint first = 0, second = 0;
    if (code < p.cardinality) {
        first = atomic_load_explicit(&slots[code].row0, memory_order_relaxed);
        second = atomic_load_explicit(&slots[code].row1, memory_order_relaxed);
    }
    const uint count = uint(first != 0) + uint(second != 0);
    const uint inclusive = simd_prefix_inclusive_sum(count);
    threadgroup uint parts[MA_GPU_SIMD_GROUPS];
    if (lane == MA_GPU_SIMD_WIDTH - 1) parts[group] = inclusive;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (first) {
        ulong offset = starts[tile] + inclusive - count;
        for (ushort other = 0; other < group; ++other) offset += parts[other];
        positions[offset] = ulong(first - 1u);
        if (second) positions[offset + 1] = ulong(second - 1u);
    }
}
