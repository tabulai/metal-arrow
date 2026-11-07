#include "ma_msl.h"
#include "ma_relational_join.h"

// Imported arrays start at row zero within each chunk's logical buffers.
inline long ma_lookup_load(ma_address values, ulong row, uint width) {
    return width == 4 ? long(((device const int*)values)[row]) : ((device const long*)values)[row];
}

inline long ma_lookup_value(device const MAChunk* chunks, uint count, ulong row, uint width) {
    device const MAChunk& chunk = chunks[ma_find(chunks, count, row)];
    return ma_lookup_load(chunk.values, row - chunk.first, width);
}

// An in-range int64 key owns one slot. Any second claim is a duplicate,
// irrespective of which thread wins. A separate slot admits all int64 keys
// and distinguishes a single null key from an unmatched probe.
kernel void ma_lookup_build_dense(constant MALeftLookupParams& p [[buffer(0)]],
                                  device const MAChunk* keys [[buffer(1)]],
                                  device atomic_uint* dense [[buffer(2)]],
                                  device atomic_uint* state [[buffer(3)]],
                                  uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint flags = 0;
    if (row < p.build_rows) {
        device const MAChunk& chunk = keys[ma_find(keys, p.build_chunks, row)];
        const ulong local = row - chunk.first;
        if (chunk.validity && !ma_bit(chunk.validity, local)) {
            if (atomic_exchange_explicit(state + 1, row + 1, memory_order_relaxed))
                flags = MA_GPU_ERROR_REPEAT;
        } else {
            const long key = ma_lookup_load(chunk.values, local, p.key_width);
            if (key < 0 || ulong(key) >= p.dense_slots) flags = MA_GPU_ERROR_RANGE;
            else if (atomic_exchange_explicit(dense + key, row + 1, memory_order_relaxed))
                flags = MA_GPU_ERROR_REPEAT;
        }
    }
    const uint group_flags = simd_or(flags);
    if (lane == 0 && group_flags) atomic_fetch_or_explicit(state, group_flags, memory_order_relaxed);
}

// sort_indices has placed a possible null at the end. Adjacent equality is
// sufficient for uniqueness of the remaining signed, sorted values.
kernel void ma_lookup_check_sorted(constant MALeftLookupParams& p [[buffer(0)]],
                                   device const MAChunk* keys [[buffer(1)]],
                                   device const ulong* order [[buffer(2)]],
                                   device atomic_uint* state [[buffer(3)]], uint row [[thread_position_in_grid]]) {
    if (row > 0 && row < p.build_rows - (p.null_row_plus_one != 0) &&
        ma_lookup_value(keys, p.build_chunks, order[row], p.key_width) ==
        ma_lookup_value(keys, p.build_chunks, order[row-1], p.key_width))
        atomic_fetch_or_explicit(state, MA_GPU_ERROR_REPEAT, memory_order_relaxed);
}

inline long ma_lookup_sorted(constant MALeftLookupParams& p, device const MAChunk* build,
                             device const ulong* order, long key) {
    const uint count = uint(p.build_rows) - (p.null_row_plus_one != 0);
    uint low = 0, high = count;
    while (low < high) {
        const uint mid = low + (high - low) / 2;
        if (ma_lookup_value(build, p.build_chunks, order[mid], p.key_width) < key) low = mid + 1;
        else high = mid;
    }
    if (low < count && ma_lookup_value(build, p.build_chunks, order[low], p.key_width) == key) return long(order[low]);
    return -1;
}

inline long ma_lookup_match(constant MALeftLookupParams& p, device const MAChunk* probe,
                            device const MAChunk* build, device const uint* index, uint row) {
    device const MAChunk& chunk = probe[ma_find(probe, p.probe_chunks, row)];
    const ulong local = row - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return long(p.null_row_plus_one) - 1;
    const long key = ma_lookup_load(chunk.values, local, p.key_width);
    if (p.sorted) return ma_lookup_sorted(p, build, (device const ulong*)index, key);
    return key >= 0 && ulong(key) < p.dense_slots ? long(index[key]) - 1 : -1;
}

kernel void ma_lookup_probe(constant MALeftLookupParams& p [[buffer(0)]],
                            device const MAChunk* probe [[buffer(1)]], device const MAChunk* build [[buffer(2)]],
                            device const uint* index [[buffer(3)]], device long* positions [[buffer(4)]],
                            device atomic_uint* nulls [[buffer(5)]], uint row [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort group [[simdgroup_index_in_threadgroup]]) {
    uint missing = 0;
    if (row < p.probe_rows) {
        const long match = ma_lookup_match(p, probe, build, index, row);
        positions[row] = match;
        missing = match < 0;
    }
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_add_count(missing, partials, nulls, tid, lane, group);
}

// Probe and immediately load the matched payload. Every group of eight lanes
// owns one whole validity byte, including the partially filled last byte.
kernel void ma_lookup_gather_i64(constant MALeftLookupParams& p [[buffer(0)]],
                                device const MAChunk* probe [[buffer(1)]], device const MAChunk* build [[buffer(2)]],
                                device const uint* index [[buffer(3)]], device const MAChunk* payload [[buffer(4)]],
                                device long* values [[buffer(5)]], device uchar* validity [[buffer(6)]],
                                device atomic_uint* nulls [[buffer(7)]], uint row [[thread_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                                ushort group [[simdgroup_index_in_threadgroup]]) {
    bool valid = false;
    if (row < p.probe_rows) {
        const long pos = ma_lookup_match(p, probe, build, index, row);
        long value = 0;
        if (pos >= 0) {
            device const MAChunk& chunk = payload[ma_find(payload, p.payload_chunks, pos)];
            const ulong local = ulong(pos) - chunk.first;
            valid = !chunk.validity || ma_bit(chunk.validity, local);
            if (valid) value = ((device const long*)chunk.values)[local];
        }
        values[row] = value;
    }
    const uint votes = uint(ulong(simd_ballot(valid)));
    if ((lane % 8) == 0 && row < p.probe_rows) validity[row / 8] = uchar(votes >> lane);
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_add_count(row < p.probe_rows && !valid, partials, nulls, tid, lane, group);
}

// Each lane owns one complete output byte; bounds cover partial last bytes.
kernel void ma_lookup_validity(constant MALeftLookupParams& p [[buffer(0)]],
                               device const long* positions [[buffer(1)]], device uchar* valid [[buffer(2)]],
                               uint byte [[thread_position_in_grid]]) {
    const ulong first = ulong(byte) * 8;
    if (first >= p.probe_rows) return;
    uchar bits = 0;
    for (uint bit = 0; bit < 8 && first + bit < p.probe_rows; ++bit)
        if (positions[first + bit] >= 0) bits |= uchar(1u << bit);
    valid[byte] = bits;
}

// Selection uses one word per 32 probe rows. The subsequent exclusive scan
// establishes a stable output base without materializing a row permutation.
kernel void ma_inner_gather_count(constant MALeftLookupParams& p [[buffer(0)]],
                                  device const MAChunk* probe [[buffer(1)]],
                                  device const MAChunk* build [[buffer(2)]],
                                  device const uint* index [[buffer(3)]],
                                  device uint* words [[buffer(4)]],
                                  device ulong* counts [[buffer(5)]],
                                  uint row [[thread_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const bool matched = row < p.probe_rows && ma_lookup_match(p, probe, build, index, row) >= 0;
    const uint bits = uint(ulong(simd_ballot(matched)));
    if (lane == 0 && row < p.probe_rows) {
        words[row / 32] = bits;
        counts[row / 32] = popcount(bits);
    }
}

// Optional cache-friendly RHS layout. Fields are ordered/aligned by width on
// the host; record padding is never read. Each lane owns one complete record.
kernel void ma_inner_gather_pack(constant MAInnerGatherParams& p [[buffer(0)]],
                                 device const MAInnerGatherColumn* columns [[buffer(1)]],
                                 device uchar* packed [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.lookup.build_rows) return;
    for (uint column = 0; column < p.columns; ++column) {
        const MAInnerGatherColumn descriptor = columns[column];
        if (!descriptor.side) continue;
        device const MAChunk* chunks = (device const MAChunk*)descriptor.chunks;
        const MAChunk chunk = chunks[descriptor.count == 1 ? 0 : ma_find(chunks, descriptor.count, row)];
        const ulong local = ulong(row) - chunk.first;
        device uchar* target = packed + ulong(row) * p.packed_stride + descriptor.packed_offset;
        switch (descriptor.width) {
        case 1: *target = chunk.values[local]; break;
        case 2: *((device ushort*)target) = ((device const ushort*)chunk.values)[local]; break;
        case 4: *((device uint*)target) = ((device const uint*)chunk.values)[local]; break;
        case 8: *((device ulong*)target) = ((device const ulong*)chunk.values)[local]; break;
        }
    }
}

// Re-probe once for each selected row and immediately gather every payload.
// Integer loads/stores preserve all float bits, including NaNs and signed zero.
kernel void ma_inner_gather_payloads(constant MAInnerGatherParams& p [[buffer(0)]],
                                     device const MAChunk* probe [[buffer(1)]],
                                     device const MAChunk* build [[buffer(2)]],
                                     device const uint* index [[buffer(3)]],
                                     device const uint* words [[buffer(4)]],
                                     device const ulong* offsets [[buffer(5)]],
                                     device const MAInnerGatherColumn* columns [[buffer(6)]],
                                     uint row [[thread_position_in_grid]]) {
    if (row >= p.lookup.probe_rows) return;
    const uint mask = words[row / 32], bit = 1u << (row % 32);
    if (!(mask & bit)) return;
    const ulong target = offsets[row / 32] + popcount(mask & (bit - 1u));
    const ulong matched = ulong(ma_lookup_match(p.lookup, probe, build, index, row));
    for (uint column = 0; column < p.columns; ++column) {
        const MAInnerGatherColumn descriptor = columns[column];
        const ulong source = descriptor.side ? matched : ulong(row);
        device const uchar* values;
        ulong local = 0;
        if (descriptor.side && p.packed) {
            values = p.packed + source * p.packed_stride + descriptor.packed_offset;
        } else {
            device const MAChunk* chunks = (device const MAChunk*)descriptor.chunks;
            const MAChunk chunk = chunks[descriptor.count == 1 ? 0 : ma_find(chunks, descriptor.count, source)];
            values = chunk.values;
            local = source - chunk.first;
        }
        switch (descriptor.width) {
        case 1: descriptor.output[target] = values[local]; break;
        case 2: ((device ushort*)descriptor.output)[target] = ((device const ushort*)values)[local]; break;
        case 4: ((device uint*)descriptor.output)[target] = ((device const uint*)values)[local]; break;
        case 8: ((device ulong*)descriptor.output)[target] = ((device const ulong*)values)[local]; break;
        }
    }
}
