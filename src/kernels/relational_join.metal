#include "ma_msl.h"
#include "ma_relational_join.h"

// Imported arrays start at row zero within each chunk's logical buffers.
inline long ma_lookup_value(device const MAChunk* chunks, uint count, ulong row) {
    device const MAChunk& chunk = chunks[ma_find(chunks, count, row)];
    return ((device const long*)chunk.values)[row - chunk.first];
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
            if (p.nulls_equal && atomic_exchange_explicit(state + 1, row + 1, memory_order_relaxed))
                flags = MA_GPU_ERROR_REPEAT;
        } else {
            const long key = ((device const long*)chunk.values)[local];
            if (key < 0 || ulong(key) >= p.build_rows) flags = MA_GPU_ERROR_RANGE;
            else if (atomic_exchange_explicit(dense + key, row + 1, memory_order_relaxed))
                flags = MA_GPU_ERROR_REPEAT;
        }
    }
    const uint group_flags = simd_or(flags);
    if (lane == 0 && group_flags) atomic_fetch_or_explicit(state, group_flags, memory_order_relaxed);
}

// sort_indices has placed all nulls at the end. Adjacent equality is
// sufficient for uniqueness of the remaining signed, sorted values.
kernel void ma_lookup_check_sorted(constant MALeftLookupParams& p [[buffer(0)]],
                                   device const MAChunk* keys [[buffer(1)]],
                                   device const ulong* order [[buffer(2)]],
                                   device atomic_uint* state [[buffer(3)]], uint row [[thread_position_in_grid]]) {
    if (row > 0 && row < p.sorted_rows &&
        ma_lookup_value(keys, p.build_chunks, order[row]) == ma_lookup_value(keys, p.build_chunks, order[row-1]))
        atomic_fetch_or_explicit(state, MA_GPU_ERROR_REPEAT, memory_order_relaxed);
}

inline long ma_lookup_sorted(constant MALeftLookupParams& p, device const MAChunk* build,
                             device const ulong* order, long key) {
    const uint count = p.sorted_rows;
    uint low = 0, high = count;
    while (low < high) {
        const uint mid = low + (high - low) / 2;
        if (ma_lookup_value(build, p.build_chunks, order[mid]) < key) low = mid + 1;
        else high = mid;
    }
    if (low < count && ma_lookup_value(build, p.build_chunks, order[low]) == key) return long(order[low]);
    return -1;
}

// Membership has no uniqueness contract: repeated claims simply set the same
// presence bit. The dense domain is bounded by build_rows, never by key width.
kernel void ma_membership_build_dense(constant MALeftLookupParams& p [[buffer(0)]],
                                      device const MAChunk* keys [[buffer(1)]],
                                      device atomic_uint* present [[buffer(2)]],
                                      device atomic_uint* state [[buffer(3)]],
                                      uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint flags = 0;
    if (row < p.build_rows) {
        device const MAChunk& chunk = keys[ma_find(keys, p.build_chunks, row)];
        const ulong local = row - chunk.first;
        if (chunk.validity && !ma_bit(chunk.validity, local)) {
            if (p.nulls_equal) atomic_store_explicit(state + 1, 1u, memory_order_relaxed);
        } else {
            const long key = ((device const long*)chunk.values)[local];
            if (key < 0 || ulong(key) >= p.build_rows) flags = MA_GPU_ERROR_RANGE;
            else atomic_fetch_or_explicit(present + (ulong(key) / 32), 1u << (uint(key) % 32), memory_order_relaxed);
        }
    }
    const uint group_flags = simd_or(flags);
    if (lane == 0 && group_flags) atomic_fetch_or_explicit(state, group_flags, memory_order_relaxed);
}

// Run after the dense build in the same serial command encoder. A range error
// invalidates this private attempt; the host discards it and retries by sorting.
// All lanes see the same completed state, so the early return is SIMD-uniform.
kernel void ma_membership_probe_dense(constant MALeftLookupParams& p [[buffer(0)]],
                                      device const MAChunk* probe [[buffer(1)]],
                                      device const uint* present [[buffer(2)]],
                                      device const uint* state [[buffer(3)]], device uchar* result [[buffer(4)]],
                                      uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (state[0] & MA_GPU_ERROR_RANGE) return;
    bool matches = false;
    if (row < p.probe_rows) {
        device const MAChunk& chunk = probe[ma_find(probe, p.probe_chunks, row)];
        const ulong local = row - chunk.first;
        if (chunk.validity && !ma_bit(chunk.validity, local)) matches = state[1] != 0;
        else {
            const long key = ((device const long*)chunk.values)[local];
            if (key >= 0 && ulong(key) < p.build_rows)
                matches = (present[ulong(key) / 32] & (1u << (uint(key) % 32))) != 0;
        }
    }
    const uint votes = uint(ulong(simd_ballot(matches)));
    if ((lane % 8) == 0 && row < p.probe_rows) result[row / 8] = uchar(votes >> lane);
}

// One row per lane, with each group of eight lanes owning one whole output
// byte. Inactive final lanes vote false, so Arrow tail bits are always zero.
kernel void ma_membership_probe(constant MALeftLookupParams& p [[buffer(0)]],
                                device const MAChunk* probe [[buffer(1)]], device const MAChunk* build [[buffer(2)]],
                                device const uint* index [[buffer(3)]], device uchar* result [[buffer(4)]],
                                uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    bool matches = false;
    if (row < p.probe_rows) {
        device const MAChunk& chunk = probe[ma_find(probe, p.probe_chunks, row)];
        const ulong local = row - chunk.first;
        if (chunk.validity && !ma_bit(chunk.validity, local)) matches = p.null_row_plus_one != 0;
        else {
            const long key = ((device const long*)chunk.values)[local];
            if (p.sorted_rows) matches = ma_lookup_sorted(p, build, (device const ulong*)index, key) >= 0;
            else if (key >= 0 && ulong(key) < p.build_rows)
                matches = (index[ulong(key) / 32] & (1u << (uint(key) % 32))) != 0;
        }
    }
    const uint votes = uint(ulong(simd_ballot(matches)));
    if ((lane % 8) == 0 && row < p.probe_rows) result[row / 8] = uchar(votes >> lane);
}

inline long ma_lookup_match(constant MALeftLookupParams& p, device const MAChunk* probe,
                            device const MAChunk* build, device const uint* index, uint row) {
    device const MAChunk& chunk = probe[ma_find(probe, p.probe_chunks, row)];
    const ulong local = row - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return long(p.null_row_plus_one) - 1;
    const long key = ((device const long*)chunk.values)[local];
    if (p.sorted_rows) return ma_lookup_sorted(p, build, (device const ulong*)index, key);
    return key >= 0 && ulong(key) < p.build_rows ? long(index[key]) - 1 : -1;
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

// Null amounts fail the predicate. Surviving rows each contribute one row,
// one valid amount, and its signed value (modulo 2^64) to the joined region.
inline bool ma_star_select(constant MAFusedStarParams& p, device const MAChunk* fact_keys,
                           device const MAChunk* amounts, device const MAChunk* dim_keys,
                           device const MAChunk* regions, device const uint* index, uint row,
                           thread ulong& amount, thread ulong& region, thread uint& region_owner) {
    if (!ma_read_i64_bits(amounts, p.amount_chunks, row, amount) ||
        as_type<long>(amount) <= as_type<long>(p.threshold_bits)) return false;
    const long match = ma_lookup_match(p.lookup, fact_keys, dim_keys, index, row);
    region_owner = 0;
    if (match >= 0 && ma_read_i64_bits(regions, p.region_chunks, uint(match), region))
        region_owner = uint(match) + 1;
    return true;
}

template<typename Cell>
inline void ma_star_add(Cell cell, uint first_inv, uint rows, uint lo, uint hi) {
    atomic_fetch_max_explicit(&cell->first_inv, first_inv, memory_order_relaxed);
    atomic_fetch_add_explicit(&cell->rows, rows, memory_order_relaxed);
    const uint carry = lo && atomic_fetch_add_explicit(&cell->lo, lo, memory_order_relaxed) > ~lo;
    hi += carry;
    if (hi) atomic_fetch_add_explicit(&cell->hi, hi, memory_order_relaxed);
}

kernel void ma_star_i64_dense(constant MAFusedStarParams& p [[buffer(0)]],
                              device const MAChunk* fact_keys [[buffer(1)]], device const MAChunk* amounts [[buffer(2)]],
                              device const MAChunk* dim_keys [[buffer(3)]], device const MAChunk* regions [[buffer(4)]],
                              device const uint* index [[buffer(5)]], device MAStarSlot* out [[buffer(6)]],
                              device atomic_uint* retry [[buffer(7)]], uint tid [[thread_index_in_threadgroup]],
                              uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MAStarSlot local[MA_GPU_THREADS + 1];
    for (uint slot = tid; slot <= MA_GPU_THREADS; slot += MA_GPU_THREADS) {
        atomic_store_explicit(&local[slot].first_inv, 0u, memory_order_relaxed);
        atomic_store_explicit(&local[slot].rows, 0u, memory_order_relaxed);
        atomic_store_explicit(&local[slot].lo, 0u, memory_order_relaxed);
        atomic_store_explicit(&local[slot].hi, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong begin = ulong(tile) * MA_STAR_TILE;
    const ulong end = min(begin + MA_STAR_TILE, p.lookup.probe_rows);
    bool outside = false;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        ulong amount, region;
        uint owner;
        if (!ma_star_select(p, fact_keys, amounts, dim_keys, regions, index, uint(row), amount, region, owner)) continue;
        if (owner && region >= MA_GPU_THREADS) {
            outside = true;
            continue;
        }
        const uint slot = owner ? uint(region) : MA_GPU_THREADS;
        ma_star_add(&local[slot], ~uint(row), 1u, uint(amount), uint(amount >> 32));
    }
    if (outside) atomic_store_explicit(retry, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = tid; slot <= MA_GPU_THREADS; slot += MA_GPU_THREADS) {
        threadgroup MAStarSlot& src = local[slot];
        const uint first = atomic_load_explicit(&src.first_inv, memory_order_relaxed);
        if (first) ma_star_add(&out[slot], first, atomic_load_explicit(&src.rows, memory_order_relaxed),
                               atomic_load_explicit(&src.lo, memory_order_relaxed),
                               atomic_load_explicit(&src.hi, memory_order_relaxed));
    }
}

kernel void ma_star_i64_sparse(constant MAFusedStarParams& p [[buffer(0)]],
                               device const MAChunk* fact_keys [[buffer(1)]], device const MAChunk* amounts [[buffer(2)]],
                               device const MAChunk* dim_keys [[buffer(3)]], device const MAChunk* regions [[buffer(4)]],
                               device const uint* index [[buffer(5)]], device MAStarSlot* out [[buffer(6)]],
                               device atomic_uint* retry [[buffer(7)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.lookup.probe_rows || atomic_load_explicit(retry, memory_order_relaxed)) return;
    ulong amount, region;
    uint witness;
    if (!ma_star_select(p, fact_keys, amounts, dim_keys, regions, index, row, amount, region, witness)) return;
    uint slot = p.slots; // extra null slot shared by unmatched rows and null regions
    if (witness) {
        slot = ma_i64_hash_slot(region, p.slots);
        for (uint examined = 0; ; ++examined, slot = (slot + 1) & (p.slots - 1)) {
            if (examined == p.probe_limit) {
                atomic_store_explicit(retry, 1u, memory_order_relaxed);
                return;
            }
            device atomic_uint* claim = &out[slot].owner;
            uint owner = atomic_load_explicit(claim, memory_order_relaxed);
            while (!owner && !atomic_compare_exchange_weak_explicit(claim, &owner, witness,
                                                                    memory_order_relaxed, memory_order_relaxed)) {}
            if (!owner || owner == witness || ulong(ma_lookup_value(regions, p.region_chunks, owner - 1)) == region)
                break;
        }
    }
    ma_star_add(&out[slot], ~row, 1u, uint(amount), uint(amount >> 32));
}
