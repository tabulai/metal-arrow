#include "ma_msl.h"
#include "ma_relational_join.h"

// Imported arrays start at row zero within each chunk's logical buffers.
static inline long ma_lookup_load(ma_address values, ulong row, uint width) {
    return width == 4 ? long(((device const int*)values)[row]) : ((device const long*)values)[row];
}

static inline long ma_lookup_value(device const MAChunk* chunks, uint count, ulong row, uint width) {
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
            if (p.match_nulls && atomic_exchange_explicit(state + 1, row + 1, memory_order_relaxed))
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

// sort_indices has placed any nulls at the end. Adjacent equality is
// sufficient for uniqueness of the remaining signed, sorted values.
kernel void ma_lookup_check_sorted(constant MALeftLookupParams& p [[buffer(0)]],
                                   device const MAChunk* keys [[buffer(1)]],
                                   device const ulong* order [[buffer(2)]],
                                   device atomic_uint* state [[buffer(3)]], uint row [[thread_position_in_grid]]) {
    if (row > 0 && row < p.build_rows - p.build_nulls &&
        ma_lookup_value(keys, p.build_chunks, order[row], p.key_width) ==
        ma_lookup_value(keys, p.build_chunks, order[row-1], p.key_width))
        atomic_fetch_or_explicit(state, MA_GPU_ERROR_REPEAT, memory_order_relaxed);
}

static inline long ma_lookup_sorted(constant MALeftLookupParams& p, device const MAChunk* build,
                                    device const ulong* order, long key) {
    const uint count = uint(p.build_rows) - p.build_nulls;
    uint low = 0, high = count;
    while (low < high) {
        const uint mid = low + (high - low) / 2;
        if (ma_lookup_value(build, p.build_chunks, order[mid], p.key_width) < key) low = mid + 1;
        else high = mid;
    }
    if (low < count && ma_lookup_value(build, p.build_chunks, order[low], p.key_width) == key) return long(order[low]);
    return -1;
}

static inline long ma_lookup_match(constant MALeftLookupParams& p, device const MAChunk* probe,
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

// Exact integer -> IEEE-754 binary64 bit conversion (Metal MSL has no double).
static inline ulong ma_u32_to_f64_bits(uint mag, ulong sign_bit) {
    if (mag == 0u) return 0ul;
    const uint lz = clz(mag);
    const ulong exp = ulong(1023u + 31u - lz);
    const ulong mant = ulong((mag << lz) & 0x7fffffffu) << 21;
    return sign_bit | (exp << 52) | mant;
}

static inline ulong ma_i32_to_f64_bits(int v) {
    if (v == 0) return 0ul;
    const ulong sign = (v < 0) ? 0x8000000000000000ul : 0ul;
    const uint mag = (v < 0) ? (0u - uint(v)) : uint(v);
    return ma_u32_to_f64_bits(mag, sign);
}

// Probe once per left row and gather 1..32 fixed-width right payload columns.
// Supports Arrow validity bitmaps (fill_mode == 0) and writable pandas sentinel
// fill (-1 for categorical codes, NaN for floats, widened exact f64 w/ NaN).
kernel void ma_lookup_gather_multi(constant MALookupGatherParams& p [[buffer(0)]],
                                   device const MAChunk* probe [[buffer(1)]],
                                   device const MAChunk* build [[buffer(2)]],
                                   device const uint* index [[buffer(3)]],
                                   device const MALookupGatherColumn* columns [[buffer(4)]],
                                   device atomic_uint* nulls [[buffer(5)]],
                                   uint row [[thread_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort group [[simdgroup_index_in_threadgroup]]) {
    const bool active = row < p.lookup.probe_rows;
    const long pos = active ? ma_lookup_match(p.lookup, probe, build, index, row) : -1L;
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    if (p.count_unmatched) {
        ma_add_count(active && pos < 0, partials, nulls + p.columns, tid, lane, group);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint col = 0; col < p.columns; ++col) {
        const MALookupGatherColumn d = columns[col];
        bool valid = false;
        if (active) {
            device const uchar* src = nullptr;
            ulong local = 0;
            if (pos >= 0) {
                device const MAChunk* chunks = (device const MAChunk*)d.chunks;
                const MAChunk chunk = chunks[d.count == 1u ? 0u : ma_find(chunks, d.count, ulong(pos))];
                local = ulong(pos) - chunk.first;
                valid = !chunk.validity || ma_bit(chunk.validity, local);
                src = chunk.values;
            }
            if (d.fill_mode == MA_LOOKUP_FILL_SINT_F64) {
                ulong bits = 0x7ff8000000000000ul;
                if (valid) {
                    int sv = 0;
                    switch (d.width) {
                    case 1: sv = int(((device const char*)src)[local]); break;
                    case 2: sv = int(((device const short*)src)[local]); break;
                    default: sv = ((device const int*)src)[local]; break;
                    }
                    bits = ma_i32_to_f64_bits(sv);
                }
                ((device ulong*)d.values)[row] = bits;
            } else if (d.fill_mode == MA_LOOKUP_FILL_UINT_F64) {
                ulong bits = 0x7ff8000000000000ul;
                if (valid) {
                    uint uv = 0u;
                    switch (d.width) {
                    case 1: uv = uint(src[local]); break;
                    case 2: uv = uint(((device const ushort*)src)[local]); break;
                    default: uv = ((device const uint*)src)[local]; break;
                    }
                    bits = ma_u32_to_f64_bits(uv, 0ul);
                }
                ((device ulong*)d.values)[row] = bits;
            } else {
                const bool m1 = (d.fill_mode == MA_LOOKUP_FILL_MINUS_ONE);
                const bool nan_fill = (d.fill_mode == MA_LOOKUP_FILL_NAN);
                switch (d.width) {
                case 1:
                    d.values[row] = valid ? src[local] : (m1 ? uchar(0xffu) : uchar(0u));
                    break;
                case 2:
                    ((device ushort*)d.values)[row] = valid ? ((device const ushort*)src)[local]
                                                            : (m1 ? ushort(0xffffu) : ushort(0u));
                    break;
                case 4:
                    ((device uint*)d.values)[row] = valid ? ((device const uint*)src)[local]
                                                          : (nan_fill ? 0x7fc00000u : (m1 ? 0xffffffffu : 0u));
                    break;
                case 8:
                    ((device ulong*)d.values)[row] = valid ? ((device const ulong*)src)[local]
                                                           : (nan_fill ? 0x7ff8000000000000ul
                                                                       : (m1 ? 0xfffffffffffffffful : 0ul));
                    break;
                }
            }
        }
        if (d.has_validity) {
            const uint votes = uint(ulong(simd_ballot(valid)));
            if ((lane % 8u) == 0u && active) d.validity[row / 8u] = uchar(votes >> lane);
            ma_add_count(active && !valid, partials, nulls + col, tid, lane, group);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (d.fill_mode == MA_LOOKUP_FILL_SINT_F64 || d.fill_mode == MA_LOOKUP_FILL_UINT_F64) {
            ma_add_count(active && !valid, partials, nulls + col, tid, lane, group);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Narrow exact integer-valued binary64 bits back to 1/2/4-byte integers when a
// writable LEFT join had zero missing entries for that column.
kernel void ma_narrow_f64_to_int(constant MANarrowParams& p [[buffer(0)]],
                                 device const ulong* src [[buffer(1)]],
                                 device uchar* dst [[buffer(2)]],
                                 uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const ulong b = src[row];
    const uint exp = uint((b >> 52) & 0x7fful);
    uint mag = 0u;
    if (exp >= 1023u) {
        const uint shift = exp - 1023u;
        const ulong sig = (1ul << 52) | (b & 0x000ffffffffffffful);
        mag = uint(sig >> (52u - shift));
    }
    const uint bits = (b >> 63) ? (0u - mag) : mag;
    switch (p.width) {
    case 1: dst[row] = uchar(bits); break;
    case 2: ((device ushort*)dst)[row] = ushort(bits); break;
    default: ((device uint*)dst)[row] = bits; break;
    }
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
                                  device uint* counts [[buffer(5)]],
                                  uint row [[thread_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const bool matched = row < p.probe_rows && ma_lookup_match(p, probe, build, index, row) >= 0;
    const uint bits = uint(ulong(simd_ballot(matched)));
    if (lane == 0 && row < p.probe_rows) {
        words[row / 32] = bits;
        counts[row / 32] = popcount(bits);
    }
}

kernel void ma_inner_gather_count_anti(constant MALeftLookupParams& p [[buffer(0)]],
                                       device const MAChunk* probe [[buffer(1)]],
                                       device const MAChunk* build [[buffer(2)]],
                                       device const uint* index [[buffer(3)]],
                                       device uint* words [[buffer(4)]],
                                       device uint* counts [[buffer(5)]],
                                       uint row [[thread_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const bool keep = row < p.probe_rows && ma_lookup_match(p, probe, build, index, row) < 0;
    const uint bits = uint(ulong(simd_ballot(keep)));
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
                                     device const uint* offsets [[buffer(5)]],
                                     device const MAInnerGatherColumn* columns [[buffer(6)]],
                                     uint row [[thread_position_in_grid]]) {
    if (row >= p.lookup.probe_rows) return;
    const uint mask = words[row / 32], bit = 1u << (row % 32);
    if (!(mask & bit)) return;
    const ulong target = ulong(offsets[row / 32] + popcount(mask & (bit - 1u)));
    ulong matched = 0ul;
    bool have_match = false;
    for (uint column = 0; column < p.columns; ++column) {
        const MAInnerGatherColumn descriptor = columns[column];
        if (descriptor.side && !have_match) {
            matched = ulong(ma_lookup_match(p.lookup, probe, build, index, row));
            have_match = true;
        }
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

kernel void ma_inner_gather_count_save(constant MALeftLookupParams& p [[buffer(0)]],
                                       device const MAChunk* probe [[buffer(1)]],
                                       device const MAChunk* build [[buffer(2)]],
                                       device const uint* index [[buffer(3)]],
                                       device uint* words [[buffer(4)]],
                                       device uint* counts [[buffer(5)]],
                                       device uint* matched_rows [[buffer(6)]],
                                       uint row [[thread_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const long match = row < p.probe_rows ? ma_lookup_match(p, probe, build, index, row) : -1L;
    const bool matched = match >= 0;
    if (matched) matched_rows[row] = uint(match);
    const uint bits = uint(ulong(simd_ballot(matched)));
    if (lane == 0 && row < p.probe_rows) {
        words[row / 32] = bits;
        counts[row / 32] = popcount(bits);
    }
}

// Gather payloads using pre-saved build row indices (avoids random >12 MiB re-probe).
kernel void ma_inner_gather_payloads_saved(constant MAInnerGatherParams& p [[buffer(0)]],
                                           device const uint* matched_rows [[buffer(1)]],
                                           device const uint* words [[buffer(2)]],
                                           device const uint* offsets [[buffer(3)]],
                                           device const MAInnerGatherColumn* columns [[buffer(4)]],
                                           uint row [[thread_position_in_grid]]) {
    if (row >= p.lookup.probe_rows) return;
    const uint mask = words[row / 32], bit = 1u << (row % 32);
    if (!(mask & bit)) return;
    const ulong target = ulong(offsets[row / 32] + popcount(mask & (bit - 1u)));
    const ulong matched = ulong(matched_rows[row]);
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

// ---- General GPU Hash-Bucket CSR Multimap Join ------------------------------

static inline uint ma_join_hash32(uint x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

static inline ulong ma_join_hash64(ulong x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdul;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ul;
    x ^= x >> 33;
    return x;
}

static inline ulong ma_join_hash_key(ulong u, uint key_width) {
    return key_width == 4u ? ulong(ma_join_hash32(uint(u))) : ma_join_hash64(u);
}

// Monotone 0 -> non-zero owner claim (row + 1). Retrying weak CAS while cur == 0u
// eliminates spurious failures, and returning `desired` on CAS success ensures
// a single atomic word owns the slot without multi-word key tearing.
static inline uint ma_join_claim_owner(device atomic_uint* word, uint desired) {
    uint cur = atomic_load_explicit(word, memory_order_relaxed);
    while (cur == 0u) {
        if (atomic_compare_exchange_weak_explicit(word, &cur, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            return desired;
        }
    }
    return cur;
}

kernel void ma_join_multimap_insert(constant MAMultimapParams& p [[buffer(0)]],
                                    device const MAChunk* build [[buffer(1)]],
                                    device atomic_uint* table [[buffer(2)]],
                                    device uint* build_slot [[buffer(3)]],
                                    device atomic_uint* max_count [[buffer(4)]],
                                    uint row [[thread_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    uint new_cnt = 0u;
    if (row < p.build_rows) {
        device const MAChunk& chunk = build[p.build_chunks == 1 ? 0 : ma_find(build, p.build_chunks, row)];
        const ulong local = ulong(row) - chunk.first;
        if (chunk.validity && !ma_bit(chunk.validity, local)) {
            if (p.match_nulls) {
                const ulong s = p.slots;
                device atomic_uint* nslot = table + s * 4ul;
                ma_join_claim_owner(nslot + 0, row + 1u);
                new_cnt = atomic_fetch_add_explicit(nslot + 3, 1u, memory_order_relaxed) + 1u;
                if (p.write_slots) build_slot[row] = uint(s);
            } else if (p.write_slots) {
                build_slot[row] = uint(p.slots + 1ul);
            }
        } else {
            const ulong u = ulong(ma_lookup_load(chunk.values, local, p.key_width));
            const uint desired = row + 1u;
            const ulong mask = p.slots - 1ul;
            ulong s = ma_join_hash_key(u, p.key_width) & mask;
            for (ulong step = 0; step < p.slots; ++step) {
                device atomic_uint* slot = table + s * 4ul;
                const uint winner = ma_join_claim_owner(slot + 0, desired);
                bool matched = (winner == desired);
                if (matched) {
                    atomic_store_explicit(slot + 1, uint(u), memory_order_relaxed);
                    atomic_store_explicit(slot + 2, p.key_width == 4u ? 0u : uint(u >> 32), memory_order_relaxed);
                } else {
                    const uint wrow = winner - 1u;
                    device const MAChunk& wchunk = build[p.build_chunks == 1 ? 0 : ma_find(build, p.build_chunks, wrow)];
                    const ulong wu = ulong(ma_lookup_load(wchunk.values, ulong(wrow) - wchunk.first, p.key_width));
                    matched = (wu == u);
                }
                if (matched) {
                    new_cnt = atomic_fetch_add_explicit(slot + 3, 1u, memory_order_relaxed) + 1u;
                    if (p.write_slots) build_slot[row] = uint(s);
                    break;
                }
                s = (s + 1ul) & mask;
            }
        }
    }
    const uint sm = simd_max(new_cnt);
    if (lane == 0u && sm > atomic_load_explicit(max_count, memory_order_relaxed)) {
        atomic_fetch_max_explicit(max_count, sm, memory_order_relaxed);
    }
}

kernel void ma_join_multimap_widen_counts(constant MAMultimapParams& p [[buffer(0)]],
                                          device const uint* table [[buffer(1)]],
                                          device uint* counts_u32 [[buffer(2)]],
                                          uint idx [[thread_position_in_grid]]) {
    if (ulong(idx) <= p.slots) {
        counts_u32[idx] = table[ulong(idx) * 4ul + 3ul];
    }
}

kernel void ma_join_multimap_scatter_csr(constant MAMultimapParams& p [[buffer(0)]],
                                         device const uint* build_slot [[buffer(1)]],
                                         device const uint* bucket_offsets [[buffer(2)]],
                                         device atomic_uint* cursors [[buffer(3)]],
                                         device uint* sorted_build_rows [[buffer(4)]],
                                         uint row [[thread_position_in_grid]]) {
    if (row >= p.build_rows) return;
    const uint s = build_slot[row];
    if (ulong(s) <= p.slots) {
        const uint pos = atomic_fetch_add_explicit(cursors + s, 1u, memory_order_relaxed);
        sorted_build_rows[bucket_offsets[s] + pos] = row;
    }
}

// Restore exact ascending build-row order inside each bucket (2 <= cnt <= 1024).
kernel void ma_join_multimap_sort_buckets(constant MAMultimapParams& p [[buffer(0)]],
                                          device const uint* table [[buffer(1)]],
                                          device const uint* bucket_offsets [[buffer(2)]],
                                          device uint* sorted_build_rows [[buffer(3)]],
                                          uint s [[thread_position_in_grid]]) {
    if (ulong(s) > p.slots) return;
    const uint cnt = table[ulong(s) * 4ul + 3ul];
    if (cnt <= 1u) return;
    device uint* arr = sorted_build_rows + bucket_offsets[s];
    if (cnt <= 16u) {
        for (uint i = 1u; i < cnt; ++i) {
            const uint v = arr[i];
            uint j = i;
            while (j > 0u && arr[j - 1u] > v) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = v;
        }
        return;
    }
    const uint gaps[8] = {701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};
    for (uint g = 0u; g < 8u; ++g) {
        const uint gap = gaps[g];
        if (gap >= cnt) continue;
        for (uint i = gap; i < cnt; ++i) {
            const uint v = arr[i];
            uint j = i;
            while (j >= gap && arr[j - gap] > v) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = v;
        }
    }
}

static inline uint ma_multimap_probe_slot(constant MAMultimapParams& p,
                                          device const MAChunk* probe,
                                          device const uint* table,
                                          uint row,
                                          thread ulong& found_slot,
                                          thread uint& found_owner) {
    device const MAChunk& chunk = probe[p.probe_chunks == 1 ? 0 : ma_find(probe, p.probe_chunks, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) {
        if (p.match_nulls) {
            found_slot = p.slots;
            found_owner = table[found_slot * 4ul];
            return table[found_slot * 4ul + 3ul];
        }
        return 0u;
    }
    const ulong u = ulong(ma_lookup_load(chunk.values, local, p.key_width));
    const ulong mask = p.slots - 1ul;
    device const uint4* table4 = (device const uint4*)table;
    ulong s = ma_join_hash_key(u, p.key_width) & mask;
    const uint u32 = uint(u);
    for (ulong step = 0; step < p.slots; ++step) {
        const uint4 sl = table4[s];
        if (sl.x == 0u) break;
        const bool eq = (p.key_width == 4u)
            ? (sl.y == u32)
            : ((ulong(sl.y) | (ulong(sl.z) << 32)) == u);
        if (eq) {
            found_slot = s;
            found_owner = sl.x;
            return sl.w;
        }
        s = (s + 1ul) & mask;
    }
    return 0u;
}

kernel void ma_join_multimap_probe_count(constant MAMultimapParams& p [[buffer(0)]],
                                         device const MAChunk* probe [[buffer(1)]],
                                         device const uint* table [[buffer(2)]],
                                         device uint* match_slot [[buffer(3)]],
                                         device uint* emit_counts [[buffer(4)]],
                                         device atomic_uint* unmatched_count [[buffer(5)]],
                                         uint row [[thread_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort group [[simdgroup_index_in_threadgroup]]) {
    uint unmatched = 0u;
    if (row < p.probe_rows) {
        ulong found_slot = 0ul;
        uint found_owner = 0u;
        const uint m = ma_multimap_probe_slot(p, probe, table, row, found_slot, found_owner);
        uint emit = 0u;
        if (p.kind == MA_JOIN_KIND_INNER) {
            emit = m;
        } else {
            emit = m ? m : 1u;
            unmatched = (m == 0u) ? 1u : 0u;
        }
        emit_counts[row] = emit;
        // For unique buckets (m == 1) when slots < 2^31, inline (owner - 1) tagged
        // with bit 31 so expand avoids a second random DRAM read of `table[slot]`.
        if (!m) {
            match_slot[row] = 0xffffffffu;
        } else if (m == 1u && p.slots < 0x80000000ul && found_owner != 0u) {
            match_slot[row] = 0x80000000u | (found_owner - 1u);
        } else {
            match_slot[row] = uint(found_slot);
        }
    }
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    if (p.kind == MA_JOIN_KIND_LEFT) {
        ma_add_count(unmatched, partials, unmatched_count, tid, lane, group);
    }
}

// SEMI / ANTI 32-bit ballot probe + native u32 word counts.
kernel void ma_join_multimap_probe_semi(constant MAMultimapParams& p [[buffer(0)]],
                                        device const MAChunk* probe [[buffer(1)]],
                                        device const uint* table [[buffer(2)]],
                                        device uint* words [[buffer(3)]],
                                        device uint* counts [[buffer(4)]],
                                        uint row [[thread_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    bool emit = false;
    if (row < p.probe_rows) {
        ulong found_slot = 0ul;
        uint found_owner = 0u;
        const uint m = ma_multimap_probe_slot(p, probe, table, row, found_slot, found_owner);
        emit = (p.kind == MA_JOIN_KIND_SEMI) ? (m != 0u) : (m == 0u);
    }
    const uint bits = uint(ulong(simd_ballot(emit)));
    if (lane == 0u && row < p.probe_rows) {
        words[row / 32u] = bits;
        counts[row / 32u] = popcount(bits);
    }
}

kernel void ma_join_multimap_semi_scatter(constant MAMultimapParams& p [[buffer(0)]],
                                          device const uint* words [[buffer(1)]],
                                          device const uint* offsets [[buffer(2)]],
                                          device long* left_out [[buffer(3)]],
                                          uint row [[thread_position_in_grid]]) {
    if (row >= p.probe_rows) return;
    const uint mask = words[row / 32u], bit = 1u << (row % 32u);
    if (!(mask & bit)) return;
    const ulong dst = ulong(offsets[row / 32u] + popcount(mask & (bit - 1u)));
    left_out[dst] = long(row);
}

static inline uint ma_bsearch_offsets_global(device const uint* out_offsets, uint low, uint high, uint target) {
    while (high - low > 1u) {
        const uint mid = low + (high - low) / 2u;
        if (out_offsets[mid] <= target) low = mid;
        else high = mid;
    }
    return low;
}

// Tile-bounded TG binary search: 2 global binary searches per 256-row tile (128x fewer).
// Static TG memory: 2,052 + 8 = 2,060 B (<= 16,384 B cap; uint32 offsets).
kernel void ma_join_multimap_expand(constant MAMultimapParams& p [[buffer(0)]],
                                    device const uint* out_offsets [[buffer(1)]],
                                    device const uint* match_slot [[buffer(2)]],
                                    device const uint* sorted_or_table [[buffer(3)]],
                                    device long* left_indices [[buffer(4)]],
                                    device long* right_indices [[buffer(5)]],
                                    device uchar* right_validity [[buffer(6)]],
                                    device const uint* bucket_offsets [[buffer(7)]],
                                    uint out_idx [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint tg_id [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const ulong tile_first = ulong(tg_id) * MA_GPU_THREADS;
    if (tile_first >= p.out_rows) return; // uniform across the entire threadgroup
    const uint tile_first_u = uint(tile_first);
    const uint tile_last_u = uint(min(tile_first + MA_GPU_THREADS, p.out_rows) - 1ul);
    threadgroup uint tile_bounds[2];
    threadgroup uint tile_off[513];
    if (tid == 0u) {
        const uint lo = ma_bsearch_offsets_global(out_offsets, 0u, uint(p.probe_rows), tile_first_u);
        tile_bounds[0] = lo;
        tile_off[0] = out_offsets[lo];
    } else if (tid == 1u) {
        tile_bounds[1] = ma_bsearch_offsets_global(out_offsets, 0u, uint(p.probe_rows), tile_last_u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lo = tile_bounds[0];
    const uint hi = tile_bounds[1];
    const uint span = hi - lo;
    if (span > 0u && span <= 512u) {
        for (uint i = tid; i <= span; i += MA_GPU_THREADS) {
            tile_off[i] = out_offsets[lo + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool valid = false;
    if (out_idx < p.out_rows) {
        uint probe_row;
        uint row_off;
        if (span == 0u) {
            probe_row = lo;
            row_off = tile_off[0];
        } else if (span <= 512u) {
            uint l = 0u, h = span + 1u;
            while (h - l > 1u) {
                const uint mid = l + (h - l) / 2u;
                if (tile_off[mid] <= out_idx) l = mid;
                else h = mid;
            }
            probe_row = lo + l;
            row_off = tile_off[l];
        } else {
            probe_row = ma_bsearch_offsets_global(out_offsets, lo, hi + 1u, out_idx);
            row_off = out_offsets[probe_row];
        }
        left_indices[out_idx] = long(probe_row);
        if (p.write_slots) {
            const uint slot = match_slot[probe_row];
            if (slot != 0xffffffffu) {
                if ((slot & 0x80000000u) != 0u) {
                    right_indices[out_idx] = long(slot & 0x7fffffffu);
                } else if (p.unique_buckets) {
                    right_indices[out_idx] = long(sorted_or_table[ulong(slot) * 4ul] - 1u);
                } else {
                    const uint base = bucket_offsets[slot];
                    const uint k = out_idx - row_off;
                    right_indices[out_idx] = long(sorted_or_table[base + k]);
                }
                valid = true;
            } else {
                right_indices[out_idx] = -1L;
            }
        }
    }
    if (p.write_validity) {
        const uint votes = uint(ulong(simd_ballot(valid)));
        if ((lane % 8u) == 0u && out_idx < p.out_rows) right_validity[out_idx / 8u] = uchar(votes >> lane);
    }
}

// ---- GPU Key Packing (<= 64-bit) & Sorted Equivalence Coding (> 64-bit) -----

// Exact IEEE-754 binary32 -> binary64 bit conversion in pure integer arithmetic
// (no hardware FTZ on subnormals, -0.0 canonicalized to +0.0).
static inline ulong ma_join_f32_to_f64_bits(uint b32) {
    const ulong sign = ulong(b32 >> 31) << 63;
    const uint exp = (b32 >> 23) & 0xffu;
    const uint mant = b32 & 0x7fffffu;
    if (exp == 0xffu) {
        return mant ? 0x7ff8000000000000ul : (sign | 0x7ff0000000000000ul);
    }
    if (exp == 0u) {
        if (mant == 0u) return 0ul;
        const uint shift = clz(mant) - 8u;
        const ulong exp64 = ulong(897u - shift);
        const ulong mant64 = ulong((mant << shift) & 0x7fffffu) << 29;
        return sign | (exp64 << 52) | mant64;
    }
    return sign | (ulong(exp + 896u) << 52) | (ulong(mant) << 29);
}

kernel void ma_join_pack_keys(constant MAJoinPackKeysParams& p [[buffer(0)]],
                              device const MAJoinKeyField* fields [[buffer(1)]],
                              device ulong* out_keys [[buffer(2)]],
                              device uchar* out_validity [[buffer(3)]],
                              device atomic_uint* null_count [[buffer(4)]],
                              uint row [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort group [[simdgroup_index_in_threadgroup]]) {
    bool row_valid = (row < p.rows);
    if (row < p.rows) {
        ulong packed = 0ul;
        for (uint k = 0; k < p.num_keys; ++k) {
            const MAJoinKeyField f = fields[k];
            if (f.transform == MA_JOIN_KEY_NULL) {
                if (!p.match_nulls || p.num_keys == 1u) {
                    row_valid = false;
                    break;
                }
                if (f.has_null_bit) packed |= (1ul << f.null_bit_offset);
                continue;
            }
            device const MAChunk* chunks = (device const MAChunk*)f.chunks;
            const MAChunk chunk = chunks[f.count == 1 ? 0 : ma_find(chunks, f.count, row)];
            const ulong local = ulong(row) - chunk.first;
            if (chunk.validity && !ma_bit(chunk.validity, local)) {
                if (p.match_nulls && f.has_null_bit) {
                    packed |= (1ul << f.null_bit_offset);
                    continue;
                }
                row_valid = false;
                break;
            }
            ulong bits = 0ul;
            if (f.transform == MA_JOIN_KEY_BOOLEAN) {
                bits = ma_bit(chunk.values, local) ? 1ul : 0ul;
            } else if (f.transform == MA_JOIN_KEY_UNSIGNED) {
                switch (f.width) {
                case 1: bits = ulong(chunk.values[local]); break;
                case 2: bits = ulong(((device const ushort*)chunk.values)[local]); break;
                case 4: bits = ulong(((device const uint*)chunk.values)[local]); break;
                case 8: bits = ((device const ulong*)chunk.values)[local]; break;
                }
            } else if (f.transform == MA_JOIN_KEY_SIGNED) {
                long sval = 0;
                switch (f.width) {
                case 1: sval = long(((device const char*)chunk.values)[local]); break;
                case 2: sval = long(((device const short*)chunk.values)[local]); break;
                case 4: sval = long(((device const int*)chunk.values)[local]); break;
                case 8: sval = ((device const long*)chunk.values)[local]; break;
                }
                bits = ulong(sval);
                if (f.value_bits < 64u) bits &= (1ul << f.value_bits) - 1ul;
            } else { // MA_JOIN_KEY_FLOAT
                if (f.width == 4u) {
                    const uint b32 = ((device const uint*)chunk.values)[local];
                    if ((b32 & 0x7fffffffu) > 0x7f800000u) {
                        if (!p.match_nulls) {
                            row_valid = false;
                            break;
                        }
                        bits = (f.value_bits == 64u) ? 0x7ff8000000000000ul : 0x7fc00000ul;
                    } else if ((b32 & 0x7fffffffu) == 0u) {
                        bits = 0ul;
                    } else {
                        bits = (f.value_bits == 64u) ? ma_join_f32_to_f64_bits(b32) : ulong(b32);
                    }
                } else {
                    const ulong b64 = ((device const ulong*)chunk.values)[local];
                    if ((b64 & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) {
                        if (!p.match_nulls) {
                            row_valid = false;
                            break;
                        }
                        bits = 0x7ff8000000000000ul;
                    } else {
                        bits = ((b64 & 0x7ffffffffffffffful) == 0ul) ? 0ul : b64;
                    }
                }
            }
            if (f.value_bits > 0u) packed |= (bits << f.bit_offset);
        }
        out_keys[row] = row_valid ? packed : 0ul;
    }
    if (p.write_validity) {
        const uint votes = uint(ulong(simd_ballot(row_valid)));
        if ((lane % 8) == 0 && row < p.rows) out_validity[row / 8] = uchar(votes >> lane);
        threadgroup uint partials[MA_GPU_SIMD_GROUPS];
        ma_add_count(row < p.rows && !row_valid, partials, null_count, tid, lane, group);
    }
}

static inline ulong ma_join_canon_float(device const uchar* values, ulong local, uint width, thread bool& is_nan) {
    if (width == 4u) {
        const uint b32 = ((device const uint*)values)[local];
        if ((b32 & 0x7fffffffu) > 0x7f800000u) {
            is_nan = true;
            return 0x7fc00000ul;
        }
        is_nan = false;
        return ((b32 & 0x7fffffffu) == 0u) ? 0ul : ulong(b32);
    }
    const ulong b64 = ((device const ulong*)values)[local];
    if ((b64 & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) {
        is_nan = true;
        return 0x7ff8000000000000ul;
    }
    is_nan = false;
    return ((b64 & 0x7ffffffffffffffful) == 0ul) ? 0ul : b64;
}

// Adjacent change detection using simd_shuffle_up (-48.4% random key reads).
// All 32 SIMD lanes stay alive across every shuffle and simd_all check.
kernel void ma_join_mark_changes(constant MAJoinEquivParams& p [[buffer(0)]],
                                 device const MAJoinKeyField* fields [[buffer(1)]],
                                 device const ulong* perm [[buffer(2)]],
                                 device ulong* starts [[buffer(3)]],
                                 device uchar* missing [[buffer(4)]],
                                 uint idx [[thread_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const bool active = idx < p.total_rows;
    const ulong r = active ? perm[idx] : 0ul;
    const ulong shuffled_r = ma_shuffle_up(r, 1);
    const ulong r_prev = (active && idx > 0u) ? (lane == 0u ? perm[idx - 1u] : shuffled_r) : 0ul;
    bool is_missing = false;
    bool changed = (idx == 0u);
    for (uint k = 0; k < p.num_keys; ++k) {
        if (simd_all(!active || (changed && (p.match_nulls || is_missing)))) break;
        const MAJoinKeyField f = fields[k];
        if (f.transform == MA_JOIN_KEY_NULL) {
            if (active && !p.match_nulls) is_missing = true;
            continue;
        }
        device const MAChunk* chunks = (device const MAChunk*)f.chunks;
        bool va = false;
        ulong w0 = 0ul, w1 = 0ul, w2 = 0ul, w3 = 0ul;
        MAChunk ca{};
        ulong la = 0ul;
        if (active) {
            ca = chunks[f.count == 1 ? 0 : ma_find(chunks, f.count, r)];
            la = r - ca.first;
            va = !ca.validity || ma_bit(ca.validity, la);
            if (va) {
                if (f.transform == MA_JOIN_KEY_BOOLEAN) {
                    w0 = ma_bit(ca.values, la) ? 1ul : 0ul;
                } else if (f.transform == MA_JOIN_KEY_FLOAT) {
                    bool nan_a = false;
                    w0 = ma_join_canon_float(ca.values, la, f.width, nan_a);
                    if (!p.match_nulls && nan_a) is_missing = true;
                } else {
                    switch (f.width) {
                    case 1: w0 = ulong(ca.values[la]); break;
                    case 2: w0 = ulong(((device const ushort*)ca.values)[la]); break;
                    case 4: w0 = ulong(((device const uint*)ca.values)[la]); break;
                    case 8: w0 = ((device const ulong*)ca.values)[la]; break;
                    case 16: {
                        device const ulong* wa = (device const ulong*)ca.values + la * 2ul;
                        w0 = wa[0]; w1 = wa[1];
                        break;
                    }
                    case 32: {
                        device const ulong* wa = (device const ulong*)ca.values + la * 4ul;
                        w0 = wa[0]; w1 = wa[1]; w2 = wa[2]; w3 = wa[3];
                        break;
                    }
                    default: break;
                    }
                }
            } else if (!p.match_nulls) {
                is_missing = true;
            }
        }
        const uint pva = simd_shuffle_up(uint(va), 1);
        const bool is_inline = (f.transform == MA_JOIN_KEY_BOOLEAN || f.transform == MA_JOIN_KEY_FLOAT ||
                                f.width == 1u || f.width == 2u || f.width == 4u || f.width == 8u ||
                                f.width == 16u || f.width == 32u);
        ulong pw0 = 0ul, pw1 = 0ul, pw2 = 0ul, pw3 = 0ul;
        if (is_inline) {
            pw0 = ma_shuffle_up(w0, 1);
            if (f.transform != MA_JOIN_KEY_BOOLEAN && f.transform != MA_JOIN_KEY_FLOAT) {
                if (f.width == 16u || f.width == 32u) pw1 = ma_shuffle_up(w1, 1);
                if (f.width == 32u) {
                    pw2 = ma_shuffle_up(w2, 1);
                    pw3 = ma_shuffle_up(w3, 1);
                }
            }
        }
        if (active && !changed) {
            if (lane > 0u && is_inline) {
                const bool vb = (pva != 0u);
                if (va != vb) {
                    changed = true;
                } else if (va) {
                    if (w0 != pw0) changed = true;
                    else if (f.transform != MA_JOIN_KEY_BOOLEAN && f.transform != MA_JOIN_KEY_FLOAT) {
                        if ((f.width == 16u || f.width == 32u) && w1 != pw1) changed = true;
                        else if (f.width == 32u && (w2 != pw2 || w3 != pw3)) changed = true;
                    }
                }
            } else {
                const MAChunk cb = chunks[f.count == 1 ? 0 : ma_find(chunks, f.count, r_prev)];
                const ulong lb = r_prev - cb.first;
                const bool vb = !cb.validity || ma_bit(cb.validity, lb);
                if (va != vb) {
                    changed = true;
                } else if (va) {
                    if (f.transform == MA_JOIN_KEY_BOOLEAN) {
                        if (w0 != (ma_bit(cb.values, lb) ? 1ul : 0ul)) changed = true;
                    } else if (f.transform == MA_JOIN_KEY_FLOAT) {
                        bool nan_b = false;
                        if (w0 != ma_join_canon_float(cb.values, lb, f.width, nan_b)) changed = true;
                    } else {
                        switch (f.width) {
                        case 1: if (w0 != ulong(cb.values[lb])) changed = true; break;
                        case 2: if (w0 != ulong(((device const ushort*)cb.values)[lb])) changed = true; break;
                        case 4: if (w0 != ulong(((device const uint*)cb.values)[lb])) changed = true; break;
                        case 8: if (w0 != ((device const ulong*)cb.values)[lb]) changed = true; break;
                        case 16: {
                            device const ulong* wb = (device const ulong*)cb.values + lb * 2ul;
                            if (w0 != wb[0] || w1 != wb[1]) changed = true;
                            break;
                        }
                        case 32: {
                            device const ulong* wb = (device const ulong*)cb.values + lb * 4ul;
                            if (w0 != wb[0] || w1 != wb[1] || w2 != wb[2] || w3 != wb[3]) changed = true;
                            break;
                        }
                        default: {
                            device const uchar* ba = ca.values + la * ulong(f.width);
                            device const uchar* bb = cb.values + lb * ulong(f.width);
                            for (uint byte = 0; byte < f.width; ++byte) {
                                if (ba[byte] != bb[byte]) { changed = true; break; }
                            }
                            break;
                        }
                        }
                    }
                }
            }
        }
    }
    if (active) {
        starts[idx] = changed ? 1ul : 0ul;
        missing[idx] = is_missing ? uchar(1) : uchar(0);
    }
}

kernel void ma_join_scatter_codes(constant MAJoinEquivParams& p [[buffer(0)]],
                                  device const ulong* perm [[buffer(1)]],
                                  device const ulong* prefix [[buffer(2)]],
                                  device const uchar* missing [[buffer(3)]],
                                  device long* left_codes [[buffer(4)]],
                                  device long* right_codes [[buffer(5)]],
                                  device atomic_uint* null_counts [[buffer(6)]],
                                  uint idx [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort group [[simdgroup_index_in_threadgroup]]) {
    uint l_miss = 0u, r_miss = 0u;
    if (idx < p.total_rows) {
        const ulong r = perm[idx];
        const bool miss = (missing[idx] != 0);
        const long code = miss ? -1L : long(prefix[idx + 1] - 1ul);
        if (r < p.left_rows) {
            left_codes[r] = code;
            l_miss = miss ? 1u : 0u;
        } else {
            right_codes[r - p.left_rows] = code;
            r_miss = miss ? 1u : 0u;
        }
    }
    threadgroup uint partials_l[MA_GPU_SIMD_GROUPS];
    threadgroup uint partials_r[MA_GPU_SIMD_GROUPS];
    ma_add_count(l_miss, partials_l, null_counts + 0, tid, lane, group);
    ma_add_count(r_miss, partials_r, null_counts + 1, tid, lane, group);
}

// ---- Unique-Lookup Compaction, Iota & General Writable Lease Gathers --------

kernel void ma_lookup_compact_count(constant MALookupCompactParams& p [[buffer(0)]],
                                    device const long* positions [[buffer(1)]],
                                    device uint* words [[buffer(2)]],
                                    device uint* counts [[buffer(3)]],
                                    uint row [[thread_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const bool keep = row < p.probe_rows && ((positions[row] >= 0) == (p.want_match != 0u));
    const uint bits = uint(ulong(simd_ballot(keep)));
    if (lane == 0 && row < p.probe_rows) {
        words[row / 32] = bits;
        counts[row / 32] = popcount(bits);
    }
}

kernel void ma_lookup_compact_scatter(constant MALookupCompactParams& p [[buffer(0)]],
                                      device const long* positions [[buffer(1)]],
                                      device const uint* words [[buffer(2)]],
                                      device const uint* offsets [[buffer(3)]],
                                      device long* left_out [[buffer(4)]],
                                      device long* right_out [[buffer(5)]],
                                      uint row [[thread_position_in_grid]]) {
    if (row >= p.probe_rows) return;
    const uint mask = words[row / 32], bit = 1u << (row % 32);
    if (!(mask & bit)) return;
    const ulong dst = ulong(offsets[row / 32] + popcount(mask & (bit - 1u)));
    left_out[dst] = long(row);
    if (p.write_right) right_out[dst] = positions[row];
}

kernel void ma_join_iota_i64(constant MALookupCompactParams& p [[buffer(0)]],
                             device long* out [[buffer(1)]],
                             uint row [[thread_position_in_grid]]) {
    if (row < p.probe_rows) out[row] = long(row);
}

kernel void ma_writable_gather_columns(constant MAWritableGatherParams& p [[buffer(0)]],
                                       device const long* left_indices [[buffer(1)]],
                                       device const long* right_indices [[buffer(2)]],
                                       device const MAInnerGatherColumn* columns [[buffer(3)]],
                                       uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const ulong l_src = p.has_left_indices ? ulong(left_indices[row]) : ulong(row);
    for (uint col = 0; col < p.columns; ++col) {
        const MAInnerGatherColumn d = columns[col];
        const ulong src = d.side ? ulong(right_indices[row]) : l_src;
        device const MAChunk* chunks = (device const MAChunk*)d.chunks;
        const MAChunk chunk = chunks[d.count == 1 ? 0 : ma_find(chunks, d.count, src)];
        const ulong local = src - chunk.first;
        switch (d.width) {
        case 1: d.output[row] = chunk.values[local]; break;
        case 2: ((device ushort*)d.output)[row] = ((device const ushort*)chunk.values)[local]; break;
        case 4: ((device uint*)d.output)[row] = ((device const uint*)chunk.values)[local]; break;
        case 8: ((device ulong*)d.output)[row] = ((device const ulong*)chunk.values)[local]; break;
        case 16: {
            device const ulong* s16 = (device const ulong*)chunk.values + local * 2ul;
            device ulong* o16 = (device ulong*)d.output + ulong(row) * 2ul;
            o16[0] = s16[0];
            o16[1] = s16[1];
            break;
        }
        }
    }
}


static inline bool ma_read_i64_bits(device const MAChunk* chunks, uint count, uint row, thread ulong& value) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    value = ((device const ulong*)chunk.values)[local];
    return true;
}

// One HyperLogLog observation: the top bits pick a register, which keeps the
// longest run of leading zeros seen in the rest. The sentinel bit bounds it.
static inline void ma_star_sketch(device atomic_uint* registers, ulong region) {
    const ulong hash = ma_join_hash64(region);
    device atomic_uint* cell = registers + uint(hash >> (64u - MA_STAR_SKETCH_BITS));
    const uint rank = uint(clz((hash << MA_STAR_SKETCH_BITS) | (1ul << (MA_STAR_SKETCH_BITS - 1u)))) + 1u;
    if (atomic_load_explicit(cell, memory_order_relaxed) < rank)
        atomic_fetch_max_explicit(cell, rank, memory_order_relaxed);
}

// Single-pass 1-hop bit-31 tagged dimension index build (requires build_rows < 2^31)
// with dim-side HLL sketch over non-null regions outside [0, MA_STAR_DENSE_SLOTS).
kernel void ma_star_build_dense(constant MAFusedStarParams& p [[buffer(0)]],
                                device const MAChunk* keys [[buffer(1)]],
                                device const MAChunk* regions [[buffer(2)]],
                                device atomic_uint* dense [[buffer(3)]],
                                device atomic_uint* state [[buffer(4)]],
                                uint row [[thread_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    uint flags = 0u;
    if (row < p.lookup.build_rows) {
        device const MAChunk& chunk = keys[p.lookup.build_chunks == 1u ? 0u : ma_find(keys, p.lookup.build_chunks, row)];
        const ulong local = ulong(row) - chunk.first;
        if (!(chunk.validity && !ma_bit(chunk.validity, local))) {
            const long key = ma_lookup_load(chunk.values, local, 8u);
            if (key < 0 || ulong(key) >= p.lookup.dense_slots) {
                flags |= MA_GPU_ERROR_RANGE;
            } else {
                ulong reg = 0ul;
                uint entry = MA_STAR_TAG_INLINE; // matched row with null region
                if (ma_read_i64_bits(regions, p.region_chunks, row, reg)) {
                    if (reg < 0x40000000ul) {
                        entry = MA_STAR_TAG_INLINE | MA_STAR_TAG_VALID | uint(reg);
                    } else {
                        entry = row + 1u; // bit 31 = 0 since build_rows < 2^31
                    }
                    if (reg >= MA_STAR_DENSE_SLOTS) {
                        flags |= MA_STAR_DIM_HAS_OUTSIDE;
                        ma_star_sketch(state + 2, reg);
                    } else {
                        flags |= MA_STAR_DIM_HAS_DENSE;
                    }
                }
                if (atomic_exchange_explicit(dense + key, entry, memory_order_relaxed))
                    flags |= MA_GPU_ERROR_REPEAT;
            }
        }
    }
    const uint group_flags = simd_or(flags);
    if (lane == 0u && group_flags) {
        if ((atomic_load_explicit(state, memory_order_relaxed) & group_flags) != group_flags)
            atomic_fetch_or_explicit(state, group_flags, memory_order_relaxed);
    }
}

// Null amounts fail the predicate. Surviving rows each contribute one row,
// one valid amount, and its signed value (modulo 2^64) to the joined region.
// When !p.lookup.sorted && p.lookup.payload_chunks != 0, `index` holds per-entry
// bit-31 tagged entries for 1-hop inline regions in [0, 2^30).
static inline bool ma_star_select(constant MAFusedStarParams& p, device const MAChunk* fact_keys,
                           device const MAChunk* amounts, device const MAChunk* dim_keys,
                           device const MAChunk* regions, device const uint* index, uint row,
                           thread ulong& amount, thread ulong& region, thread uint& region_owner) {
    if (!ma_read_i64_bits(amounts, p.amount_chunks, row, amount) ||
        as_type<long>(amount) <= as_type<long>(p.threshold_bits)) return false;
    region_owner = 0u;
    if (!p.lookup.sorted && p.lookup.payload_chunks != 0u) {
        ulong key_bits = 0ul;
        if (!ma_read_i64_bits(fact_keys, p.lookup.probe_chunks, row, key_bits)) return true;
        const long key = as_type<long>(key_bits);
        if (key < 0 || ulong(key) >= p.lookup.dense_slots) return true;
        const uint entry = index[key];
        if (entry == 0u) return true;
        if (entry & MA_STAR_TAG_INLINE) {
            if (entry & MA_STAR_TAG_VALID) {
                region = ulong(entry & MA_STAR_TAG_MASK);
                region_owner = entry; // bit 31 = 1 inline witness
            }
            return true;
        }
        if (ma_read_i64_bits(regions, p.region_chunks, entry - 1u, region))
            region_owner = entry; // bit 31 = 0 dim row + 1 fallback
        return true;
    }
    const long match = ma_lookup_match(p.lookup, fact_keys, dim_keys, index, row);
    if (match >= 0 && ma_read_i64_bits(regions, p.region_chunks, uint(match), region))
        region_owner = uint(match) + 1u;
    return true;
}

template<typename Cell>
static inline void ma_star_add(Cell cell, uint first_inv, uint rows, uint lo, uint hi) {
    if (atomic_load_explicit(&cell->first_inv, memory_order_relaxed) < first_inv)
        atomic_fetch_max_explicit(&cell->first_inv, first_inv, memory_order_relaxed);
    atomic_fetch_add_explicit(&cell->rows, rows, memory_order_relaxed);
    const uint carry = lo && atomic_fetch_add_explicit(&cell->lo, lo, memory_order_relaxed) > ~lo;
    hi += carry;
    if (hi) atomic_fetch_add_explicit(&cell->hi, hi, memory_order_relaxed);
}

// Slim 16B local slots (513 * 16 + 4 = 8,212 B <= 16,384 B cap).
kernel void ma_star_i64_dense(constant MAFusedStarParams& p [[buffer(0)]],
                              device const MAChunk* fact_keys [[buffer(1)]], device const MAChunk* amounts [[buffer(2)]],
                              device const MAChunk* dim_keys [[buffer(3)]], device const MAChunk* regions [[buffer(4)]],
                              device const uint* index [[buffer(5)]], device MAStarSlot* out [[buffer(6)]],
                              device atomic_uint* retry [[buffer(7)]], uint tid [[thread_index_in_threadgroup]],
                              uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MAStarLocalSlot local[MA_STAR_DENSE_SLOTS + 1];
    threadgroup atomic_uint tg_outside;
    if (tid == 0u) atomic_store_explicit(&tg_outside, 0u, memory_order_relaxed);
    for (uint slot = tid; slot <= MA_STAR_DENSE_SLOTS; slot += MA_GPU_THREADS) {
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
        if (owner && region >= MA_STAR_DENSE_SLOTS) {
            // This pass is discarded. Count what the hash route will have to hold.
            outside = true;
            ma_star_sketch(retry + 1, region);
            continue;
        }
        if (outside) continue; // skip local atomic work once pass is known discarded
        const uint slot = owner ? uint(region) : MA_STAR_DENSE_SLOTS;
        ma_star_add(&local[slot], ~uint(row), 1u, uint(amount), uint(amount >> 32));
    }
    if (outside) {
        atomic_store_explicit(&tg_outside, 1u, memory_order_relaxed);
        atomic_store_explicit(retry, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&tg_outside, memory_order_relaxed) ||
        atomic_load_explicit(retry, memory_order_relaxed)) return;
    for (uint slot = tid; slot <= MA_STAR_DENSE_SLOTS; slot += MA_GPU_THREADS) {
        threadgroup MAStarLocalSlot& src = local[slot];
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
        const bool tagged = (!p.lookup.sorted && p.lookup.payload_chunks != 0u);
        slot = uint(ma_join_hash64(region)) & (p.slots - 1);
        for (uint examined = 0; ; ++examined, slot = (slot + 1) & (p.slots - 1)) {
            if (examined == p.probe_limit) {
                atomic_store_explicit(retry, 1u, memory_order_relaxed);
                return;
            }
            device atomic_uint* claim = &out[slot].owner;
            uint owner = atomic_load_explicit(claim, memory_order_relaxed);
            while (!owner && !atomic_compare_exchange_weak_explicit(claim, &owner, witness,
                                                                    memory_order_relaxed, memory_order_relaxed)) {}
            if (!owner || owner == witness) break;
            if (tagged && ((owner | witness) & MA_STAR_TAG_INLINE)) continue;
            if (ulong(ma_lookup_value(regions, p.region_chunks, owner - 1u, 8u)) == region)
                break;
        }
    }
    ma_star_add(&out[slot], ~row, 1u, uint(amount), uint(amount >> 32));
}
