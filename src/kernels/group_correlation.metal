#include "ma_msl.h"
#include "group_correlation.h"

// 64-byte aligned slot (padded from 60 B so slots never straddle 128 B cache
// lines on Apple Silicon). Each limb is an independent modulo-2^32 sum.
struct MACorrSlot {
    atomic_uint count, first_inverse;
    atomic_uint sx[2], sy[2], xx[3], yy[3], xy[3];
    uint pad;
};

// Plain non-atomic mirror used by the replica merge kernel (1 thread per key).
struct MACorrPlainSlot {
    uint count, first_inverse;
    uint sx[2], sy[2], xx[3], yy[3], xy[3];
    uint pad;
};

// Unpadded 60 B threadgroup slot (240 * 60 = 14,400 B <= 16,384 B cap).
struct MALocalCorrSlot {
    atomic_uint count, first_inverse;
    atomic_uint sx[2], sy[2], xx[3], yy[3], xy[3];
};

#define MA_CORR_OPS(SPACE)                                                                           \
inline bool ma_corr_add_word(SPACE atomic_uint* target, uint word) {                                 \
    return word && atomic_fetch_add_explicit(target, word, memory_order_relaxed) > ~word;            \
}                                                                                                    \
inline void ma_corr_add_i32(SPACE atomic_uint* sum, int value) {                                     \
    const uint hi = uint(value >> 31) + uint(ma_corr_add_word(sum, uint(value)));                    \
    if (hi) atomic_fetch_add_explicit(sum + 1, hi, memory_order_relaxed);                            \
}                                                                                                    \
inline void ma_corr_add_u64(SPACE atomic_uint* sum, ulong value) {                                   \
    const uint hi = uint(value >> 32);                                                               \
    const uint mid = hi + uint(ma_corr_add_word(sum, uint(value)));                                  \
    const uint top = uint(mid < hi) + uint(ma_corr_add_word(sum + 1, mid));                          \
    if (top) atomic_fetch_add_explicit(sum + 2, top, memory_order_relaxed);                          \
}                                                                                                    \
inline void ma_corr_add_i64(SPACE atomic_uint* sum, long value) {                                    \
    const uint hi = uint(ulong(value) >> 32);                                                        \
    const uint mid = hi + uint(ma_corr_add_word(sum, uint(value)));                                  \
    const uint top = uint(value >> 63) + uint(mid < hi) + uint(ma_corr_add_word(sum + 1, mid));      \
    if (top) atomic_fetch_add_explicit(sum + 2, top, memory_order_relaxed);                          \
}
MA_CORR_OPS(device)
MA_CORR_OPS(threadgroup)

inline void ma_corr_merge_64(device atomic_uint* dst, uint w0, uint w1) {
    const uint m1 = w1 + uint(ma_corr_add_word(dst, w0));
    if (m1) atomic_fetch_add_explicit(dst + 1, m1, memory_order_relaxed);
}

inline void ma_corr_merge_96(device atomic_uint* dst, uint w0, uint w1, uint w2) {
    const uint c0 = uint(ma_corr_add_word(dst, w0));
    const uint m1 = w1 + c0;
    const uint c1 = uint(m1 < w1) + uint(ma_corr_add_word(dst + 1, m1));
    const uint m2 = w2 + c1;
    if (m2) atomic_fetch_add_explicit(dst + 2, m2, memory_order_relaxed);
}

template<typename Code>
inline void ma_corr_row(constant MAGroupCorrParams& p, device const Code* k0, device const int* k1,
                        device const int* xs, device const int* ys, device atomic_uint* raw_slots,
                        device atomic_uint* bad, uint row, uint tgid) {
    if (row >= p.rows) return;
    const uint a = uint(k0[p.key0_offset + row]), b = uint(k1[p.key1_offset + row]);
    if (a >= p.cardinality0 || b >= p.cardinality1) {
        atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    const uint rep = p.replicas > 1u ? (tgid % p.replicas) : 0u;
    // Normal path uses slot_words == 16 (64 B cache-line-aligned slots);
    // tight-budget fallback uses slot_words == 15 (60 B compact layout).
    device atomic_uint* base =
        raw_slots + (ulong(rep) * ulong(p.domain) + (a * p.cardinality1 + b)) * ulong(p.slot_words);
    const int x = xs[p.x_offset + row], y = ys[p.y_offset + row];
    atomic_fetch_add_explicit(base + 0u, 1u, memory_order_relaxed);
    if (~row > atomic_load_explicit(base + 1u, memory_order_relaxed))
        atomic_fetch_max_explicit(base + 1u, ~row, memory_order_relaxed);
    ma_corr_add_i32(base + 2u, x);
    ma_corr_add_i32(base + 4u, y);
    ma_corr_add_u64(base + 6u, ulong(long(x) * long(x)));
    ma_corr_add_u64(base + 9u, ulong(long(y) * long(y)));
    ma_corr_add_i64(base + 12u, long(x) * long(y));
}

template<typename Code>
inline void ma_corr_tg_impl(constant MAGroupCorrParams& p, device const Code* k0, device const int* k1,
                            device const int* xs, device const int* ys, device MACorrSlot* slots,
                            device atomic_uint* bad, threadgroup MALocalCorrSlot* local,
                            uint tgid, uint tid) {
    if (tid < p.domain) {
        threadgroup MALocalCorrSlot& s = local[tid];
        atomic_store_explicit(&s.count, 0u, memory_order_relaxed);
        atomic_store_explicit(&s.first_inverse, 0u, memory_order_relaxed);
        atomic_store_explicit(&s.sx[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.sx[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.sy[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.sy[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.xx[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.xx[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.xx[2], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.yy[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.yy[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.yy[2], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.xy[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.xy[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&s.xy[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong stride = ulong(p.grid_groups) * MA_GPU_THREADS;
    bool bad_key = false;
    for (ulong row = ulong(tgid) * MA_GPU_THREADS + tid; row < p.rows; row += stride) {
        const uint a = uint(k0[p.key0_offset + row]), b = uint(k1[p.key1_offset + row]);
        if (a >= p.cardinality0 || b >= p.cardinality1) {
            bad_key = true;
            continue;
        }
        threadgroup MALocalCorrSlot& s = local[a * p.cardinality1 + b];
        const int x = xs[p.x_offset + row], y = ys[p.y_offset + row];
        atomic_fetch_add_explicit(&s.count, 1u, memory_order_relaxed);
        const uint inv = ~uint(row);
        if (inv > atomic_load_explicit(&s.first_inverse, memory_order_relaxed))
            atomic_fetch_max_explicit(&s.first_inverse, inv, memory_order_relaxed);
        ma_corr_add_i32(s.sx, x);
        ma_corr_add_i32(s.sy, y);
        ma_corr_add_u64(s.xx, ulong(long(x) * long(x)));
        ma_corr_add_u64(s.yy, ulong(long(y) * long(y)));
        ma_corr_add_i64(s.xy, long(x) * long(y));
    }
    if (bad_key) atomic_store_explicit(bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.domain) {
        threadgroup MALocalCorrSlot& s = local[tid];
        const uint c = atomic_load_explicit(&s.count, memory_order_relaxed);
        if (c) {
            device MACorrSlot& dst = slots[tid];
            atomic_fetch_add_explicit(&dst.count, c, memory_order_relaxed);
            const uint f = atomic_load_explicit(&s.first_inverse, memory_order_relaxed);
            if (f > atomic_load_explicit(&dst.first_inverse, memory_order_relaxed))
                atomic_fetch_max_explicit(&dst.first_inverse, f, memory_order_relaxed);
            ma_corr_merge_64(dst.sx, atomic_load_explicit(&s.sx[0], memory_order_relaxed),
                             atomic_load_explicit(&s.sx[1], memory_order_relaxed));
            ma_corr_merge_64(dst.sy, atomic_load_explicit(&s.sy[0], memory_order_relaxed),
                             atomic_load_explicit(&s.sy[1], memory_order_relaxed));
            ma_corr_merge_96(dst.xx, atomic_load_explicit(&s.xx[0], memory_order_relaxed),
                             atomic_load_explicit(&s.xx[1], memory_order_relaxed),
                             atomic_load_explicit(&s.xx[2], memory_order_relaxed));
            ma_corr_merge_96(dst.yy, atomic_load_explicit(&s.yy[0], memory_order_relaxed),
                             atomic_load_explicit(&s.yy[1], memory_order_relaxed),
                             atomic_load_explicit(&s.yy[2], memory_order_relaxed));
            ma_corr_merge_96(dst.xy, atomic_load_explicit(&s.xy[0], memory_order_relaxed),
                             atomic_load_explicit(&s.xy[1], memory_order_relaxed),
                             atomic_load_explicit(&s.xy[2], memory_order_relaxed));
        }
    }
}

#define MA_CORR(NAME, TG_NAME, CODE)                                                                   \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                  \
kernel void NAME(constant MAGroupCorrParams& p [[buffer(0)]], device const CODE* a [[buffer(1)]],      \
                 device const int* b [[buffer(2)]], device const int* x [[buffer(3)]],                 \
                 device const int* y [[buffer(4)]], device atomic_uint* slots [[buffer(5)]],           \
                 device atomic_uint* bad [[buffer(6)]],                                                \
                 uint row [[thread_position_in_grid]], uint tgid [[threadgroup_position_in_grid]]) {   \
    ma_corr_row(p, a, b, x, y, slots, bad, row, tgid);                                                 \
}                                                                                                      \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                  \
kernel void TG_NAME(constant MAGroupCorrParams& p [[buffer(0)]], device const CODE* a [[buffer(1)]],   \
                    device const int* b [[buffer(2)]], device const int* x [[buffer(3)]],              \
                    device const int* y [[buffer(4)]], device MACorrSlot* slots [[buffer(5)]],         \
                    device atomic_uint* bad [[buffer(6)]],                                             \
                    uint tgid [[threadgroup_position_in_grid]],                                        \
                    uint tid [[thread_index_in_threadgroup]]) {                                        \
    threadgroup MALocalCorrSlot local[MA_GROUP_CORR_TG_MAX_SLOTS];                                     \
    ma_corr_tg_impl(p, a, b, x, y, slots, bad, local, tgid, tid);                                      \
}
MA_CORR(ma_group_corr_w1, ma_group_corr_tg_w1, char)
MA_CORR(ma_group_corr_w2, ma_group_corr_tg_w2, short)
MA_CORR(ma_group_corr_w4, ma_group_corr_tg_w4, int)

inline void ma_plain_add_96(thread ulong& lo, thread uint& hi, uint w0, uint w1, uint w2) {
    const ulong add_lo = (ulong(w1) << 32) | ulong(w0);
    const ulong next_lo = lo + add_lo;
    hi += w2 + uint(next_lo < lo);
    lo = next_lo;
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_corr_merge(constant MAGroupCorrParams& p [[buffer(0)]],
                                device MACorrPlainSlot* slots [[buffer(1)]],
                                uint key [[thread_position_in_grid]]) {
    if (key >= p.domain) return;
    MACorrPlainSlot acc = slots[key];
    ulong sx = (ulong(acc.sx[1]) << 32) | ulong(acc.sx[0]);
    ulong sy = (ulong(acc.sy[1]) << 32) | ulong(acc.sy[0]);
    ulong xx_lo = (ulong(acc.xx[1]) << 32) | ulong(acc.xx[0]); uint xx_hi = acc.xx[2];
    ulong yy_lo = (ulong(acc.yy[1]) << 32) | ulong(acc.yy[0]); uint yy_hi = acc.yy[2];
    ulong xy_lo = (ulong(acc.xy[1]) << 32) | ulong(acc.xy[0]); uint xy_hi = acc.xy[2];
    for (uint r = 1u; r < p.replicas; ++r) {
        const MACorrPlainSlot s = slots[ulong(r) * ulong(p.domain) + key];
        if (!s.count) continue;
        acc.count += s.count;
        if (s.first_inverse > acc.first_inverse) acc.first_inverse = s.first_inverse;
        sx += (ulong(s.sx[1]) << 32) | ulong(s.sx[0]);
        sy += (ulong(s.sy[1]) << 32) | ulong(s.sy[0]);
        ma_plain_add_96(xx_lo, xx_hi, s.xx[0], s.xx[1], s.xx[2]);
        ma_plain_add_96(yy_lo, yy_hi, s.yy[0], s.yy[1], s.yy[2]);
        ma_plain_add_96(xy_lo, xy_hi, s.xy[0], s.xy[1], s.xy[2]);
    }
    acc.sx[0] = uint(sx); acc.sx[1] = uint(sx >> 32);
    acc.sy[0] = uint(sy); acc.sy[1] = uint(sy >> 32);
    acc.xx[0] = uint(xx_lo); acc.xx[1] = uint(xx_lo >> 32); acc.xx[2] = xx_hi;
    acc.yy[0] = uint(yy_lo); acc.yy[1] = uint(yy_lo >> 32); acc.yy[2] = yy_hi;
    acc.xy[0] = uint(xy_lo); acc.xy[1] = uint(xy_lo >> 32); acc.xy[2] = xy_hi;
    slots[key] = acc;
}
