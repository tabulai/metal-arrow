#include "ma_msl.h"
#include "group_correlation.h"

// Each limb is an independent modulo-2^32 sum. Exactly one carry is added
// to the next limb whenever an addition wraps, regardless of interleaving.
struct MACorrSlot {
    atomic_uint count, first_inverse;
    atomic_uint sx[2], sy[2], xx[3], yy[3], xy[3];
};

inline bool ma_corr_add_word(device atomic_uint* target, uint word) {
    return word && atomic_fetch_add_explicit(target, word, memory_order_relaxed) > ~word;
}

inline void ma_corr_add_i32(device atomic_uint* sum, int value) {
    const uint hi = uint(value >> 31) + uint(ma_corr_add_word(sum, uint(value)));
    if (hi) atomic_fetch_add_explicit(sum + 1, hi, memory_order_relaxed);
}

inline void ma_corr_add_i64(device atomic_uint* sum, long value) {
    const uint hi = uint(ulong(value) >> 32);
    const uint mid = hi + uint(ma_corr_add_word(sum, uint(value)));
    // Carrying into a 0xffffffff middle ADDEND can wrap even before it is
    // added to the shared middle limb. Keep both sources of carry.
    const uint top = uint(value >> 63) + uint(mid < hi) + uint(ma_corr_add_word(sum + 1, mid));
    if (top) atomic_fetch_add_explicit(sum + 2, top, memory_order_relaxed);
}

template<typename Code>
inline void ma_corr_row(constant MAGroupCorrParams& p, device const Code* k0, device const int* k1,
                        device const int* xs, device const int* ys, device MACorrSlot* slots,
                        device atomic_uint* bad, uint row) {
    if (row >= p.rows) return;
    const uint a = uint(k0[p.key0_offset + row]), b = uint(k1[p.key1_offset + row]);
    if (a >= p.cardinality0 || b >= p.cardinality1) {
        atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    device MACorrSlot& slot = slots[a * p.cardinality1 + b];
    const int x = xs[p.x_offset + row], y = ys[p.y_offset + row];
    atomic_fetch_add_explicit(&slot.count, 1u, memory_order_relaxed);
    if (~row > atomic_load_explicit(&slot.first_inverse, memory_order_relaxed))
        atomic_fetch_max_explicit(&slot.first_inverse, ~row, memory_order_relaxed);
    ma_corr_add_i32(slot.sx, x);
    ma_corr_add_i32(slot.sy, y);
    ma_corr_add_i64(slot.xx, long(x) * x);
    ma_corr_add_i64(slot.yy, long(y) * y);
    ma_corr_add_i64(slot.xy, long(x) * y);
}

#define MA_CORR(NAME, CODE)                                                                    \
kernel void NAME(constant MAGroupCorrParams& p [[buffer(0)]], device const CODE* a [[buffer(1)]], \
                 device const int* b [[buffer(2)]], device const int* x [[buffer(3)]],          \
                 device const int* y [[buffer(4)]], device MACorrSlot* slots [[buffer(5)]],     \
                 device atomic_uint* bad [[buffer(6)]], uint row [[thread_position_in_grid]]) {  \
    ma_corr_row(p, a, b, x, y, slots, bad, row);                                                \
}
MA_CORR(ma_group_corr_w1, char)
MA_CORR(ma_group_corr_w2, short)
MA_CORR(ma_group_corr_w4, int)
