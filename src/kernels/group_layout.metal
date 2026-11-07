#include "ma_msl.h"
#include "group_layout.h"

struct MALayoutSlot { atomic_uint first_inverse; uint start; };

kernel void ma_group_layout_pack(constant MAGroupLayoutParams& p [[buffer(0)]],
                                 device const uint* key0 [[buffer(1)]], device const uint* key1 [[buffer(2)]],
                                 device uint* packed [[buffer(3)]], device MALayoutSlot* slots [[buffer(4)]],
                                 device atomic_uint* invalid [[buffer(5)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint a = key0[p.key0_offset + row], b = key1[p.key1_offset + row];
    if (a >= p.cardinality0 || b >= p.cardinality1) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    const uint key = a * p.cardinality1 + b;
    packed[row] = key;
    // An unobserved slot is zero. All valid row IDs have a nonzero inverse.
    device atomic_uint* first = &slots[key].first_inverse;
    const uint inverse = ~row;
    if (inverse > atomic_load_explicit(first, memory_order_relaxed))
        atomic_fetch_max_explicit(first, inverse, memory_order_relaxed);
}

kernel void ma_group_layout_starts(constant MAGroupLayoutParams& p [[buffer(0)]],
                                   device const uint* sorted [[buffer(1)]], device MALayoutSlot* slots [[buffer(2)]],
                                   uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint key = sorted[row];
    if (row == 0 || sorted[row - 1] != key) slots[key].start = row;
}
