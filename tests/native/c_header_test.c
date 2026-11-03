#include "ma.h"
#include <stddef.h>
_Static_assert(offsetof(ma_buffer_view, struct_size) == 0, "size tag first");
_Static_assert(sizeof(((ma_buffer_view*)0)->byte_offset) == 8, "64-bit offsets");
int main(void) {
    uint64_t sum = 0;
    return MA_BUFFER_ABI_VERSION != 1 ||
           ma_checked_add(2, 3, &sum) != MA_OK || sum != 5 ||
           ma_buffer_validate(NULL, 8) != MA_EINVAL;
}
