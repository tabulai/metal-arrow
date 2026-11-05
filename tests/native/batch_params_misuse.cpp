// Must not compile. Each MA_MISUSE variant breaks one compile-time rule of the
// typed Batch::dispatch overloads (src/runtime/metal_compute.hpp): parameters
// are trivially copyable, a multiple of 8 bytes and at most 4 KiB, because
// they travel through setBytes. ctest compiles each variant with -fsyntax-only
// and passes only when the compiler reports that rule's static_assert message
// (tests/native/x0_tests.cmake, batch_params_* tests).
#include "gpu_support.hpp"

#include <cstdint>
#include <string>

namespace {
#if MA_MISUSE == 1
struct Params { // 12 bytes
    uint32_t a, b, c;
};
#elif MA_MISUSE == 2
struct Params { // not trivially copyable
    std::string text;
};
#elif MA_MISUSE == 3
struct Params { // 4104 bytes
    uint64_t words[513];
};
#else
#error "define MA_MISUSE as 1, 2 or 3"
#endif
} // namespace

void dispatch_misuse(ma::detail::gpu::Batch& batch, ma::detail::gpu::Binding binding) {
    const Params params{};
    batch.dispatch("ma_iota_u32", params, {binding}, 1);
}
