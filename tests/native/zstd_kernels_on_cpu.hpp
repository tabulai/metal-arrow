#pragma once
// Runs the GPU's Zstd kernels on the CPU (see metal_on_cpu.hpp). They need a source file of their own,
// zstd_kernels_on_cpu.cpp, because the structs that they share with the host look different there.

#include <cstdint>
#include <string_view>
#include <vector>

namespace zstd_on_cpu {

// What a dispatch binds: a place in a buffer, and the bytes of that buffer that the kernels may count on.
struct Binding {
    uint8_t* at;
    uint8_t *begin, *end;
};

// Runs a dispatch to its end. The seed decides about everything that a GPU leaves open: the order of threads and
// threadgroups, and what fresh threadgroup memory holds. The program stops with a message if the kernel does
// something that it must not do.
void dispatch(std::string_view kernel, const void* params, const std::vector<Binding>& bindings, uint64_t groups, uint64_t seed);

// Says what the kernels work on, for messages.
void name_subject(const char* name);

// What all dispatches have done.
struct Totals {
    uint64_t blocks = 0, sequences = 0;       // that stage 1 got
    uint64_t pages = 0;                       // that stage 2 got
    uint64_t refused_blocks = 0;              // pages that stage 1 refused
    uint64_t refused_pages = 0;               // and stage 2, among the others
    uint64_t text_blocks = 0, refused_text_blocks = 0;
    uint64_t meetings = 0;                    // simd_ functions and barriers that SIMD groups came to
};
const Totals& totals();

// Whether all loops of the kernels have been in use.
bool every_loop_ran();
// Prints the most rounds that each loop has taken in one run, and the shifts by more bits than a type has.
void print_loops();

} // namespace zstd_on_cpu
