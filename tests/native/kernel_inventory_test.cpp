// Kernel inventory: every function in the built metallib is a kernel named
// ma_*, builds a compute pipeline on the default device, runs 32-lane SIMD
// groups, admits the 256-thread threadgroups every route dispatches (the host
// refuses any other pipeline: MA_GPU_SIMD_WIDTH and MA_GPU_THREADS in
// ma_kernels.h) and declares at most 16 KiB of static threadgroup memory, the
// kernel convention (docs/s1/kernel-conventions.md; the device allows 32 KiB).
// Standalone: it loads the metallib file CMake builds for macore rather than
// the copy embedded in the library, and links no runtime internals. A path
// argument checks another metallib instead (the self-test's fixture). A kernel
// that declares function constants would need them supplied here.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "../../src/kernels/ma_kernels.h"

#include <cstdio>
#include <string>
#include <vector>

#ifndef MA_METALLIB_PATH
#error "define MA_METALLIB_PATH as the path of the built metal_arrow.metallib"
#endif

namespace {
// Static threadgroup memory per kernel (docs/s1/kernel-conventions.md).
constexpr NS::UInteger threadgroup_memory_cap = 16384;

std::string describe(NS::Error* error) {
    const NS::String* text = error ? error->localizedDescription() : nullptr;
    const char* bytes = text ? text->utf8String() : nullptr;
    return bytes ? bytes : "no Metal error description";
}
std::string number(NS::UInteger value) { return std::to_string(static_cast<unsigned long long>(value)); }
} // namespace

int main(int argc, char** argv) {
    const char* const path = argc > 1 ? argv[1] : MA_METALLIB_PATH;
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    if (!device) {
        std::fprintf(stderr, "kernel inventory: no Metal device\n");
        return 1;
    }
    NS::Error* error = nullptr;
    MTL::Library* library = device->newLibrary(NS::String::string(path, NS::UTF8StringEncoding), &error);
    if (!library) {
        std::fprintf(stderr, "kernel inventory: cannot load %s: %s\n", path, describe(error).c_str());
        return 1;
    }
    NS::Array* names = library->functionNames();
    const NS::UInteger count = names ? names->count() : 0;
    std::vector<std::string> failures;
    if (count == 0) failures.push_back("the library holds no functions");
    NS::UInteger largest = 0;
    std::string largest_name = "none";
    for (NS::UInteger index = 0; index < count; ++index) {
        const std::string name = names->object<NS::String>(index)->utf8String();
        const auto fail = [&](const std::string& why) { failures.push_back(name + ": " + why); };
        if (!name.starts_with("ma_")) fail("name lacks the ma_ prefix");
        MTL::Function* function = library->newFunction(NS::String::string(name.c_str(), NS::UTF8StringEncoding));
        if (!function) {
            fail("function lookup failed");
            continue;
        }
        if (function->functionType() != MTL::FunctionTypeKernel) fail("not a kernel function");
        error = nullptr;
        MTL::ComputePipelineState* pipeline = device->newComputePipelineState(function, &error);
        function->release();
        if (!pipeline) {
            fail("compute pipeline creation failed: " + describe(error));
            continue;
        }
        const NS::UInteger width = pipeline->threadExecutionWidth();
        const NS::UInteger threads = pipeline->maxTotalThreadsPerThreadgroup();
        const NS::UInteger memory = pipeline->staticThreadgroupMemoryLength();
        pipeline->release();
        if (width != MA_GPU_SIMD_WIDTH)
            fail("threadExecutionWidth " + number(width) + ", expected " + number(MA_GPU_SIMD_WIDTH));
        if (threads < MA_GPU_THREADS)
            fail("maxTotalThreadsPerThreadgroup " + number(threads) + " is below " + number(MA_GPU_THREADS));
        if (memory > threadgroup_memory_cap)
            fail("static threadgroup memory " + number(memory) + " bytes exceeds " + number(threadgroup_memory_cap));
        if (memory > largest) {
            largest = memory;
            largest_name = name;
        }
    }
    for (const auto& failure : failures) std::fprintf(stderr, "kernel inventory: %s\n", failure.c_str());
    std::printf("kernel inventory: %llu kernels; largest static threadgroup memory %llu bytes (%s)\n",
                static_cast<unsigned long long>(count), static_cast<unsigned long long>(largest), largest_name.c_str());
    library->release();
    device->release();
    pool->release();
    return failures.empty() ? 0 : 1;
}
