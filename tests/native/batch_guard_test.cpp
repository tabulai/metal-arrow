// Batch guards (src/runtime/metal_compute.hpp; docs/s1/kernel-conventions.md):
// a dispatch binds at most max_bound_buffers buffers after its parameters, and
// its parameters are a multiple of 8 bytes and at most max_params_bytes; any
// other dispatch is MA_EBACKEND before anything is encoded. use() accepts
// repeated resources, a committed batch refuses further work with MA_ESTATE,
// and commit_and_wait records the host wait. Links the core's internal C++
// symbols; Metal builds only.
#include "gpu_scan_u32.hpp"
#include "gpu_support.hpp"
#include "ma_runtime.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::detail;
using namespace ma::detail::gpu;

ma_execution_info counters(ma_context* context) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &info) == MA_OK);
    return info;
}
// The status and message of a call that must throw.
template<class Call> Error failure(Call&& call) {
    try {
        call();
    } catch (const Error& error) {
        return error;
    }
    std::fprintf(stderr, "expected an MA error\n");
    std::abort();
}

// Metal's buffer argument table has 31 entries and the parameters take index
// 0; setBytes takes at most 4 KiB. The tests use these numbers, not the
// runtime's constants, so a changed constant is caught.
constexpr size_t metal_buffers = 30, metal_bytes = 4096;

void dispatch_limits(ma_context* context) {
    CHECK(max_bound_buffers == metal_buffers && max_params_bytes == metal_bytes);
    auto buffer = allocate(context, 64, Fill::zero);
    const Binding binding = bind_new(buffer, context);
    const auto before = counters(context);
    Batch batch(context);
    // Zero threadgroups encode nothing, after the guards: no kernel runs here.
    std::vector<Binding> bindings(metal_buffers, binding);
    uint64_t params[metal_bytes / sizeof(uint64_t) + 1] = {};
    batch.dispatch("ma_iota_u32", params, metal_bytes, bindings.data(), bindings.size(), 0);
    batch.dispatch("ma_iota_u32", params, 8, bindings.data(), 0, 0);

    bindings.push_back(binding);
    auto refused = failure([&] { batch.dispatch("ma_iota_u32", params, 8, bindings.data(), bindings.size(), 0); });
    CHECK(refused.status == MA_EBACKEND && std::string(refused.what()) == "GPU dispatch binds more than 30 buffers");
    for (const size_t bytes : {size_t{4}, size_t{12}, metal_bytes - 4, metal_bytes + 8}) {
        refused = failure([&] { batch.dispatch("ma_iota_u32", params, bytes, bindings.data(), 1, 0); });
        CHECK(refused.status == MA_EBACKEND &&
              std::string(refused.what()) ==
                  "GPU dispatch parameters must be a multiple of 8 bytes and at most 4 KiB");
    }
    // Repeated resources are declared once; an empty list is accepted.
    batch.use({binding.buffer, binding.buffer, binding.buffer});
    batch.use({}, MTL::ResourceUsageWrite);
    batch.commit_and_wait();
    const auto after = counters(context);
    CHECK(after.gpu_command_buffers == before.gpu_command_buffers + 1);
    CHECK(after.gpu_dispatches == before.gpu_dispatches); // nothing was encoded
    CHECK(after.host_wait_ns > before.host_wait_ns);

    refused = failure([&] { batch.dispatch("ma_iota_u32", params, 8, bindings.data(), 1, 1); });
    CHECK(refused.status == MA_ESTATE && std::string(refused.what()) == "GPU batch used after commit");
    refused = failure([&] { batch.use({binding.buffer}); });
    CHECK(refused.status == MA_ESTATE);
    refused = failure([&] { batch.commit_and_wait(); });
    CHECK(refused.status == MA_ESTATE && std::string(refused.what()) == "GPU batch committed twice");
}

// A dispatch at the limits runs: 30 bound buffers, the first written.
void dispatch_at_limits_runs(ma_context* context) {
    const uint64_t count = 1000;
    auto output = allocate(context, count * sizeof(uint32_t), Fill::unfilled);
    auto spare = allocate(context, 64, Fill::zero);
    std::vector<Binding> bindings(metal_buffers, bind_new(spare, context));
    bindings[0] = bind_new(output, context);
    MARadixParams params{};
    params.count = count;
    Batch batch(context);
    batch.dispatch("ma_iota_u32", &params, sizeof(params), bindings.data(), bindings.size(),
                   groups(count, MA_GPU_THREADS));
    batch.commit_and_wait();
    for (uint64_t index = 0; index < count; ++index) CHECK(word(output, context, index) == index);
}

// Concurrent batch executes independent writes, honors explicit buffer barriers
// before dependent reads, and refuses barrier() after commit.
void concurrent_batch_barrier(ma_context* context) {
    const uint64_t count = 1024;
    auto a = allocate(context, count * sizeof(uint32_t), Fill::unfilled);
    auto b = allocate(context, count * sizeof(uint32_t), Fill::unfilled);
    auto scanned = allocate(context, (count + 1) * sizeof(uint32_t), Fill::unfilled);
    auto flags = allocate(context, sizeof(uint32_t), Fill::device_zero);
    const auto scan = prepare_scan_u32(context, count, true);
    MARadixParams iota{};
    iota.count = count;
    const auto before = counters(context);
    Batch batch(context, true);
    batch.barrier(); // leading no-op
    batch.dispatch("ma_iota_u32", iota, {bind_new(a, context)}, groups(count, MA_GPU_THREADS));
    batch.dispatch("ma_iota_u32", iota, {bind_new(b, context)}, groups(count, MA_GPU_THREADS));
    batch.barrier();
    batch.barrier(); // duplicate barrier coalesced
    const Binding sums = bind_new(scan.sums, context);
    batch.dispatch("ma_scan_u32_reduce", scan.params, {bind_new(a, context), sums, bind_new(flags, context)},
                   scan.params.tiles);
    batch.barrier();
    batch.dispatch("ma_scan_u32_partials", scan.params, {sums, bind_new(flags, context)}, 1);
    batch.barrier();
    batch.dispatch("ma_scan_u32_apply", scan.params, {bind_new(a, context), sums, bind_new(scanned, context)},
                   scan.params.tiles);
    batch.commit_and_wait();
    const auto after = counters(context);
    CHECK(after.gpu_command_buffers == before.gpu_command_buffers + 1);
    CHECK(after.gpu_dispatches == before.gpu_dispatches + 5);
    CHECK(word(flags, context, 0) == 0);
    CHECK(word(b, context, count - 1) == count - 1);
    CHECK(word(scanned, context, count) == static_cast<uint32_t>(count * (count - 1) / 2));
    auto refused = failure([&] { batch.barrier(); });
    CHECK(refused.status == MA_ESTATE && std::string(refused.what()) == "GPU batch used after commit");
}
} // namespace

int main() {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.flags = MA_CONTEXT_POISON_UNWRITTEN;
    options.memory_limit_bytes = 1ull << 30;
    ma_context* context = nullptr;
    CHECK(ma_context_create(&options, &context) == MA_OK);
    require_runtime();
    dispatch_limits(context);
    dispatch_at_limits_runs(context);
    concurrent_batch_barrier(context);
    ma_context_release(context);
    std::printf("batch guards: limits enforced before encoding\n");
    return 0;
}
