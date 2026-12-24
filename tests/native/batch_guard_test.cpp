// Batch guards (src/runtime/metal_compute.hpp; docs/s1/kernel-conventions.md):
// a dispatch binds at most max_bound_buffers buffers after its parameters, and
// its parameters are a multiple of 8 bytes and at most max_params_bytes; any
// other dispatch is MA_EBACKEND before anything is encoded. use() accepts
// repeated resources, a committed batch refuses further work with MA_ESTATE,
// commit_and_wait records the host wait, and a batch that waits for a fence
// sees what the batch that signals it wrote. Links the core's internal C++
// symbols; Metal builds only.
#include "gpu_scan_u32.hpp"
#include "gpu_support.hpp"
#include "ma_runtime.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Indirect dispatch honors {0, 1, 1} as a valid no-op, supports non-zero 4-byte-
// aligned offsets (including scratch slices), tracks indirect.handle across async
// batches, and enforces validation guards before encoding.
void indirect_dispatch_and_guards(ma_context* context) {
    const uint64_t count = 1024;
    auto output = allocate(context, count * sizeof(uint32_t), Fill::zero);
    auto ind_buf = scratch(context, 4 * 4 * sizeof(uint32_t), Fill::scratch_uninitialized);
    uint32_t args[16] = {
        0u, 1u, 1u, 0u, // offset 0: valid zero-threadgroup no-op
        4u, 1u, 1u, 0u, // offset 16: 4 threadgroups * 256 = 1024 threads
        0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u,
    };
    std::memcpy(mutable_data(ind_buf.get()), args, sizeof(args));
    const Binding out_b = bind_new(output, context);
    const Binding ind_b = bind_new(ind_buf, context);
    MARadixParams params{};
    params.count = count;

    // 1. Guards before encoding.
    {
        Batch batch(context);
        auto refused = failure([&] {
            batch.dispatch_indirect("ma_iota_u32", params, {out_b}, Binding{}, 0);
        });
        CHECK(refused.status == MA_EBACKEND);
        refused = failure([&] {
            batch.dispatch_indirect("ma_iota_u32", params, {out_b}, ind_b, 2); // misaligned
        });
        CHECK(refused.status == MA_EBACKEND);
        refused = failure([&] {
            batch.dispatch_indirect("ma_iota_u32", params, {out_b}, ind_b, 60); // 60 + 12 > 64
        });
        CHECK(refused.status == MA_EBACKEND);
        std::vector<Binding> too_many(metal_buffers + 1, out_b);
        refused = failure([&] {
            batch.dispatch_indirect("ma_iota_u32", &params, sizeof(params), too_many.data(), too_many.size(), ind_b, 0);
        });
        CHECK(refused.status == MA_EBACKEND);
        uint32_t bad_params[1] = {0};
        refused = failure([&] {
            batch.dispatch_indirect("ma_iota_u32", bad_params, sizeof(bad_params), &out_b, 1, ind_b, 0);
        });
        CHECK(refused.status == MA_EBACKEND);

        // 2. {0, 1, 1} no-op leaves output completely untouched (all zeros).
        const auto before = counters(context);
        batch.dispatch_indirect("ma_iota_u32", params, {out_b}, ind_b, 0);
        batch.commit_and_wait();
        const auto after = counters(context);
        CHECK(after.gpu_command_buffers == before.gpu_command_buffers + 1);
        CHECK(after.gpu_dispatches == before.gpu_dispatches + 1);
        for (uint64_t i = 0; i < count; ++i) CHECK(word(output, context, i) == 0u);

        refused = failure([&] { batch.dispatch_indirect("ma_iota_u32", params, {out_b}, ind_b, 0); });
        CHECK(refused.status == MA_ESTATE);
    }

    // 3. Non-zero offset {4, 1, 1} writes exact iota [0, 1024).
    {
        Batch batch(context);
        batch.dispatch_indirect("ma_iota_u32", params, {out_b}, ind_b, 16);
        batch.commit_and_wait();
        for (uint64_t i = 0; i < count; ++i) CHECK(word(output, context, i) == static_cast<uint32_t>(i));
    }

    // 4. Async producer fills indirect args {0, 1, 1} -> indirect consumer tracks indirect.handle.
    {
        auto async_ind = allocate(context, 4 * sizeof(uint32_t), Fill::unfilled);
        auto out2 = allocate(context, count * sizeof(uint32_t), Fill::zero);
        MARadixParams init_p{};
        init_p.count = 3; // ma_iota_u32 writes {0, 1, 2} -> x == 0 no-op!
        {
            Batch producer(context);
            producer.dispatch("ma_iota_u32", init_p, {bind_new(async_ind, context)}, 1);
            producer.commit_async({async_ind.get()});
        }
        {
            Batch consumer(context);
            consumer.dispatch_indirect("ma_iota_u32", params, {bind_new(out2, context)},
                                       bind_new(async_ind, context), 0);
            consumer.commit_and_wait();
        }
        for (uint64_t i = 0; i < count; ++i) CHECK(word(out2, context, i) == 0u);
    }
}

// Metal does not order batches that share the buffers of a Residency, a fence does. One threadgroup
// writes to `target` again and again and the right values last, and the second batch copies them.
// The batches bind no common buffer, because that would order them too.
void fence_orders_untracked_writes(ma_context* context) {
    const uint64_t rows = MA_GPU_THREADS, passes = 5000;
    auto source = allocate(context, 2 * rows * sizeof(uint64_t), Fill::zero);
    auto target = allocate(context, rows * sizeof(uint64_t), Fill::zero);
    auto copy = allocate(context, rows * sizeof(uint64_t), Fill::zero);
    auto chunks = allocate(context, 3 * sizeof(MAChunk), Fill::zero);
    auto columns = allocate(context, passes * sizeof(MAGatherColumn), Fill::zero);
    const uint64_t from = address(source.get(), context), to = address(target.get(), context);
    const uint64_t table = address(chunks.get(), context);
    const MAChunk contents[] = {{to, 0, 0, rows, 0, 0}, {from, 0, 0, rows, 0, 0}, {from + rows * 8, 0, 0, rows, 0, 0}};
    std::memcpy(mutable_data(chunks.get()), contents, sizeof(contents));
    auto* const column = reinterpret_cast<MAGatherColumn*>(mutable_data(columns.get()));
    for (uint64_t pass = 0; pass < passes; ++pass)
        column[pass] = {table + (pass + 1 < passes ? 1 : 2) * sizeof(MAChunk), to, 0, 1, 8};
    const Residency residency({resource(source.get(), context), resource(target.get(), context),
                               resource(chunks.get(), context)});

    for (uint64_t round = 1; round <= 10; ++round) {
        auto* const values = reinterpret_cast<uint64_t*>(mutable_data(source.get()));
        for (uint64_t row = 0; row < 2 * rows; ++row) values[row] = round * 1000 + row;
        const Fence written;
        Batch first(context), second(context);
        first.use(residency);
        first.dispatch("ma_gather_columns_valid", MAGatherMultiParams{rows, 0, uint32_t(passes), 1},
                       {bind_new(columns, context), bind_new(columns, context)}, 1);
        first.signal(written);
        const auto running = first.commit_overlapped();
        second.use(residency);
        second.wait(written);
        second.dispatch("ma_gather_w8", MAGatherParams{rows, 0, 8, 1, 1, 0, 0},
                        {bind_new(chunks, context), bind_new(chunks, context), bind_new(copy, context)}, 1);
        second.commit_and_wait();
        running->wait();
        CHECK(std::memcmp(read(copy.get(), context).data, values + rows, rows * sizeof(uint64_t)) == 0);

        for (Batch* batch : {&first, &second}) {
            auto refused = failure([&] { batch->signal(written); });
            CHECK(refused.status == MA_ESTATE && std::string(refused.what()) == "GPU batch used after commit");
            refused = failure([&] { batch->wait(written); });
            CHECK(refused.status == MA_ESTATE && std::string(refused.what()) == "GPU batch used after commit");
        }
    }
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
    indirect_dispatch_and_guards(context);
    fence_orders_untracked_writes(context);
    ma_context_release(context);
    std::printf("batch guards: limits enforced before encoding\n");
    return 0;
}
