// External qualification for the isolated cache-checkout discard prototype.
#include "ma_runtime.h"
#include "ma/detail/storage.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace ma::detail;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
extern "C" ma_status ma_probe_set_cache_discard(uint32_t);
extern "C" ma_status ma_probe_cache_discard_info(uint32_t*, uint64_t*, uint64_t);
extern "C" ma_status ma_probe_set_cache_discard_failure(uint32_t);
extern "C" ma_status ma_probe_cache_discard_failure_info(uint32_t*);
namespace {
uint64_t cases = 0;
const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
struct Context {
    ma_context* value = nullptr;
    Context(uint32_t kind, bool poison = false, uint64_t limit = 64 << 20) {
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = kind;
        options.flags = poison ? MA_CONTEXT_POISON_UNWRITTEN : 0;
        options.memory_limit_bytes = limit;
        CHECK(ma_context_create(&options, &value) == MA_OK);
    }
    ~Context() { if (value) ma_context_release(value); }
};
struct Probe { uint32_t mode = 99; std::array<uint64_t, 10> counts{}; };
Probe probe() {
    Probe result;
    CHECK(ma_probe_cache_discard_info(&result.mode, result.counts.data(), result.counts.size()) == MA_OK);
    return result;
}
void reset(uint32_t mode = 1) {
    CHECK(ma_probe_set_cache_discard(mode) == MA_OK);
    CHECK(ma_probe_set_cache_discard_failure(0) == MA_OK);
    CHECK(probe().mode == mode);
    for (auto count : probe().counts) CHECK(count == 0);
}
void check_success(uint64_t count, uint64_t capacity) {
    const auto state = probe();
    CHECK(state.mode == 1 && state.counts[0] == count && state.counts[1] == count);
    CHECK(state.counts[2] == capacity && state.counts[9] == 0);
    for (size_t index = 4; index <= 8; ++index) CHECK(state.counts[index] == count);
    if (count) CHECK(state.counts[3] > 0);
    ++cases;
}
ma_memory_info memory(ma_context* context) {
    ma_memory_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &result) == MA_OK);
    CHECK(result.total_bytes == result.owned_bytes + result.borrowed_bytes + result.reserved_bytes
          + result.cached_bytes + result.external_bytes);
    CHECK(result.total_bytes <= result.limit_bytes && result.peak_bytes <= result.limit_bytes);
    return result;
}
ma_execution_info counters(ma_context* context) {
    ma_execution_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &result) == MA_OK);
    return result;
}
BufferPtr allocation(ma_context* context, uint64_t size, Fill fill = Fill::unfilled) {
    auto reservation = reserve(context, padded_capacity(size, context));
    return allocate_reserved(context, reservation, size, fill);
}
void fill(ma_buffer* buffer, uint8_t value) {
    const auto view = read(buffer);
    std::memset(mutable_data(buffer), value, view.size);
}
void check_bytes(const uint8_t* data, uint64_t bytes, uint8_t expected) {
    for (uint64_t index = 0; index < bytes; ++index) CHECK(data[index] == expected);
}
void initialization_and_counters() {
    for (bool poison : {false, true}) for (Fill policy : {Fill::zero, Fill::unfilled}) {
        Context context(MA_BUFFER_METAL, poison);
        for (uint64_t size : {0ull, 1ull, 63ull, page - 1, page, page + 1, 3 * page + 29}) {
            CHECK(ma_context_trim(context.value) == MA_OK);
            reset();
            auto first = allocation(context.value, size);
            fill(first.get(), 0x19);
            const uint64_t capacity = owned_capacity(first.get());
            first.reset();
            check_success(0, 0); // Returning storage to the cache performs no discard.
            const auto before = counters(context.value);
            auto second = allocation(context.value, size, policy);
            const auto after = counters(context.value);
            CHECK(after.cached_reuses - before.cached_reuses == 1);
            CHECK(after.native_allocations == before.native_allocations);
            check_success(1, capacity);
            const auto* bytes = read(second.get()).data;
            if (policy == Fill::zero) check_bytes(bytes, capacity, 0);
            else {
                if (poison) check_bytes(bytes, size, 0xa5);
                check_bytes(bytes + size, capacity - size, 0);
                // A normal unfilled producer must write before publishing;
                // discarded old contents are deliberately not inspected.
                fill(second.get(), 0x52);
                check_bytes(bytes, size, 0x52);
            }
            second.reset();
            check_success(1, capacity);
            CHECK(ma_context_trim(context.value) == MA_OK);
            CHECK(memory(context.value).total_bytes == 0);
            ++cases;
        }
    }
}
void live_owners_are_never_discarded() {
    Context context(MA_BUFFER_METAL);
    const uint64_t size = page + 29;
    reset();
    auto first = allocation(context.value, size);
    fill(first.get(), 0x63);
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(first.get(), &exported) == MA_OK);
    const void* original_resource = exported.metal_buffer;
    const uint64_t capacity = exported.capacity;
    ma_buffer* raw_slice = nullptr;
    CHECK(ma_buffer_slice(first.get(), 1, size - 2, &raw_slice) == MA_OK);
    BufferPtr slice(raw_slice);
    ma_buffer_retain(first.get());
    ma_buffer* retained = first.release();
    ma_buffer_release(retained); // One handle, slice and exported owner remain.
    for (int round = 0; round < 4; ++round) {
        auto scratch = allocation(context.value, size, Fill::zero);
        CHECK(device_view(scratch.get(), context.value).resource != original_resource);
        check_bytes(static_cast<const uint8_t*>(exported.host_base), size, 0x63);
        check_bytes(read(slice.get()).data, size - 2, 0x63);
        check_bytes(read(retained).data, size, 0x63);
    }
    check_success(3, 3 * capacity);
    ma_buffer_release(retained);
    exported.release(exported.owner);
    check_bytes(read(slice.get()).data, size - 2, 0x63);
    slice.reset(); // Its raw allocation now becomes the most-recent idle buffer.
    check_success(3, 3 * capacity);
    auto reused = allocation(context.value, size, Fill::zero);
    CHECK(device_view(reused.get(), context.value).resource == original_resource);
    check_success(4, 4 * capacity);
    ++cases;
}
void excluded_paths() {
    reset();
    Context cpu(MA_BUFFER_CPU);
    for (int round = 0; round < 3; ++round) {
        auto buffer = allocation(cpu.value, page + 1, Fill::zero);
    }
    check_success(0, 0);
    Context metal(MA_BUFFER_METAL);
    void* raw = nullptr;
    CHECK(posix_memalign(&raw, page, 2 * page) == 0);
    std::memset(raw, 0x39, 2 * page);
    auto owner = std::shared_ptr<void>(raw, free);
    auto foreign = wrap_immutable(metal.value, raw, page + 1, raw, 2 * page, owner);
    CHECK(memory(metal.value).borrowed_bytes == 2 * page);
    foreign.reset();
    CHECK(memory(metal.value).cached_bytes == 0);
    check_success(0, 0);
    check_bytes(static_cast<const uint8_t*>(raw), 2 * page, 0x39);
    reset(0);
    for (int round = 0; round < 3; ++round) {
        auto buffer = allocation(metal.value, page + 1, Fill::zero);
    }
    CHECK(counters(metal.value).cached_reuses == 2);
    for (auto count : probe().counts) CHECK(count == 0);
    ++cases;
}
void injected_failure_unwinds() {
    for (uint32_t stage : {1u, 2u}) {
        Context context(MA_BUFFER_METAL, false, 4 * page);
        reset();
        auto initial = allocation(context.value, page - 64);
        initial.reset();
        CHECK(memory(context.value).cached_bytes == page);
        const auto before = counters(context.value);
        CHECK(ma_probe_set_cache_discard_failure(stage) == MA_OK);
        ma_buffer* output = reinterpret_cast<ma_buffer*>(17);
        CHECK(ma_buffer_zeros(context.value, page - 64, &output) == MA_EBACKEND);
        CHECK(output == reinterpret_cast<ma_buffer*>(17));
        uint32_t pending_failure = 99;
        CHECK(ma_probe_cache_discard_failure_info(&pending_failure) == MA_OK && pending_failure == 0);
        const auto info = memory(context.value);
        CHECK(info.owned_bytes == 0 && info.cached_bytes == 0 && info.reserved_bytes == 0
              && info.allocation_count == 0 && info.total_bytes == 0);
        const auto state = probe();
        CHECK(state.counts[0] == 1 && state.counts[1] == 0 && state.counts[2] == page
              && state.counts[3] > 0 && state.counts[9] == 1);
        for (size_t index = 4; index <= 6; ++index) CHECK(state.counts[index] == 1);
        for (size_t index = 7; index <= 8; ++index) CHECK(state.counts[index] == (stage == 2));
        const auto after = counters(context.value);
        CHECK(after.native_allocations == before.native_allocations && after.cached_reuses == before.cached_reuses);
        auto subsequent = allocation(context.value, page - 64, Fill::zero);
        CHECK(counters(context.value).native_allocations == before.native_allocations + 1);
        CHECK(probe().counts == state.counts); // No broken raw allocation was recached.
        ++cases;
    }
    Context bounded(MA_BUFFER_METAL, false, 2 * page);
    reset();
    auto initial = allocation(bounded.value, page - 64);
    initial.reset();
    CHECK(memory(bounded.value).cached_bytes == page);
    ma_buffer* unchanged = reinterpret_cast<ma_buffer*>(19);
    CHECK(ma_buffer_zeros(bounded.value, 2 * page + 1, &unchanged) == MA_EOOM);
    CHECK(unchanged == reinterpret_cast<ma_buffer*>(19));
    CHECK(memory(bounded.value).total_bytes == 0);
    check_success(0, 0); // Admission evicted idle storage; it never checked it out.
}
void controls_and_fork() {
    reset(0);
    CHECK(ma_probe_set_cache_discard(3) == MA_EINVAL && probe().mode == 0);
    CHECK(ma_probe_set_cache_discard_failure(3) == MA_EINVAL);
    uint32_t mode = 97;
    std::array<uint64_t, 10> values;
    values.fill(99);
    CHECK(ma_probe_cache_discard_info(&mode, values.data(), 9) == MA_EINVAL);
    CHECK(mode == 97 && std::all_of(values.begin(), values.end(), [](auto v) { return v == 99; }));
    CHECK(ma_probe_cache_discard_info(nullptr, values.data(), 10) == MA_EINVAL);
    CHECK(ma_probe_cache_discard_info(&mode, nullptr, 10) == MA_EINVAL);
    CHECK(ma_probe_cache_discard_failure_info(nullptr) == MA_EINVAL);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) _exit(ma_probe_set_cache_discard(1) == MA_ESTATE ? 0 : 1);
    int status = -1;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ++cases;
}
}
int main() {
    CHECK(page >= 64 && !(page & (page - 1)));
    initialization_and_counters();
    live_owners_are_never_discarded();
    excluded_paths();
    injected_failure_unwinds();
    controls_and_fork();
    std::printf("PASS: %llu cache-discard state, initialization, lifetime, exclusion, failure, budget and fork checks.\n",
                static_cast<unsigned long long>(cases));
}
