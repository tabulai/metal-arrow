#include "ma_runtime.h"
#include "ma/detail/storage.hpp"
#include <algorithm>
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
extern "C" ma_status ma_probe_set_output_prefault(uint32_t);
extern "C" ma_status ma_probe_output_prefault_info(uint32_t*, uint64_t*, uint64_t*);
namespace {
uint64_t cases = 0;
const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
struct Context {
    ma_context* value = nullptr;
    Context(uint32_t kind, bool poison = false) {
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = kind;
        options.flags = poison ? MA_CONTEXT_POISON_UNWRITTEN : 0;
        options.memory_limit_bytes = 64 << 20;
        CHECK(ma_context_create(&options, &value) == MA_OK);
    }
    ~Context() { ma_context_release(value); }
};
BufferPtr allocation(ma_context* context, uint64_t size) {
    auto reservation = reserve(context, padded_capacity(size, context));
    return allocate_reserved(context, reservation, size, Fill::unfilled);
}
uint64_t fills(ma_context* context) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &info) == MA_OK);
    return info.host_fill_bytes;
}
template<class Function> void rejects(ma_status status, Function function) {
    try { function(); CHECK(false); }
    catch (const Error& error) { CHECK(error.status == status); }
    ++cases;
}
void touches_and_poison() {
    for (bool poison : {false, true}) {
        Context context(MA_BUFFER_METAL, poison);
        for (uint32_t workers : {1u, 4u}) {
            for (uint64_t size : {0ull, 1ull, 63ull, page - 1, page, page + 1, 3 * page + 29}) {
                auto buffer = allocation(context.value, size);
                auto* bytes = mutable_data(buffer.get());
                if (!poison) std::memset(bytes, 0x7c, size);
                const auto capacity = owned_capacity(buffer.get());
                const auto first = page - (reinterpret_cast<uintptr_t>(bytes) & (page - 1));
                std::vector<uint64_t> touched;
                if (size) touched.push_back(0);
                for (uint64_t offset = first; offset < size; offset += page) touched.push_back(offset);
                const auto before = fills(context.value);
                CHECK(probe_prefault_unpublished(context.value, buffer.get(), workers) == touched.size());
                CHECK(fills(context.value) - before == touched.size());
                size_t next = 0;
                for (uint64_t offset = 0; offset < size; ++offset) {
                    const bool touch = next < touched.size() && touched[next] == offset;
                    CHECK(bytes[offset] == (poison ? 0xa5 : touch ? 0 : 0x7c));
                    if (touch) ++next;
                }
                CHECK(next == touched.size());
                for (uint64_t offset = size; offset < capacity; ++offset) CHECK(bytes[offset] == 0);
                ++cases;
            }
        }
        CHECK(ma_context_trim(context.value) == MA_OK);
        ma_memory_info info{};
        info.struct_size = sizeof(info);
        info.abi_version = MA_RUNTIME_ABI_VERSION;
        CHECK(ma_context_memory_info(context.value, &info) == MA_OK);
        CHECK(info.owned_bytes == 0 && info.cached_bytes == 0 && info.total_bytes == 0);
        ++cases;
    }
}
void ownership_guards() {
    Context cpu(MA_BUFFER_CPU), metal(MA_BUFFER_METAL), other(MA_BUFFER_METAL);
    auto cpu_buffer = allocation(cpu.value, page + 7);
    auto owned = allocation(metal.value, page + 7);
    rejects(MA_ENOTSUP, [&] { probe_prefault_unpublished(cpu.value, cpu_buffer.get(), 1); });
    rejects(MA_EINVAL, [&] { probe_prefault_unpublished(other.value, owned.get(), 1); });
    for (uint32_t workers : {0u, 2u, 8u})
        rejects(MA_EINVAL, [&] { probe_prefault_unpublished(metal.value, owned.get(), workers); });
    ma_buffer_retain(owned.get());
    rejects(MA_ESTATE, [&] { probe_prefault_unpublished(metal.value, owned.get(), 1); });
    ma_buffer_release(owned.get());
    ma_buffer* view = nullptr;
    CHECK(ma_buffer_slice(owned.get(), 1, page, &view) == MA_OK);
    rejects(MA_EINVAL, [&] { probe_prefault_unpublished(metal.value, view, 1); });
    rejects(MA_ESTATE, [&] { probe_prefault_unpublished(metal.value, owned.get(), 1); });
    ma_buffer_release(view);
    CHECK(ma_buffer_slice(owned.get(), 0, page + 7, &view) == MA_OK);
    rejects(MA_ESTATE, [&] { probe_prefault_unpublished(metal.value, view, 1); });
    ma_buffer_release(view);
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(owned.get(), &exported) == MA_OK);
    rejects(MA_ESTATE, [&] { probe_prefault_unpublished(metal.value, owned.get(), 1); });
    exported.release(exported.owner);
    // Immutable page-backed foreign storage is never a mutable producer destination.
    void* raw = nullptr;
    CHECK(posix_memalign(&raw, page, 2 * page) == 0);
    std::memset(raw, 0x39, 2 * page);
    auto owner = std::shared_ptr<void>(raw, free);
    auto foreign = wrap_immutable(metal.value, raw, page + 7, raw, 2 * page, owner);
    rejects(MA_EINVAL, [&] { probe_prefault_unpublished(metal.value, foreign.get(), 1); });
    CHECK(std::all_of(static_cast<const uint8_t*>(raw), static_cast<const uint8_t*>(raw) + 2 * page,
                      [](uint8_t byte) { return byte == 0x39; }));
    ++cases;
}
void mode_api() {
    uint32_t workers = 0;
    uint64_t calls = 0, pages = 0;
    for (uint32_t mode : {0u, 1u, 4u, 0u}) {
        CHECK(ma_probe_set_output_prefault(mode) == MA_OK);
        CHECK(ma_probe_output_prefault_info(&workers, &calls, &pages) == MA_OK);
        CHECK(workers == mode && !calls && !pages);
        ++cases;
    }
    CHECK(ma_probe_set_output_prefault(2) == MA_EINVAL);
    CHECK(ma_probe_output_prefault_info(nullptr, &calls, &pages) == MA_EINVAL);
    CHECK(ma_probe_output_prefault_info(&workers, nullptr, &pages) == MA_EINVAL);
    CHECK(ma_probe_output_prefault_info(&workers, &calls, nullptr) == MA_EINVAL);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) _exit(ma_probe_set_output_prefault(1) == MA_ESTATE ? 0 : 1);
    int status = -1;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    cases += 5;
}
}
int main() {
    CHECK(page >= 64 && !(page & (page - 1)));
    touches_and_poison();
    ownership_guards();
    mode_api();
    std::printf("PASS: %llu prefault page, poison, ownership, counter, budget and mode/fork checks; page_size=%llu.\n",
                static_cast<unsigned long long>(cases), static_cast<unsigned long long>(page));
}
