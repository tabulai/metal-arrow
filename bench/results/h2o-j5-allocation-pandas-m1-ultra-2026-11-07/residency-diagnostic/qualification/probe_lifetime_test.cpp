#include "ma_runtime.h"
#include "ma/detail/backend.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sys/mman.h>
#include <unistd.h>

extern "C" ma_status ma_probe_set_residency(int);
extern "C" ma_status ma_probe_residency_info(uint64_t*, uint64_t*, uint64_t*, uint32_t*, uint32_t*);
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
struct Info { uint64_t count, bytes, set_bytes; uint32_t enabled, requested; };
Info info() {
    Info out{};
    CHECK(ma_probe_residency_info(&out.count, &out.bytes, &out.set_bytes, &out.enabled, &out.requested) == MA_OK);
    return out;
}
int main() {
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    CHECK(info().enabled == 1 && info().requested == 0 && info().count == 0);
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.memory_limit_bytes = 32 * page;
    ma_context* ctx = nullptr;
    CHECK(ma_context_create(&options, &ctx) == MA_OK);
    ma_buffer *a = nullptr, *out = nullptr;
    CHECK(ma_buffer_zeros(ctx, 8, &a) == MA_OK);
    CHECK(info().count == 1 && info().bytes == page && info().requested == 0);
    CHECK(ma_cpu_exclusive_scan_u64(ctx, a, 0, 1, 1, MA_EXECUTION_GPU, &out) == MA_OK);
    CHECK(info().requested == 1 && info().set_bytes == info().bytes);
    ma_buffer_release(out);
    ma_buffer_release(a);
    CHECK(ma_context_trim(ctx) == MA_OK && info().count == 0 && info().set_bytes == 0);

    CHECK(ma_probe_set_residency(-1) == MA_EINVAL);
    CHECK(ma_probe_set_residency(0) == MA_OK && !info().requested && !info().enabled);
    CHECK(ma_buffer_zeros(ctx, 2 * page - 64, &a) == MA_OK);
    CHECK(info().count == 1 && info().bytes == 2 * page);
    ma_buffer_release(a);
    CHECK(info().count == 1); // cached native lifetime is preserved
    CHECK(ma_probe_set_residency(1) == MA_OK && info().requested && info().set_bytes == 2 * page);
    CHECK(ma_probe_set_residency(1) == MA_OK && info().count == 1); // idempotent
    CHECK(ma_buffer_zeros(ctx, 2 * page - 64, &a) == MA_OK);
    CHECK(info().count == 1 && info().bytes == 2 * page); // reuse is not added twice
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(a, &exported) == MA_OK);
    ma_buffer_release(a);
    CHECK(ma_context_trim(ctx) == MA_OK && info().count == 1); // export is live
    exported.release(exported.owner);
    CHECK(info().count == 1);
    CHECK(ma_context_trim(ctx) == MA_OK && info().count == 0 && info().set_bytes == 0);

    // A no-copy foreign MTLBuffer remains outside the owned residency set.
    void* memory = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(memory != MAP_FAILED);
    auto producer = std::shared_ptr<void>(memory, [page](void* p) { CHECK(munmap(p, page) == 0); });
    {
        auto foreign = ma::detail::wrap_metal_pages(memory, page, producer);
        CHECK(foreign.metal && info().count == 0 && info().bytes == 0 && info().set_bytes == 0);
    }
    producer.reset();

    CHECK(ma_context_set_cache_limit(ctx, page) == MA_OK);
    CHECK(ma_buffer_zeros(ctx, 2 * page - 64, &a) == MA_OK);
    CHECK(info().set_bytes == 2 * page);
    ma_buffer_release(a); // oversize eviction must remove actual Metal set membership
    CHECK(info().count == 0 && info().bytes == 0 && info().set_bytes == 0);
    auto* sentinel = reinterpret_cast<ma_buffer*>(uintptr_t{1});
    a = sentinel;
    CHECK(ma_buffer_zeros(ctx, 33 * page, &a) == MA_EOOM && a == sentinel);
    CHECK(info().count == 0 && info().set_bytes == 0);
    CHECK(ma_buffer_zeros(ctx, page - 64, &a) == MA_OK);
    CHECK(ma_buffer_export(a, &exported) == MA_OK);
    ma_buffer_release(a);
    ma_context_release(ctx);
    CHECK(info().count == 1 && info().set_bytes == page); // export outlives context
    exported.release(exported.owner);
    CHECK(info().count == 0 && info().set_bytes == 0);
    CHECK(ma_probe_set_residency(0) == MA_OK && !info().requested && !info().enabled);
    std::puts("probe lifecycle, real set membership, trim, eviction, exports and foreign exclusion passed");
}
