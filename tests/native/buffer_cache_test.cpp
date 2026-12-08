// The context buffer cache: Metal storage reuses idle buffers of the same
// capacity, re-initializes them like new ones and keeps them charged until
// eviction. CPU storage never caches. Run with --metal for the Metal cases.
#include "ma_runtime.h"
#include "ma/detail/storage.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using Bytes = std::vector<uint8_t>;
const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE)); // Metal capacities round to pages

ma_context* create(uint32_t kind, uint64_t limit, uint32_t flags = 0, uint64_t external = 0) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = kind;
    options.flags = flags;
    options.memory_limit_bytes = limit;
    options.external_reservation_bytes = external;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
struct Context {
    ma_context* handle;
    explicit Context(uint32_t kind, uint64_t limit = 64 << 20, uint32_t flags = 0) : handle(create(kind, limit, flags)) {}
    ~Context() { ma_context_release(handle); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
};
ma_memory_info memory(ma_context* ctx) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &info) == MA_OK);
    CHECK(info.total_bytes == info.owned_bytes + info.borrowed_bytes + info.reserved_bytes + info.cached_bytes +
                                  info.external_bytes);
    CHECK(info.total_bytes <= info.limit_bytes && info.peak_bytes <= info.limit_bytes);
    return info;
}
ma_execution_info counters(ma_context* ctx) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(ctx, &info) == MA_OK);
    return info;
}
uint64_t cache_limit(ma_context* ctx) {
    uint64_t value = 1;
    CHECK(ma_context_cache_limit(ctx, &value) == MA_OK);
    return value;
}
ma_buffer* zeros(ma_context* ctx, uint64_t bytes) {
    ma_buffer* result = nullptr;
    CHECK(ma_buffer_zeros(ctx, bytes, &result) == MA_OK);
    return result;
}
ma_buffer* copy(ma_context* ctx, const Bytes& data) {
    ma_buffer* result = nullptr;
    CHECK(ma_buffer_copy_from_host(ctx, data.data(), data.size(), &result) == MA_OK);
    return result;
}
Bytes bytes(const ma_buffer* buffer) {
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(ma_buffer_data(buffer, &data, &size) == MA_OK);
    const auto* begin = static_cast<const uint8_t*>(data);
    return size ? Bytes(begin, begin + size) : Bytes{};
}
// The allocation behind a buffer, read through a short-lived export.
struct Backing {
    const void* metal;
    const uint8_t* host;
    uint64_t capacity, id;
    Bytes all; // every capacity byte, padding included
};
Backing backing(const ma_buffer* buffer) {
    ma_buffer_view view{};
    CHECK(ma_buffer_export(buffer, &view) == MA_OK);
    const auto* host = static_cast<const uint8_t*>(view.host_base);
    Backing result{view.metal_buffer, host, view.capacity, view.allocation_id, Bytes(host, host + view.capacity)};
    view.release(view.owner);
    return result;
}
// Logical sizes whose padded capacity is exactly `pages` pages.
uint64_t logical(uint64_t pages) { return pages * page - 64; }
bool all_equal(const uint8_t* begin, const uint8_t* end, uint8_t value) {
    for (; begin != end; ++begin)
        if (*begin != value) return false;
    return true;
}

void limits_and_options() {
    {
        Context ctx(MA_BUFFER_METAL);
        CHECK(cache_limit(ctx.handle) == (64u << 20) / 4); // a quarter of the budget by default
        CHECK(ma_context_set_cache_limit(ctx.handle, 5 * page) == MA_OK && cache_limit(ctx.handle) == 5 * page);
        CHECK(ma_context_set_cache_limit(ctx.handle, 0) == MA_OK && cache_limit(ctx.handle) == 0);
        CHECK(ma_context_cache_limit(ctx.handle, nullptr) == MA_EINVAL);
    }
    auto* external = create(MA_BUFFER_METAL, 64 << 20, 0, 16 << 20);
    CHECK(cache_limit(external) == (48u << 20) / 4); // the budget left after external headroom
    ma_context_release(external);
    uint64_t value = 0;
    CHECK(ma_context_cache_limit(nullptr, &value) == MA_EINVAL);
    CHECK(ma_context_set_cache_limit(nullptr, 0) == MA_EINVAL);
    CHECK(ma_context_trim(nullptr) == MA_EINVAL);

    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.memory_limit_bytes = 1 << 20;
    ma_context* rejected = nullptr;
    options.flags = MA_CONTEXT_POISON_UNWRITTEN << 1; // undefined bits are refused
    CHECK(ma_context_create(&options, &rejected) == MA_EINVAL && !rejected);
    options.flags = MA_CONTEXT_POISON_UNWRITTEN;
    CHECK(ma_context_create(&options, &rejected) == MA_OK && rejected);
    ma_context_release(rejected);
}

void automatic_limit_retains_a_multiphase_working_set() {
    Context ctx(MA_BUFFER_METAL, 24 * page);
    CHECK(cache_limit(ctx.handle) == 6 * page);
    const auto before = counters(ctx.handle);
    // Scratch dies before the two outputs are allocated. The maximum live
    // footprint is eight pages, but all eleven pages recur in the next call.
    for (int round = 0; round < 3; ++round) {
        auto* scratch = zeros(ctx.handle, logical(3));
        ma_buffer_release(scratch);
        auto* a = zeros(ctx.handle, logical(4));
        auto* b = zeros(ctx.handle, logical(4));
        CHECK(memory(ctx.handle).owned_bytes == 8 * page);
        CHECK(memory(ctx.handle).cached_bytes == 3 * page);
        CHECK(cache_limit(ctx.handle) == 11 * page);
        ma_buffer_release(a);
        ma_buffer_release(b);
        const auto info = memory(ctx.handle);
        CHECK(info.owned_bytes == 0 && info.cached_bytes == 11 * page);
        CHECK(counters(ctx.handle).native_allocations == before.native_allocations + 3);
        CHECK(counters(ctx.handle).cached_reuses == before.cached_reuses + round * 3);
    }
    CHECK(ma_context_trim(ctx.handle) == MA_OK);
    CHECK(memory(ctx.handle).total_bytes == 0 && cache_limit(ctx.handle) == 11 * page);
    ma_buffer_release(zeros(ctx.handle, logical(3)));
    CHECK(memory(ctx.handle).cached_bytes == 3 * page && cache_limit(ctx.handle) == 11 * page);
}

void automatic_limit_excludes_reservations_and_foreign_storage() {
    Context ctx(MA_BUFFER_METAL, 16 * page);
    CHECK(cache_limit(ctx.handle) == 4 * page);
    {
        // Reservations admit future bytes, not reusable physical storage.
        auto pending = ma::detail::reserve(ctx.handle, 10 * page);
        CHECK(memory(ctx.handle).reserved_bytes == 10 * page);
        auto* small = zeros(ctx.handle, logical(1));
        CHECK(cache_limit(ctx.handle) == 4 * page);
        ma_buffer_release(small);
        CHECK(cache_limit(ctx.handle) == 4 * page);
    }
    CHECK(memory(ctx.handle).reserved_bytes == 0);
    const auto before = counters(ctx.handle);
    auto* sentinel = reinterpret_cast<ma_buffer*>(uintptr_t{0x40});
    ma_buffer* refused = sentinel;
    CHECK(ma_buffer_zeros(ctx.handle, logical(17), &refused) == MA_EOOM && refused == sentinel);
    CHECK(cache_limit(ctx.handle) == 4 * page && memory(ctx.handle).reserved_bytes == 0);
    CHECK(counters(ctx.handle).native_allocations == before.native_allocations);

    // Importing a tiny slice temporarily admits the entire foreign capacity.
    // That borrowed storage must not raise the owned-storage cache target.
    Bytes source(10 * page, 0x31);
    unsigned refs = 1;
    ma_buffer_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = MA_BUFFER_ABI_VERSION;
    view.kind = MA_BUFFER_CPU;
    view.flags = MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE | MA_BUFFER_PRODUCER_COMPLETE;
    view.allocation_id = 1000000;
    view.host_base = source.data();
    view.byte_length = 64;
    view.capacity = source.size();
    view.owner = &refs;
    view.retain = [](void* owner) { ++*static_cast<unsigned*>(owner); };
    view.release = [](void* owner) { --*static_cast<unsigned*>(owner); };
    ma_import_result imported{};
    CHECK(ma_buffer_import(ctx.handle, &view, MA_COPY_ALWAYS, &imported) == MA_OK);
    CHECK(refs == 1 && imported.copied_bytes == 64 && imported.borrowed_bytes == 0);
    CHECK(bytes(imported.buffer) == Bytes(64, 0x31));
    CHECK(memory(ctx.handle).owned_bytes == page && memory(ctx.handle).borrowed_bytes == 0);
    CHECK(cache_limit(ctx.handle) == 4 * page);
    ma_buffer_release(imported.buffer);
}

void automatic_ceiling_and_explicit_limits() {
    auto* ctx = create(MA_BUFFER_METAL, 20 * page, 0, 4 * page);
    CHECK(cache_limit(ctx) == 4 * page); // available budget, after external headroom
    auto* large = zeros(ctx, logical(9));
    CHECK(cache_limit(ctx) == 8 * page); // at most half of the sixteen available pages
    ma_buffer_release(large);
    CHECK(memory(ctx).cached_bytes == 0); // one buffer larger than the ceiling

    CHECK(ma_context_set_cache_limit(ctx, 3 * page) == MA_OK);
    ma_buffer_release(zeros(ctx, logical(7)));
    CHECK(cache_limit(ctx) == 3 * page && memory(ctx).cached_bytes == 0);
    CHECK(ma_context_trim(ctx) == MA_OK && cache_limit(ctx) == 3 * page);
    CHECK(ma_context_set_cache_limit(ctx, 0) == MA_OK);
    ma_buffer_release(zeros(ctx, logical(9)));
    CHECK(cache_limit(ctx) == 0 && memory(ctx).cached_bytes == 0);

    // Explicit limits above the automatic ceiling keep their existing meaning.
    CHECK(ma_context_set_cache_limit(ctx, 10 * page) == MA_OK);
    ma_buffer_release(zeros(ctx, logical(9)));
    CHECK(cache_limit(ctx) == 10 * page && memory(ctx).cached_bytes == 9 * page);
    CHECK(ma_context_trim(ctx) == MA_OK && memory(ctx).total_bytes == 4 * page);
    ma_context_release(ctx);
}

void automatic_growth_preserves_live_exports() {
    Context ctx(MA_BUFFER_METAL, 16 * page);
    auto* first = zeros(ctx.handle, logical(5));
    const auto original = backing(first).metal;
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(first, &exported) == MA_OK);
    ma_buffer_release(first);
    CHECK(cache_limit(ctx.handle) == 5 * page && memory(ctx.handle).cached_bytes == 0);
    auto* second = zeros(ctx.handle, logical(5));
    CHECK(backing(second).metal != original && cache_limit(ctx.handle) == 8 * page);
    CHECK(memory(ctx.handle).owned_bytes == 10 * page && memory(ctx.handle).cached_bytes == 0);
    exported.release(exported.owner);
    CHECK(memory(ctx.handle).owned_bytes == 5 * page && memory(ctx.handle).cached_bytes == 5 * page);
    auto* third = zeros(ctx.handle, logical(5));
    CHECK(backing(third).metal == original && memory(ctx.handle).cached_bytes == 0);
    CHECK(memory(ctx.handle).owned_bytes == 10 * page);
    ma_buffer_release(second);
    ma_buffer_release(third);
    CHECK(memory(ctx.handle).cached_bytes == 5 * page && cache_limit(ctx.handle) == 8 * page);
}

void reuse_by_capacity() {
    Context ctx(MA_BUFFER_METAL);
    const auto start = counters(ctx.handle);
    auto* first = zeros(ctx.handle, logical(3));
    const auto original = backing(first);
    CHECK(original.capacity == 3 * page);
    ma_buffer_release(first);
    auto info = memory(ctx.handle);
    CHECK(info.owned_bytes == 0 && info.cached_bytes == 3 * page && info.allocation_count == 0);
    CHECK(info.total_bytes == 3 * page && info.reserved_bytes == 0);

    // The same page-rounded capacity is served from the cache under a new identity.
    auto* second = zeros(ctx.handle, logical(3) - 100);
    const auto reused = backing(second);
    CHECK(reused.metal == original.metal && reused.host == original.host && reused.capacity == 3 * page);
    CHECK(reused.id != original.id);
    auto after = counters(ctx.handle);
    CHECK(after.native_allocations == start.native_allocations + 1 && after.cached_reuses == start.cached_reuses + 1);
    info = memory(ctx.handle);
    CHECK(info.cached_bytes == 0 && info.owned_bytes == 3 * page && info.allocation_count == 1);

    // Another capacity allocates natively, even with a larger buffer cached.
    ma_buffer_release(second);
    auto* smaller = zeros(ctx.handle, logical(2));
    CHECK(backing(smaller).metal != original.metal);
    after = counters(ctx.handle);
    CHECK(after.native_allocations == start.native_allocations + 2 && after.cached_reuses == start.cached_reuses + 1);
    ma_buffer_release(smaller);
    CHECK(memory(ctx.handle).cached_bytes == 5 * page);

    // Among equal capacities, the most recently cached buffer is reused first.
    auto* a = zeros(ctx.handle, logical(1));
    auto* b = zeros(ctx.handle, logical(1));
    const auto newest = backing(b).metal;
    ma_buffer_release(a);
    ma_buffer_release(b);
    auto* c = zeros(ctx.handle, logical(1));
    CHECK(backing(c).metal == newest);
    ma_buffer_release(c);
}

void reused_storage_is_reinitialized() {
    Context ctx(MA_BUFFER_METAL);
    const Bytes dirty(logical(2), 0x5a);
    auto* first = copy(ctx.handle, dirty);
    const auto original = backing(first);
    CHECK(all_equal(original.all.data() + dirty.size(), original.all.data() + original.capacity, 0));
    ma_buffer_release(first);

    // A shorter zeroed request reads zero across the whole capacity, including
    // formerly dirty bytes that are now padding.
    auto* zeroed = zeros(ctx.handle, logical(2) - 5000);
    const auto cleared = backing(zeroed);
    CHECK(cleared.metal == original.metal && all_equal(cleared.all.data(), cleared.all.data() + cleared.capacity, 0));
    ma_buffer_release(zeroed);

    // A shorter copy rewrites its bytes; stale bytes beyond it become zero padding.
    ma_buffer_release(copy(ctx.handle, dirty));
    const Bytes shorter(logical(2) - 5000, 0x11);
    auto* rewritten = copy(ctx.handle, shorter);
    const auto padded = backing(rewritten);
    CHECK(padded.metal == original.metal && padded.capacity == 2 * page);
    CHECK(bytes(rewritten) == shorter);
    CHECK(all_equal(padded.all.data() + shorter.size(), padded.all.data() + padded.capacity, 0));
    ma_buffer_release(rewritten);
}

// Poison fills storage a producer promised to overwrite; correct producers
// hide it completely, and zeroed storage is unaffected.
void poison_is_invisible_to_complete_producers(uint32_t kind) {
    Context ctx(kind, 64 << 20, MA_CONTEXT_POISON_UNWRITTEN);
    const Bytes data(5000, 0x3c);
    for (int round = 0; round < 3; ++round) { // fresh, then reused (Metal)
        auto* copied = copy(ctx.handle, data);
        const auto view = backing(copied);
        CHECK(bytes(copied) == data && all_equal(view.all.data() + data.size(), view.all.data() + view.capacity, 0));
        ma_buffer_release(copied);
        auto* zeroed = zeros(ctx.handle, data.size());
        const auto cleared = backing(zeroed);
        CHECK(all_equal(cleared.all.data(), cleared.all.data() + cleared.capacity, 0));
        ma_buffer_release(zeroed);
    }
    // Native CPU primitives write every output byte.
    const std::vector<uint64_t> values{5, 1, 4, 2, 3};
    const Bytes raw(reinterpret_cast<const uint8_t*>(values.data()),
                    reinterpret_cast<const uint8_t*>(values.data() + values.size()));
    auto* input = copy(ctx.handle, raw);
    ma_buffer* scanned = nullptr;
    CHECK(ma_cpu_exclusive_scan_u64(ctx.handle, input, 0, 5, 1, MA_EXECUTION_CPU, &scanned) == MA_OK);
    const std::vector<uint64_t> prefixes{0, 5, 6, 10, 12, 15};
    CHECK(bytes(scanned) == Bytes(reinterpret_cast<const uint8_t*>(prefixes.data()),
                                  reinterpret_cast<const uint8_t*>(prefixes.data() + prefixes.size())));
    ma_fixed_width_view keys{sizeof(keys), MA_RUNTIME_ABI_VERSION, input, nullptr, 0, 0, 5, 8, 0};
    ma_sort_pairs_result sorted{};
    CHECK(ma_cpu_sort_pairs(ctx.handle, &keys, nullptr, 3, MA_EXECUTION_CPU, &sorted) == MA_OK);
    const std::vector<uint64_t> order{1, 3, 4, 2, 0};
    CHECK(bytes(sorted.values) == Bytes(reinterpret_cast<const uint8_t*>(order.data()),
                                        reinterpret_cast<const uint8_t*>(order.data() + order.size())));
    for (auto* buffer : {input, scanned, sorted.keys, sorted.values}) ma_buffer_release(buffer);
}

void eviction_under_budget_pressure() {
    Context ctx(MA_BUFFER_METAL, 10 * page);
    CHECK(ma_context_set_cache_limit(ctx.handle, 10 * page) == MA_OK);
    std::vector<const void*> cached;
    std::vector<ma_buffer*> held;
    for (int index = 0; index < 4; ++index) {
        held.push_back(zeros(ctx.handle, logical(2)));
        cached.push_back(backing(held.back()).metal);
    }
    for (auto* buffer : held) ma_buffer_release(buffer); // cached oldest first: 0, 1, 2, 3
    CHECK(memory(ctx.handle).cached_bytes == 8 * page);

    // Six pages fit only after evicting the two least recently cached buffers.
    auto* big = zeros(ctx.handle, logical(6));
    auto info = memory(ctx.handle);
    CHECK(info.cached_bytes == 4 * page && info.owned_bytes == 6 * page && info.total_bytes == 10 * page);
    // Admission precedes reuse: this reservation evicts buffer 2, then the
    // allocation reuses buffer 3, the most recently cached.
    auto* again = zeros(ctx.handle, logical(2));
    CHECK(backing(again).metal == cached[3]);
    info = memory(ctx.handle);
    CHECK(info.cached_bytes == 0 && info.owned_bytes == 8 * page && info.total_bytes == 8 * page);
    const auto before_next = counters(ctx.handle);
    auto* next = zeros(ctx.handle, logical(2)); // nothing cached: a native allocation
    CHECK(counters(ctx.handle).native_allocations == before_next.native_allocations + 1);
    info = memory(ctx.handle);
    CHECK(info.cached_bytes == 0 && info.owned_bytes == 10 * page);

    // With nothing left to evict, admission fails and changes nothing.
    ma_buffer* refused = reinterpret_cast<ma_buffer*>(uintptr_t{0x10});
    CHECK(ma_buffer_zeros(ctx.handle, 1, &refused) == MA_EOOM && refused == reinterpret_cast<ma_buffer*>(uintptr_t{0x10}));
    info = memory(ctx.handle);
    CHECK(info.owned_bytes == 10 * page && info.reserved_bytes == 0 && info.peak_bytes == 10 * page);
    for (auto* buffer : {big, again, next}) ma_buffer_release(buffer);
    info = memory(ctx.handle);
    CHECK(info.owned_bytes == 0 && info.cached_bytes == 10 * page && info.allocation_count == 0);
}

void cache_limit_bounds_idle_storage() {
    Context ctx(MA_BUFFER_METAL);
    CHECK(ma_context_set_cache_limit(ctx.handle, 3 * page) == MA_OK);
    auto* a = zeros(ctx.handle, logical(2));
    auto* b = zeros(ctx.handle, logical(2));
    const auto kept = backing(b).metal;
    ma_buffer_release(a);
    ma_buffer_release(b); // evicts a to stay within three pages
    CHECK(memory(ctx.handle).cached_bytes == 2 * page);
    auto* reused = zeros(ctx.handle, logical(2));
    CHECK(backing(reused).metal == kept);
    ma_buffer_release(reused);

    // A buffer larger than the limit is freed rather than cached.
    ma_buffer_release(zeros(ctx.handle, logical(4)));
    CHECK(memory(ctx.handle).cached_bytes == 2 * page);
    // Shrinking the limit evicts down to it; zero disables caching.
    CHECK(ma_context_set_cache_limit(ctx.handle, page) == MA_OK);
    CHECK(memory(ctx.handle).cached_bytes == 0 && memory(ctx.handle).total_bytes == 0);
    CHECK(ma_context_set_cache_limit(ctx.handle, 0) == MA_OK);
    const auto before = counters(ctx.handle);
    for (int round = 0; round < 3; ++round) ma_buffer_release(zeros(ctx.handle, logical(1)));
    const auto after = counters(ctx.handle);
    CHECK(after.native_allocations == before.native_allocations + 3 && after.cached_reuses == before.cached_reuses);
    CHECK(memory(ctx.handle).total_bytes == 0);
}

void trim_and_context_release() {
    auto* ctx = create(MA_BUFFER_METAL, 64 << 20);
    for (uint64_t pages = 1; pages <= 3; ++pages) ma_buffer_release(zeros(ctx, logical(pages)));
    CHECK(memory(ctx).cached_bytes == 6 * page);
    CHECK(ma_context_trim(ctx) == MA_OK);
    auto info = memory(ctx);
    CHECK(info.cached_bytes == 0 && info.total_bytes == 0);

    // Releasing the context frees its cache; surviving buffers free directly later.
    const Bytes pattern(3000, 0x77);
    auto* survivor = copy(ctx, pattern);
    ma_buffer_release(zeros(ctx, logical(2)));
    ma_context_release(ctx);
    CHECK(bytes(survivor) == pattern);
    ma_buffer_release(survivor);
}

void live_views_are_never_cached() {
    Context ctx(MA_BUFFER_METAL);
    auto* owner = zeros(ctx.handle, logical(2));
    const auto original = backing(owner).metal;
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(owner, &exported) == MA_OK);
    ma_buffer* slice = nullptr;
    CHECK(ma_buffer_slice(owner, 64, 128, &slice) == MA_OK);
    ma_buffer_release(owner);
    // The export and the slice keep the allocation live: nothing to reuse.
    auto* fresh = zeros(ctx.handle, logical(2));
    CHECK(backing(fresh).metal != original);
    exported.release(exported.owner);
    auto* still = zeros(ctx.handle, logical(2));
    CHECK(backing(still).metal != original);
    ma_buffer_release(slice);
    auto* reused = zeros(ctx.handle, logical(2));
    CHECK(backing(reused).metal == original);
    for (auto* buffer : {fresh, still, reused}) ma_buffer_release(buffer);
}

void concurrent_reuse_never_aliases_live_buffers() {
    Context ctx(MA_BUFFER_METAL, 1ull << 30);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int thread = 0; thread < 8; ++thread)
        threads.emplace_back([&, thread] {
            ma_buffer* previous = nullptr;
            Bytes expected;
            for (int round = 0; round < 300; ++round) {
                const Bytes data(logical(1 + round % 3), static_cast<uint8_t>(thread * 31 + round));
                ma_buffer* current = nullptr;
                if (ma_buffer_copy_from_host(ctx.handle, data.data(), data.size(), &current) != MA_OK) {
                    failures.fetch_add(1);
                    break;
                }
                // Neither the new buffer nor the one still held may share storage.
                if (bytes(current) != data || (previous && bytes(previous) != expected)) failures.fetch_add(1);
                ma_buffer_release(previous);
                previous = current;
                expected = data;
            }
            ma_buffer_release(previous);
        });
    for (auto& thread : threads) thread.join();
    CHECK(failures.load() == 0);
    const auto info = memory(ctx.handle);
    CHECK(info.owned_bytes == 0 && info.reserved_bytes == 0 && info.allocation_count == 0);
    CHECK(info.cached_bytes <= cache_limit(ctx.handle) && info.total_bytes == info.cached_bytes);
    CHECK(counters(ctx.handle).cached_reuses > 0);
}

void fork_leaves_the_cache_alone() {
    Context ctx(MA_BUFFER_METAL);
    auto* first = zeros(ctx.handle, logical(2));
    const auto original = backing(first).metal;
    ma_buffer_release(first);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(10);
        auto* sentinel = reinterpret_cast<ma_buffer*>(uintptr_t{0x20});
        ma_buffer* out = sentinel;
        CHECK(ma_buffer_zeros(ctx.handle, logical(2), &out) == MA_ESTATE && out == sentinel);
        CHECK(ma_context_trim(ctx.handle) == MA_ESTATE);
        CHECK(ma_context_set_cache_limit(ctx.handle, 0) == MA_ESTATE);
        auto* fresh = create(MA_BUFFER_METAL, 1 << 20);
        CHECK(ma_buffer_zeros(fresh, 64, &out) == MA_ESTATE && out == sentinel);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    auto* reused = zeros(ctx.handle, logical(2));
    CHECK(backing(reused).metal == original);
    ma_buffer_release(reused);
}

// host_fill_bytes counts what the host zero-fills: a zeroed buffer's whole
// capacity, only the padding of a complete producer's buffer, again when
// storage is served from the cache, and never the test-only poison.
void host_fill_bytes_count_zeroing(uint32_t kind) {
    for (const uint32_t flags : {0u, uint32_t{MA_CONTEXT_POISON_UNWRITTEN}}) {
        Context ctx(kind, 64 << 20, flags);
        const uint64_t start = counters(ctx.handle).host_fill_bytes;
        const uint64_t owned = memory(ctx.handle).owned_bytes;
        ma_buffer* zeroed = zeros(ctx.handle, 1000);
        const uint64_t capacity = memory(ctx.handle).owned_bytes - owned;
        CHECK(capacity >= 1000 && counters(ctx.handle).host_fill_bytes == start + capacity);
        const Bytes data(1000, 0x5a);
        ma_buffer* copied = copy(ctx.handle, data);
        CHECK(counters(ctx.handle).host_fill_bytes == start + capacity + (capacity - data.size()));
        ma_buffer_release(zeroed);
        ma_buffer* again = zeros(ctx.handle, 1000); // Metal: the released buffer, from the cache
        CHECK(counters(ctx.handle).host_fill_bytes == start + 2 * capacity + (capacity - data.size()));
        ma_buffer_release(again);
        ma_buffer_release(copied);
    }
}

void cpu_storage_never_caches() {
    Context ctx(MA_BUFFER_CPU);
    CHECK(cache_limit(ctx.handle) == 0);
    CHECK(ma_context_set_cache_limit(ctx.handle, page) == MA_ENOTSUP && cache_limit(ctx.handle) == 0);
    CHECK(ma_context_set_cache_limit(ctx.handle, 0) == MA_OK && ma_context_trim(ctx.handle) == MA_OK);
    const auto before = counters(ctx.handle);
    for (int round = 0; round < 3; ++round) ma_buffer_release(zeros(ctx.handle, 1000));
    const auto after = counters(ctx.handle);
    CHECK(after.native_allocations == before.native_allocations + 3 && after.cached_reuses == 0);
    const auto info = memory(ctx.handle);
    CHECK(info.cached_bytes == 0 && info.total_bytes == 0);
}

void arena_slab_scratch_suballocation() {
    constexpr uint64_t slab_bytes = 256u << 10;
    Context ctx(MA_BUFFER_METAL, 64 << 20);
    const auto before = counters(ctx.handle);
    auto s1 = ma::detail::allocate_scratch(ctx.handle, 12, ma::detail::Fill::zero);
    auto s2 = ma::detail::allocate_scratch(ctx.handle, 300, ma::detail::Fill::zero);
    auto s3 = ma::detail::allocate_scratch(ctx.handle, 4096, ma::detail::Fill::zero);
    CHECK(ma::detail::is_scratch_slice(s1.get()) && ma::detail::is_scratch_slice(s2.get()) &&
          ma::detail::is_scratch_slice(s3.get()));
    const auto v1 = ma::detail::device_view(s1.get(), ctx.handle);
    const auto v2 = ma::detail::device_view(s2.get(), ctx.handle);
    const auto v3 = ma::detail::device_view(s3.get(), ctx.handle);
    CHECK(v1.resource == v2.resource && v2.resource == v3.resource);
    CHECK(v1.offset == 0 && v2.offset == 256 && v3.offset == 768);
    CHECK(v1.offset % 256 == 0 && v2.offset % 256 == 0 && v3.offset % 256 == 0);
    const auto active = memory(ctx.handle);
    CHECK(active.owned_bytes == slab_bytes && active.cached_bytes == 0 && active.allocation_count == 3);
    const auto mid = counters(ctx.handle);
    CHECK(mid.native_allocations == before.native_allocations + 1 && mid.cached_reuses == before.cached_reuses + 2);

    // Releasing partial slices keeps the 256 KiB slab active in owned_bytes.
    s1.reset();
    s2.reset();
    CHECK(memory(ctx.handle).owned_bytes == slab_bytes && memory(ctx.handle).cached_bytes == 0);
    // Releasing the final slice transitions the slab to cached_bytes.
    s3.reset();
    CHECK(memory(ctx.handle).owned_bytes == 0 && memory(ctx.handle).cached_bytes == slab_bytes);

    // Next scratch slice checks out the cached slab and resets bump to offset 0.
    auto s4 = ma::detail::allocate_scratch(ctx.handle, 64, ma::detail::Fill::zero);
    const auto v4 = ma::detail::device_view(s4.get(), ctx.handle);
    CHECK(v4.resource == v1.resource && v4.offset == 0);
    CHECK(counters(ctx.handle).native_allocations == mid.native_allocations &&
          counters(ctx.handle).cached_reuses == mid.cached_reuses + 1);
    s4.reset();

    // Mid-size slices (32 KiB < size <= 256 KiB) use the 2 MiB ArenaSlab tier when headroom >= 48 MiB,
    // while allocations above the 256 KiB slice cap bypass ArenaSlab.
    auto mid_large = ma::detail::allocate_scratch(ctx.handle, 40000, ma::detail::Fill::zero);
    CHECK(ma::detail::is_scratch_slice(mid_large.get()));
    mid_large.reset();
    auto large = ma::detail::allocate_scratch(ctx.handle, 300000, ma::detail::Fill::zero);
    CHECK(!ma::detail::is_scratch_slice(large.get()));
    large.reset();

    // Cache limit below 256 KiB evicts the idle slab and routes scratch to page allocations.
    CHECK(ma_context_set_cache_limit(ctx.handle, 2 * page) == MA_OK);
    auto non_slab = ma::detail::allocate_scratch(ctx.handle, 32, ma::detail::Fill::zero);
    CHECK(!ma::detail::is_scratch_slice(non_slab.get()));
    non_slab.reset();
    CHECK(ma_context_trim(ctx.handle) == MA_OK && memory(ctx.handle).cached_bytes == 0);

    // Tight context (< 4 MiB total headroom) also bypasses ArenaSlab cleanly.
    Context tight(MA_BUFFER_METAL, 2u << 20);
    auto tight_scratch = ma::detail::allocate_scratch(tight.handle, 32, ma::detail::Fill::zero);
    CHECK(!ma::detail::is_scratch_slice(tight_scratch.get()));
}

void bounded_overfit_reuse() {
    Context ctx(MA_BUFFER_METAL, 64 << 20);
    const uint64_t cap_100 = 1u << 20;                  // 1.00 MiB
    const uint64_t cap_125 = 5 * (1u << 18);            // 1.25 MiB (<= 1.5x of 1 MiB)
    const uint64_t cap_1375 = 11 * (1u << 17);          // 1.375 MiB
    const uint64_t cap_175 = 7 * (1u << 18);            // 1.75 MiB (> 1.5x of 1 MiB)
    CHECK(cap_100 % page == 0 && cap_125 % page == 0 && cap_1375 % page == 0 && cap_175 % page == 0);

    auto* b1375 = copy(ctx.handle, Bytes(cap_1375 - 64, 0x33));
    auto* b125_a = copy(ctx.handle, Bytes(cap_125 - 64, 0x44));
    auto* b125_b = copy(ctx.handle, Bytes(cap_125 - 64, 0x55));
    const void* metal_125_b = backing(b125_b).metal;
    ma_buffer_release(b1375);
    ma_buffer_release(b125_a);
    ma_buffer_release(b125_b); // MRU at the smallest >= 1 MiB over-fit bucket (1.25 MiB)

    const auto before = counters(ctx.handle);
    auto* reused = zeros(ctx.handle, cap_100 - 64);
    const auto after = counters(ctx.handle);
    CHECK(after.native_allocations == before.native_allocations && after.cached_reuses == before.cached_reuses + 1);
    CHECK(backing(reused).metal == metal_125_b);
    CHECK(backing(reused).capacity == cap_125);
    // Deterministic logical capacity for Arrow accounting, physical capacity for memory budget.
    CHECK(ma::detail::owned_capacity(reused) == cap_100);
    CHECK(memory(ctx.handle).owned_bytes == cap_125);
    const auto zero_bytes = bytes(reused);
    CHECK(zero_bytes.size() == cap_100 - 64 && all_equal(zero_bytes.data(), zero_bytes.data() + zero_bytes.size(), 0));
    ma_buffer_release(reused);

    // > 1.5x cached buffer (1.75 MiB) must NOT over-fit a 1.0 MiB request.
    CHECK(ma_context_trim(ctx.handle) == MA_OK);
    ma_buffer_release(zeros(ctx.handle, cap_175 - 64));
    const auto before_miss = counters(ctx.handle);
    auto* exact_100 = zeros(ctx.handle, cap_100 - 64);
    const auto after_miss = counters(ctx.handle);
    CHECK(after_miss.native_allocations == before_miss.native_allocations + 1 &&
          after_miss.cached_reuses == before_miss.cached_reuses);
    CHECK(backing(exact_100).capacity == cap_100);
    ma_buffer_release(exact_100);

    // >= 64 KiB allocations participate in <= 1.5x bounded over-fit (768 KiB serves 512 KiB).
    CHECK(ma_context_trim(ctx.handle) == MA_OK);
    const uint64_t cap_768k = 3 * (1u << 18), cap_512k = 2 * (1u << 18);
    ma_buffer_release(zeros(ctx.handle, cap_768k - 64));
    const auto before_mid = counters(ctx.handle);
    auto* fit_512k = zeros(ctx.handle, cap_512k - 64);
    const auto after_mid = counters(ctx.handle);
    CHECK(after_mid.native_allocations == before_mid.native_allocations &&
          after_mid.cached_reuses == before_mid.cached_reuses + 1);
    CHECK(backing(fit_512k).capacity == cap_768k);
    CHECK(ma::detail::owned_capacity(fit_512k) == cap_512k);
    ma_buffer_release(fit_512k);

    // < 64 KiB allocations remain exact-capacity only (48 KiB does not serve 32 KiB).
    CHECK(ma_context_trim(ctx.handle) == MA_OK);
    const uint64_t cap_48k = 3 * (1u << 14), cap_32k = 2 * (1u << 14);
    ma_buffer_release(zeros(ctx.handle, cap_48k - 64));
    const auto before_small = counters(ctx.handle);
    auto* exact_32k = zeros(ctx.handle, cap_32k - 64);
    const auto after_small = counters(ctx.handle);
    CHECK(after_small.native_allocations == before_small.native_allocations + 1 &&
          after_small.cached_reuses == before_small.cached_reuses);
    CHECK(backing(exact_32k).capacity == cap_32k);
    ma_buffer_release(exact_32k);
}

void metal_export_and_import_with_completion_event() {
    Context producer(MA_BUFFER_METAL, 64 << 20);
    Context consumer(MA_BUFFER_METAL, 64 << 20);
    constexpr uint64_t n = 262144;
    std::vector<uint64_t> ones(n, 1);
    ma_buffer* src = nullptr;
    CHECK(ma_buffer_copy_from_host(producer.handle, ones.data(), n * sizeof(uint64_t), &src) == MA_OK);

    // GPU exclusive scan commits asynchronously via MTLSharedEvent.
    ma_buffer* scanned = nullptr;
    CHECK(ma_cpu_exclusive_scan_u64(producer.handle, src, 0, n, 0, MA_EXECUTION_GPU, &scanned) == MA_OK);
    ma_buffer_release(src);

    // Export immediately before any host read: descriptor exposes MA_BUFFER_METAL + event.
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(scanned, &exported) == MA_OK);
    CHECK(exported.kind == MA_BUFFER_METAL && exported.metal_buffer != nullptr);
    if (!(exported.flags & MA_BUFFER_PRODUCER_COMPLETE))
        CHECK(exported.completion_event != nullptr && exported.completion_value > 0);

    // Reject malformed incomplete MA_BUFFER_METAL descriptors without an event/ticket.
    ma_buffer_view bad = exported;
    bad.flags &= ~uint32_t{MA_BUFFER_PRODUCER_COMPLETE};
    bad.completion_event = nullptr;
    ma_import_result rejected{};
    CHECK(ma_buffer_import(consumer.handle, &bad, MA_COPY_NEVER, &rejected) == MA_EINVAL);

    // Zero-copy import into a second Metal context and chain a second GPU scan via encodeWait.
    ma_import_result imported{};
    CHECK(ma_buffer_import(consumer.handle, &exported, MA_COPY_NEVER, &imported) == MA_OK);
    exported.release(exported.owner);
    ma_buffer_release(scanned);
    CHECK(imported.copied_bytes == 0 && imported.borrowed_bytes == exported.capacity);

    ma_buffer* scanned_twice = nullptr;
    CHECK(ma_cpu_exclusive_scan_u64(consumer.handle, imported.buffer, 0, n, 0, MA_EXECUTION_GPU, &scanned_twice) == MA_OK);
    ma_buffer_release(imported.buffer);

    const void* raw_out = nullptr;
    uint64_t out_bytes = 0;
    CHECK(ma_buffer_data(scanned_twice, &raw_out, &out_bytes) == MA_OK && out_bytes == n * sizeof(uint64_t));
    const auto* got = static_cast<const uint64_t*>(raw_out);
    for (uint64_t k = 0; k < n; k += 4093)
        CHECK(got[k] == (k * (k - 1)) / 2);
    CHECK(got[n - 1] == ((n - 1) * (n - 2)) / 2);
    ma_buffer_release(scanned_twice);
}
} // namespace

int main(int argc, char** argv) {
    const bool metal = argc == 2 && std::strcmp(argv[1], "--metal") == 0;
    cpu_storage_never_caches();
    poison_is_invisible_to_complete_producers(MA_BUFFER_CPU);
    host_fill_bytes_count_zeroing(MA_BUFFER_CPU);
    if (!metal) {
        std::puts("CPU storage never caches buffers; poison stays invisible to complete producers");
        return 0;
    }
    limits_and_options();
    automatic_limit_retains_a_multiphase_working_set();
    automatic_limit_excludes_reservations_and_foreign_storage();
    automatic_ceiling_and_explicit_limits();
    automatic_growth_preserves_live_exports();
    reuse_by_capacity();
    reused_storage_is_reinitialized();
    poison_is_invisible_to_complete_producers(MA_BUFFER_METAL);
    host_fill_bytes_count_zeroing(MA_BUFFER_METAL);
    eviction_under_budget_pressure();
    cache_limit_bounds_idle_storage();
    trim_and_context_release();
    live_views_are_never_cached();
    concurrent_reuse_never_aliases_live_buffers();
    fork_leaves_the_cache_alone();
    arena_slab_scratch_suballocation();
    bounded_overfit_reuse();
    metal_export_and_import_with_completion_event();
    std::puts("Metal buffer cache reuse, re-initialization, accounting, eviction and lifetime checks passed");
}
