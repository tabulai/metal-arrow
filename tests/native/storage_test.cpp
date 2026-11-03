#include "ma_runtime.h"
#include "ma/detail/storage.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "storage failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static ma_context* context(uint64_t limit = 1 << 20, uint64_t external = 0) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_CPU;
    options.memory_limit_bytes = limit;
    options.external_reservation_bytes = external;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
static ma_memory_info memory(ma_context* ctx) {
    ma_memory_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &result) == MA_OK);
    CHECK(result.total_bytes == result.owned_bytes + result.borrowed_bytes + result.reserved_bytes + result.external_bytes);
    CHECK(result.total_bytes <= result.limit_bytes && result.peak_bytes <= result.limit_bytes);
    CHECK(result.cached_bytes == 0 && result.scratch_bytes == 0 && !result.external_accounting_complete);
    return result;
}
static void bytes_equal(ma_buffer* buffer, const void* expected, uint64_t size) {
    const void* data = nullptr;
    uint64_t actual = 999;
    CHECK(ma_buffer_data(buffer, &data, &actual) == MA_OK);
    CHECK(actual == size);
    CHECK(!size || std::memcmp(data, expected, static_cast<size_t>(size)) == 0);
}
struct Owner {
    std::atomic<unsigned> refs{1}, retained{0}, released{0};
    ma_context* reenter = nullptr;
};
static void retain(void* pointer) {
    auto& owner = *static_cast<Owner*>(pointer);
    if (owner.reenter) (void)memory(owner.reenter);
    ++owner.refs;
    ++owner.retained;
}
static void release(void* pointer) {
    auto& owner = *static_cast<Owner*>(pointer);
    if (owner.reenter) (void)memory(owner.reenter);
    --owner.refs;
    ++owner.released;
}
static ma_buffer_view foreign(Owner& owner, void* base, uint64_t capacity, uint64_t offset,
                              uint64_t length, uint64_t id = 1000000) {
    ma_buffer_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = MA_BUFFER_ABI_VERSION;
    view.kind = MA_BUFFER_CPU;
    view.flags = MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE | MA_BUFFER_PRODUCER_COMPLETE;
    view.allocation_id = id;
    view.host_base = base;
    view.byte_offset = offset;
    view.byte_length = length;
    view.capacity = capacity;
    view.owner = &owner;
    view.retain = retain;
    view.release = release;
    return view;
}

static void owned_storage_and_aliases() {
    auto* ctx = context(512, 64);
    CHECK(memory(ctx).total_bytes == 64);
    std::array<unsigned char, 65> input{};
    for (size_t index = 0; index < input.size(); ++index) input[index] = static_cast<unsigned char>(index + 1);
    ma_buffer* buffer = nullptr;
    CHECK(ma_buffer_copy_from_host(ctx, input.data(), input.size(), &buffer) == MA_OK);
    bytes_equal(buffer, input.data(), input.size());
    ma_buffer_view whole{};
    CHECK(ma_buffer_export(buffer, &whole) == MA_OK);
    CHECK(whole.capacity == 192 && whole.byte_offset == 0);
    CHECK(reinterpret_cast<uintptr_t>(whole.host_base) % 64 == 0);
    CHECK(ma_buffer_validate(&whole, 64) == MA_OK);
    const auto* data = static_cast<const unsigned char*>(whole.host_base);
    for (uint64_t index = input.size(); index < whole.capacity; ++index) CHECK(data[index] == 0);
    auto accounting = memory(ctx);
    CHECK(accounting.owned_bytes == 192 && accounting.allocation_count == 1);
    ma_buffer* slice = nullptr;
    CHECK(ma_buffer_slice(buffer, 3, 7, &slice) == MA_OK);
    ma_buffer* nested = nullptr;
    CHECK(ma_buffer_slice(slice, 2, 4, &nested) == MA_OK);
    bytes_equal(nested, input.data() + 5, 4);
    ma_buffer_view view{};
    CHECK(ma_buffer_export(nested, &view) == MA_OK);
    CHECK(view.allocation_id == whole.allocation_id && view.host_base == whole.host_base);
    CHECK(view.byte_offset == 5 && view.byte_length == 4 && view.capacity == whole.capacity);
    ma_import_result imported{};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_NEVER, &imported) == MA_OK);
    CHECK(imported.copied_bytes == 0 && imported.borrowed_bytes == 192);
    CHECK(memory(ctx).owned_bytes == 192 && memory(ctx).borrowed_bytes == 0);
    ma_buffer_release(imported.buffer);
    ma_buffer_release(nested);
    ma_buffer_release(slice);
    ma_buffer_release(buffer);
    whole.release(whole.owner);
    CHECK(memory(ctx).owned_bytes == 192); // the last export pins the allocation
    ma_context_release(ctx);
    CHECK(std::memcmp(static_cast<unsigned char*>(view.host_base) + view.byte_offset, input.data() + 5, 4) == 0);
    view.retain(view.owner);
    view.release(view.owner);
    view.release(view.owner);
}

static void foreign_borrow_and_snapshot() {
    std::array<unsigned char, 64> input{};
    for (size_t index = 0; index < input.size(); ++index) input[index] = static_cast<unsigned char>(index + 17);
    auto* ctx = context(256);
    Owner owner;
    owner.reenter = ctx; // callbacks must run outside the accounting mutex
    auto view = foreign(owner, input.data(), input.size(), 7, 9);
    ma_import_result first{}, second{};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_NEVER, &first) == MA_OK);
    view.byte_offset = 9;
    view.byte_length = 7;
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_AUTO, &second) == MA_OK);
    CHECK(owner.refs == 2 && owner.retained == 1);
    CHECK(first.borrowed_bytes == 64 && first.copied_bytes == 0);
    CHECK(memory(ctx).borrowed_bytes == 64 && memory(ctx).allocation_count == 1);
    bytes_equal(first.buffer, input.data() + 7, 9);
    bytes_equal(second.buffer, input.data() + 9, 7);
    ma_buffer_release(first.buffer);
    ma_buffer_release(second.buffer);
    CHECK(owner.refs == 1 && owner.released == 1);
    CHECK(memory(ctx).total_bytes == 0);

    view.flags &= ~MA_BUFFER_IMMUTABLE;
    ma_import_result unchanged{reinterpret_cast<ma_buffer*>(uintptr_t{17}), 41, 42};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_NEVER, &unchanged) == MA_ENOTSUP);
    CHECK(unchanged.buffer == reinterpret_cast<ma_buffer*>(uintptr_t{17}) && unchanged.copied_bytes == 41 && unchanged.borrowed_bytes == 42);
    ma_import_result snapshot{};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_AUTO, &snapshot) == MA_OK);
    CHECK(snapshot.copied_bytes == 7 && snapshot.borrowed_bytes == 0 && owner.refs == 1);
    auto copied = std::array<unsigned char, 7>{};
    std::memcpy(copied.data(), input.data() + 9, copied.size());
    input[9] ^= 0xff;
    bytes_equal(snapshot.buffer, copied.data(), copied.size());
    auto accounting = memory(ctx);
    CHECK(accounting.owned_bytes == 128 && accounting.borrowed_bytes == 0 && accounting.peak_bytes == 192);
    ma_buffer_release(snapshot.buffer);
    CHECK(owner.retained == owner.released && memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

static void independent_exports_cross_context() {
    auto* source = context();
    auto* target = context(128);
    const unsigned char input[] = {4, 5, 6};
    ma_buffer* original = nullptr;
    CHECK(ma_buffer_copy_from_host(source, input, sizeof(input), &original) == MA_OK);
    ma_buffer_view left{}, right{};
    CHECK(ma_buffer_export(original, &left) == MA_OK);
    CHECK(ma_buffer_export(original, &right) == MA_OK);
    CHECK(left.owner != right.owner);
    ma_import_result a{}, b{};
    CHECK(ma_buffer_import(target, &left, MA_COPY_NEVER, &a) == MA_OK);
    CHECK(ma_buffer_import(target, &right, MA_COPY_NEVER, &b) == MA_OK);
    CHECK(memory(target).borrowed_bytes == 128 && memory(target).allocation_count == 1);
    left.release(left.owner);
    right.release(right.owner);
    ma_buffer_release(original);
    ma_context_release(source);
    bytes_equal(a.buffer, input, sizeof(input));
    ma_buffer_view propagated{};
    CHECK(ma_buffer_export(a.buffer, &propagated) == MA_OK);
    ma_import_result c{};
    CHECK(ma_buffer_import(target, &propagated, MA_COPY_NEVER, &c) == MA_OK);
    CHECK(memory(target).allocation_count == 1);
    propagated.release(propagated.owner);
    ma_buffer_release(a.buffer);
    ma_buffer_release(b.buffer);
    ma_buffer_release(c.buffer);
    CHECK(memory(target).total_bytes == 0);
    ma_context_release(target);
}

static void rejected_inputs_and_rollback() {
    auto* ctx = context(191);
    std::array<unsigned char, 64> bytes{};
    Owner owner;
    auto view = foreign(owner, bytes.data(), bytes.size(), 0, 3);
    ma_import_result output{reinterpret_cast<ma_buffer*>(uintptr_t{17}), 41, 42};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_ALWAYS, &output) == MA_EOOM);
    CHECK(output.buffer == reinterpret_cast<ma_buffer*>(uintptr_t{17}) && output.copied_bytes == 41 && output.borrowed_bytes == 42);
    CHECK(owner.refs == 1 && owner.retained == owner.released);
    CHECK(memory(ctx).total_bytes == 0 && memory(ctx).reserved_bytes == 0);

    ma_import_result borrowed{};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_NEVER, &borrowed) == MA_OK);
    std::array<unsigned char, 64> other{};
    auto collision = view;
    collision.host_base = other.data();
    CHECK(ma_buffer_import(ctx, &collision, MA_COPY_NEVER, &output) == MA_EINVAL);
    Owner other_owner;
    collision = view;
    collision.owner = &other_owner;
    CHECK(ma_buffer_import(ctx, &collision, MA_COPY_NEVER, &output) == MA_EINVAL);
    CHECK(other_owner.retained == 0);
    CHECK(memory(ctx).borrowed_bytes == 64 && owner.refs == 2);
    ma_buffer_release(borrowed.buffer);

    auto metal = view;
    metal.kind = MA_BUFFER_METAL;
    metal.device_id = 1;
    metal.metal_buffer = bytes.data();
    CHECK(ma_buffer_import(ctx, &metal, MA_COPY_ALWAYS, &output) == MA_ENOTSUP);
    view.byte_offset = 63;
    view.byte_length = 2;
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_AUTO, &output) == MA_EINVAL);
    view.byte_offset = UINT64_MAX;
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_AUTO, &output) == MA_EOVERFLOW);

    ma_buffer* sentinel = reinterpret_cast<ma_buffer*>(uintptr_t{17});
    CHECK(ma_buffer_zeros(ctx, UINT64_MAX, &sentinel) == MA_EOVERFLOW);
    CHECK(sentinel == reinterpret_cast<ma_buffer*>(uintptr_t{17}));
    CHECK(ma_buffer_zeros(ctx, 128, &sentinel) == MA_EOOM); // capacity 192
    CHECK(sentinel == reinterpret_cast<ma_buffer*>(uintptr_t{17}));
    char error[256]{};
    CHECK(ma_context_error_copy(ctx, error, sizeof(error)) == MA_OK && error[0]);
    char tiny = 'x';
    CHECK(ma_context_error_copy(ctx, &tiny, 1) == MA_EINVAL && tiny == 'x');
    char again[256]{};
    CHECK(ma_context_error_copy(ctx, again, sizeof(again)) == MA_OK && std::strcmp(error, again) == 0);
    CHECK(memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

static void empty_bounds_and_reservations() {
    auto* ctx = context(256);
    ma_buffer* empty = nullptr;
    CHECK(ma_buffer_copy_from_host(ctx, nullptr, 0, &empty) == MA_OK);
    CHECK(memory(ctx).owned_bytes == 64);
    ma_buffer* slice = nullptr;
    CHECK(ma_buffer_slice(empty, 0, 0, &slice) == MA_OK);
    bytes_equal(slice, nullptr, 0);
    ma_buffer* unchanged = empty;
    CHECK(ma_buffer_slice(empty, 0, 1, &unchanged) == MA_EINVAL && unchanged == empty);
    CHECK(ma_buffer_slice(empty, UINT64_MAX, 1, &unchanged) == MA_EOVERFLOW && unchanged == empty);
    const void* pointer = reinterpret_cast<void*>(uintptr_t{17});
    CHECK(ma_buffer_data(empty, &pointer, nullptr) == MA_EINVAL && pointer == reinterpret_cast<void*>(uintptr_t{17}));
    ma_buffer_release(slice);
    ma_buffer_release(empty);
    {
        auto reservation = ma::detail::reserve(ctx, 256);
        CHECK(memory(ctx).reserved_bytes == 256);
        auto first = ma::detail::allocate_reserved(ctx, reservation, 1);
        CHECK(memory(ctx).reserved_bytes == 128 && memory(ctx).owned_bytes == 128);
        try { auto invalid = ma::detail::allocate_reserved(ctx, reservation, 65); CHECK(false); }
        catch (const ma::detail::Error& error) { CHECK(error.status == MA_EINVAL); }
        CHECK(memory(ctx).reserved_bytes == 128 && memory(ctx).owned_bytes == 128);
    }
    CHECK(memory(ctx).total_bytes == 0);
    Owner owner;
    auto view = foreign(owner, nullptr, 0, 0, 0);
    ma_import_result zero{};
    CHECK(ma_buffer_import(ctx, &view, MA_COPY_NEVER, &zero) == MA_OK);
    bytes_equal(zero.buffer, nullptr, 0);
    CHECK(memory(ctx).borrowed_bytes == 0 && memory(ctx).allocation_count == 1);
    ma_buffer_release(zero.buffer);
    CHECK(owner.refs == 1);
    ma_context_release(ctx);
}

static void concurrent_admission_and_aliases() {
    constexpr unsigned count = 24;
    auto* ctx = context(4 * 128 + 17, 17);
    std::barrier barrier(count + 1);
    std::atomic<unsigned> admitted{0};
    std::vector<std::thread> threads;
    for (unsigned index = 0; index < count; ++index) threads.emplace_back([&] {
        ma_buffer* buffer = nullptr;
        const auto status = ma_buffer_zeros(ctx, 1, &buffer);
        CHECK(status == MA_OK || status == MA_EOOM);
        if (status == MA_OK) ++admitted;
        else CHECK(!buffer);
        barrier.arrive_and_wait();
        barrier.arrive_and_wait();
        ma_buffer_release(buffer);
    });
    barrier.arrive_and_wait();
    CHECK(admitted == 4);
    CHECK(memory(ctx).owned_bytes == 512 && memory(ctx).allocation_count == 4);
    barrier.arrive_and_wait();
    for (auto& thread : threads) thread.join();
    CHECK(memory(ctx).total_bytes == 17 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);

    ctx = context(64);
    Owner owner;
    std::array<unsigned char, 64> data{};
    auto view = foreign(owner, data.data(), 64, 2, 4);
    threads.clear();
    for (unsigned index = 0; index < count; ++index) threads.emplace_back([&] {
        ma_import_result result{};
        CHECK(ma_buffer_import(ctx, &view, MA_COPY_NEVER, &result) == MA_OK);
        barrier.arrive_and_wait();
        barrier.arrive_and_wait();
        ma_buffer_release(result.buffer);
    });
    barrier.arrive_and_wait();
    CHECK(memory(ctx).borrowed_bytes == 64 && memory(ctx).allocation_count == 1 && owner.refs == 2);
    barrier.arrive_and_wait();
    for (auto& thread : threads) thread.join();
    CHECK(owner.refs == 1 && owner.retained == owner.released && memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

static void fork_guards() {
    auto* ctx = context();
    ma_buffer* buffer = nullptr;
    CHECK(ma_buffer_zeros(ctx, 3, &buffer) == MA_OK);
    ma_buffer_view view{};
    CHECK(ma_buffer_export(buffer, &view) == MA_OK);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        ma_buffer* output = buffer;
        CHECK(ma_buffer_zeros(ctx, 1, &output) == MA_ESTATE && output == buffer);
        const void* data = nullptr;
        uint64_t bytes = 17;
        CHECK(ma_buffer_data(buffer, &data, &bytes) == MA_ESTATE && !data && bytes == 17);
        char error = 'x';
        CHECK(ma_context_error_copy(ctx, &error, 1) == MA_ESTATE && error == 'x');
        auto* fresh = context();
        ma_import_result imported{};
        CHECK(ma_buffer_import(fresh, &view, MA_COPY_ALWAYS, &imported) == MA_ESTATE && !imported.buffer);
        ma_context_release(fresh);
        ma_buffer_retain(buffer);
        ma_buffer_release(buffer);
        ma_context_retain(ctx);
        ma_context_release(ctx);
        view.retain(view.owner);
        view.release(view.owner);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    view.release(view.owner);
    ma_buffer_release(buffer);
    CHECK(memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

int main() {
    owned_storage_and_aliases();
    foreign_borrow_and_snapshot();
    independent_exports_cross_context();
    rejected_inputs_and_rollback();
    empty_bounds_and_reservations();
    concurrent_admission_and_aliases();
    fork_guards();
    std::puts("S1 immutable CPU storage, retained aliases, admission, rollback, callbacks and fork guards passed");
}
