#include "ma/detail/storage.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unistd.h>

namespace {
using ma::detail::Error;
using ma::detail::RawAllocation;

struct Key {
    uint32_t kind;
    uint64_t device, id;
    bool operator==(const Key&) const = default;
};
struct KeyHash {
    size_t operator()(const Key& key) const noexcept {
        return std::hash<uint64_t>{}(key.id) ^
               (std::hash<uint64_t>{}(key.device) << 1) ^ key.kind;
    }
};
struct Allocation;
struct Entry { std::weak_ptr<Allocation> allocation; uint64_t generation; };
struct State {
    pid_t pid = getpid();
    uint32_t kind;
    bool poison, open = true; // open: a context handle can still reuse cached storage
    uint64_t limit, external, owned = 0, borrowed = 0, pending = 0, cached = 0, peak, count = 0;
    uint64_t cache_limit;
    bool explicit_cache_limit = false;
    std::mutex mutex;
    char error[256]{};
    std::unordered_map<Key, Entry, KeyHash> allocations;
    // Idle owned Metal storage, least recently cached first, indexed by
    // capacity. It stays charged as cached bytes until reused or evicted.
    std::list<RawAllocation> cache;
    std::multimap<uint64_t, std::list<RawAllocation>::iterator> cache_index;
    std::atomic<uint64_t> gpu_operations{0}, gpu_command_buffers{0}, gpu_dispatches{0}, gpu_ns{0};
    std::atomic<uint64_t> native_allocations{0}, cached_reuses{0};
    std::atomic<uint64_t> host_wait_ns{0}, host_fill_bytes{0};
    explicit State(const ma_context_options& options)
        : kind(options.storage_kind), poison((options.flags & MA_CONTEXT_POISON_UNWRITTEN) != 0),
          limit(options.memory_limit_bytes), external(options.external_reservation_bytes), peak(external),
          cache_limit(kind == MA_BUFFER_METAL ? (limit - external) / 4 : 0) {}
    uint64_t total() const noexcept { return external + owned + borrowed + pending + cached; }
    // Learn the actual owned-storage footprint, including idle scratch from an
    // earlier phase of a synchronous operation. Pending reservations can count
    // cached storage a second time, and borrowed storage cannot be reused here.
    // An explicit caller limit always wins, including a limit of zero.
    void observe_owned_storage() noexcept {
        if (kind == MA_BUFFER_METAL && !explicit_cache_limit)
            cache_limit = std::max(cache_limit, std::min(owned + cached, (limit - external) / 2));
    }
    // The caller holds mutex. Storage is freed before its bytes leave the budget.
    void evict_oldest() noexcept {
        const auto oldest = cache.begin();
        const auto range = cache_index.equal_range(oldest->capacity);
        for (auto entry = range.first; entry != range.second; ++entry)
            if (entry->second == oldest) {
                cache_index.erase(entry);
                break;
            }
        const uint64_t capacity = oldest->capacity;
        cache.erase(oldest);
        cached -= capacity;
    }
    void shrink_cache(uint64_t bytes) noexcept {
        while (cached > bytes) evict_oldest();
    }
    // Idle cached storage gives way before admission fails.
    void admit(uint64_t bytes) {
        while (bytes > limit - total() && !cache.empty()) evict_oldest();
        if (bytes > limit - total()) throw Error(MA_EOOM, "context memory limit exceeded");
    }
    void mark_peak() noexcept { peak = std::max(peak, total()); }
};

// An identity also includes the producer owner/callback convention. Equal IDs
// with different backing or owners are rejected, rather than treated as aliases.
struct Identity {
    void* owner;
    ma_owner_callback retain, release;
    bool operator==(const Identity&) const = default;
};
std::atomic<uint64_t> next_id{1}, next_generation{1};

struct ForeignHold {
    ma_buffer_view view{};
    bool active = false;
    explicit ForeignHold(const ma_buffer_view& source) : view(source) {
        view.retain(view.owner);
        active = true;
    }
    ~ForeignHold() noexcept {
        if (active) {
            // C owner callbacks must not throw. Contain a misbehaving callback
            // at the ABI boundary; there is no recoverable ownership protocol.
            try { view.release(view.owner); } catch (...) {}
        }
    }
};
struct Allocation {
    std::shared_ptr<State> state;
    Key key{};
    uint64_t generation = next_generation.fetch_add(1, std::memory_order_relaxed);
    uint64_t capacity = 0, owned_logical_bytes = 0;
    void* host = nullptr;
    void* metal = nullptr;
    Identity identity{};
    // Foreign Arrow releases can re-enter the context. Destroy this hold after
    // the MTLBuffer, and outside the state lock held by the destructor body.
    std::shared_ptr<void> producer;
    RawAllocation raw;
    std::unique_ptr<ForeignHold> foreign;
    bool owned = false, charged = false;
    ~Allocation() noexcept {
        // Handles and descriptor owners prevent destruction in inherited
        // processes. Uncharged storage was never published: free it directly.
        foreign.reset();
        if (!charged) return;
        std::lock_guard lock(state->mutex);
        if (owned) state->owned -= capacity;
        else state->borrowed -= capacity;
        --state->count;
        auto entry = state->allocations.find(key);
        if (entry != state->allocations.end() && entry->second.generation == generation)
            state->allocations.erase(entry);
        // Owned Metal storage returns to an open context's cache when it fits.
        // Anything else is freed before its bytes leave the budget.
        if (owned && raw.metal && state->open && capacity <= state->cache_limit) {
            state->shrink_cache(state->cache_limit - capacity);
            try {
                state->cache.push_back(std::move(raw));
                try {
                    state->cache_index.emplace(capacity, std::prev(state->cache.end()));
                } catch (...) {
                    state->cache.pop_back();
                    throw;
                }
                state->cached += capacity;
                return;
            } catch (...) {} // no memory for bookkeeping: free instead
        }
        raw.owner.reset();
    }
};

void state_error(const std::shared_ptr<State>& state, const char* message) noexcept {
    if (!state || state->pid != getpid()) return;
    try {
        std::lock_guard lock(state->mutex);
        const char* text = message ? message : "";
        size_t length = 0;
        while (length + 1 < sizeof(state->error) && text[length]) ++length;
        std::memcpy(state->error, text, length);
        state->error[length] = '\0';
    } catch (...) {}
}

uint64_t checked_add(uint64_t left, uint64_t right) {
    uint64_t result;
    if (ma_checked_add(left, right, &result) != MA_OK)
        throw Error(MA_EOVERFLOW, "buffer size arithmetic overflow");
    return result;
}
} // namespace

struct ma_context {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    std::shared_ptr<State> state;
    explicit ma_context(std::shared_ptr<State> value) : state(std::move(value)) {}
    ~ma_context() {
        // Without a handle nothing can reuse cached storage: free it, and let
        // surviving buffers free their storage directly.
        if (pid != getpid()) return;
        std::lock_guard lock(state->mutex);
        state->open = false;
        state->shrink_cache(0);
    }
};
struct ma_buffer {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    std::shared_ptr<Allocation> allocation;
    uint64_t offset, size;
    ma_buffer(std::shared_ptr<Allocation> value, uint64_t start, uint64_t length)
        : allocation(std::move(value)), offset(start), size(length) {}
};

namespace {
void check_buffer(const ma_buffer* buffer) {
    if (!buffer) throw Error(MA_EINVAL, "null buffer");
    if (buffer->pid != getpid()) throw Error(MA_ESTATE, "inherited buffer is unusable after fork");
}
template<class Function> ma_status buffer_api(const ma_buffer* buffer, Function&& function) noexcept {
    try {
        check_buffer(buffer);
        function();
        state_error(buffer->allocation->state, "");
        return MA_OK;
    } catch (const Error& error) {
        if (buffer && buffer->pid == getpid()) state_error(buffer->allocation->state, error.what());
        return error.status;
    } catch (const std::bad_alloc&) {
        if (buffer && buffer->pid == getpid()) state_error(buffer->allocation->state, "native allocation failed");
        return MA_EOOM;
    } catch (...) {
        if (buffer && buffer->pid == getpid()) state_error(buffer->allocation->state, "native buffer operation failed");
        return MA_EBACKEND;
    }
}
struct ExportOwner {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    std::shared_ptr<Allocation> allocation;
    explicit ExportOwner(std::shared_ptr<Allocation> value) : allocation(std::move(value)) {}
};
void export_retain(void* pointer) noexcept {
    auto* owner = static_cast<ExportOwner*>(pointer);
    if (owner && owner->pid == getpid()) owner->refs.fetch_add(1, std::memory_order_relaxed);
}
void export_release(void* pointer) noexcept {
    auto* owner = static_cast<ExportOwner*>(pointer);
    if (owner && owner->pid == getpid() && owner->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete owner;
}

Identity source_identity(const ma_buffer_view& source) {
    if (source.retain == export_retain && source.release == export_release) {
        const auto* owner = static_cast<const ExportOwner*>(source.owner);
        if (owner->pid != getpid()) throw Error(MA_ESTATE, "inherited export is unusable after fork");
        const auto& allocation = owner->allocation;
        if (allocation->key != Key{source.kind, source.device_id, source.allocation_id} ||
            allocation->host != source.host_base || allocation->metal != source.metal_buffer ||
            allocation->capacity != source.capacity)
            throw Error(MA_EINVAL, "native export backing metadata changed");
        return allocation->identity;
    }
    return {source.owner, source.retain, source.release};
}
bool same_backing(const Allocation& allocation, const ma_buffer_view& source, Identity identity) {
    return allocation.host == source.host_base && allocation.metal == source.metal_buffer &&
           allocation.capacity == source.capacity && allocation.identity == identity;
}

std::shared_ptr<Allocation> admitted_source(ma_context* context, const ma_buffer_view& source) {
    const Identity identity = source_identity(source);
    const Key key{source.kind, source.device_id, source.allocation_id};
    const auto state = context->state;
    std::shared_ptr<Allocation> existing;
    {
        std::lock_guard lock(state->mutex);
        auto entry = state->allocations.find(key);
        if (entry != state->allocations.end()) existing = entry->second.allocation.lock();
    }
    if (existing) {
        if (!same_backing(*existing, source, identity))
            throw Error(MA_EINVAL, "allocation identity collides with different backing");
        return existing;
    }
    // Retain/release may reenter this context; neither runs under its mutex.
    auto candidate = std::make_shared<Allocation>();
    candidate->state = state;
    candidate->key = key;
    candidate->capacity = source.capacity;
    candidate->host = source.host_base;
    candidate->metal = source.metal_buffer;
    candidate->identity = identity;
    candidate->foreign = std::make_unique<ForeignHold>(source);
    std::shared_ptr<Allocation> result;
    {
        std::lock_guard lock(state->mutex);
        auto entry = state->allocations.find(key);
        if (entry != state->allocations.end()) result = entry->second.allocation.lock();
        if (result) {
            if (!same_backing(*result, source, identity))
                throw Error(MA_EINVAL, "allocation identity collides with different backing");
        } else {
            state->admit(source.capacity);
            state->allocations.insert_or_assign(key, Entry{candidate, candidate->generation});
            state->borrowed += source.capacity;
            ++state->count;
            candidate->charged = true;
            state->mark_peak();
            result = candidate;
        }
    }
    return result;
}
} // namespace

namespace ma::detail {
struct Reservation::Impl {
    std::shared_ptr<State> state;
    uint64_t remaining;
    pid_t pid = getpid();
    Impl(std::shared_ptr<State> value, uint64_t bytes) : state(std::move(value)), remaining(bytes) {}
};
namespace {
void dispose_reservation(Reservation::Impl* reservation) noexcept {
    if (!reservation || reservation->pid != getpid()) return;
    {
        std::lock_guard lock(reservation->state->mutex);
        reservation->state->pending -= reservation->remaining;
    }
    delete reservation;
}
}
Reservation::~Reservation() { dispose_reservation(impl_); }
Reservation& Reservation::operator=(Reservation&& other) noexcept {
    if (this != &other) {
        dispose_reservation(impl_);
        impl_ = std::exchange(other.impl_, nullptr);
    }
    return *this;
}
void check_context(ma_context* context) {
    if (!context) throw Error(MA_EINVAL, "null context");
    if (context->pid != getpid()) throw Error(MA_ESTATE, "inherited context is unusable after fork");
}
void set_error(ma_context* context, ma_status, const char* message) noexcept {
    if (context && context->pid == getpid()) state_error(context->state, message);
}
uint64_t padded_capacity(uint64_t logical, ma_context* context) {
    uint64_t alignment = 64;
    if (context) {
        check_context(context);
        if (context->state->kind == MA_BUFFER_METAL) {
            const long page_size = sysconf(_SC_PAGESIZE);
            if (page_size < 64 || (page_size & (page_size - 1)))
                throw Error(MA_EBACKEND, "unsupported host page size for Metal admission");
            alignment = static_cast<uint64_t>(page_size);
        }
    }
    const uint64_t size = checked_add(logical, 64);
    const uint64_t capacity = checked_add(size, alignment - 1) & ~(alignment - 1);
    if (capacity > std::numeric_limits<size_t>::max())
        throw Error(MA_EOVERFLOW, "buffer exceeds host address range");
    return capacity;
}
Reservation reserve(ma_context* context, uint64_t bytes) {
    check_context(context);
    auto reservation = std::make_unique<Reservation::Impl>(context->state, bytes);
    {
        std::lock_guard lock(context->state->mutex);
        context->state->admit(bytes);
        context->state->pending += bytes;
        context->state->mark_peak();
    }
    return Reservation(reservation.release());
}
namespace {
// Pending bytes that keep a reused buffer charged between leaving the cache and
// registration; released if allocation fails in between.
struct Held {
    std::shared_ptr<State> state;
    uint64_t bytes = 0;
    ~Held() {
        if (!bytes) return;
        std::lock_guard lock(state->mutex);
        state->pending -= bytes;
    }
};
RawAllocation native_allocation(State& state, uint64_t capacity) {
    if (state.kind == MA_BUFFER_CPU) {
        void* pointer = nullptr;
        if (posix_memalign(&pointer, 64, static_cast<size_t>(capacity)))
            throw Error(MA_EOOM, "aligned CPU allocation failed");
        RawAllocation raw;
        raw.owner = std::shared_ptr<void>(pointer, std::free);
        raw.host = pointer;
        raw.capacity = capacity;
        return raw;
    }
    try {
        return allocate_metal(capacity);
    } catch (const Error& error) {
        if (error.status != MA_EOOM) throw;
        // The device, not the budget, refused: free idle storage and retry once.
        {
            std::lock_guard lock(state.mutex);
            if (state.cache.empty()) throw;
            state.shrink_cache(0);
        }
        return allocate_metal(capacity);
    }
}
// Zeroed storage, or for complete producers only zeroed padding. Returns the
// bytes zero-filled (test-only poisoning is not counted).
uint64_t initialize(uint8_t* host, uint64_t logical, uint64_t capacity, Fill fill, bool poison) {
    if (fill == Fill::zero) {
        std::memset(host, 0, static_cast<size_t>(capacity));
        return capacity;
    }
    if (poison && logical) std::memset(host, 0xa5, static_cast<size_t>(logical));
    std::memset(host + logical, 0, static_cast<size_t>(capacity - logical));
    return capacity - logical;
}

// Caller holds state.mutex. Foreign IDs come from producers, so skip any
// live conflicting IDs before publishing this allocation.
void register_native(State& state, const std::shared_ptr<Allocation>& allocation) {
    for (;;) {
        const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        if (!id) throw Error(MA_EOVERFLOW, "allocation ID space exhausted");
        allocation->key = {state.kind, allocation->raw.device_id, id};
        auto entry = state.allocations.find(allocation->key);
        if (entry == state.allocations.end() || entry->second.allocation.expired()) break;
    }
    state.allocations.insert_or_assign(allocation->key, Entry{allocation, allocation->generation});
}
} // namespace

BufferPtr allocate_reserved(ma_context* context, Reservation& reservation, uint64_t logical, Fill fill) {
    check_context(context);
    if (!reservation.impl_ || reservation.impl_->pid != getpid())
        throw Error(MA_ESTATE, "missing or inherited reservation");
    if (reservation.impl_->state != context->state)
        throw Error(MA_EINVAL, "reservation belongs to another context");
    const uint64_t capacity = padded_capacity(logical, context);
    if (capacity > reservation.impl_->remaining)
        throw Error(MA_EINVAL, "allocation exceeds reservation");
    auto& state = *context->state;
    Held held{context->state}; // declared first: storage is freed before its bytes are released
    auto allocation = std::make_shared<Allocation>();
    allocation->state = context->state;
    allocation->owned = true;
    allocation->owned_logical_bytes = logical;
    allocation->capacity = capacity;
    if (state.kind == MA_BUFFER_METAL) {
        // Reuse the most recently cached buffer of this capacity.
        std::lock_guard lock(state.mutex);
        const auto range = state.cache_index.equal_range(capacity);
        if (range.first != range.second) {
            const auto entry = std::prev(range.second);
            allocation->raw = std::move(*entry->second);
            state.cache.erase(entry->second);
            state.cache_index.erase(entry);
            state.cached -= capacity;
            state.pending += capacity;
            held.bytes = capacity;
        }
    }
    const bool reused = held.bytes != 0;
    if (!reused) allocation->raw = native_allocation(state, capacity);
    // Checkout has exclusive storage and has released state.mutex. Any failure
    // frees the uncharged raw allocation before Held releases its pending charge.
    // Initialization below restores the same fill and padding contract as new storage.
    if (reused) prepare_cached_metal(allocation->raw);
    if (!allocation->raw.owner || !allocation->raw.host || allocation->raw.capacity != capacity ||
        (reinterpret_cast<uintptr_t>(allocation->raw.host) & 63u) ||
        (state.kind == MA_BUFFER_METAL && (!allocation->raw.metal || !allocation->raw.device_id)))
        throw Error(MA_EBACKEND, "storage backend returned invalid allocation");
    allocation->host = allocation->raw.host;
    allocation->metal = allocation->raw.metal;
    allocation->identity = {allocation.get(), export_retain, export_release};
    state.host_fill_bytes.fetch_add(initialize(static_cast<uint8_t*>(allocation->host), logical, capacity, fill,
                                               state.poison),
                                    std::memory_order_relaxed);
    BufferPtr buffer(new ma_buffer(allocation, 0, logical));
    {
        std::lock_guard lock(state.mutex);
        register_native(state, allocation);
        // A reused buffer consumes the reservation without new storage.
        state.pending -= capacity + held.bytes;
        held.bytes = 0;
        state.owned += capacity;
        ++state.count;
        reservation.impl_->remaining -= capacity;
        allocation->charged = true;
        state.observe_owned_storage();
    }
    (reused ? state.cached_reuses : state.native_allocations).fetch_add(1, std::memory_order_relaxed);
    return buffer;
}

BufferPtr wrap_immutable(ma_context* context, const void* bytes, uint64_t length, const void* owner_base,
                         uint64_t owner_size, std::shared_ptr<void> producer) {
    if (storage_kind(context) != MA_BUFFER_METAL || !bytes || !length || !owner_base || !producer)
        throw Error(MA_ENOTSUP, "no-copy import requires Metal and an immutable buffer owner");
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (page_size < 64 || (page_size & (page_size - 1)))
        throw Error(MA_EBACKEND, "unsupported host page size for Metal import");
    const auto mask = static_cast<uint64_t>(page_size - 1);
    const auto first = reinterpret_cast<uintptr_t>(bytes);
    const auto base = first & ~mask;
    const auto end = checked_add(checked_add(first, length), mask) & ~mask;
    const auto capacity = end - base;
    const auto witness = reinterpret_cast<uintptr_t>(owner_base);
    if (base < witness || end > checked_add(witness, owner_size))
        throw Error(MA_ENOTSUP, "page-rounded buffer lies outside its immutable owner");

    auto reservation = reserve(context, capacity);
    auto allocation = std::make_shared<Allocation>();
    allocation->state = context->state;
    allocation->producer = std::move(producer);
    allocation->capacity = capacity;
    allocation->raw = wrap_metal_pages(reinterpret_cast<const void*>(base), capacity, allocation->producer);
    allocation->host = allocation->raw.host;
    allocation->metal = allocation->raw.metal;
    allocation->identity = {allocation.get(), export_retain, export_release};
    BufferPtr buffer(new ma_buffer(allocation, first - base, length));
    auto& state = *context->state;
    {
        std::lock_guard lock(state.mutex);
        register_native(state, allocation);
        state.pending -= capacity;
        reservation.impl_->remaining -= capacity;
        state.borrowed += capacity;
        ++state.count;
        allocation->charged = true;
    }
    return buffer;
}
ReadView read(const ma_buffer* buffer, ma_context* expected) {
    check_buffer(buffer);
    if (expected) {
        check_context(expected);
        if (buffer->allocation->state != expected->state)
            throw Error(MA_EINVAL, "buffer must first be admitted to operation context");
    }
    const auto* base = static_cast<const uint8_t*>(buffer->allocation->host);
    return {base ? base + buffer->offset : nullptr, buffer->size};
}
uint64_t owned_capacity(const ma_buffer* buffer) {
    check_buffer(buffer);
    return buffer->allocation->owned ? buffer->allocation->capacity : 0;
}
bool whole_owned_buffer(const ma_buffer* buffer, uint64_t logical_bytes) {
    check_buffer(buffer);
    return buffer->allocation->owned && buffer->offset == 0 && buffer->size == logical_bytes &&
           buffer->allocation->owned_logical_bytes == logical_bytes;
}
DeviceView device_view(const ma_buffer* buffer, ma_context* expected) {
    const auto view = read(buffer, expected);
    if (!buffer->allocation->metal) throw Error(MA_ENOTSUP, "buffer has no Metal resource");
    return {buffer->allocation->metal, buffer->offset, view.size};
}
uint32_t storage_kind(ma_context* context) {
    check_context(context);
    return context->state->kind;
}
void record_host_wait(ma_context* context, uint64_t nanoseconds) noexcept {
    if (!context || context->pid != getpid()) return;
    context->state->host_wait_ns.fetch_add(nanoseconds, std::memory_order_relaxed);
}
void record_gpu(ma_context* context, uint64_t operations, uint64_t command_buffers, uint64_t dispatches,
                uint64_t gpu_ns) noexcept {
    if (!context || context->pid != getpid()) return;
    auto& state = *context->state;
    state.gpu_operations.fetch_add(operations, std::memory_order_relaxed);
    state.gpu_command_buffers.fetch_add(command_buffers, std::memory_order_relaxed);
    state.gpu_dispatches.fetch_add(dispatches, std::memory_order_relaxed);
    state.gpu_ns.fetch_add(gpu_ns, std::memory_order_relaxed);
}
uint8_t* mutable_data(ma_buffer* buffer) {
    check_buffer(buffer);
    if (!buffer->allocation->owned) throw Error(MA_ESTATE, "borrowed buffers are immutable");
    return static_cast<uint8_t*>(buffer->allocation->host) + buffer->offset;
}
} // namespace ma::detail

extern "C" {
ma_status ma_context_create(const ma_context_options* options, ma_context** out) {
    try {
        if (!options || !out || options->struct_size < sizeof(*options) ||
            options->abi_version != MA_RUNTIME_ABI_VERSION || (options->flags & ~MA_CONTEXT_POISON_UNWRITTEN) ||
            options->reserved[0] || options->reserved[1] ||
            (options->storage_kind != MA_BUFFER_CPU && options->storage_kind != MA_BUFFER_METAL) ||
            !options->memory_limit_bytes || options->external_reservation_bytes > options->memory_limit_bytes)
            return MA_EINVAL;
        auto state = std::make_shared<State>(*options);
        auto context = std::make_unique<ma_context>(std::move(state));
        *out = context.release();
        return MA_OK;
    } catch (const std::bad_alloc&) { return MA_EOOM; }
    catch (...) { return MA_EBACKEND; }
}
void ma_context_retain(ma_context* context) {
    if (context && context->pid == getpid()) context->refs.fetch_add(1, std::memory_order_relaxed);
}
void ma_context_release(ma_context* context) {
    if (context && context->pid == getpid() && context->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete context;
}
ma_status ma_context_memory_info(ma_context* context, ma_memory_info* out) {
    return ma::detail::api(context, [&] {
        if (!out || out->struct_size < sizeof(*out) || out->abi_version != MA_RUNTIME_ABI_VERSION)
            throw Error(MA_EINVAL, "memory info requires initialized size and version");
        ma_memory_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = MA_RUNTIME_ABI_VERSION;
        {
            std::lock_guard lock(context->state->mutex);
            result.limit_bytes = context->state->limit;
            result.owned_bytes = context->state->owned;
            result.borrowed_bytes = context->state->borrowed;
            result.reserved_bytes = context->state->pending;
            result.cached_bytes = context->state->cached;
            result.external_bytes = context->state->external;
            result.total_bytes = context->state->total();
            result.peak_bytes = context->state->peak;
            result.allocation_count = context->state->count;
        }
        *out = result;
    });
}
ma_status ma_context_execution_info(ma_context* context, ma_execution_info* out) {
    return ma::detail::api(context, [&] {
        if (!out || out->struct_size < sizeof(*out) || out->abi_version != MA_RUNTIME_ABI_VERSION)
            throw Error(MA_EINVAL, "execution info requires initialized size and version");
        const auto& state = *context->state;
        ma_execution_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = MA_RUNTIME_ABI_VERSION;
        result.gpu_operations = state.gpu_operations.load(std::memory_order_relaxed);
        result.gpu_command_buffers = state.gpu_command_buffers.load(std::memory_order_relaxed);
        result.gpu_dispatches = state.gpu_dispatches.load(std::memory_order_relaxed);
        result.gpu_time_ns = state.gpu_ns.load(std::memory_order_relaxed);
        result.native_allocations = state.native_allocations.load(std::memory_order_relaxed);
        result.cached_reuses = state.cached_reuses.load(std::memory_order_relaxed);
        result.host_wait_ns = state.host_wait_ns.load(std::memory_order_relaxed);
        result.host_fill_bytes = state.host_fill_bytes.load(std::memory_order_relaxed);
        *out = result;
    });
}
ma_status ma_context_cache_limit(ma_context* context, uint64_t* out) {
    return ma::detail::api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "cache limit output pointer is null");
        std::lock_guard lock(context->state->mutex);
        *out = context->state->cache_limit;
    });
}
ma_status ma_context_set_cache_limit(ma_context* context, uint64_t bytes) {
    return ma::detail::api(context, [&] {
        auto& state = *context->state;
        if (bytes && state.kind != MA_BUFFER_METAL) throw Error(MA_ENOTSUP, "only Metal storage caches buffers");
        std::lock_guard lock(state.mutex);
        state.explicit_cache_limit = true;
        state.cache_limit = bytes;
        state.shrink_cache(bytes);
    });
}
ma_status ma_context_trim(ma_context* context) {
    return ma::detail::api(context, [&] {
        std::lock_guard lock(context->state->mutex);
        context->state->shrink_cache(0);
    });
}
ma_status ma_context_error_copy(ma_context* context, char* destination, uint64_t capacity) {
    try {
        ma::detail::check_context(context);
        if (!destination) return MA_EINVAL;
        std::lock_guard lock(context->state->mutex);
        const size_t needed = std::strlen(context->state->error) + 1;
        if (capacity < needed) return MA_EINVAL;
        std::memcpy(destination, context->state->error, needed);
        return MA_OK;
    } catch (const Error& error) { return error.status; }
    catch (...) { return MA_EBACKEND; }
}
const char* ma_status_message(ma_status status) {
    switch (status) {
        case MA_OK: return "success";
        case MA_EINVAL: return "invalid argument";
        case MA_ENOTSUP: return "unsupported operation";
        case MA_EOVERFLOW: return "integer overflow";
        case MA_EOOM: return "memory admission or allocation failed";
        case MA_ETIMEOUT: return "operation timed out";
        case MA_EBACKEND: return "backend failure";
        case MA_ESTATE: return "invalid process or object state";
        default: return "unknown status";
    }
}
ma_status ma_buffer_zeros(ma_context* context, uint64_t bytes, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "null output");
        auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(bytes, context));
        auto buffer = ma::detail::allocate_reserved(context, reservation, bytes);
        *out = buffer.release();
    });
}
ma_status ma_buffer_copy_from_host(ma_context* context, const void* source, uint64_t bytes, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (!out || (!source && bytes)) throw Error(MA_EINVAL, "null source or output");
        auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(bytes, context));
        auto buffer = ma::detail::allocate_reserved(context, reservation, bytes, ma::detail::Fill::unfilled);
        if (bytes) std::memcpy(ma::detail::mutable_data(buffer.get()), source, static_cast<size_t>(bytes));
        *out = buffer.release();
    });
}
void ma_buffer_retain(ma_buffer* buffer) {
    if (buffer && buffer->pid == getpid()) buffer->refs.fetch_add(1, std::memory_order_relaxed);
}
void ma_buffer_release(ma_buffer* buffer) {
    if (buffer && buffer->pid == getpid() && buffer->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete buffer;
}
ma_status ma_buffer_data(const ma_buffer* buffer, const void** data, uint64_t* bytes) {
    return buffer_api(buffer, [&] {
        if (!data || !bytes) throw Error(MA_EINVAL, "null data output");
        const auto result = ma::detail::read(buffer);
        *data = result.data;
        *bytes = result.size;
    });
}
ma_status ma_buffer_slice(const ma_buffer* buffer, uint64_t offset, uint64_t length, ma_buffer** out) {
    return buffer_api(buffer, [&] {
        if (!out) throw Error(MA_EINVAL, "null slice output");
        if (checked_add(offset, length) > buffer->size) throw Error(MA_EINVAL, "slice exceeds logical bounds");
        auto result = std::make_unique<ma_buffer>(buffer->allocation, checked_add(buffer->offset, offset), length);
        *out = result.release();
    });
}
ma_status ma_buffer_import(ma_context* context, const ma_buffer_view* source, ma_copy_policy policy, ma_import_result* out) {
    return ma::detail::api(context, [&] {
        if (!source || !out || (policy != MA_COPY_AUTO && policy != MA_COPY_NEVER && policy != MA_COPY_ALWAYS))
            throw Error(MA_EINVAL, "invalid import arguments");
        const ma_status valid = ma_buffer_validate(source, 1);
        if (valid != MA_OK) throw Error(valid, "invalid import descriptor");
        const ma_buffer_view descriptor = *source;
        if (descriptor.kind != MA_BUFFER_CPU)
            throw Error(MA_ENOTSUP, "first storage slice accepts ready CPU descriptors only");
        const bool eligible = (descriptor.flags & MA_BUFFER_IMMUTABLE) && context->state->kind == MA_BUFFER_CPU;
        if (policy == MA_COPY_NEVER && !eligible)
            throw Error(MA_ENOTSUP, "never-copy requires immutable CPU source and CPU destination");
        auto input = admitted_source(context, descriptor);
        ma_import_result result{};
        if (eligible && policy != MA_COPY_ALWAYS) {
            auto buffer = std::make_unique<ma_buffer>(input, descriptor.byte_offset, descriptor.byte_length);
            result.buffer = buffer.release();
            result.borrowed_bytes = descriptor.capacity;
        } else {
            auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(descriptor.byte_length, context));
            auto buffer = ma::detail::allocate_reserved(context, reservation, descriptor.byte_length,
                                                        ma::detail::Fill::unfilled);
            if (descriptor.byte_length) {
                const auto* data = static_cast<const uint8_t*>(input->host) + descriptor.byte_offset;
                std::memcpy(ma::detail::mutable_data(buffer.get()), data, static_cast<size_t>(descriptor.byte_length));
            }
            result.buffer = buffer.release();
            result.copied_bytes = descriptor.byte_length;
        }
        *out = result;
    });
}
ma_status ma_buffer_export(const ma_buffer* buffer, ma_buffer_view* out) {
    return buffer_api(buffer, [&] {
        if (!out) throw Error(MA_EINVAL, "null export output");
        const auto& allocation = buffer->allocation;
        auto owner = std::make_unique<ExportOwner>(allocation);
        ma_buffer_view result{};
        result.struct_size = sizeof(result);
        result.abi_version = MA_BUFFER_ABI_VERSION;
        result.kind = allocation->key.kind;
        result.flags = MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE | MA_BUFFER_PRODUCER_COMPLETE;
        result.allocation_id = allocation->key.id;
        result.device_id = allocation->key.device;
        result.host_base = allocation->host;
        result.metal_buffer = allocation->metal;
        result.byte_offset = buffer->offset;
        result.byte_length = buffer->size;
        result.capacity = allocation->capacity;
        result.owner = owner.get();
        result.retain = export_retain;
        result.release = export_release;
        *out = result;
        owner.release();
    });
}
} // extern C
