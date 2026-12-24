#pragma once
// Stands in for the library's runtime below the Zstd decoders: a test that includes this header does not link the
// library. Scratch memory comes from the heap, and command batches run their kernels on the CPU.
//
// Everything that the real runtime leaves open follows from the context's seed, so that a run can be repeated:
// what fresh memory holds, when the "GPU" gets to a batch, and in which order lanes run. Only lanes_at_once leaves
// something to chance.

#include "zstd_kernels_on_cpu.hpp"

#include "../../src/runtime/gpu_support.hpp"
#include "../../src/kernels/zstd_decode.h"
#include "../../src/kernels/zstd_text.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MA_RUNTIME_ON_CPU_ASAN 1
#include <sanitizer/asan_interface.h>
#elif __has_feature(thread_sanitizer)
#define MA_RUNTIME_ON_CPU_TSAN 1
#endif
#endif

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s (%s)\n", __FILE__, __LINE__, #x, current); std::abort(); } } while (0)

inline char current[256] = "start";  // what is being checked

// Bytes that a kernel gets the address of, with some around them that nobody may write to. The address sanitizer
// reports any access there. Without it, check() finds what was written.
class GuardedBytes {
public:
    static constexpr size_t kGuard = 1024;

    // The `size` bytes start at a multiple of `alignment`, but at no larger power of two. The kernels may also read
    // `padding` bytes behind them, which are zeros on request.
    GuardedBytes(size_t size, size_t padding, size_t alignment, std::mt19937_64& random, bool zeros = false)
        : size_(size), padding_(padding), memory_(new(std::align_val_t(4096)) uint8_t[kGuard + alignment + size + padding + kGuard]) {
        at_ = memory_.get() + kGuard + alignment;
        const size_t all = kGuard + alignment + size + padding + kGuard;
        const uint64_t pattern = random();
        for (size_t i = 0; i < all; ++i) memory_[i] = uint8_t((pattern >> (i % 8 * 8)) + i / 8);
        if (zeros) std::memset(at_ + size, 0, padding);
        copy_.assign(memory_.get(), memory_.get() + all);
#ifdef MA_RUNTIME_ON_CPU_ASAN
        ASAN_POISON_MEMORY_REGION(memory_.get(), kGuard + alignment);
        ASAN_POISON_MEMORY_REGION(at_ + size + padding, kGuard);
#endif
    }
    GuardedBytes(GuardedBytes&&) = default;
    ~GuardedBytes() {
#ifdef MA_RUNTIME_ON_CPU_ASAN
        if (memory_) ASAN_UNPOISON_MEMORY_REGION(memory_.get(), copy_.size());
#endif
    }

    uint8_t* data() const { return at_; }
    size_t size() const { return size_; }
    size_t padding() const { return padding_; }
    // Whether the bytes behind the end are what they were, and those in front.
    bool intact() const {
        open();
        const size_t before = size_t(at_ - memory_.get()), after = before + size_;
        return !std::memcmp(memory_.get(), copy_.data(), before) &&
               !std::memcmp(memory_.get() + after, copy_.data() + after, copy_.size() - after);
    }
    // Whether all bytes are.
    bool untouched() const { return intact() && !std::memcmp(at_, copy_.data() + (at_ - memory_.get()), size_); }

private:
    struct Free { void operator()(uint8_t* p) const { ::operator delete[](p, std::align_val_t(4096)); } };
    void open() const {
#ifdef MA_RUNTIME_ON_CPU_ASAN
        ASAN_UNPOISON_MEMORY_REGION(memory_.get(), copy_.size());
#endif
    }

    size_t size_, padding_;
    std::unique_ptr<uint8_t[], Free> memory_;
    uint8_t* at_ = nullptr;
    std::vector<uint8_t> copy_;
};

struct ma_context {
    std::mt19937_64 random;
    int allocations_left = INT_MAX;  // before memory runs out
    int live = 0;                    // buffers
    int most_polls = 0;              // how often a batch may be asked whether it is finished before it is
    int batches = 0;                 // that got to the GPU
    int failing = -1;                // the batch whose command fails, counted from 0

    explicit ma_context(uint64_t seed) : random(seed) {}
};

struct ma_buffer {
    ma_context* context;
    GuardedBytes bytes;
};

// Lanes that run at the same time only touch contexts, batches and the kernels with this lock.
inline std::recursive_mutex stand_in;

inline void ma_buffer_release(ma_buffer* buffer) {
    if (!buffer) return;
    std::lock_guard lock(stand_in);
    CHECK(buffer->bytes.intact());
    --buffer->context->live;
    delete buffer;
}

namespace on_cpu {
// A batch whose turn comes when somebody waits for it, or asks for it often enough. The GPU may be that late, so
// everything that the batch uses has to live until then.
class Work {
public:
    struct Command {
        std::string kernel;  // empty for a barrier
        std::vector<uint64_t> params;
        std::vector<ma::detail::gpu::Binding> buffers;
        uint64_t groups = 0;
    };

    ma_context* context = nullptr;
    bool concurrent = false;
    std::vector<Command> commands;
    std::vector<const MTL::ResidencySet*> residencies;

    void commit() {
        std::lock_guard lock(stand_in);
        fails_ = context->batches++ == context->failing;
        polls_ = int(context->random() % uint64_t(context->most_polls + 1));
        if (!polls_) finish();
    }
    bool poll() {
        std::lock_guard lock(stand_in);
        if (--polls_ <= 0) finish();
        return done_;
    }
    bool fails() const { return fails_; }
    void finish() {
        std::lock_guard lock(stand_in);
        if (std::exchange(done_, true)) return;
        // Metal may run the dispatches between two barriers of a concurrent batch in any order.
        for (size_t first = 0; first < commands.size();) {
            size_t end = first;
            while (end < commands.size() && !commands[end].kernel.empty()) ++end;
            if (concurrent) std::shuffle(commands.begin() + ptrdiff_t(first), commands.begin() + ptrdiff_t(end), context->random);
            for (; first < end; ++first) run(commands[first]);
            ++first;
        }
        if (fails_) spoil();
    }

private:
    // Nobody knows what a failed command has written. Here its results say that all is well, but nothing else got to the
    // memory, which holds zeros, or parts of the records did not. In the place of these are any bytes, or records of
    // the same lengths with other offsets.
    void spoil() const {
        const uint64_t way = context->random() % 3;
        for (const Command& c : commands) {
            if (c.kernel != "ma_zstd_text_sequences") continue;
            const GuardedBytes& output = c.buffers.at(3).handle->bytes;
            if (way == 0) std::memset(output.data(), 0, output.size());
            auto* const records = reinterpret_cast<uint32_t*>(output.data() + c.buffers[3].offset);
            const size_t count = (c.buffers.at(4).offset - c.buffers[3].offset) / 4;
            for (size_t i = 0; way && i < count; i += 32) {
                if (context->random() % 8) continue;
                for (size_t k = i; k < std::min(i + 32, count); ++k)
                    if (way == 1) records[k] = uint32_t(context->random());
                    else if (records[k] % (1u << MA_TEXT_VALUE_BITS) > 7) records[k] ^= 1;
            }
        }
    }
    void run(const Command& c) const {
        std::vector<zstd_on_cpu::Binding> bindings;
        for (const auto& b : c.buffers) {
            const GuardedBytes& bytes = b.handle->bytes;
            CHECK(b.offset < bytes.size());
            bindings.push_back({bytes.data() + b.offset, bytes.data(), bytes.data() + bytes.size() + bytes.padding()});
        }
        // Kernels may only follow addresses into buffers that the batch declares.
        if (c.kernel == "ma_zstd_pages") {
            const auto& p = *reinterpret_cast<const MAZstdPagesParams*>(c.params.data());
            const auto* const pages = reinterpret_cast<const MAZstdPage*>(bindings.at(3).at);
            for (uint32_t i = 0; i < p.pages; ++i) CHECK(resident(pages[i].values, pages[i].bytes - p.strip));
        }
        zstd_on_cpu::name_subject(current);
        zstd_on_cpu::dispatch(c.kernel, c.params.data(), bindings, c.groups, context->random());
    }
    bool resident(uint64_t at, uint64_t bytes) const {
        for (const auto* const set : residencies)
            for (const MTL::Buffer* const b : *reinterpret_cast<const std::vector<MTL::Buffer*>*>(set)) {
                const auto* const buffer = reinterpret_cast<const GuardedBytes*>(b);
                const uint64_t first = reinterpret_cast<uint64_t>(buffer->data());
                if (at >= first && at + bytes <= first + buffer->size()) return true;
            }
        return false;
    }

    int polls_ = 0;
    bool done_ = false, fails_ = false;
};
} // namespace on_cpu

namespace ma::detail {
inline uint32_t storage_kind(ma_context*) { return MA_BUFFER_METAL; }
inline uint8_t* mutable_data(ma_buffer* buffer) { return buffer->bytes.data(); }
inline ReadView read(const ma_buffer* buffer, ma_context*) { return {buffer->bytes.data(), buffer->bytes.size()}; }
inline void record_gpu(ma_context*, uint64_t, uint64_t, uint64_t, uint64_t) noexcept {}

namespace gpu {
inline void require_gpu(ma_context*, uint64_t) {}
inline Binding bind_new(const ma_buffer* buffer, ma_context*) { return {nullptr, 0, buffer}; }

// What allocate_scratch() in src/runtime/storage.cpp promises: 64 bytes behind the end belong to the buffer, too.
// Buffers of up to 256 KiB with them are slices of a larger one, which start at a multiple of 256. Their padding
// holds old contents. The others have allocations of their own, which count as aligned from 64 bytes on, and a
// padding of zeros.
inline BufferPtr scratch(ma_context* context, uint64_t bytes, Fill fill) {
    constexpr size_t kPadding = 64;
    std::lock_guard lock(stand_in);
    CHECK(fill == Fill::unfilled || fill == Fill::device_unfilled);
    if (context->allocations_left-- <= 0) throw Error(MA_EOOM, "no memory left");
    const bool slice = bytes + kPadding <= 256 << 10;
    BufferPtr buffer(new ma_buffer{context, GuardedBytes(bytes, kPadding, slice ? 256 : 64, context->random, !slice)});
    ++context->live;
    return buffer;
}

// The test gives the guarded memory of its pages as MTL::Buffer.
inline Residency::Residency(const std::vector<MTL::Buffer*>& buffers)
    : set_(reinterpret_cast<MTL::ResidencySet*>(new std::vector<MTL::Buffer*>(buffers))) {}
inline Residency::~Residency() { delete reinterpret_cast<std::vector<MTL::Buffer*>*>(set_); }
inline Fence::Fence() = default;
inline Fence::~Fence() = default;

inline Batch::Batch(ma_context* context, bool concurrent) : context_(context), concurrent_(concurrent) {
    auto* const work = new on_cpu::Work;
    work->context = context;
    work->concurrent = concurrent;
    command_ = reinterpret_cast<MTL::CommandBuffer*>(work);
}
inline Batch::~Batch() { delete reinterpret_cast<on_cpu::Work*>(command_); }
inline void Batch::dispatch(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count, uint64_t threadgroups) {
    CHECK(bytes % 8 == 0 && bytes <= max_params_bytes && count <= max_bound_buffers && threadgroups);
    on_cpu::Work::Command command{kernel, std::vector<uint64_t>(bytes / 8), {buffers, buffers + count}, threadgroups};
    std::memcpy(command.params.data(), params, bytes);
    reinterpret_cast<on_cpu::Work*>(command_)->commands.push_back(std::move(command));
}
inline void Batch::use(const Residency& residency) { reinterpret_cast<on_cpu::Work*>(command_)->residencies.push_back(residency.set_); }
inline void Batch::signal(const Fence&) {}
inline void Batch::barrier() { reinterpret_cast<on_cpu::Work*>(command_)->commands.emplace_back(); }
inline std::unique_ptr<OverlappedBatch> Batch::commit_overlapped() {
    reinterpret_cast<on_cpu::Work*>(command_)->commit();
    return std::unique_ptr<OverlappedBatch>(new OverlappedBatch(context_, std::exchange(command_, nullptr), {}));
}

inline OverlappedBatch::OverlappedBatch(ma_context* context, MTL::CommandBuffer* command, PreparedGpuBatch)
    : context_(context), command_(command), done_(nullptr) {}
inline OverlappedBatch::~OverlappedBatch() {
    reinterpret_cast<on_cpu::Work*>(command_)->finish();
    delete reinterpret_cast<on_cpu::Work*>(command_);
}
inline bool OverlappedBatch::finished() const noexcept { return reinterpret_cast<on_cpu::Work*>(command_)->poll(); }
inline void OverlappedBatch::wait() {
    if (std::exchange(waited_, true)) return;
    reinterpret_cast<on_cpu::Work*>(command_)->finish();
    if (reinterpret_cast<on_cpu::Work*>(command_)->fails()) throw Error(MA_EBACKEND, "the command failed");
}
} // namespace gpu
} // namespace ma::detail

// Lanes run one after the other here, in any order. That is all that dispatch_apply promises. With lanes_at_once,
// each has a thread of its own.
inline std::mt19937_64 lane_order;
inline bool lanes_at_once = false;
extern "C" void dispatch_apply_f(size_t lanes, dispatch_queue_t, void* context, void (*work)(void*, size_t)) {
    std::vector<size_t> order(lanes);
    std::iota(order.begin(), order.end(), size_t(0));
    std::shuffle(order.begin(), order.end(), lane_order);
    if (!lanes_at_once) {
        for (const size_t lane : order) work(context, lane);
        return;
    }
    std::vector<std::thread> threads;
    for (const size_t lane : order) threads.emplace_back(work, context, lane);
    for (std::thread& thread : threads) thread.join();
}
