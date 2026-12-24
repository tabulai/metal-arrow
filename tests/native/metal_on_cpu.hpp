#pragma once
// Compiles Metal kernels as C++ and runs them on the CPU. Tests can then give them input that must never
// reach a GPU, and the sanitizers see every step.
//
// A source file includes this header and then the .metal files, inside a namespace. At the end of this header
// the words of the Metal language become macros, so nothing else may be included behind it.
//
// The 32 lanes of a SIMD group are fibers of one thread. A lane runs until it comes to a simd_ function or a
// barrier, where it waits for the others. If lanes wait at different places, or if one has ended, a GPU's
// results are undefined, and the program stops with a message. Between two such places the lanes run one
// after the other, in an order that a seed decides, and the SIMD groups of a threadgroup take turns. Results
// that depend on the order therefore differ between seeds. What this cannot show is a write that the other
// lanes of a GPU would not see yet.

#ifndef __aarch64__
#error "The fibers need an ARM CPU."
#endif

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <source_location>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MA_ON_CPU_ASAN 1
#include <sanitizer/asan_interface.h>
#include <sanitizer/common_interface_defs.h>
#endif
#endif

namespace metal_on_cpu {
using Site = std::source_location;  // of a call in a kernel
constexpr uint32_t kLanes = 32, kMostSimds = 32;  // SIMD groups that run at the same time

inline char subject[256] = "";      // what the kernel works on, for messages

[[noreturn, gnu::format(printf, 1, 2)]] inline void fail(const char* format, ...) {
    std::fputs("kernel on the CPU: ", stderr);
    va_list values;
    va_start(values, format);
    std::vfprintf(stderr, format, values);
    va_end(values);
    std::fprintf(stderr, " (%s)\n", subject);
    std::abort();
}

// What one thread has to do, as far as the rounds of its loops depend on it.
struct Work {
    uint64_t pages = 0, blocks = 0, sequences = 0, bytes = 0;
};

struct Random {
    uint64_t state;
    explicit Random(uint64_t seed) : state((seed * 0x9e3779b97f4a7c15u) | 1) {}
    uint32_t below(uint32_t n) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return uint32_t(((state >> 32) * n) >> 32);
    }
};

// Saves the registers that a function must keep and continues on another stack.
constexpr size_t kFrame = 160;
__attribute__((naked, noinline)) inline void switch_stacks(void** /*save*/, void* /*load*/) {
    __asm__ volatile(
        "sub sp, sp, #160\n"
        "stp x19, x20, [sp]\n"
        "stp x21, x22, [sp, #16]\n"
        "stp x23, x24, [sp, #32]\n"
        "stp x25, x26, [sp, #48]\n"
        "stp x27, x28, [sp, #64]\n"
        "stp x29, x30, [sp, #80]\n"
        "stp d8, d9, [sp, #96]\n"
        "stp d10, d11, [sp, #112]\n"
        "stp d12, d13, [sp, #128]\n"
        "stp d14, d15, [sp, #144]\n"
        "mov x9, sp\n"
        "str x9, [x0]\n"
        "mov sp, x1\n"
        "ldp x19, x20, [sp]\n"
        "ldp x21, x22, [sp, #16]\n"
        "ldp x23, x24, [sp, #32]\n"
        "ldp x25, x26, [sp, #48]\n"
        "ldp x27, x28, [sp, #64]\n"
        "ldp x29, x30, [sp, #80]\n"
        "ldp d8, d9, [sp, #96]\n"
        "ldp d10, d11, [sp, #112]\n"
        "ldp d12, d13, [sp, #128]\n"
        "ldp d14, d15, [sp, #144]\n"
        "add sp, sp, #160\n"
        "ret\n"
        : : : "memory");
}

// Runs one threadgroup at a time. Only one thread may use it at a time.
class Machine {
public:
    struct Thread {
        enum class State : uint8_t { fresh, running, waiting, ended };
        State state = State::fresh;
        uint32_t simd = 0, lane = 0;
        Work work;
        uint64_t item = 0;                       // changes when the thread gets new work
        Site site;                               // where it waits, and with what
        void* call = nullptr;
        void (*answer)(void* const*) = nullptr;
        void* stack_pointer = nullptr;
        uint8_t* stack = nullptr;
        void* fake_stack = nullptr;              // belongs to the address sanitizer
    };
    struct Job {
        std::function<void(uint32_t simd, uint32_t lane)> body;
        std::function<Work(uint32_t simd, uint32_t lane)> first;  // what a thread has to do at the start
        std::function<Work(uint32_t number)> next;                // and after its SIMD group took a number
    };

    uint64_t meetings = 0;                       // of all runs

    const Thread& current() const { return *current_; }

    void run(const Job& job, uint32_t simds, uint64_t seed) {
        if (simds > kMostSimds) fail("%u SIMD groups in a threadgroup", simds);
        job_ = &job;
        running_ = this;
        Random random(seed);
        Order order[kMostSimds] = {};
        uint32_t left[kMostSimds], count = simds;
        for (uint32_t s = 0; s < simds; ++s) {
            left[s] = s;
            took_[s] = false;
            shuffle(order[s], random);
            for (uint32_t i = 0; i < kLanes; ++i) {
                Thread& t = threads_[s * kLanes + i];
                t.state = Thread::State::fresh;
                t.simd = s;
                t.lane = i;
                t.work = job.first ? job.first(s, i) : Work{};
                ++t.item;
            }
        }
        while (count) {
            const uint32_t at = random.below(count), simd = left[at];
            Order& o = order[simd];
            for (uint32_t steps = 1 + random.below(2 * kLanes); steps; --steps) {
                if (o.next == kLanes) {
                    if (!meet(simd)) {
                        left[at] = left[--count];
                        break;
                    }
                    shuffle(o, random);
                }
                resume(threads_[simd * kLanes + o.lane[o.next++]]);
            }
        }
    }

    // For the lanes: waits until all 32 are here. The last one to come has `answer` called with what each brought.
    void wait(const Site& site, void* call, void (*answer)(void* const*)) {
        Thread& self = *current_;
        self.site = site;
        self.call = call;
        self.answer = answer;
        self.state = Thread::State::waiting;
        leave(self);
    }
    // The current SIMD group took the number of its next item from a shared counter.
    void took(uint32_t number) {
        took_[current_->simd] = true;
        number_[current_->simd] = number;
    }

private:
    static constexpr size_t kStack = 256 << 10;
    struct Order {
        uint8_t lane[kLanes];
        uint32_t next;
    };
    static void shuffle(Order& o, Random& random) {
        for (uint32_t i = 0; i < kLanes; ++i) {
            const uint32_t k = random.below(i + 1);
            o.lane[i] = o.lane[k];
            o.lane[k] = uint8_t(i);
        }
        o.next = 0;
    }

    // Each lane of a SIMD group has come as far as it can alone. False if all have ended.
    bool meet(uint32_t simd) {
        Thread* const lanes = threads_ + simd * kLanes;
        const Thread* const first =
            std::find_if(lanes, lanes + kLanes, [](const Thread& t) { return t.state == Thread::State::waiting; });
        if (first == lanes + kLanes) return false;
        void* calls[kLanes];
        for (uint32_t i = 0; i < kLanes; ++i) {
            const Thread& t = lanes[i];
            if (t.state == Thread::State::ended)
                fail("lane %u has ended while lane %u waits in line %u", i, first->lane, first->site.line());
            if (t.site.line() != first->site.line() || t.site.column() != first->site.column())
                fail("lane %u waits in line %u and lane %u in line %u", i, t.site.line(), first->lane, first->site.line());
            calls[i] = t.call;
        }
        first->answer(calls);
        ++meetings;
        if (std::exchange(took_[simd], false)) {
            const Work work = job_->next ? job_->next(number_[simd]) : Work{};
            for (uint32_t i = 0; i < kLanes; ++i) {
                lanes[i].work = work;
                ++lanes[i].item;
            }
        }
        return true;
    }

    void resume(Thread& t) {
        if (t.state == Thread::State::fresh) start(t);
        t.state = Thread::State::running;
        current_ = &t;
#ifdef MA_ON_CPU_ASAN
        void* fake_stack = nullptr;
        __sanitizer_start_switch_fiber(&fake_stack, t.stack, kStack);
#endif
        switch_stacks(&home_, t.stack_pointer);
#ifdef MA_ON_CPU_ASAN
        __sanitizer_finish_switch_fiber(fake_stack, nullptr, nullptr);
#endif
        if (t.state == Thread::State::ended) stacks_.push_back(t.stack);
    }
    void leave(Thread& self) {
#ifdef MA_ON_CPU_ASAN
        const bool ends = self.state == Thread::State::ended;
        __sanitizer_start_switch_fiber(ends ? nullptr : &self.fake_stack, home_bottom_, home_size_);
#endif
        switch_stacks(&self.stack_pointer, home_);
#ifdef MA_ON_CPU_ASAN
        __sanitizer_finish_switch_fiber(self.fake_stack, &home_bottom_, &home_size_);
#endif
    }
    [[noreturn]] static void enter() {
        Machine& m = *running_;
        Thread& self = *m.current_;
#ifdef MA_ON_CPU_ASAN
        __sanitizer_finish_switch_fiber(nullptr, &m.home_bottom_, &m.home_size_);
#endif
        m.job_->body(self.simd, self.lane);
        self.state = Thread::State::ended;
        m.leave(self);
        __builtin_unreachable();
    }
    void start(Thread& t) {
        if (stacks_.empty()) {
            // The page below a stack cannot be used, so that an overflow does not go unnoticed.
            const size_t guard = size_t(getpagesize());
            void* const p = mmap(nullptr, guard + kStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED || mprotect(p, guard, PROT_NONE)) fail("no memory for a stack");
            stacks_.push_back(static_cast<uint8_t*>(p) + guard);
        }
        t.stack = stacks_.back();
        stacks_.pop_back();
        t.fake_stack = nullptr;
#ifdef MA_ON_CPU_ASAN
        __asan_unpoison_memory_region(t.stack, kStack);
#endif
        // The registers that switch_stacks() loads: all 0, but it returns to enter().
        uint64_t* const frame = reinterpret_cast<uint64_t*>(t.stack + kStack - kFrame);
        std::memset(frame, 0, kFrame);
        frame[11] = reinterpret_cast<uint64_t>(&Machine::enter);
        t.stack_pointer = frame;
    }

    static inline Machine* running_ = nullptr;
    const Job* job_ = nullptr;
    Thread* current_ = nullptr;
    Thread threads_[kMostSimds * kLanes];
    bool took_[kMostSimds] = {};
    uint32_t number_[kMostSimds] = {};
    void* home_ = nullptr;                       // the stack of the thread that called run()
    [[maybe_unused]] const void* home_bottom_ = nullptr;  // for the address sanitizer
    [[maybe_unused]] size_t home_size_ = 0;
    std::vector<uint8_t*> stacks_;               // that no lane uses
};
inline Machine machine;

// ---- Loops

// The most rounds that one run of a loop may take. A loop is known by its function and the text of its head.
struct Bound {
    const char* function;
    const char* head;
    uint64_t (*rounds)(const Work&);
};
inline std::span<const Bound> bounds;  // the test sets them, for every loop of the kernels

class Loop {
public:
    const char *const head, *const function;
    const uint32_t line;
    uint64_t most = 0;                 // rounds that a run has taken

    Loop(const char* text, const char* name, uint32_t number) : head(text), function(name), line(number) {
        for (const Bound& b : bounds)
            if (!std::strcmp(b.head, head) && !std::strcmp(b.function, function)) bound_ = b.rounds;
        if (!bound_) fail("line %u: no bound for the loop (%s) in %s", line, head, function);
        all().push_back(this);
    }
    Loop(const Loop&) = delete;
    Loop& operator=(const Loop&) = delete;
    static std::vector<Loop*>& all() {
        static std::vector<Loop*> loops;
        return loops;
    }

    uint64_t allowed() const { return bound_(machine.current().work); }
    void check(uint64_t rounds, uint64_t limit) {
        most = std::max(most, rounds);
        if (rounds > limit)
            fail("line %u: more than %llu rounds of the loop (%s) in %s", line, static_cast<unsigned long long>(limit),
                 head, function);
    }
    // The value of a condition that decides about another round. A loop can also be left in other ways, so the
    // count starts anew with the thread's next item, too.
    bool again(bool more) {
        const Machine::Thread& t = machine.current();
        Count& c = counts_[t.simd * kLanes + t.lane];
        if (c.item != t.item) c = {t.item, 0};
        if (more) check(++c.rounds, allowed());
        else c.rounds = 0;
        return more;
    }

private:
    struct Count { uint64_t item = 0, rounds = 0; };
    uint64_t (*bound_)(const Work&) = nullptr;
    Count counts_[kMostSimds * kLanes];
};

// One run of a `for` loop.
class Rounds {
public:
    explicit Rounds(Loop& loop) : loop_(loop), allowed_(loop.allowed()) {}
    bool once() { return !std::exchange(entered_, true); }
    bool next() {
        loop_.check(++rounds_, allowed_);
        return false;
    }

private:
    Loop& loop_;
    uint64_t allowed_, rounds_ = 0;
    bool entered_ = false;
};

// ---- Shifts

// Metal takes a shift count modulo the width of the type. C++ does not define counts from the width on. So
// 64-bit numbers are a class here, which does what Metal does and notes the lines that need it. For 32 bits the
// undefined behavior sanitizer has to find such shifts.
struct LongShift {
    uint32_t line = 0, largest = 0;
    uint64_t times = 0;
};
inline std::vector<LongShift> long_shifts;

struct ShiftCount {
    uint32_t count;
    Site site;
    ShiftCount(uint32_t n, Site where = Site::current()) : count(n), site(where) {}
    uint32_t below_64() const {
        if (count > 63) note();
        return count & 63;
    }

private:
    __attribute__((noinline)) void note() const {
        auto at = std::find_if(long_shifts.begin(), long_shifts.end(),
                               [&](const LongShift& s) { return s.line == site.line(); });
        if (at == long_shifts.end()) at = long_shifts.insert(at, {site.line(), 0, 0});
        at->largest = std::max(at->largest, count);
        ++at->times;
    }
};
} // namespace metal_on_cpu

namespace metal {
using metal_on_cpu::Site;
using uchar = uint8_t;
using ushort = uint16_t;
using uint = uint32_t;

struct ulong {
    uint64_t value;

    ulong() = default;
    template <class T> requires std::is_integral_v<T>
    constexpr ulong(T v) : value(uint64_t(v)) {}
    template <class T>
    explicit ulong(T* p) : value(reinterpret_cast<uint64_t>(p)) {}
    template <class T> requires std::is_integral_v<T>
    constexpr explicit operator T() const { return T(value); }
    template <class T>
    explicit operator T*() const { return reinterpret_cast<T*>(value); }

    friend constexpr ulong operator+(ulong a, ulong b) { return a.value + b.value; }
    friend constexpr ulong operator-(ulong a, ulong b) { return a.value - b.value; }
    friend constexpr ulong operator&(ulong a, ulong b) { return a.value & b.value; }
    friend constexpr ulong operator|(ulong a, ulong b) { return a.value | b.value; }
    friend ulong operator<<(ulong a, metal_on_cpu::ShiftCount n) { return a.value << n.below_64(); }
    friend ulong operator>>(ulong a, metal_on_cpu::ShiftCount n) { return a.value >> n.below_64(); }
    template <class T>
    friend T* operator+(T* p, ulong n) { return p + n.value; }
};

// ---- Vectors, with the alignment that they have in memory

struct packed_uint2 { uint x, y; explicit packed_uint2(struct uint2 v); };
struct packed_uint3 { uint x, y, z; };
struct packed_uint4 { uint x, y, z, w; explicit packed_uint4(struct uint4 v); };
struct packed_uchar4 { uchar x, y, z, w; };

struct alignas(4) ushort2 {
    ushort x, y;
    ushort2() = default;
    ushort2(ushort a, ushort b) : x(a), y(b) {}
};
struct alignas(4) uchar4 {
    uchar x, y, z, w;
    explicit uchar4(packed_uchar4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
};
struct alignas(8) uint2 {
    uint x, y;
    uint2() = default;
    uint2(uint a) : x(a), y(a) {}
    uint2(uint a, uint b) : x(a), y(b) {}
    explicit uint2(packed_uint2 v) : x(v.x), y(v.y) {}
    friend uint2 operator&(uint2 a, uint2 b) { return {a.x & b.x, a.y & b.y}; }
    friend uint2 operator|(uint2 a, uint2 b) { return {a.x | b.x, a.y | b.y}; }
    friend uint2 operator~(uint2 a) { return {~a.x, ~a.y}; }
};
struct bool3 { bool x, y, z; };
struct alignas(16) uint3 {
    union {
        struct { uint x, y, z; };
        uint2 xy;
    };
    uint3() = default;
    uint3(uint a) : x(a), y(a), z(a) {}
    uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {}
    uint3(uint2 a, uint b) : x(a.x), y(a.y), z(b) {}
    uint3(uint a, uint2 b) : x(a), y(b.x), z(b.y) {}
    explicit uint3(packed_uint3 v) : x(v.x), y(v.y), z(v.z) {}
    friend bool3 operator>=(uint3 a, uint3 b) { return {a.x >= b.x, a.y >= b.y, a.z >= b.z}; }
};
struct alignas(16) uint4 {
    union {
        struct { uint x, y, z, w; };
        uint at[4];
    };
    uint4() = default;
    uint4(uint a) : x(a), y(a), z(a), w(a) {}
    uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
    uint4(uint2 a, uint2 b) : x(a.x), y(a.y), z(b.x), w(b.y) {}
    explicit uint4(packed_uint4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    explicit uint4(uchar4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    uint& operator[](uint i) { return at[i]; }
    uint operator[](uint i) const { return at[i]; }
};
inline packed_uint2::packed_uint2(uint2 v) : x(v.x), y(v.y) {}
inline packed_uint4::packed_uint4(uint4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}

// ---- Functions of one thread

template <class To, class From>
constexpr To as_type(From v) { return std::bit_cast<To>(v); }
template <class T> constexpr T min(T a, T b) { return b < a ? b : a; }
template <class T> constexpr T max(T a, T b) { return a < b ? b : a; }
template <class T> T clamp(T v, T low, T high, Site site = Site::current()) {
    if (high < low) metal_on_cpu::fail("line %u: clamp() with a lower bound above the upper one", site.line());
    return min(max(v, low), high);
}
template <class T> constexpr T select(T a, T b, bool second) { return second ? b : a; }
template <class T> constexpr T abs(T v) { return T(v < 0 ? -v : v); }
// The lowest `bits` bits of `insert` in place of those from `offset` on.
inline uint insert_bits(uint base, uint insert, uint offset, uint bits, Site site = Site::current()) {
    if (!bits || offset + bits > 32) metal_on_cpu::fail("line %u: insert_bits() with bits %u to %u", site.line(), offset, offset + bits);
    const uint mask = (~0u >> (32 - bits)) << offset;
    return (base & ~mask) | (insert << offset & mask);
}
template <class T> constexpr T popcount(T v) { return T(std::popcount(v)); }
template <class T> constexpr T clz(T v) { return T(std::countl_zero(v)); }  // the width of the type for 0
inline bool any(bool3 v) { return v.x || v.y || v.z; }

struct atomic_uint { uint value; };
enum memory_order { memory_order_relaxed };
inline void atomic_store_explicit(atomic_uint* to, uint value, memory_order) { to->value = value; }
inline uint atomic_fetch_add_explicit(atomic_uint* at, uint n, memory_order) {
    const uint before = at->value;
    at->value += n;
    metal_on_cpu::machine.took(before);
    return before;
}

// ---- Functions of a SIMD group

namespace on_cpu {
// Waits for all lanes. `answer` makes the results of all lanes from what they bring.
template <class In, class Out, class Answer>
Out meet(const Site& site, const In& in, Answer) {
    struct Call { In in; Out out; };
    Call call{in, Out{}};
    metal_on_cpu::machine.wait(site, &call, [](void* const* calls) {
        In all[metal_on_cpu::kLanes];
        Out out[metal_on_cpu::kLanes];
        for (uint i = 0; i < metal_on_cpu::kLanes; ++i) all[i] = static_cast<Call*>(calls[i])->in;
        Answer{}(all, out);
        for (uint i = 0; i < metal_on_cpu::kLanes; ++i) static_cast<Call*>(calls[i])->out = out[i];
    });
    return call.out;
}
template <class T> struct FromLane { T value; uint lane; };
} // namespace on_cpu

struct simd_vote {
    using vote_t = ulong;
    uint64_t lanes;
    operator vote_t() const { return lanes; }
};
inline simd_vote simd_ballot(bool here, Site site = Site::current()) {
    return {on_cpu::meet<bool, uint64_t>(site, here, [](const bool* in, uint64_t* out) {
        uint64_t lanes = 0;
        for (uint i = 0; i < 32; ++i) lanes |= uint64_t(in[i]) << i;
        std::fill_n(out, 32, lanes);
    })};
}
inline bool simd_any(bool here, Site site = Site::current()) {
    return on_cpu::meet<bool, bool>(site, here, [](const bool* in, bool* out) {
        std::fill_n(out, 32, std::any_of(in, in + 32, [](bool b) { return b; }));
    });
}
inline bool simd_all(bool here, Site site = Site::current()) {
    return on_cpu::meet<bool, bool>(site, here, [](const bool* in, bool* out) {
        std::fill_n(out, 32, std::all_of(in, in + 32, [](bool b) { return b; }));
    });
}
template <class T> T simd_sum(T value, Site site = Site::current()) {
    return on_cpu::meet<T, T>(site, value, [](const T* in, T* out) {
        T sum = 0;
        for (uint i = 0; i < 32; ++i) sum += in[i];
        std::fill_n(out, 32, sum);
    });
}
template <class T> T simd_prefix_exclusive_sum(T value, Site site = Site::current()) {
    return on_cpu::meet<T, T>(site, value, [](const T* in, T* out) {
        T sum = 0;
        for (uint i = 0; i < 32; ++i) {
            out[i] = sum;
            sum += in[i];
        }
    });
}
// Every lane can name another one here, but it has to be one of the 32.
template <class T> T simd_shuffle(T value, uint from, Site site = Site::current()) {
    using In = on_cpu::FromLane<T>;
    return on_cpu::meet<In, T>(site, In{value, from}, [](const In* in, T* out) {
        for (uint i = 0; i < 32; ++i) {
            if (in[i].lane > 31) metal_on_cpu::fail("lane %u asks for the value of lane %u", i, in[i].lane);
            out[i] = in[in[i].lane].value;
        }
    });
}
// All lanes have to name the same one.
template <class T> T simd_broadcast(T value, uint from, Site site = Site::current()) {
    using In = on_cpu::FromLane<T>;
    return on_cpu::meet<In, T>(site, In{value, from}, [](const In* in, T* out) {
        for (uint i = 0; i < 32; ++i)
            if (in[i].lane > 31 || in[i].lane != in[0].lane)
                metal_on_cpu::fail("broadcast from lane %u in lane 0, but from lane %u in lane %u", in[0].lane, in[i].lane, i);
        std::fill_n(out, 32, in[in[0].lane].value);
    });
}
template <class T> T simd_broadcast_first(T value, Site site = Site::current()) {
    return on_cpu::meet<T, T>(site, value, [](const T* in, T* out) { std::fill_n(out, 32, in[0]); });
}
// The value of the lane `by` before. The first ones get those of the last lanes of `fill`.
template <class T> T simd_shuffle_and_fill_up(T value, T fill, uint by, Site site = Site::current()) {
    struct In { T value, fill; uint by; };
    return on_cpu::meet<In, T>(site, In{value, fill, by}, [](const In* in, T* out) {
        for (uint i = 0; i < 32; ++i) {
            if (in[i].by > 31 || in[i].by != in[0].by) metal_on_cpu::fail("lane %u shifts by %u", i, in[i].by);
            out[i] = i >= in[i].by ? in[i - in[i].by].value : in[32 + i - in[i].by].fill;
        }
    });
}

enum class mem_flags : uint { mem_none = 0, mem_device = 1, mem_threadgroup = 2 };
constexpr mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(uint(a) | uint(b)); }
inline void simdgroup_barrier(mem_flags flags, Site site = Site::current()) {
    on_cpu::meet<mem_flags, bool>(site, flags, [](const mem_flags*, bool* out) { std::fill_n(out, 32, true); });
}
} // namespace metal

// ---- The words of the language. Nothing else may be included from here on.

#pragma clang diagnostic ignored "-Wunknown-attributes"  // [[buffer(0)]] and the like
#pragma clang diagnostic ignored "-Wdangling-else"
#pragma clang diagnostic ignored "-Wpass-failed"         // loops that can no longer be unrolled
#pragma clang diagnostic ignored "-Wunused-function"

#define constant const
#define device
#define thread
// In front of types this means nothing. A kernel that declares such memory needs another meaning for that.
#define threadgroup
#define kernel

// Loops count their rounds. `break` and `continue` still belong to the loop they are written in.
#define MA_ON_CPU_LOOP(text)                                              \
    ([](const char* function) -> ::metal_on_cpu::Loop& {                  \
        static ::metal_on_cpu::Loop loop(text, function, __LINE__);       \
        return loop;                                                      \
    }(__func__))
#define for(...)                                                                                 \
    for (::metal_on_cpu::Rounds ma_rounds(MA_ON_CPU_LOOP(#__VA_ARGS__)); ma_rounds.once();)      \
        for (__VA_ARGS__) if (ma_rounds.next()) {} else
#define while(...) while (MA_ON_CPU_LOOP(#__VA_ARGS__).again(bool(__VA_ARGS__)))
