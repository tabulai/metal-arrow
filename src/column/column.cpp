#include "ma/detail/column.hpp"
#include "ma/detail/cpu.hpp"
#include "ma/detail/keys.hpp"
#include "selection_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
using namespace ma::detail;
void check_native_array_process(const ArrowArray*);
uint64_t add(uint64_t a, uint64_t b) {
    uint64_t result;
    if (ma_checked_add(a,b,&result) != MA_OK) throw Error(MA_EOVERFLOW,"Arrow size addition overflow");
    return result;
}
uint64_t mul(uint64_t a, uint64_t b) {
    uint64_t result;
    if (ma_checked_mul(a,b,&result) != MA_OK) throw Error(MA_EOVERFLOW,"Arrow size multiplication overflow");
    return result;
}
uint64_t bits_size(uint64_t bits) { return bits / 8 + (bits % 8 != 0); }
const uint8_t* address(const void* base, uint64_t offset, uint64_t length) {
    if (!base) {
        if (length) throw Error(MA_EINVAL,"missing Arrow data buffer");
        return nullptr;
    }
    const auto location = reinterpret_cast<uintptr_t>(base);
    const auto end = add(add(location,offset),length);
    if (end > std::numeric_limits<uintptr_t>::max()) throw Error(MA_EOVERFLOW,"Arrow address range overflow");
    return reinterpret_cast<const uint8_t*>(location + offset);
}
uint64_t offset_at(const void* base, uint64_t index, uint32_t width) {
    const auto* bytes = address(base,mul(index,width),width);
    if (width == 4) {
        int32_t value; std::memcpy(&value,bytes,4);
        if (value < 0) throw Error(MA_EINVAL,"negative Arrow offset");
        return static_cast<uint64_t>(value);
    }
    int64_t value; std::memcpy(&value,bytes,8);
    if (value < 0) throw Error(MA_EINVAL,"negative Arrow offset");
    return static_cast<uint64_t>(value);
}
bool is_all_ascii_range(const uint8_t* data, uint64_t size) noexcept {
    uint64_t i = 0;
#if defined(__ARM_NEON)
    while (size - i >= 64) {
        const uint8x16_t v0 = vld1q_u8(data + i);
        const uint8x16_t v1 = vld1q_u8(data + i + 16);
        const uint8x16_t v2 = vld1q_u8(data + i + 32);
        const uint8x16_t v3 = vld1q_u8(data + i + 48);
        const uint8x16_t or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
        if (vmaxvq_u8(or_all) >= 0x80u) return false;
        i += 64;
    }
    while (size - i >= 16) {
        if (vmaxvq_u8(vld1q_u8(data + i)) >= 0x80u) return false;
        i += 16;
    }
#endif
    while (size - i >= 8) {
        uint64_t word;
        std::memcpy(&word, data + i, sizeof(word));
        if ((word & 0x8080808080808080ull) != 0) return false;
        i += 8;
    }
    for (; i < size; ++i) {
        if (data[i] >= 0x80u) return false;
    }
    return true;
}
bool is_all_ascii(const uint8_t* data, uint64_t size) {
    if (size < (256u << 10)) return is_all_ascii_range(data, size);
    std::atomic<bool> non_ascii{false};
    parallel::parallel_for(size, 65536, [&](unsigned, uint64_t begin, uint64_t end) {
        if (non_ascii.load(std::memory_order_relaxed)) return;
        if (!is_all_ascii_range(data + begin, end - begin))
            non_ascii.store(true, std::memory_order_relaxed);
    });
    return !non_ascii.load(std::memory_order_relaxed);
}
bool utf8(const uint8_t* data, uint64_t size) noexcept {
    uint64_t i = 0;
    while (i < size) {
#if defined(__ARM_NEON)
        while (size - i >= 64) {
            const uint8x16_t v0 = vld1q_u8(data + i);
            const uint8x16_t v1 = vld1q_u8(data + i + 16);
            const uint8x16_t v2 = vld1q_u8(data + i + 32);
            const uint8x16_t v3 = vld1q_u8(data + i + 48);
            const uint8x16_t or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
            if (vmaxvq_u8(or_all) >= 0x80u) break;
            i += 64;
        }
        while (size - i >= 16) {
            if (vmaxvq_u8(vld1q_u8(data + i)) >= 0x80u) break;
            i += 16;
        }
#endif
        while (size - i >= 8) {
            uint64_t word;
            std::memcpy(&word, data + i, sizeof(word));
            if ((word & 0x8080808080808080ull) != 0) break;
            i += 8;
        }
        if (i >= size) break;
        uint32_t value = data[i++], count = 0, minimum = 0;
        if (value < 0x80) continue;
        if (value >= 0xc2 && value <= 0xdf) { value &= 31; count = 1; minimum = 0x80; }
        else if (value >= 0xe0 && value <= 0xef) { value &= 15; count = 2; minimum = 0x800; }
        else if (value >= 0xf0 && value <= 0xf4) { value &= 7; count = 3; minimum = 0x10000; }
        else return false;
        if (count > size - i) return false;
        for (uint32_t j = 0; j < count; ++j) {
            const auto ch = data[i++];
            if ((ch & 0xc0) != 0x80) return false;
            value = (value << 6) | (ch & 63);
        }
        if (value < minimum || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)) return false;
    }
    return true;
}
template<class Off>
void validate_offsets_typed(const uint8_t* base, uint64_t length, uint64_t& begin_out, uint64_t& end_out) {
    auto load_off = [base](uint64_t i) noexcept -> Off {
        Off value;
        std::memcpy(&value, base + i * sizeof(Off), sizeof(Off));
        return value;
    };
    if (length < 65536) {
        const Off first = load_off(0);
        if (first < 0) throw Error(MA_EINVAL, "negative Arrow offset");
        Off prev = first;
        for (uint64_t i = 1; i <= length; ++i) {
            const Off next = load_off(i);
            if (next < 0) throw Error(MA_EINVAL, "negative Arrow offset");
            if (next < prev) throw Error(MA_EINVAL, "non-monotonic Arrow offsets");
            prev = next;
        }
        begin_out = static_cast<uint64_t>(first);
        end_out = static_cast<uint64_t>(prev);
        return;
    }
    parallel::EarliestError err;
    parallel::parallel_for(length + 1, 65536, [&](unsigned, uint64_t b, uint64_t e) {
        if (b >= err.min_key()) return;
        Off prev = b == 0 ? Off{0} : load_off(b - 1);
        for (uint64_t i = b; i < e; ++i) {
            const Off cur = load_off(i);
            if (cur < 0) {
                err.record(i, MA_EINVAL, "negative Arrow offset");
                return;
            }
            if (i > 0 && cur < prev) {
                err.record(i, MA_EINVAL, "non-monotonic Arrow offsets");
                return;
            }
            prev = cur;
        }
    });
    err.rethrow();
    begin_out = static_cast<uint64_t>(load_off(0));
    end_out = static_cast<uint64_t>(load_off(length));
}
template<class Off>
void validate_utf8_strings_typed(const uint8_t* off_base, const uint8_t* data_base, uint64_t begin_off,
                                 const uint8_t* validity, uint64_t physical, uint64_t length, bool has_nulls) {
    auto load_off = [off_base](uint64_t i) noexcept -> uint64_t {
        Off value;
        std::memcpy(&value, off_base + i * sizeof(Off), sizeof(Off));
        return static_cast<uint64_t>(value);
    };
    auto check_range = [&](uint64_t b, uint64_t e, std::atomic<bool>* stop) noexcept -> bool {
        uint64_t left = load_off(b);
        for (uint64_t i = b; i < e; ++i) {
            if (stop && (i & 1023u) == 0 && stop->load(std::memory_order_relaxed)) return true;
            const uint64_t right = load_off(i + 1);
            if ((!has_nulls || cpu::bit(validity, physical + i)) && right > left) {
                if (!utf8(data_base + (left - begin_off), right - left)) return false;
            }
            left = right;
        }
        return true;
    };
    if (length < 16384) {
        if (!check_range(0, length, nullptr)) throw Error(MA_EINVAL, "invalid UTF-8 Arrow string");
        return;
    }
    std::atomic<bool> bad{false};
    parallel::parallel_for(length, 16384, [&](unsigned, uint64_t b, uint64_t e) {
        if (bad.load(std::memory_order_relaxed)) return;
        if (!check_range(b, e, &bad)) bad.store(true, std::memory_order_relaxed);
    });
    if (bad.load(std::memory_order_relaxed)) throw Error(MA_EINVAL, "invalid UTF-8 Arrow string");
}
template<class T>
void validate_dict_indices_typed(const uint8_t* values_base, const uint8_t* validity, uint64_t physical,
                                 uint64_t length, uint64_t dict_len, bool has_nulls) {
    constexpr bool is_signed = std::is_signed_v<T>;
    auto check_one = [values_base, dict_len](uint64_t i, const char*& msg) noexcept -> bool {
        T raw;
        std::memcpy(&raw, values_base + i * sizeof(T), sizeof(T));
        if constexpr (is_signed) {
            const int64_t s = static_cast<int64_t>(raw);
            if (static_cast<uint64_t>(s) >= dict_len) {
                msg = s < 0 ? "negative Arrow dictionary index" : "Arrow dictionary index exceeds dictionary";
                return false;
            }
        } else {
            if (static_cast<uint64_t>(raw) >= dict_len) {
                msg = "Arrow dictionary index exceeds dictionary";
                return false;
            }
        }
        return true;
    };
    if (length < 65536) {
        const char* msg = nullptr;
        if (!has_nulls) {
            for (uint64_t i = 0; i < length; ++i)
                if (!check_one(i, msg)) throw Error(MA_EINVAL, msg);
        } else {
            for (uint64_t i = 0; i < length; ++i)
                if (cpu::bit(validity, physical + i) && !check_one(i, msg)) throw Error(MA_EINVAL, msg);
        }
        return;
    }
    parallel::EarliestError err;
    parallel::parallel_for(length, 65536, [&](unsigned, uint64_t b, uint64_t e) {
        if (b >= err.min_key()) return;
        const char* msg = nullptr;
        if (!has_nulls) {
            for (uint64_t i = b; i < e; ++i) {
                if (!check_one(i, msg)) {
                    err.record(i, MA_EINVAL, msg);
                    return;
                }
            }
        } else {
            for (uint64_t i = b; i < e; ++i) {
                if (cpu::bit(validity, physical + i) && !check_one(i, msg)) {
                    err.record(i, MA_EINVAL, msg);
                    return;
                }
            }
        }
    });
    err.rethrow();
}
// Buffers of live exports, by first byte. A consumer that wraps an export and
// re-exports it (PyArrow does) installs its own release callback but passes our
// buffer pointers through, so import recognizes exports by buffer, not by root.
// An entry lives exactly as long as the export owner holding it; a hit is only
// used while its buffer is still alive (weak_ptr) and in the import context.
struct ExportedEntry {
    std::weak_ptr<ma_buffer> buffer;
    std::weak_ptr<const ArrayData> array;
    uint8_t slot = 0;
};
struct ExportRegistry {
    pid_t pid = getpid();
    std::atomic<size_t> count{0};
    std::mutex mutex;
    std::multimap<const void*, ExportedEntry> buffers;
};
using Registration = std::multimap<const void*, ExportedEntry>::iterator;
// A forked child gets a fresh registry: the parent's may be locked by a thread
// that does not exist in the child, and its buffers are unusable there anyway.
ExportRegistry& export_registry() {
    static std::atomic<ExportRegistry*> current{nullptr};
    auto* registry = current.load(std::memory_order_acquire);
    if (registry && registry->pid == getpid()) return *registry;
    auto* fresh = new ExportRegistry; // an inherited registry is deliberately leaked
    if (current.compare_exchange_strong(registry, fresh, std::memory_order_acq_rel)) return *fresh;
    delete fresh;
    return *registry;
}
struct ExportedMatch {
    SharedBuffer buffer;
    std::shared_ptr<const ArrayData> array;
    uint64_t size = 0;
};
// The live exported buffer of ctx spanning exactly [start, start + bytes), if any.
SharedBuffer exported_buffer(ma_context* ctx, const uint8_t* start, uint64_t bytes) {
    if (!start || !bytes) return {};
    auto& registry = export_registry();
    if (registry.count.load(std::memory_order_acquire) == 0) return {};
    std::vector<std::weak_ptr<ma_buffer>> candidates;
    {
        std::lock_guard lock(registry.mutex);
        const auto range = registry.buffers.equal_range(start);
        for (auto entry = range.first; entry != range.second; ++entry) candidates.push_back(entry->second.buffer);
    }
    for (const auto& candidate : candidates) {
        auto buffer = candidate.lock();
        if (!buffer) continue;
        try {
            const auto view = read(buffer.get(), ctx); // throws for another context or process
            if (view.data == start && view.size == bytes) return buffer;
        } catch (const Error&) {}
    }
    return {};
}
// Matches a live immutable exported ArrayData of ctx owning `base` at `slot`.
template<class Pred>
ExportedMatch find_exported_array(ma_context* ctx, const void* base, uint8_t slot, Pred&& pred) {
    if (!base) return {};
    auto& registry = export_registry();
    if (registry.count.load(std::memory_order_acquire) == 0) return {};
    std::vector<ExportedEntry> candidates;
    {
        std::lock_guard lock(registry.mutex);
        const auto range = registry.buffers.equal_range(base);
        for (auto entry = range.first; entry != range.second; ++entry) {
            if (entry->second.slot == slot) candidates.push_back(entry->second);
        }
    }
    for (const auto& candidate : candidates) {
        auto buffer = candidate.buffer.lock();
        auto array = candidate.array.lock();
        if (!buffer || !array) continue;
        try {
            const auto view = read(buffer.get(), ctx); // throws for another context or process
            if (view.data == base && pred(*array, view.size)) return {std::move(buffer), std::move(array), view.size};
        } catch (const Error&) {}
    }
    return {};
}
struct BufferPlan {
    enum class Kind { Copy, Bitmap, Offsets, Zero, Retain } kind = Kind::Zero;
    const void* source = nullptr;
    uint64_t bytes = 0, start = 0, count = 0, base = 0;
    uint32_t width = 0;
    SharedBuffer retained; // Retain: an existing native buffer holding exactly these bytes
};
struct ArrayPlan {
    std::shared_ptr<const Schema> schema;
    int64_t length = 0, null_count = 0;
    std::vector<BufferPlan> buffers;
    std::vector<std::unique_ptr<ArrayPlan>> children;
    std::unique_ptr<ArrayPlan> dictionary;
    // capacity counts every payload buffer; reserve only the ones to allocate.
    uint64_t copied = 0, capacity = 0, reserve = 0, empty_arrays = 0;
};
struct Planner {
    ma_context* context;
    uint64_t nodes = 0;
    std::unordered_set<const ArrowArray*> active;
    bool retain = true; // false for MA_COPY_ALWAYS
    // After validation: share a buffer instead of copying it when its exact
    // normalized bytes already are one of ctx's live exported buffers. Offsets
    // must already start at zero and bitmaps on a byte, with zero tail bits.
    void adopt(BufferPlan& buffer) const {
        if (!retain || !buffer.bytes) return;
        const uint8_t* start = nullptr;
        if (buffer.kind == BufferPlan::Kind::Copy) start = static_cast<const uint8_t*>(buffer.source);
        else if (buffer.kind == BufferPlan::Kind::Bitmap) {
            if (buffer.start % 8) return;
            start = address(buffer.source, buffer.start / 8, buffer.bytes);
        } else if (buffer.kind == BufferPlan::Kind::Offsets) {
            if (buffer.base) return;
            start = address(buffer.source, mul(buffer.start, buffer.width), buffer.bytes);
        } else return;
        auto native = exported_buffer(context, start, buffer.bytes);
        if (!native) return;
        if (buffer.kind == BufferPlan::Kind::Bitmap && buffer.count % 8 &&
            (start[buffer.bytes - 1] >> (buffer.count % 8)))
            return;
        buffer.kind = BufferPlan::Kind::Retain;
        buffer.retained = std::move(native);
    }
    std::unique_ptr<ArrayPlan> build(const ArrowArray* input, std::shared_ptr<const Schema> schema,
                                    uint64_t start, uint64_t length, uint32_t depth=0) {
        if (!input || !input->release) throw Error(MA_EINVAL,"Arrow array is missing or released");
        check_native_array_process(input);
        if (depth > 64 || ++nodes > 65536) throw Error(MA_EINVAL,"Arrow array nesting/node limit exceeded");
        if (!active.insert(input).second) throw Error(MA_EINVAL,"cyclic Arrow array");
        struct Pop { std::unordered_set<const ArrowArray*>& set; const ArrowArray* pointer; ~Pop(){set.erase(pointer);} } pop{active,input};
        if (input->length < 0 || input->offset < 0 || input->null_count < -1 || input->null_count > input->length)
            throw Error(MA_EINVAL,"invalid Arrow length, offset or null count");
        if (add(static_cast<uint64_t>(input->offset),static_cast<uint64_t>(input->length)) > INT64_MAX)
            throw Error(MA_EOVERFLOW,"Arrow offset plus length exceeds int64");
        if (add(start,length) > static_cast<uint64_t>(input->length)) throw Error(MA_EINVAL,"Arrow child range is too short");
        if (input->n_children != static_cast<int64_t>(schema->children.size()) || (input->n_children && !input->children))
            throw Error(MA_EINVAL,"Arrow children disagree with schema");
        if (bool(input->dictionary) != bool(schema->dictionary)) throw Error(MA_EINVAL,"Arrow dictionary disagrees with schema");
        const auto kind=schema->layout.kind;
        const int64_t buffer_count = kind==LayoutKind::Null ? 0 :
            (kind==LayoutKind::Struct || kind==LayoutKind::FixedList ? 1 : (kind==LayoutKind::Binary ? 3 : 2));
        if (input->n_buffers != buffer_count || (buffer_count && !input->buffers))
            throw Error(MA_EINVAL,"Arrow buffer count disagrees with physical layout");
        auto result=std::make_unique<ArrayPlan>();
        result->schema=std::move(schema); result->length=static_cast<int64_t>(length);
        result->buffers.resize(static_cast<size_t>(buffer_count));
        result->empty_arrays=length==0;
        const auto physical=add(static_cast<uint64_t>(input->offset),start);
        const void* validity=buffer_count ? input->buffers[0] : nullptr;
        uint64_t nulls=0;
        SharedBuffer retained_validity;
        if (kind==LayoutKind::Null) nulls=length;
        else {
            if (!validity && input->null_count>0) throw Error(MA_EINVAL,"nulls require an Arrow validity bitmap");
            if (length && validity) {
                const uint64_t valid_span = bits_size(add(physical,length));
                address(validity,0,valid_span);
                bool counted = false;
                if (retain && physical == 0) {
                    auto match = find_exported_array(context, validity, 0, [&](const ArrayData& a, uint64_t size) {
                        return static_cast<uint64_t>(a.length) == length && size == valid_span;
                    });
                    if (match.array) {
                        nulls = static_cast<uint64_t>(match.array->null_count);
                        const auto* bytes = static_cast<const uint8_t*>(validity);
                        if (nulls && (length % 8 == 0 || (bytes[valid_span - 1] >> (length % 8)) == 0))
                            retained_validity = std::move(match.buffer);
                        counted = true;
                    }
                }
                if (!counted) {
                    // The entire bitmap range is checked above; count complete
                    // words rather than validating its address again for each bit.
                    nulls=length-cpu::count_set(static_cast<const uint8_t*>(validity),physical,length);
                }
            }
        }
        if (input->null_count >= 0 && ((start==0 && length==static_cast<uint64_t>(input->length)) || input->null_count==0) &&
            nulls != static_cast<uint64_t>(input->null_count))
            throw Error(MA_EINVAL,"Arrow null count disagrees with bitmap");
        // Preserve field nullability as schema metadata. Physical child nulls
        // can be masked by a null parent even for a non-nullable child field;
        // a local bitmap check cannot validate that logical ancestor contract.
        result->null_count=static_cast<int64_t>(nulls);
        if (kind!=LayoutKind::Null && nulls) {
            if (retained_validity)
                result->buffers[0]={BufferPlan::Kind::Retain,validity,bits_size(length),physical,length,0,0,std::move(retained_validity)};
            else
                result->buffers[0]={BufferPlan::Kind::Bitmap,validity,bits_size(length),physical,length,0,0,{}};
        }
        const auto& layout=result->schema->layout;
        if (kind==LayoutKind::Fixed) {
            const auto bytes=mul(length,layout.byte_width);
            const auto* data = length && input->buffers[1] ? address(input->buffers[1],mul(physical,layout.byte_width),bytes) : nullptr;
            if (bytes && !data && nulls!=length) throw Error(MA_EINVAL,"missing non-null Arrow values");
            result->buffers[1]={data ? BufferPlan::Kind::Copy : BufferPlan::Kind::Zero,data,bytes,0,0,0,0,{}};
        } else if (kind==LayoutKind::Boolean) {
            if (length && !input->buffers[1] && nulls!=length) throw Error(MA_EINVAL,"missing Arrow boolean values");
            if (length && input->buffers[1]) address(input->buffers[1],0,bits_size(add(physical,length)));
            result->buffers[1]={input->buffers[1] ? BufferPlan::Kind::Bitmap : BufferPlan::Kind::Zero,input->buffers[1],bits_size(length),physical,length,0,0,{}};
        } else if (kind==LayoutKind::Binary || kind==LayoutKind::List) {
            uint64_t begin=0,end=0;
            const uint64_t off_count = add(length, 1);
            const uint64_t off_bytes = mul(off_count, layout.offset_width);
            const uint8_t* off_base = nullptr;
            ExportedMatch off_match;
            if (length) {
                off_base = address(input->buffers[1], mul(physical, layout.offset_width), off_bytes);
                if (retain) {
                    off_match = find_exported_array(context, input->buffers[1], 1, [&](const ArrayData& a, uint64_t) {
                        const auto ak = a.schema->layout.kind;
                        return (ak == LayoutKind::Binary || ak == LayoutKind::List) &&
                               a.schema->layout.offset_width == layout.offset_width &&
                               physical + length <= static_cast<uint64_t>(a.length);
                    });
                }
                if (off_match.array) {
                    begin = offset_at(input->buffers[1], physical, layout.offset_width);
                    end = offset_at(input->buffers[1], physical + length, layout.offset_width);
                } else if (layout.offset_width == 4) {
                    validate_offsets_typed<int32_t>(off_base, length, begin, end);
                } else {
                    validate_offsets_typed<int64_t>(off_base, length, begin, end);
                }
            }
            if (length && off_match.array && physical == 0 && begin == 0 && off_match.size == off_bytes) {
                result->buffers[1]={BufferPlan::Kind::Retain,input->buffers[1],off_bytes,physical,off_count,begin,layout.offset_width,off_match.buffer};
            } else {
                result->buffers[1]={length ? BufferPlan::Kind::Offsets : BufferPlan::Kind::Zero,input->buffers[1],off_bytes,physical,off_count,begin,layout.offset_width,{}};
            }
            if (kind==LayoutKind::Binary) {
                const auto bytes=end-begin;
                const auto* data=bytes ? address(input->buffers[2],begin,bytes) : nullptr;
                bool utf8_trusted = false;
                SharedBuffer retained_data;
                if (retain && bytes && off_match.array && off_match.array->buffers.size() > 2 && off_match.array->buffers[2]) {
                    const auto dview = read(off_match.array->buffers[2].get(), context);
                    if (dview.data == input->buffers[2]) {
                        if (begin == 0 && dview.size == bytes) retained_data = off_match.array->buffers[2];
                        const auto& ofmt = off_match.array->schema->format;
                        if (ofmt == "u" || ofmt == "U") {
                            if (off_match.array->null_count == 0) {
                                utf8_trusted = true;
                            } else if (validity && !off_match.array->buffers.empty() && off_match.array->buffers[0] &&
                                       read(off_match.array->buffers[0].get(), context).data == validity) {
                                utf8_trusted = true;
                            }
                        }
                    }
                }
                if (retained_data)
                    result->buffers[2]={BufferPlan::Kind::Retain,data,bytes,0,0,0,0,std::move(retained_data)};
                else
                    result->buffers[2]={BufferPlan::Kind::Copy,data,bytes,0,0,0,0,{}};
                if (!utf8_trusted && bytes && (result->schema->format=="u" || result->schema->format=="U")) {
                    if (!is_all_ascii(data, bytes)) {
                        const auto* vbits = static_cast<const uint8_t*>(validity);
                        if (layout.offset_width == 4)
                            validate_utf8_strings_typed<int32_t>(off_base, data, begin, vbits, physical, length, nulls != 0);
                        else
                            validate_utf8_strings_typed<int64_t>(off_base, data, begin, vbits, physical, length, nulls != 0);
                    }
                }
            } else {
                result->children.push_back(build(input->children[0],result->schema->children[0],begin,end-begin,depth+1));
            }
        } else if (kind==LayoutKind::Struct || kind==LayoutKind::FixedList) {
            const uint64_t child_start=length ? (kind==LayoutKind::FixedList ? mul(physical,static_cast<uint64_t>(layout.list_size)) : physical) : 0;
            const uint64_t child_length=kind==LayoutKind::FixedList ? mul(length,static_cast<uint64_t>(layout.list_size)) : length;
            for (size_t i=0;i<result->schema->children.size();++i)
                result->children.push_back(build(input->children[i],result->schema->children[i],child_start,child_length,depth+1));
        }
        if (input->dictionary) {
            if (input->dictionary->length < 0) throw Error(MA_EINVAL,"negative dictionary length");
            result->dictionary=build(input->dictionary,result->schema->dictionary,0,static_cast<uint64_t>(input->dictionary->length),depth+1);
            // Dictionary indices are integer storage. Check defined indices only.
            if (length && nulls != length) {
                const uint64_t dict_len = static_cast<uint64_t>(input->dictionary->length);
                bool dict_trusted = false;
                if (retain && input->buffers[1]) {
                    auto match = find_exported_array(context, input->buffers[1], 1, [&](const ArrayData& a, uint64_t) {
                        if (!a.dictionary || a.schema->format != result->schema->format ||
                            a.schema->layout.byte_width != layout.byte_width ||
                            physical + length > static_cast<uint64_t>(a.length) ||
                            static_cast<uint64_t>(a.dictionary->length) > dict_len)
                            return false;
                        if (a.null_count == 0) return true;
                        return validity && !a.buffers.empty() && a.buffers[0] &&
                               read(a.buffers[0].get(), context).data == validity;
                    });
                    if (match.array) {
                        dict_trusted = true;
                        if (physical == 0 && match.size == result->buffers[1].bytes &&
                            result->buffers[1].kind == BufferPlan::Kind::Copy) {
                            result->buffers[1].kind = BufferPlan::Kind::Retain;
                            result->buffers[1].retained = std::move(match.buffer);
                        }
                    }
                }
                if (!dict_trusted) {
                    const auto* values_base = static_cast<const uint8_t*>(result->buffers[1].source);
                    const auto* vbits = static_cast<const uint8_t*>(validity);
                    const bool is_signed = result->schema->format.size() == 1 &&
                                           std::string_view("csil").find(result->schema->format[0]) != std::string_view::npos;
                    const bool has_nulls = nulls != 0;
                    if (is_signed) {
                        if (layout.byte_width == 1) validate_dict_indices_typed<int8_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                        else if (layout.byte_width == 2) validate_dict_indices_typed<int16_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                        else if (layout.byte_width == 4) validate_dict_indices_typed<int32_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                        else validate_dict_indices_typed<int64_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                    } else {
                        if (layout.byte_width == 1) validate_dict_indices_typed<uint8_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                        else if (layout.byte_width == 2) validate_dict_indices_typed<uint16_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                        else if (layout.byte_width == 4) validate_dict_indices_typed<uint32_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                        else validate_dict_indices_typed<uint64_t>(values_base, vbits, physical, length, dict_len, has_nulls);
                    }
                }
            }
        }
        for (auto& buffer:result->buffers) if (buffer.bytes) {
            adopt(buffer);
            if (buffer.kind==BufferPlan::Kind::Retain) {
                result->capacity=add(result->capacity,owned_capacity(buffer.retained.get()));
                continue;
            }
            const auto padded=padded_capacity(buffer.bytes,context);
            result->capacity=add(result->capacity,padded);
            result->copied=add(result->copied,buffer.bytes);
            result->reserve=add(result->reserve,padded);
        }
        auto accumulate=[&](const ArrayPlan& child) {
            result->copied=add(result->copied,child.copied); result->capacity=add(result->capacity,child.capacity);
            result->reserve=add(result->reserve,child.reserve);
            result->empty_arrays=add(result->empty_arrays,child.empty_arrays);
        };
        for (const auto& child:result->children) accumulate(*child);
        if (result->dictionary) accumulate(*result->dictionary);
        return result;
    }
};
void copy_import_payload(uint8_t* destination, const void* source, size_t bytes,
                         [[maybe_unused]] bool gpu_key_snapshot) {
#ifdef __APPLE__
    constexpr size_t min_lane_bytes = 8u << 20;
    static std::binary_semaphore gpu_copy_slot{1};
    const size_t hw = static_cast<size_t>(parallel::hardware_lanes());
    if (hw > 1) {
        size_t lanes = 1;
        bool release_slot = false;
        dispatch_queue_t queue = nullptr;
        if (gpu_key_snapshot) {
            if (bytes >= min_lane_bytes && gpu_copy_slot.try_acquire()) {
                release_slot = true;
                lanes = std::min<size_t>({12, hw, bytes / (1u << 20)});
                queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            }
        } else if (bytes >= 2 * min_lane_bytes) {
            // Preserve gpu_copy_slot throttling so concurrent wide snapshots do
            // not oversubscribe GCD; an uncontended <256 MiB snapshot uses up to
            // 12 lanes instead of capping at 4.
            const bool wide = gpu_copy_slot.try_acquire();
            release_slot = wide;
            const size_t max_lanes = bytes >= (256u << 20) ? 16 : (wide ? 12 : 4);
            lanes = std::min<size_t>({max_lanes, hw, bytes / min_lane_bytes});
        }
        if (lanes > 1) {
            struct Copy {
                uint8_t* destination;
                const uint8_t* source;
                size_t bytes, stride, lanes;
            };
            // Keep the first lanes page-aligned on Apple Silicon; the final lane
            // owns the remainder. All copies complete before the producer is released.
            constexpr size_t alignment = 16u << 10;
            Copy copy{destination, static_cast<const uint8_t*>(source), bytes, bytes / lanes / alignment * alignment, lanes};
            dispatch_apply_f(lanes, queue, &copy, [](void* data, size_t lane) {
                const auto& work = *static_cast<const Copy*>(data);
                const size_t start = lane * work.stride;
                const size_t length = lane + 1 == work.lanes ? work.bytes - start : work.stride;
                std::memcpy(work.destination + start, work.source + start, length);
            });
            if (release_slot) gpu_copy_slot.release();
            return;
        }
        if (release_slot) gpu_copy_slot.release();
    }
#endif
    std::memcpy(destination, source, bytes);
}

struct MaterializeCopyTask {
    const BufferPlan* plan;
    uint8_t* data;
    bool gpu_key_snapshot;
};

void execute_materialize_task(const MaterializeCopyTask& task, bool allow_nested_parallel) {
    const BufferPlan& buffer = *task.plan;
    uint8_t* data = task.data;
    if (buffer.kind == BufferPlan::Kind::Copy) {
        if (allow_nested_parallel) {
            copy_import_payload(data, buffer.source, static_cast<size_t>(buffer.bytes), task.gpu_key_snapshot);
        } else {
            std::memcpy(data, buffer.source, static_cast<size_t>(buffer.bytes));
        }
    } else if (buffer.kind == BufferPlan::Kind::Bitmap) {
        const auto* source = static_cast<const uint8_t*>(buffer.source);
        if (buffer.start % 8 == 0) {
            if (allow_nested_parallel) {
                copy_import_payload(data, source + buffer.start / 8, static_cast<size_t>(buffer.bytes), false);
            } else {
                std::memcpy(data, source + buffer.start / 8, static_cast<size_t>(buffer.bytes));
            }
            if (buffer.count % 8) data[buffer.bytes - 1] &= static_cast<uint8_t>((1u << (buffer.count % 8)) - 1);
        } else {
            cpu::BitWriter writer(data);
            writer.copy(source, buffer.start, buffer.count);
            writer.finish();
        }
    } else if (buffer.kind == BufferPlan::Kind::Offsets) {
        const auto* src = static_cast<const uint8_t*>(buffer.source) + buffer.start * buffer.width;
        if (buffer.base == 0) {
            if (allow_nested_parallel) {
                copy_import_payload(data, src, static_cast<size_t>(buffer.bytes), task.gpu_key_snapshot);
            } else {
                std::memcpy(data, src, static_cast<size_t>(buffer.bytes));
            }
        } else if (buffer.width == 4) {
            const int32_t base32 = static_cast<int32_t>(buffer.base);
            if (allow_nested_parallel) {
                parallel::parallel_for(buffer.count, 65536, [&](unsigned, uint64_t b, uint64_t e) {
                    for (uint64_t i = b; i < e; ++i) {
                        int32_t v;
                        std::memcpy(&v, src + i * 4, 4);
                        v -= base32;
                        std::memcpy(data + i * 4, &v, 4);
                    }
                });
            } else {
                for (uint64_t i = 0; i < buffer.count; ++i) {
                    int32_t v;
                    std::memcpy(&v, src + i * 4, 4);
                    v -= base32;
                    std::memcpy(data + i * 4, &v, 4);
                }
            }
        } else {
            const int64_t base64 = static_cast<int64_t>(buffer.base);
            if (allow_nested_parallel) {
                parallel::parallel_for(buffer.count, 65536, [&](unsigned, uint64_t b, uint64_t e) {
                    for (uint64_t i = b; i < e; ++i) {
                        int64_t v;
                        std::memcpy(&v, src + i * 8, 8);
                        v -= base64;
                        std::memcpy(data + i * 8, &v, 8);
                    }
                });
            } else {
                for (uint64_t i = 0; i < buffer.count; ++i) {
                    int64_t v;
                    std::memcpy(&v, src + i * 8, 8);
                    v -= base64;
                    std::memcpy(data + i * 8, &v, 8);
                }
            }
        }
    }
}

std::shared_ptr<const ArrayData> allocate_materialize_tree(ma_context* ctx, const ArrayPlan& plan,
                                                           Reservation& reservation, bool gpu_execution,
                                                           std::vector<MaterializeCopyTask>& tasks) {
    // S1c: Extend gpu_key_snapshot from integer-only to all plain LayoutKind::Fixed
    // buffers so f32/f64/timestamps parallelize starting at 8 MiB instead of 16 MiB.
    const bool gpu_key_snapshot =
        gpu_execution && plan.schema->layout.kind == LayoutKind::Fixed && !extension(*plan.schema);
    auto result = std::make_shared<ArrayData>();
    result->schema = plan.schema;
    result->length = plan.length;
    result->null_count = plan.null_count;
    result->copied_bytes = plan.copied;
    result->owned_capacity_bytes = plan.capacity;
    result->normalized_empty_arrays = plan.empty_arrays;
    result->buffers.reserve(plan.buffers.size());
    for (const auto& buffer : plan.buffers) {
        if (!buffer.bytes) {
            result->buffers.emplace_back();
            continue;
        }
        if (buffer.kind == BufferPlan::Kind::Retain) {
            result->buffers.push_back(buffer.retained);
            continue;
        }
        // Copy, Bitmap and Offsets overwrite every logical byte, including the
        // last partial bitmap byte. Keep zero fill only for Zero buffers.
        const auto fill = buffer.kind == BufferPlan::Kind::Zero ? Fill::zero : Fill::unfilled;
        auto output = allocate_reserved(ctx, reservation, buffer.bytes, fill);
        if (buffer.kind != BufferPlan::Kind::Zero) {
            tasks.push_back(MaterializeCopyTask{&buffer, mutable_data(output.get()), gpu_key_snapshot});
        }
        result->buffers.emplace_back(std::move(output));
    }
    result->children.reserve(plan.children.size());
    for (const auto& child : plan.children) {
        result->children.push_back(allocate_materialize_tree(ctx, *child, reservation, gpu_execution, tasks));
    }
    if (plan.dictionary) {
        result->dictionary = allocate_materialize_tree(ctx, *plan.dictionary, reservation, gpu_execution, tasks);
    }
    return result;
}

std::shared_ptr<const ArrayData> materialize(ma_context* ctx, const ArrayPlan& plan, Reservation& reservation,
                                             bool gpu_execution = false) {
    // S1c: Pre-allocate every BufferPtr in deterministic DFS order first, then
    // parallelize >= 2 sub-8 MiB copies (total >= 4 MiB) across GCD lanes.
    std::vector<MaterializeCopyTask> tasks;
    auto result = allocate_materialize_tree(ctx, plan, reservation, gpu_execution, tasks);
    if (tasks.empty()) return result;
    if (tasks.size() == 1) {
        execute_materialize_task(tasks[0], true);
        return result;
    }
#ifdef __APPLE__
    constexpr uint64_t kSmallTaskCutoff = 8ull << 20;
    constexpr uint64_t kParallelSmallMinTotal = 4ull << 20;
    std::vector<MaterializeCopyTask> small_tasks;
    std::vector<MaterializeCopyTask> large_tasks;
    uint64_t small_total = 0;
    for (const auto& task : tasks) {
        if (task.plan->bytes < kSmallTaskCutoff) {
            small_tasks.push_back(task);
            small_total += task.plan->bytes;
        } else {
            large_tasks.push_back(task);
        }
    }
    if (small_tasks.size() >= 2 && small_total >= kParallelSmallMinTotal && parallel::hardware_lanes() > 1) {
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply_f(small_tasks.size(), queue, &small_tasks, [](void* raw, size_t idx) {
            const auto& batch = *static_cast<const std::vector<MaterializeCopyTask>*>(raw);
            execute_materialize_task(batch[idx], false);
        });
    } else {
        for (const auto& task : small_tasks) execute_materialize_task(task, true);
    }
    for (const auto& task : large_tasks) execute_materialize_task(task, true);
#else
    for (const auto& task : tasks) execute_materialize_task(task, true);
#endif
    return result;
}
void release_array(ArrowArray& array) noexcept { if (array.release) {try {array.release(&array);}catch(...){} array.release=nullptr;} }
struct BorrowedArray {
    ArrowArray array{};
    ~BorrowedArray() { release_array(array); }
};

void require_witness(const void* allocation, uint64_t capacity, const void* buffer,
                     uint64_t offset, uint64_t length) {
    const auto start = reinterpret_cast<uintptr_t>(address(buffer, offset, length));
    const auto base = reinterpret_cast<uintptr_t>(allocation);
    const auto end = add(base, capacity);
    if (!allocation || start < base || start > end || length > end - start)
        throw Error(MA_ENOTSUP, "integer key bytes lie outside their immutable owner");
}
void release_schema(ArrowSchema& schema) noexcept { if (schema.release) {try {schema.release(&schema);}catch(...){} schema.release=nullptr;} }
struct ArrayOwner {
    pid_t pid=getpid();
    std::shared_ptr<const ArrayData> data;
    std::vector<const void*> buffers;
    std::vector<ArrowArray*> children;
    ArrowArray* dictionary=nullptr;
    ExportRegistry* registry=nullptr;
    std::vector<Registration> registrations;
    ~ArrayOwner() {
        if (registry && registry->pid==getpid() && !registrations.empty()) {
            std::lock_guard lock(registry->mutex);
            for (const auto& entry:registrations) registry->buffers.erase(entry);
            registry->count.store(registry->buffers.size(), std::memory_order_release);
        }
        for (auto* child:children) {release_array(*child);delete child;}
        if (dictionary) {release_array(*dictionary);delete dictionary;}
    }
};
void exported_release(ArrowArray* array) noexcept {
    if (!array || !array->release) return;
    auto* owner=static_cast<ArrayOwner*>(array->private_data);
    if (!owner || owner->pid!=getpid()) return;
    array->release=nullptr;array->private_data=nullptr;
    delete owner;
}
void export_view(std::shared_ptr<const ArrayData> data,int64_t offset,int64_t length,int64_t null_count,ArrowArray* out) {
    if (!out || out->release) throw Error(MA_EINVAL,"Arrow array output must be released");
    auto owner=std::make_unique<ArrayOwner>(); owner->data=std::move(data);
    const auto& value=*owner->data;
    owner->buffers.reserve(value.buffers.size());
    for (const auto& buffer:value.buffers) owner->buffers.push_back(buffer ? read(buffer.get()).data : nullptr);
    {
        auto& registry=export_registry();
        owner->registry=&registry;
        owner->registrations.reserve(value.buffers.size());
        std::lock_guard lock(registry.mutex);
        for (size_t i=0;i<value.buffers.size();++i)
            if (owner->buffers[i] && read(value.buffers[i].get()).size)
                owner->registrations.push_back(registry.buffers.emplace(
                    owner->buffers[i], ExportedEntry{value.buffers[i], owner->data, static_cast<uint8_t>(i)}));
        if (!owner->registrations.empty())
            registry.count.store(registry.buffers.size(), std::memory_order_release);
    }
    owner->children.reserve(value.children.size());
    for (const auto& child:value.children) {
        auto item=std::make_unique<ArrowArray>();
        export_array(child,item.get());owner->children.push_back(item.release());
    }
    if (value.dictionary) {auto item=std::make_unique<ArrowArray>();export_array(value.dictionary,item.get());owner->dictionary=item.release();}
    ArrowArray result{};
    result.length=length;result.null_count=null_count;result.offset=offset;result.n_buffers=static_cast<int64_t>(owner->buffers.size());
    result.n_children=static_cast<int64_t>(owner->children.size());result.buffers=owner->buffers.empty()?nullptr:owner->buffers.data();
    result.children=owner->children.empty()?nullptr:owner->children.data();result.dictionary=owner->dictionary;
    result.release=exported_release;result.private_data=owner.get();*out=result;owner.release();
}
void check_native_array_process(const ArrowArray* array) {
    if (array->release != exported_release) return;
    const auto* owner=static_cast<const ArrayOwner*>(array->private_data);
    if (!owner || owner->pid!=getpid())
        throw Error(MA_ESTATE,"inherited Arrow array is unusable after fork");
}
}

struct ma_column {
    std::atomic<uint64_t> refs{1};
    pid_t pid=getpid();
    ma_context* context;
    std::shared_ptr<const ma::detail::ArrayData> data;
    ma_column(ma_context* ctx,std::shared_ptr<const ma::detail::ArrayData> value):context(ctx),data(std::move(value)){ma_context_retain(context);}
    ~ma_column(){ma_context_release(context);}
};
namespace ma::detail {
ma_arrow_import_options import_options(const ma_arrow_import_options* input) {
    ma_arrow_import_options result{sizeof(result),MA_ARROW_ABI_VERSION,MA_COPY_AUTO,0,1048576,INT64_MAX,{0,0}};
    if (input) {
        if (input->struct_size<sizeof(*input) || input->abi_version!=MA_ARROW_ABI_VERSION || input->flags || input->reserved[0] || input->reserved[1] || input->max_rows<0)
            throw Error(MA_EINVAL,"invalid Arrow import options");
        result=*input;
    }
    if (result.copy_policy!=MA_COPY_AUTO && result.copy_policy!=MA_COPY_NEVER && result.copy_policy!=MA_COPY_ALWAYS)
        throw Error(MA_EINVAL,"invalid Arrow copy policy");
    return result;
}
std::shared_ptr<const ArrayData> import_array_data(ma_context* ctx, const ArrowArray* array,
    std::shared_ptr<const Schema> schema, const ma_arrow_import_options& options, ma_execution execution) {
    check_context(ctx);
    if (!array || array->length<0) throw Error(MA_EINVAL,"invalid Arrow array length");
    if (array->length>options.max_rows) throw Error(MA_EOOM,"Arrow array exceeds declared row bound");
    const bool gpu_execution = cpu::gpu_route(execution) && storage_kind(ctx) == MA_BUFFER_METAL;
    Planner planner{ctx,0,{},options.copy_policy!=MA_COPY_ALWAYS};
    auto plan=planner.build(array,std::move(schema),0,static_cast<uint64_t>(array->length));
    // NEVER admits only arrays whose every payload byte is already ctx's: its
    // own unmodified exports. Foreign capacities are unknown, so no borrowing.
    if (options.copy_policy==MA_COPY_NEVER && plan->copied)
        throw Error(MA_ENOTSUP,"MA_COPY_NEVER: Arrow array is not an unmodified export of this context");
    auto reservation=reserve(ctx,plan->reserve);
    return materialize(ctx,*plan,reservation,gpu_execution);
}
const std::shared_ptr<const ArrayData>& column_data(const ma_column* column,ma_context* expected) {
    if (!column) throw Error(MA_EINVAL,"null column");
    if (column->pid!=getpid()) throw Error(MA_ESTATE,"inherited Arrow column is unusable after fork");
    if (expected) {check_context(expected);if (column->context!=expected) throw Error(MA_EINVAL,"column belongs to another context");}
    return column->data;
}
ColumnPtr make_column(ma_context* ctx,std::shared_ptr<const ArrayData> data) {
    check_context(ctx);return ColumnPtr(new ma_column(ctx,std::move(data)));
}
void export_array(std::shared_ptr<const ArrayData> data,ArrowArray* out) {
    if (!data) throw Error(MA_EINVAL,"missing Arrow array data");
    const auto length=data->length,null_count=data->null_count;
    export_view(std::move(data),0,length,null_count,out);
}
void export_slice(std::shared_ptr<const ArrayData> data,int64_t offset,int64_t length,ArrowArray* out) {
    if (!data || offset<0 || length<0 || offset>data->length-length) throw Error(MA_EINVAL,"invalid Arrow array slice");
    int64_t nulls=0;
    if (data->schema->layout.kind==LayoutKind::Null) nulls=length;
    else if (data->buffers[0])
        nulls=length-static_cast<int64_t>(cpu::count_set(read(data->buffers[0].get()).data,static_cast<uint64_t>(offset),static_cast<uint64_t>(length)));
    export_view(std::move(data),offset,length,nulls,out);
}
void export_batch(const std::vector<ColumnSlice>& columns,int64_t length,ArrowArray* out) {
    if (!out || out->release) throw Error(MA_EINVAL,"Arrow array output must be released");
    auto owner=std::make_unique<ArrayOwner>();
    owner->buffers.push_back(nullptr);
    owner->children.reserve(columns.size());
    for (const auto& column:columns) {
        if (column.length!=length) throw Error(MA_EINVAL,"record batch columns have different lengths");
        auto item=std::make_unique<ArrowArray>();
        export_slice(column.data,column.offset,column.length,item.get());owner->children.push_back(item.release());
    }
    ArrowArray result{};
    result.length=length;result.n_buffers=1;result.buffers=owner->buffers.data();
    result.n_children=static_cast<int64_t>(owner->children.size());result.children=owner->children.empty()?nullptr:owner->children.data();
    result.release=exported_release;result.private_data=owner.get();*out=result;owner.release();
}
}
namespace {
template<class Fn> ma_status column_api(const ma_column* column,Fn&& fn) noexcept {
    try {ma::detail::column_data(column);return ma::detail::api(column->context,std::forward<Fn>(fn));}
    catch(const ma::detail::Error& error){return error.status;}catch(...){return MA_EBACKEND;}
}
}
extern "C" {
ma_status ma_column_import(ma_context* ctx,ArrowArray* array,ArrowSchema* schema,const ma_arrow_import_options* options,ma_column** out) {
    return ma_column_import_for_execution(ctx, array, schema, options, MA_EXECUTION_CPU, out);
}
ma_status ma_column_import_for_execution(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
                                         const ma_arrow_import_options* options, ma_execution execution, ma_column** out) {
    return ma::detail::api(ctx,[&] {
        if (!out || !array || !schema) throw Error(MA_EINVAL,"null Arrow import argument");
        const auto settings=ma::detail::import_options(options);
        auto copied_schema=ma::detail::clone_schema(schema);
        auto data=ma::detail::import_array_data(ctx,array,std::move(copied_schema),settings,execution);
        auto column=ma::detail::make_column(ctx,std::move(data));
        // Move producer roots only after every fallible allocation/validation.
        ArrowArray moved_array=*array;ArrowSchema moved_schema=*schema;
        array->release=nullptr;schema->release=nullptr;
        release_array(moved_array);release_schema(moved_schema);
        *out=column.release();
    });
}
ma_status ma_column_import_integer_nocopy(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
        const void* values_base, uint64_t values_capacity, const void* validity_base, uint64_t validity_capacity,
        ma_column** out) {
    return ma_column_import_integer_nocopy_for_execution(ctx, array, schema, values_base, values_capacity,
                                                          validity_base, validity_capacity, MA_EXECUTION_CPU, out);
}
static ma_status column_import_nocopy_impl(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
        const void* values_base, uint64_t values_capacity, const void* validity_base, uint64_t validity_capacity,
        ma_execution execution, bool integer_only, ma_column** out) {
    using namespace ma::detail;
    return api(ctx, [&] {
        const bool prefetch = cpu::gpu_route(execution);
        if (!out || !array || !schema || array->length < 0)
            throw Error(MA_EINVAL, integer_only ? "invalid integer import arguments" : "invalid fixed import arguments");
        if (storage_kind(ctx) != MA_BUFFER_METAL) throw Error(MA_ENOTSUP, "no-copy import requires Metal storage");
        const auto type = clone_schema(schema);
        if (integer_only) {
            if (!selection::integer_storage(*type) || extension(*type))
                throw Error(MA_ENOTSUP, "no-copy import requires a plain integer key");
        } else {
            const auto kind = type->layout.kind;
            if ((kind != LayoutKind::Fixed && kind != LayoutKind::Boolean) || type->dictionary || extension(*type))
                throw Error(MA_ENOTSUP, "no-copy import requires a plain fixed-width or boolean column");
        }
        if (!array->release || array->offset < 0 || array->n_buffers != 2 || !array->buffers)
            throw Error(MA_EINVAL, integer_only ? "invalid Arrow integer array descriptor"
                                                : "invalid Arrow fixed array descriptor");
        check_native_array_process(array);
        const auto length = static_cast<uint64_t>(array->length);
        const auto offset = static_cast<uint64_t>(array->offset);
        const auto end_row = add(offset, length);
        if (end_row > INT64_MAX) throw Error(MA_EOVERFLOW, "Arrow offset plus length exceeds int64");
        const bool is_bool = type->layout.kind == LayoutKind::Boolean;
        // Planner counts nulls by reading the bitmap. Verify the exact sliced
        // byte spans first, including a possibly partial first/last bitmap byte.
        if (length && array->buffers[0])
            require_witness(validity_base, validity_capacity, array->buffers[0], offset / 8, bits_size(end_row) - offset / 8);
        if (length && array->buffers[1]) {
            if (is_bool) {
                require_witness(values_base, values_capacity, array->buffers[1], offset / 8,
                                bits_size(end_row) - offset / 8);
            } else if (type->layout.byte_width) {
                require_witness(values_base, values_capacity, array->buffers[1], mul(offset, type->layout.byte_width),
                                mul(length, type->layout.byte_width));
            }
        }
        Planner planner{ctx, 0, {}, false};
        const auto plan = planner.build(array, type, 0, length);

        auto data = std::make_shared<ArrayData>();
        data->schema = type;
        data->length = plan->length;
        data->null_count = plan->null_count;
        data->normalized_empty_arrays = plan->empty_arrays;
        data->buffers.resize(2);
        auto owner = std::make_shared<BorrowedArray>();
        const auto& values = plan->buffers[1];
        const uint8_t* value_ptr = nullptr;
        if (values.bytes) {
            if (!values.source)
                throw Error(MA_ENOTSUP, integer_only ? "no-copy import requires element-aligned integer values"
                                                     : "no-copy import requires a non-null values buffer");
            if (is_bool) {
                if (values.start % 8) throw Error(MA_ENOTSUP, "no-copy boolean values must start on a byte boundary");
                value_ptr = address(values.source, values.start / 8, values.bytes);
                if (values.count % 8 && (value_ptr[values.bytes - 1] >> (values.count % 8)))
                    throw Error(MA_ENOTSUP, "no-copy boolean values require zero unused tail bits");
            } else {
                const uint64_t align = type->format.starts_with("w:") ? 1 : type->layout.byte_width;
                if (align > 1 && reinterpret_cast<uintptr_t>(values.source) % align)
                    throw Error(MA_ENOTSUP, integer_only ? "no-copy import requires element-aligned integer values"
                                                         : "no-copy import requires element-aligned fixed values");
                value_ptr = static_cast<const uint8_t*>(values.source);
            }
        }
        const auto& valid = plan->buffers[0];
        const uint8_t* bitmap = nullptr;
        if (valid.bytes) {
            if (valid.start % 8) throw Error(MA_ENOTSUP, "no-copy validity must start on a byte boundary");
            bitmap = address(valid.source, valid.start / 8, valid.bytes);
            if (valid.count % 8 && (bitmap[valid.bytes - 1] >> (valid.count % 8)))
                throw Error(MA_ENOTSUP, "no-copy validity requires zero unused tail bits");
        }
        // IPC commonly places the bitmap immediately before the values. A
        // first Metal registration can split the VM region of their shared
        // boundary page. Register adjoining spans of the same owner together.
        const uint64_t v = reinterpret_cast<uintptr_t>(value_ptr);
        const uint64_t b = reinterpret_cast<uintptr_t>(bitmap);
        const auto v_end = add(v, values.bytes), b_end = add(b, valid.bytes);
        const auto page = static_cast<uint64_t>(getpagesize());
        if (bitmap && values.bytes && values_base == validity_base && values_capacity == validity_capacity &&
            v / page <= (b_end - 1) / page && b / page <= (v_end - 1) / page) {
            const auto first = std::min(v, b), end = std::max(v_end, b_end);
            auto pages = wrap_immutable(ctx, reinterpret_cast<const void*>(first), end - first,
                                        values_base, values_capacity, owner, prefetch);
            const auto slice = [&](uint64_t addr, uint64_t size) {
                ma_buffer* part = nullptr;
                const auto rc = ma_buffer_slice(pages.get(), addr - first, size, &part);
                if (rc != MA_OK) throw Error(rc, "failed to slice no-copy key registration");
                return SharedBuffer(BufferPtr(part));
            };
            data->buffers[0] = slice(b, valid.bytes);
            data->buffers[1] = slice(v, values.bytes);
        } else {
            if (values.bytes)
                data->buffers[1] = wrap_immutable(ctx, value_ptr, values.bytes, values_base, values_capacity,
                                                  owner, prefetch);
            if (bitmap)
                data->buffers[0] = wrap_immutable(ctx, bitmap, valid.bytes, validity_base, validity_capacity,
                                                  owner, prefetch);
        }
        auto column = make_column(ctx, std::move(data));
        owner->array = *array;
        array->release = nullptr;
        ArrowSchema moved_schema = *schema;
        schema->release = nullptr;
        release_schema(moved_schema);
        *out = column.release();
    });
}
ma_status ma_column_import_integer_nocopy_for_execution(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
        const void* values_base, uint64_t values_capacity, const void* validity_base, uint64_t validity_capacity,
        ma_execution execution, ma_column** out) {
    return column_import_nocopy_impl(ctx, array, schema, values_base, values_capacity, validity_base, validity_capacity,
                                     execution, true, out);
}
ma_status ma_column_import_fixed_nocopy(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
        const void* values_base, uint64_t values_capacity, const void* validity_base, uint64_t validity_capacity,
        ma_column** out) {
    return ma_column_import_fixed_nocopy_for_execution(ctx, array, schema, values_base, values_capacity,
                                                       validity_base, validity_capacity, MA_EXECUTION_CPU, out);
}
ma_status ma_column_import_fixed_nocopy_for_execution(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
        const void* values_base, uint64_t values_capacity, const void* validity_base, uint64_t validity_capacity,
        ma_execution execution, ma_column** out) {
    return column_import_nocopy_impl(ctx, array, schema, values_base, values_capacity, validity_base, validity_capacity,
                                     execution, false, out);
}
void ma_column_retain(ma_column* value){if(value && value->pid==getpid())value->refs.fetch_add(1,std::memory_order_relaxed);}
void ma_column_release(ma_column* value){if(value && value->pid==getpid() && value->refs.fetch_sub(1,std::memory_order_acq_rel)==1)delete value;}
ma_status ma_column_get_info(const ma_column* column,ma_column_info* out) {
    return column_api(column,[&] {
        if(!out || out->struct_size<sizeof(*out) || out->abi_version!=MA_ARROW_ABI_VERSION)throw Error(MA_EINVAL,"initialize column info size/version");
        const auto& d=*column->data;
        *out={sizeof(*out),MA_ARROW_ABI_VERSION,d.length,d.null_count,0,d.copied_bytes,d.owned_capacity_bytes,d.normalized_empty_arrays};
    });
}
ma_status ma_column_get_values_buffer(const ma_column* column, ma_buffer** out) {
    using namespace ma::detail;
    return column_api(column, [&] {
        if (!out) throw Error(MA_EINVAL, "null values buffer output");
        const auto& data = *column->data;
        const auto& schema = *data.schema;
        constexpr std::string_view numeric = "cCsSiIlLefg";
        if (schema.format.size() != 1 || numeric.find(schema.format[0]) == numeric.npos ||
            schema.dictionary || extension(schema) || data.null_count || data.buffers.size() != 2 ||
            !data.buffers[1])
            throw Error(MA_ENOTSUP, "expected a plain non-null numeric column with a values buffer");
        auto* values = data.buffers[1].get();
        const auto bytes = mul(static_cast<uint64_t>(data.length), schema.layout.byte_width);
        if (!whole_owned_buffer(values, bytes))
            throw Error(MA_ENOTSUP, "values must cover an entire native-owned logical buffer");
        ma_buffer_retain(values);
        *out = values;
    });
}
ma_status ma_column_export(const ma_column* column,ArrowArray* out_array,ArrowSchema* out_schema) {
    return column_api(column,[&] {
        if(!out_array || out_array->release || !out_schema || out_schema->release)throw Error(MA_EINVAL,"Arrow export outputs must be released");
        ArrowArray array{};ArrowSchema schema{};
        try {ma::detail::export_array(column->data,&array);ma::detail::export_schema(column->data->schema,&schema);}
        catch(...){release_array(array);release_schema(schema);throw;}
        *out_array=array;*out_schema=schema;
    });
}
ma_status ma_column_export_schema(const ma_column* column,ArrowSchema* out) {
    return column_api(column,[&] {ma::detail::export_schema(column->data->schema,out);});
}
}
