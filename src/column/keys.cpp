#include "ma/detail/keys.hpp"

#include <array>
#include <atomic>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>

namespace ma::detail {
namespace {
constexpr uint64_t null_rank = std::numeric_limits<uint64_t>::max();
constexpr uint64_t max_record_width = 33; // decimal256 value bytes plus the class byte
} // namespace

Classes classes_for(uint32_t placement) {
    return placement == MA_NULLS_AT_START ? Classes{2, 1, 0} : Classes{0, 1, 2};
}

bool extension(const Schema& schema) {
    if (!schema.metadata) return false;
    const auto& bytes = *schema.metadata;
    size_t offset = 0;
    auto word = [&]() {
        int32_t value = -1;
        if (bytes.size() - offset >= sizeof(value)) std::memcpy(&value, bytes.data() + offset, sizeof(value));
        offset += sizeof(value);
        if (value < 0 || offset > bytes.size() || static_cast<size_t>(value) > bytes.size() - offset)
            throw Error(MA_EINVAL, "malformed internal Arrow metadata");
        return static_cast<size_t>(value);
    };
    const auto pairs = word();
    for (size_t pair = 0; pair < pairs; ++pair) {
        const auto key_size = word();
        const std::string_view key(bytes.data() + offset, key_size);
        offset += key_size;
        offset += word();
        if (key == "ARROW:extension:name") return true;
    }
    return false;
}

KeySpec spec_of(const Schema& schema, bool dictionary_values) {
    if (extension(schema)) throw Error(MA_ENOTSUP, "extension types are not keyed by their storage");
    if (schema.dictionary) {
        if (dictionary_values) throw Error(MA_ENOTSUP, "nested dictionary keys are unsupported");
        spec_of(*schema.dictionary, true);
        return {Kind::Dictionary};
    }
    const std::string_view format = schema.format;
    const auto width = schema.layout.byte_width;
    switch (schema.layout.kind) {
    case LayoutKind::Null: return {Kind::Null};
    case LayoutKind::Boolean: return {Kind::Fixed, Transform::Boolean, 1};
    case LayoutKind::Binary: return {Kind::Bytes};
    case LayoutKind::Fixed:
        if (format.size() == 1) {
            if (std::string_view("csil").find(format[0]) != std::string_view::npos) return {Kind::Fixed, Transform::Signed, width};
            if (std::string_view("CSIL").find(format[0]) != std::string_view::npos) return {Kind::Fixed, Transform::Unsigned, width};
            if (format == "f" || format == "g") return {Kind::Fixed, Transform::Float, width};
            throw Error(MA_ENOTSUP, "float16 keys are unsupported");
        }
        if (format.starts_with("w:")) return {Kind::Bytes};
        if (format.starts_with("ti")) throw Error(MA_ENOTSUP, "interval keys have no total order");
        // Decimal, date, time, timestamp and duration storage are signed integers.
        if (format.starts_with("d:") || format.starts_with("t")) return {Kind::Fixed, Transform::Signed, width};
        break;
    default: break;
    }
    throw Error(MA_ENOTSUP, "nested key types are unsupported");
}
KeySpec identity_spec_of(const Schema& schema) {
    if (schema.dictionary)
        throw Error(MA_ENOTSUP, "decode dictionary keys first; dictionary unification is a separate operation");
    if (!extension(schema) && schema.layout.kind == LayoutKind::Fixed && schema.format.starts_with("ti"))
        return {Kind::Fixed, Transform::Unsigned, schema.layout.byte_width}; // equal iff the storage is equal
    return spec_of(schema);
}

uint64_t record_width(const Key& key) {
    return (key.spec.kind == Kind::Dictionary ? 8 : key.spec.width) + 1;
}
void write_record(uint8_t* record, const Key& key, const Located& at, const Classes& classes) {
    const uint64_t width = record_width(key) - 1;
    std::memset(record, 0, static_cast<size_t>(width));
    record[width] = classes.null;
    if (at.null()) return;
    if (key.spec.kind == Kind::Dictionary) {
        const auto& index = key.schema->layout;
        const bool is_signed = key.schema->format[0] >= 'a';
        const uint8_t* bytes = at.values + at.row * index.byte_width;
        const int64_t code = is_signed ? signed_value(bytes, index.byte_width)
                                       : static_cast<int64_t>(unsigned_value(bytes, index.byte_width));
        const uint64_t base = at.dict_base != std::numeric_limits<uint64_t>::max()
                                  ? at.dict_base
                                  : key.ranks->base.at(at.array->dictionary.get());
        const uint64_t rank = (*key.ranks->ranks)[base + static_cast<uint64_t>(code)];
        if (rank == null_rank) return;
        std::memcpy(record, &rank, sizeof(rank));
    } else if (key.spec.transform == Transform::Boolean) {
        record[0] = cpu::bit(at.values, at.row);
    } else {
        std::memcpy(record, at.values + at.row * width, static_cast<size_t>(width));
        if (key.spec.transform == Transform::Signed) {
            record[width - 1] ^= 0x80;
        } else if (key.spec.transform == Transform::Float) {
            const uint64_t sign = uint64_t{1} << (width * 8 - 1);
            const uint64_t magnitude = sign - 1, infinity = width == 4 ? 0x7f800000u : 0x7ff0000000000000u;
            uint64_t bits = unsigned_value(record, width);
            if (key.floats != FloatMode::Bitwise) {
                if ((bits & magnitude) > infinity) {
                    std::memset(record, 0, static_cast<size_t>(width)); // every NaN payload ties
                    record[width] = key.floats == FloatMode::NanMissing ? classes.null : classes.nan;
                    return;
                }
                if (bits == sign) bits = 0; // -0 ties with +0
            }
            bits = bits & sign ? ~bits : bits | sign;
            std::memcpy(record, &bits, static_cast<size_t>(width));
        }
    }
    if (key.descending)
        for (uint64_t byte = 0; byte < width; ++byte) record[byte] = static_cast<uint8_t>(~record[byte]);
    record[width] = classes.value;
}
View view_of(const Located& at, const Classes& classes) {
    if (at.null()) return {nullptr, 0, classes.null};
    const auto& layout = at.array->schema->layout;
    if (layout.kind == LayoutKind::Fixed)
        return {at.values + at.row * layout.byte_width, layout.byte_width, classes.value};
    uint64_t begin, end;
    if (layout.offset_width == 4) {
        begin = static_cast<uint64_t>(signed_value(at.values + at.row * 4, 4));
        end = static_cast<uint64_t>(signed_value(at.values + (at.row + 1) * 4, 4));
    } else {
        begin = unsigned_value(at.values + at.row * 8, 8);
        end = unsigned_value(at.values + (at.row + 1) * 8, 8);
    }
    return {at.data ? at.data + begin : nullptr, end - begin, classes.value};
}

namespace {
struct EncodedKey64 {
    uint64_t value_bits;
    uint8_t klass;
};

[[gnu::always_inline]] EncodedKey64 encode_key64(const Key& key, const Located& at, const Classes& classes) {
    if (at.null()) return {0, classes.null};
    uint64_t v = 0;
    const uint64_t w = key.spec.kind == Kind::Dictionary ? 8 : key.spec.width;
    const uint64_t mask = w >= 8 ? ~uint64_t{0} : ((uint64_t{1} << (w * 8)) - 1);
    if (key.spec.kind == Kind::Dictionary) {
        const auto& index = key.schema->layout;
        const bool is_signed = key.schema->format[0] >= 'a';
        const uint8_t* bytes = at.values + at.row * index.byte_width;
        const int64_t code = is_signed ? signed_value(bytes, index.byte_width)
                                       : static_cast<int64_t>(unsigned_value(bytes, index.byte_width));
        const uint64_t base = at.dict_base != std::numeric_limits<uint64_t>::max()
                                  ? at.dict_base
                                  : key.ranks->base.at(at.array->dictionary.get());
        const uint64_t rank = (*key.ranks->ranks)[base + static_cast<uint64_t>(code)];
        if (rank == null_rank) return {0, classes.null};
        v = rank;
    } else if (key.spec.transform == Transform::Boolean) {
        v = cpu::bit(at.values, at.row) ? 1u : 0u;
    } else {
        v = unsigned_value(at.values + at.row * w, w);
        if (key.spec.transform == Transform::Signed) {
            v ^= uint64_t{1} << (w * 8 - 1);
        } else if (key.spec.transform == Transform::Float) {
            const uint64_t sign = uint64_t{1} << (w * 8 - 1);
            const uint64_t magnitude = sign - 1;
            const uint64_t infinity = w == 4 ? 0x7f800000u : 0x7ff0000000000000ULL;
            if (key.floats != FloatMode::Bitwise) {
                if ((v & magnitude) > infinity) {
                    return {0, key.floats == FloatMode::NanMissing ? classes.null : classes.nan};
                }
                if (v == sign) v = 0;
            }
            v = ((v & sign) ? ~v : (v | sign)) & mask;
        }
    }
    if (key.descending) v = (~v) & mask;
    return {v, classes.value};
}

bool before(const View& left, const View& right, uint8_t value_class, bool descending) {
    if (left.klass != right.klass) return left.klass < right.klass;
    if (left.klass != value_class) return false;
    const View& a = descending ? right : left;
    const View& b = descending ? left : right;
    const uint64_t common = std::min(a.length, b.length);
    const int compared = common ? std::memcmp(a.data, b.data, static_cast<size_t>(common)) : 0;
    return compared < 0 || (compared == 0 && a.length < b.length);
}
bool same(const View& left, const View& right, uint8_t value_class) {
    if (left.klass != right.klass) return false;
    if (left.klass != value_class) return true;
    return left.length == right.length &&
           (!left.length || std::memcmp(left.data, right.data, static_cast<size_t>(left.length)) == 0);
}
} // namespace

void sort_by(ma_context* context, const Key& key, const Classes& classes, uint64_t* permutation,
             uint64_t* scratch, uint64_t count, uint8_t* starts) {
    if (key.spec.kind == Kind::Null) { // every row is null: all ties
        if (starts && count) {
            std::fill(starts, starts + count, uint8_t{0});
            starts[0] = 1;
        }
        return;
    }
    if (!count) return;
    ResolvedRows resolved(context, key.rows);
    if (key.spec.kind == Kind::Dictionary) resolved.resolve_dictionary_bases(*key.ranks);
    if (key.spec.kind == Kind::Bytes) {
        const uint64_t total_rows = resolved.length();
        if (count < total_rows / 4) {
            auto less = [&](uint64_t a, uint64_t b) {
                return before(view_of(resolved.at(a), classes), view_of(resolved.at(b), classes), classes.value,
                              key.descending);
            };
            cpu::stable_merge_sort(permutation, scratch, count, less);
            if (starts) {
                parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                    for (uint64_t index = begin; index < end; ++index)
                        starts[index] = index == 0 || less(permutation[index - 1], permutation[index]);
                });
            }
            return;
        }
        UninitializedScratch<View> views(context, total_rows);
        const auto& chunks = resolved.chunks();
        parallel::parallel_for(total_rows, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
            auto it = std::upper_bound(chunks.begin(), chunks.end(), begin,
                                       [](uint64_t r, const ResolvedChunk& c) { return r < c.end; });
            for (uint64_t row = begin; row < end && it != chunks.end();) {
                const uint64_t stop = std::min(end, it->end);
                for (; row < stop; ++row) {
                    views[row] = view_of({it->array, it->validity, it->values, it->data, row - it->begin}, classes);
                }
                if (row == it->end) ++it;
            }
        });
        auto less = [&](uint64_t a, uint64_t b) { return before(views[a], views[b], classes.value, key.descending); };
        cpu::stable_merge_sort(permutation, scratch, count, less);
        if (starts) {
            parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                for (uint64_t index = begin; index < end; ++index)
                    starts[index] = index == 0 || less(permutation[index - 1], permutation[index]);
            });
        }
        return;
    }

    const uint64_t width = record_width(key);
    // Fast native uint64_t record packing for width <= 8 (value_width <= 7) and
    // width == 9 (8-byte values + 1-byte class).
    if (width <= 8) {
        std::optional<UninitializedScratch<uint64_t>> keys64, keys64_scratch;
        try {
            keys64.emplace(context, count);
            keys64_scratch.emplace(context, count);
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            keys64.reset();
            keys64_scratch.reset();
        }
        if (keys64 && keys64_scratch) {
            const uint64_t val_bits = (width - 1) * 8;
            uint64_t* kdata = keys64->data();
            parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                for (uint64_t index = begin; index < end; ++index) {
                    const auto enc = encode_key64(key, resolved.at(permutation[index]), classes);
                    kdata[index] = enc.value_bits | (static_cast<uint64_t>(enc.klass) << val_bits);
                }
            });
            cpu::radix_sort(reinterpret_cast<uint8_t*>(kdata), reinterpret_cast<uint8_t*>(keys64_scratch->data()),
                            sizeof(uint64_t), width, reinterpret_cast<uint8_t*>(permutation),
                            reinterpret_cast<uint8_t*>(scratch), sizeof(uint64_t), count);
            if (starts) {
                parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                    for (uint64_t index = begin; index < end; ++index)
                        starts[index] = index == 0 || kdata[index - 1] != kdata[index];
                });
            }
            return;
        }
    } else if (width == 9) {
        UninitializedScratch<uint64_t> keys64(context, count), keys64_scratch(context, count);
        uint64_t* kdata = keys64.data();
        std::atomic<bool> has_non_value{false};
        parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
            bool local_non_val = false;
            for (uint64_t index = begin; index < end; ++index) {
                const auto enc = encode_key64(key, resolved.at(permutation[index]), classes);
                kdata[index] = enc.value_bits;
                local_non_val |= (enc.klass != classes.value);
            }
            if (local_non_val) has_non_value.store(true, std::memory_order_relaxed);
        });
        cpu::radix_sort(reinterpret_cast<uint8_t*>(kdata), reinterpret_cast<uint8_t*>(keys64_scratch.data()),
                        sizeof(uint64_t), sizeof(uint64_t), reinterpret_cast<uint8_t*>(permutation),
                        reinterpret_cast<uint8_t*>(scratch), sizeof(uint64_t), count);
        if (!has_non_value.load(std::memory_order_relaxed)) {
            if (starts) {
                parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                    for (uint64_t index = begin; index < end; ++index)
                        starts[index] = index == 0 || kdata[index - 1] != kdata[index];
                });
            }
            return;
        }
        UninitializedScratch<uint8_t> klasses(context, count);
        uint8_t* kl_ptr = klasses.data();
        const unsigned lanes = parallel::choose_lanes(count, 16384);
        std::array<uint64_t, parallel::max_lanes + 1> bounds{};
        const uint64_t base_chunk = count / lanes;
        const uint64_t remainder = count % lanes;
        for (unsigned l = 0; l <= lanes; ++l)
            bounds[l] = base_chunk * l + std::min<uint64_t>(l, remainder);
        alignas(64) uint64_t lane_hist[parallel::max_lanes][4]{};
        parallel::run_lanes(lanes, [&](unsigned l) {
            const uint64_t begin = bounds[l], end = bounds[l + 1];
            uint64_t h0 = 0, h1 = 0, h2 = 0;
            for (uint64_t index = begin; index < end; ++index) {
                const uint8_t kl = encode_key64(key, resolved.at(permutation[index]), classes).klass;
                kl_ptr[index] = kl;
                h0 += (kl == 0);
                h1 += (kl == 1);
                h2 += (kl == 2);
            }
            lane_hist[l][0] = h0;
            lane_hist[l][1] = h1;
            lane_hist[l][2] = h2;
        });
        uint64_t hist[3] = {0, 0, 0};
        for (unsigned l = 0; l < lanes; ++l) {
            hist[0] += lane_hist[l][0];
            hist[1] += lane_hist[l][1];
            hist[2] += lane_hist[l][2];
        }
        if (hist[kl_ptr[0]] == count) {
            if (starts) {
                parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                    for (uint64_t index = begin; index < end; ++index)
                        starts[index] = index == 0 || kdata[index - 1] != kdata[index];
                });
            }
            return;
        }
        alignas(64) uint64_t lane_offs[parallel::max_lanes][4]{};
        uint64_t running = 0;
        for (unsigned c = 0; c < 3; ++c) {
            for (unsigned l = 0; l < lanes; ++l) {
                lane_offs[l][c] = running;
                running += lane_hist[l][c];
            }
        }
        if (starts) {
            uint64_t* ksorted = keys64_scratch.data();
            parallel::run_lanes(lanes, [&](unsigned l) {
                const uint64_t begin = bounds[l], end = bounds[l + 1];
                uint64_t o[3] = {lane_offs[l][0], lane_offs[l][1], lane_offs[l][2]};
                for (uint64_t index = begin; index < end; ++index) {
                    const uint8_t kl = kl_ptr[index];
                    const uint64_t pos = o[kl]++;
                    scratch[pos] = permutation[index];
                    ksorted[pos] = kdata[index];
                }
            });
            const uint64_t b1 = hist[0];
            const uint64_t b2 = hist[0] + hist[1];
            parallel::run_lanes(lanes, [&](unsigned l) {
                const uint64_t begin = bounds[l], end = bounds[l + 1];
                if (begin < end) {
                    std::memcpy(permutation + begin, scratch + begin,
                                static_cast<size_t>((end - begin) * sizeof(uint64_t)));
                    for (uint64_t index = begin; index < end; ++index) {
                        starts[index] = index == 0 || index == b1 || index == b2 ||
                                        ksorted[index - 1] != ksorted[index];
                    }
                }
            });
        } else {
            parallel::run_lanes(lanes, [&](unsigned l) {
                const uint64_t begin = bounds[l], end = bounds[l + 1];
                uint64_t o[3] = {lane_offs[l][0], lane_offs[l][1], lane_offs[l][2]};
                for (uint64_t index = begin; index < end; ++index)
                    scratch[o[kl_ptr[index]]++] = permutation[index];
            });
            parallel::run_lanes(lanes, [&](unsigned l) {
                const uint64_t begin = bounds[l], end = bounds[l + 1];
                if (begin < end)
                    std::memcpy(permutation + begin, scratch + begin,
                                static_cast<size_t>((end - begin) * sizeof(uint64_t)));
            });
        }
        return;
    }

    const uint64_t bytes = cpu::multiply(count, width, "sort record size overflow");
    UninitializedScratch<uint8_t> records(context, bytes), records_scratch(context, bytes);
    parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t index = begin; index < end; ++index)
            write_record(records.data() + index * width, key, resolved.at(permutation[index]), classes);
    });
    cpu::radix_sort(records.data(), records_scratch.data(), width, width,
                    reinterpret_cast<uint8_t*>(permutation), reinterpret_cast<uint8_t*>(scratch), sizeof(uint64_t), count);
    if (starts) {
        parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
            for (uint64_t index = begin; index < end; ++index)
                starts[index] = index == 0 || std::memcmp(records.data() + (index - 1) * width,
                                                          records.data() + index * width, static_cast<size_t>(width)) != 0;
        });
    }
}

void mark_changes(ma_context* context, const Key& key, const Classes& classes, const uint64_t* permutation,
                  uint64_t count, uint8_t* starts, uint8_t* missing) {
    if (!count) return;
    if (key.spec.kind == Kind::Null) { // one class of null rows: no changes, all missing
        if (missing) std::fill(missing, missing + count, uint8_t{1});
        return;
    }
    ResolvedRows resolved(context, key.rows);
    if (key.spec.kind == Kind::Dictionary) resolved.resolve_dictionary_bases(*key.ranks);
    if (key.spec.kind == Kind::Bytes) {
        parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
            View previous = begin ? view_of(resolved.at(permutation[begin - 1]), classes) : View{};
            for (uint64_t index = begin; index < end; ++index) {
                const View current = view_of(resolved.at(permutation[index]), classes);
                if (index && !same(previous, current, classes.value)) starts[index] = 1;
                if (missing && current.klass == classes.null) missing[index] = 1;
                previous = current;
            }
        });
        return;
    }
    const uint64_t width = record_width(key);
    if (width <= 9) {
        parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
            EncodedKey64 previous = begin ? encode_key64(key, resolved.at(permutation[begin - 1]), classes) : EncodedKey64{};
            for (uint64_t index = begin; index < end; ++index) {
                const EncodedKey64 current = encode_key64(key, resolved.at(permutation[index]), classes);
                if (index && (previous.klass != current.klass || previous.value_bits != current.value_bits))
                    starts[index] = 1;
                if (missing && current.klass == classes.null) missing[index] = 1;
                previous = current;
            }
        });
        return;
    }
    if (width > max_record_width) throw Error(MA_EBACKEND, "internal key record is wider than expected");
    parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
        std::array<uint8_t, max_record_width> previous{}, current{};
        if (begin) write_record(previous.data(), key, resolved.at(permutation[begin - 1]), classes);
        for (uint64_t index = begin; index < end; ++index) {
            write_record(current.data(), key, resolved.at(permutation[index]), classes);
            if (index && std::memcmp(previous.data(), current.data(), static_cast<size_t>(width)) != 0)
                starts[index] = 1;
            if (missing && current[width - 1] == classes.null) missing[index] = 1;
            std::swap(previous, current);
        }
    });
}

std::unique_ptr<DictionaryRanks> rank_dictionaries(ma_context* context, const Rows& rows, const Schema& schema) {
    auto result = std::make_unique<DictionaryRanks>();
    std::vector<std::shared_ptr<const ArrayData>> dictionaries;
    std::vector<int64_t> offsets{0};
    for (size_t chunk = 0; chunk < rows.count; ++chunk) {
        const auto& dictionary = rows.chunks[chunk]->dictionary;
        if (!dictionary) throw Error(MA_EBACKEND, "internal dictionary array has no dictionary");
        if (!result->base.emplace(dictionary.get(), static_cast<uint64_t>(offsets.back())).second) continue;
        dictionaries.push_back(dictionary);
        offsets.push_back(offsets.back() + dictionary->length);
    }
    const Rows entries{dictionaries.data(), offsets.data(), dictionaries.size()};
    const uint64_t count = entries.length();
    const Key values{entries, spec_of(*schema.dictionary, true), schema.dictionary.get()};
    UninitializedScratch<uint64_t> order(context, count), order_scratch(context, count);
    UninitializedScratch<uint8_t> starts(context, count);
    std::iota(order.data(), order.data() + count, uint64_t{0});
    sort_by(context, values, classes_for(MA_NULLS_AT_END), order.data(), order_scratch.data(), count, starts.data());
    result->ranks = std::make_unique<Scratch<uint64_t>>(context, count);
    const ResolvedRows resolved(context, entries);
    uint64_t rank = 0;
    bool ranked = false;
    for (uint64_t index = 0; index < count; ++index) {
        const uint64_t entry = order[index];
        if (resolved.at(entry).null()) {
            (*result->ranks)[entry] = null_rank;
            continue;
        }
        if (ranked && starts[index]) ++rank;
        ranked = true;
        (*result->ranks)[entry] = rank;
    }
    return result;
}

std::shared_ptr<const Schema> result_schema(const Schema& type, int64_t flags) {
    auto result = std::make_shared<Schema>();
    result->format = type.format;
    result->name = "";
    result->flags = flags;
    result->layout = type.layout;
    return result;
}
std::shared_ptr<const ArrayData> result_array(ma_context* context, std::shared_ptr<const Schema> schema, uint64_t length,
                                              uint64_t nulls, BufferPtr validity, BufferPtr values) {
    auto result = std::make_shared<ArrayData>();
    result->schema = std::move(schema);
    result->length = static_cast<int64_t>(length);
    result->null_count = static_cast<int64_t>(nulls);
    for (const auto* buffer : {validity.get(), values.get()}) {
        if (!buffer) continue;
        const auto bytes = buffer_size(buffer, context);
        result->copied_bytes = cpu::add(result->copied_bytes, bytes, "result size overflow");
        result->owned_capacity_bytes = cpu::add(result->owned_capacity_bytes, padded_capacity(bytes, context), "result size overflow");
    }
    result->normalized_empty_arrays = length == 0;
    result->buffers.emplace_back(std::move(validity));
    result->buffers.emplace_back(std::move(values));
    return result;
}
} // namespace ma::detail
