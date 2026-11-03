#include "ma/detail/arrow_schema.hpp"

#include <charconv>
#include <cstring>
#include <limits>
#include <string_view>
#include <unordered_set>
#include <unistd.h>

namespace ma::detail {
namespace {
struct Budget {
    uint64_t nodes = 0, bytes = 0;
    void node(uint64_t depth) {
        if (depth > schema_max_depth || ++nodes > schema_max_nodes)
            throw Error(MA_EINVAL, "Arrow schema exceeds depth or node limit");
    }
    void add_bytes(uint64_t size) {
        if (size > schema_max_total_bytes - bytes)
            throw Error(MA_EINVAL, "Arrow schema exceeds aggregate byte limit");
        bytes += size;
    }
};

void valid_utf8(std::string_view value) {
    for (size_t index = 0; index < value.size();) {
        const auto first = static_cast<unsigned char>(value[index++]);
        if (first < 0x80) continue;
        uint32_t code = 0, minimum = 0;
        unsigned extra = 0;
        if (first >= 0xc2 && first <= 0xdf) { code = first & 0x1f; extra = 1; minimum = 0x80; }
        else if (first >= 0xe0 && first <= 0xef) { code = first & 0x0f; extra = 2; minimum = 0x800; }
        else if (first >= 0xf0 && first <= 0xf4) { code = first & 0x07; extra = 3; minimum = 0x10000; }
        else throw Error(MA_EINVAL, "Arrow schema string is not valid UTF-8");
        if (extra > value.size() - index) throw Error(MA_EINVAL, "truncated UTF-8 schema string");
        while (extra--) {
            const auto next = static_cast<unsigned char>(value[index++]);
            if ((next & 0xc0) != 0x80) throw Error(MA_EINVAL, "invalid UTF-8 continuation in schema");
            code = (code << 6) | (next & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
            throw Error(MA_EINVAL, "invalid UTF-8 code point in schema");
    }
}

std::string copy_string(const char* source, Budget& budget) {
    if (!source) throw Error(MA_EINVAL, "missing Arrow format string");
    size_t length = 0;
    while (length <= schema_max_string_bytes && source[length]) ++length;
    if (length > schema_max_string_bytes) throw Error(MA_EINVAL, "Arrow schema string exceeds limit");
    budget.add_bytes(length);
    std::string result(source, length);
    valid_utf8(result);
    return result;
}

// C data metadata has native-endian int32 lengths and no supplied extent.
// Producer-provided pointers must be readable; bound every declared length
// before advancing or copying, and preserve the bytes instead of decoding them.
std::vector<char> copy_metadata(const char* source, Budget& budget) {
    uint64_t offset = 0;
    auto word = [&]() {
        if (offset > schema_max_metadata_bytes - sizeof(int32_t))
            throw Error(MA_EINVAL, "Arrow metadata exceeds byte limit");
        int32_t result;
        std::memcpy(&result, source + offset, sizeof(result));
        offset += sizeof(result);
        return result;
    };
    const int32_t pairs = word();
    if (pairs < 0 || static_cast<uint64_t>(pairs) > schema_max_metadata_pairs)
        throw Error(MA_EINVAL, "invalid or oversized Arrow metadata pair count");
    for (int32_t pair = 0; pair < pairs; ++pair) {
        for (unsigned item = 0; item < 2; ++item) {
            const int32_t size = word();
            if (size < 0 || static_cast<uint64_t>(size) > schema_max_metadata_bytes - offset)
                throw Error(MA_EINVAL, "invalid or oversized Arrow metadata item");
            offset += static_cast<uint64_t>(size);
        }
    }
    budget.add_bytes(offset);
    return std::vector<char>(source, source + offset);
}

int64_t integer(std::string_view value, const char* message) {
    int64_t result = 0;
    if (value.empty()) throw Error(MA_EINVAL, message);
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
        throw Error(MA_EINVAL, message);
    return result;
}
bool integer_index(std::string_view format) {
    return format.size() == 1 && std::string_view("cCsSiIlL").find(format[0]) != std::string_view::npos;
}
Layout parse_layout(std::string_view format) {
    if (format == "n") return {LayoutKind::Null};
    if (format == "b") return {LayoutKind::Boolean};
    if (format.size() == 1) {
        switch (format[0]) {
            case 'c': case 'C': return {LayoutKind::Fixed, 1};
            case 's': case 'S': case 'e': return {LayoutKind::Fixed, 2};
            case 'i': case 'I': case 'f': return {LayoutKind::Fixed, 4};
            case 'l': case 'L': case 'g': return {LayoutKind::Fixed, 8};
            case 'z': case 'u': return {LayoutKind::Binary, 0, 4};
            case 'Z': case 'U': return {LayoutKind::Binary, 0, 8};
        }
    }
    if (format.starts_with("w:")) {
        const auto width = integer(format.substr(2), "invalid fixed binary width");
        if (width < 0 || width > INT32_MAX) throw Error(MA_EINVAL, "fixed binary width outside Arrow range");
        return {LayoutKind::Fixed, static_cast<uint64_t>(width)};
    }
    if (format.starts_with("d:")) {
        const auto parameters = format.substr(2);
        const auto first = parameters.find(',');
        if (first == std::string_view::npos) throw Error(MA_EINVAL, "decimal requires precision and scale");
        const auto second = parameters.find(',', first + 1);
        const auto precision = integer(parameters.substr(0, first), "invalid decimal precision");
        const auto scale = integer(parameters.substr(first + 1, second == std::string_view::npos ? second : second - first - 1), "invalid decimal scale");
        const auto bits = second == std::string_view::npos ? 128 : integer(parameters.substr(second + 1), "invalid decimal bit width");
        int64_t maximum = 0;
        switch (bits) {
            case 32: maximum = 9; break;
            case 64: maximum = 18; break;
            case 128: maximum = 38; break;
            case 256: maximum = 76; break;
            default: throw Error(MA_ENOTSUP, "unsupported decimal bit width");
        }
        if (precision < 1 || precision > maximum || scale < INT32_MIN || scale > INT32_MAX)
            throw Error(MA_EINVAL, "decimal precision or scale outside Arrow range");
        return {LayoutKind::Fixed, static_cast<uint64_t>(bits / 8)};
    }
    if (format == "tdD" || format == "tts" || format == "ttm" || format == "tiM")
        return {LayoutKind::Fixed, 4};
    if (format == "tdm" || format == "ttu" || format == "ttn" || format == "tiD" ||
        format == "tDs" || format == "tDm" || format == "tDu" || format == "tDn")
        return {LayoutKind::Fixed, 8};
    if (format == "tin") return {LayoutKind::Fixed, 16};
    if (format.size() >= 4 && format.starts_with("ts") && format[3] == ':' &&
        std::string_view("smun").find(format[2]) != std::string_view::npos)
        return {LayoutKind::Fixed, 8};
    if (format == "+s") return {LayoutKind::Struct};
    if (format == "+l") return {LayoutKind::List, 0, 4};
    if (format == "+L") return {LayoutKind::List, 0, 8};
    if (format.starts_with("+w:")) {
        const auto size = integer(format.substr(3), "invalid fixed list size");
        if (size < 0 || size > INT32_MAX) throw Error(MA_EINVAL, "fixed list size outside Arrow range");
        return {LayoutKind::FixedList, 0, 0, size};
    }
    if (format.empty() || format[0] == 't' || format.starts_with("d:") || format.starts_with("w:"))
        throw Error(MA_EINVAL, "malformed Arrow format string");
    throw Error(MA_ENOTSUP, "unsupported Arrow storage layout");
}
void child_count(const Layout& layout, uint64_t children, bool dictionary, std::string_view format) {
    switch (layout.kind) {
        case LayoutKind::List: case LayoutKind::FixedList:
            if (children != 1) throw Error(MA_EINVAL, "list schema requires exactly one child");
            break;
        case LayoutKind::Struct: break;
        default:
            if (children) throw Error(MA_EINVAL, "primitive schema cannot have children");
    }
    if (dictionary && !integer_index(format))
        throw Error(MA_EINVAL, "dictionary indices require an integer storage type");
}

struct ExportState {
    pid_t pid = getpid();
    std::shared_ptr<const Schema> schema;
    std::vector<ArrowSchema> children;
    std::vector<ArrowSchema*> pointers;
    std::optional<ArrowSchema> dictionary;
    ~ExportState() {
        for (auto& child : children) if (child.release) child.release(&child);
        if (dictionary && dictionary->release) dictionary->release(&*dictionary);
    }
};
void release_export(ArrowSchema* schema) noexcept {
    if (!schema || !schema->release) return;
    auto* state = static_cast<ExportState*>(schema->private_data);
    if (!state || state->pid != getpid()) return;
    schema->release = nullptr;
    schema->private_data = nullptr;
    delete state;
}

std::shared_ptr<const Schema> clone_node(const ArrowSchema* source, uint64_t depth, Budget& budget,
                                        std::unordered_set<const ArrowSchema*>& active) {
    if (!source || !source->release) throw Error(MA_EINVAL, "null or released Arrow schema");
    if (source->release == release_export &&
        (!source->private_data || static_cast<const ExportState*>(source->private_data)->pid != getpid()))
        throw Error(MA_ESTATE, "inherited Arrow schema export is unusable after fork");
    budget.node(depth);
    if (!active.insert(source).second) throw Error(MA_EINVAL, "cyclic Arrow schema");
    if (source->n_children < 0 || static_cast<uint64_t>(source->n_children) > schema_max_nodes ||
        (source->n_children && !source->children))
        throw Error(MA_EINVAL, "invalid Arrow schema child array");
    auto result = std::make_shared<Schema>();
    result->format = copy_string(source->format, budget);
    result->layout = parse_layout(result->format);
    child_count(result->layout, source->n_children, source->dictionary != nullptr, result->format);
    if (source->name) result->name = copy_string(source->name, budget);
    if (source->metadata) result->metadata = copy_metadata(source->metadata, budget);
    result->flags = source->flags;
    result->children.reserve(static_cast<size_t>(source->n_children));
    for (int64_t index = 0; index < source->n_children; ++index)
        result->children.push_back(clone_node(source->children[index], depth + 1, budget, active));
    if (source->dictionary) result->dictionary = clone_node(source->dictionary, depth + 1, budget, active);
    active.erase(source);
    return result;
}

void validate_internal(const Schema& source, uint64_t depth, Budget& budget,
                       std::unordered_set<const Schema*>& active) {
    budget.node(depth);
    if (!active.insert(&source).second) throw Error(MA_EINVAL, "cyclic internal Arrow schema");
    if (source.format.size() > schema_max_string_bytes ||
        (source.name && source.name->size() > schema_max_string_bytes))
        throw Error(MA_EINVAL, "internal Arrow schema string exceeds limit");
    if (source.format.find('\0') != std::string::npos || (source.name && source.name->find('\0') != std::string::npos))
        throw Error(MA_EINVAL, "embedded NUL in Arrow schema string");
    valid_utf8(source.format);
    if (source.name) valid_utf8(*source.name);
    budget.add_bytes(source.format.size() + (source.name ? source.name->size() : 0));
    if (parse_layout(source.format) != source.layout) throw Error(MA_EINVAL, "schema layout does not match format");
    child_count(source.layout, source.children.size(), source.dictionary != nullptr, source.format);
    if (source.metadata) {
        // Internal metadata has an actual extent; validate it without reading
        // outside that vector before exporting a foreign-facing pointer.
        const auto& bytes = *source.metadata;
        size_t offset = 0;
        auto word = [&]() {
            if (offset > bytes.size() || bytes.size() - offset < 4)
                throw Error(MA_EINVAL, "truncated internal Arrow metadata");
            int32_t value;
            std::memcpy(&value, bytes.data() + offset, 4);
            offset += 4;
            return value;
        };
        if (bytes.size() > schema_max_metadata_bytes) throw Error(MA_EINVAL, "internal Arrow metadata exceeds limit");
        const auto pairs = word();
        if (pairs < 0 || static_cast<uint64_t>(pairs) > schema_max_metadata_pairs)
            throw Error(MA_EINVAL, "invalid internal Arrow metadata pair count");
        for (int32_t pair = 0; pair < pairs; ++pair) for (unsigned item = 0; item < 2; ++item) {
            const auto size = word();
            if (size < 0 || static_cast<size_t>(size) > bytes.size() - offset)
                throw Error(MA_EINVAL, "invalid internal Arrow metadata item length");
            offset += static_cast<size_t>(size);
        }
        if (offset != bytes.size()) throw Error(MA_EINVAL, "trailing bytes in internal Arrow metadata");
        budget.add_bytes(bytes.size());
    }
    for (const auto& child : source.children) {
        if (!child) throw Error(MA_EINVAL, "null internal Arrow schema child");
        validate_internal(*child, depth + 1, budget, active);
    }
    if (source.dictionary) validate_internal(*source.dictionary, depth + 1, budget, active);
    active.erase(&source);
}

void export_node(std::shared_ptr<const Schema> schema, ArrowSchema* out) {
    auto state = std::make_unique<ExportState>();
    state->schema = std::move(schema);
    const auto& source = *state->schema;
    state->children.resize(source.children.size());
    state->pointers.reserve(source.children.size());
    for (size_t index = 0; index < source.children.size(); ++index) {
        export_node(source.children[index], &state->children[index]);
        state->pointers.push_back(&state->children[index]);
    }
    if (source.dictionary) {
        state->dictionary.emplace();
        export_node(source.dictionary, &*state->dictionary);
    }
    ArrowSchema result{};
    result.format = source.format.c_str();
    result.name = source.name ? source.name->c_str() : nullptr;
    result.metadata = source.metadata ? source.metadata->data() : nullptr;
    result.flags = source.flags;
    result.n_children = static_cast<int64_t>(source.children.size());
    result.children = state->pointers.empty() ? nullptr : state->pointers.data();
    result.dictionary = state->dictionary ? &*state->dictionary : nullptr;
    result.release = release_export;
    result.private_data = state.get();
    *out = result;
    state.release();
}

bool equal_node(const Schema& left, const Schema& right) {
    if (left.format != right.format || left.name != right.name || left.metadata != right.metadata ||
        left.flags != right.flags || left.layout != right.layout || left.children.size() != right.children.size() ||
        static_cast<bool>(left.dictionary) != static_cast<bool>(right.dictionary)) return false;
    for (size_t index = 0; index < left.children.size(); ++index)
        if (!equal_node(*left.children[index], *right.children[index])) return false;
    return !left.dictionary || equal_node(*left.dictionary, *right.dictionary);
}
} // namespace

std::shared_ptr<const Schema> clone_schema(const ArrowSchema* source) {
    Budget budget;
    std::unordered_set<const ArrowSchema*> active;
    return clone_node(source, 1, budget, active);
}
bool equal_schema(const Schema& left, const Schema& right) {
    Budget left_budget, right_budget;
    std::unordered_set<const Schema*> active;
    validate_internal(left, 1, left_budget, active);
    validate_internal(right, 1, right_budget, active);
    return equal_node(left, right);
}
void export_schema(std::shared_ptr<const Schema> source, ArrowSchema* out) {
    if (!source || !out || out->release) throw Error(MA_EINVAL, "schema export requires an empty output");
    Budget budget;
    std::unordered_set<const Schema*> active;
    validate_internal(*source, 1, budget, active);
    export_node(std::move(source), out);
}
} // namespace ma::detail
