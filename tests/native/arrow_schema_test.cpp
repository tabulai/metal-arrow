#include "ma/detail/arrow_schema.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Arrow schema failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
using namespace ma::detail;

static void source_release(ArrowSchema* schema) { schema->release = nullptr; }
static ArrowSchema schema(const char* format, const char* name = nullptr) {
    ArrowSchema result{};
    result.format = format;
    result.name = name;
    result.release = source_release;
    return result;
}
static void word(std::vector<char>& result, int32_t value) {
    const auto offset = result.size();
    result.resize(offset + 4);
    std::memcpy(result.data() + offset, &value, 4);
}
static std::vector<char> metadata(const std::vector<std::pair<std::string, std::string>>& pairs) {
    std::vector<char> result;
    word(result, static_cast<int32_t>(pairs.size()));
    for (const auto& pair : pairs) for (const auto* item : {&pair.first, &pair.second}) {
        word(result, static_cast<int32_t>(item->size()));
        result.insert(result.end(), item->begin(), item->end());
    }
    return result;
}
template<class Function> static void expect(ma_status code, Function function) {
    try { function(); CHECK(false); }
    catch (const Error& error) { CHECK(error.status == code); }
}

static void exact_clone_and_exports() {
    std::string field_name = "field-\xc3\xa9";
    auto bytes = metadata({{std::string("a\0b", 3), std::string("v\0x", 3)},
                           {"ARROW:extension:name", "custom.opaque"},
                           {"duplicate", "first"}, {"duplicate", "second"}});
    const auto original_bytes = bytes;
    auto values = schema("g", field_name.c_str());
    values.metadata = bytes.data();
    values.flags = ARROW_FLAG_NULLABLE | (int64_t{1} << 42); // preserve unknown bits
    auto dictionary = schema("u", "");
    auto indices = schema("C", nullptr);
    indices.dictionary = &dictionary;
    indices.flags = ARROW_FLAG_DICTIONARY_ORDERED;
    auto list = schema("+L", "samples");
    ArrowSchema* list_children[] = {&values};
    list.children = list_children;
    list.n_children = 1;
    auto root = schema("+s", "root");
    ArrowSchema* children[] = {&list, &indices};
    root.children = children;
    root.n_children = 2;
    root.metadata = bytes.data();
    auto copy = clone_schema(&root);
    CHECK(root.release && values.release && dictionary.release); // cloning is non-consuming
    CHECK(copy->children[0]->layout.kind == LayoutKind::List && copy->children[0]->layout.offset_width == 8);
    CHECK(copy->children[0]->children[0]->flags == values.flags);
    CHECK(copy->children[1]->dictionary->name && copy->children[1]->dictionary->name->empty());
    CHECK(!copy->children[1]->name);
    CHECK(*copy->metadata == original_bytes && *copy->children[0]->children[0]->metadata == original_bytes);
    bytes.assign(bytes.size(), 'x');
    field_name.assign(field_name.size(), 'z');
    root.release(&root);
    CHECK(*copy->metadata == original_bytes && *copy->children[0]->children[0]->name == "field-\xc3\xa9");

    ArrowSchema first{}, second{};
    export_schema(copy, &first);
    export_schema(copy, &second);
    CHECK(first.private_data != second.private_data && first.children != second.children);
    CHECK(std::memcmp(first.metadata, original_bytes.data(), original_bytes.size()) == 0);
    CHECK(equal_schema(*copy, *clone_schema(&first)));
    CHECK(equal_schema(*copy, *clone_schema(&second)));
    copy.reset();

    // C data permits moving a base structure without retaining its address.
    ArrowSchema moved = first;
    first.release = nullptr;
    first = {};
    second.release(&second);
    CHECK(!second.release);
    CHECK(std::strcmp(moved.children[0]->children[0]->name, "field-\xc3\xa9") == 0);
    CHECK(std::memcmp(moved.metadata, original_bytes.data(), original_bytes.size()) == 0);

    // A moved child must survive the immediate release of its parent.
    ArrowSchema child = *moved.children[0];
    moved.children[0]->release = nullptr;
    moved.release(&moved);
    CHECK(!moved.release && child.release && child.children[0]->release);
    CHECK(std::strcmp(child.children[0]->format, "g") == 0);
    child.release(&child);
    CHECK(!child.release);
}

static void dictionary_move_and_equality() {
    auto value = schema("w:0", "");
    auto index = schema("l");
    index.dictionary = &value;
    auto copy = clone_schema(&index);
    ArrowSchema exported{};
    export_schema(copy, &exported);
    ArrowSchema moved = *exported.dictionary;
    exported.dictionary->release = nullptr;
    exported.release(&exported);
    copy.reset();
    CHECK(std::strcmp(moved.format, "w:0") == 0 && moved.name && !moved.name[0]);
    moved.release(&moved);

    auto unnamed = schema("i");
    auto named = schema("i", "");
    auto a = clone_schema(&unnamed);
    auto b = clone_schema(&named);
    CHECK(!equal_schema(*a, *b));
    auto empty = metadata({});
    unnamed.metadata = empty.data();
    auto c = clone_schema(&unnamed);
    CHECK(!equal_schema(*a, *c));
    unnamed.flags = ARROW_FLAG_NULLABLE;
    CHECK(!equal_schema(*c, *clone_schema(&unnamed)));
    unnamed.flags = 0;
    auto ordered = metadata({{"a", "1"}, {"b", "2"}});
    auto reversed = metadata({{"b", "2"}, {"a", "1"}});
    unnamed.metadata = ordered.data();
    named.name = nullptr;
    named.metadata = reversed.data();
    CHECK(!equal_schema(*clone_schema(&unnamed), *clone_schema(&named)));
}

static void supported_formats() {
    for (const auto& [format, width] : std::vector<std::pair<const char*, uint64_t>>{
        {"c",1},{"C",1},{"s",2},{"S",2},{"i",4},{"I",4},{"l",8},{"L",8},
        {"e",2},{"f",4},{"g",8},{"w:0",0},{"w:217",217},
        {"d:9,2,32",4},{"d:18,-7,64",8},{"d:38,0",16},{"d:38,45,128",16},{"d:76,0,256",32},
        {"tdD",4},{"tdm",8},{"tts",4},{"ttm",4},{"ttu",8},{"ttn",8},
        {"tss:",8},{"tsm:America/New_York",8},{"tsu:UTC",8},{"tsn:+05:30",8},
        {"tDs",8},{"tDm",8},{"tDu",8},{"tDn",8},{"tiM",4},{"tiD",8},{"tin",16}}) {
        auto input = schema(format);
        auto copy = clone_schema(&input);
        CHECK(copy->layout.kind == LayoutKind::Fixed && copy->layout.byte_width == width);
        ArrowSchema out{};
        export_schema(copy, &out);
        CHECK(std::strcmp(format, out.format) == 0);
        out.release(&out);
    }
    for (const auto format : {"n", "b", "u", "z", "U", "Z", "+s"}) {
        auto input = schema(format);
        CHECK(clone_schema(&input));
    }
    auto leaf = schema("i");
    ArrowSchema* children[] = {&leaf};
    for (const auto format : {"+l", "+L", "+w:0", "+w:27"}) {
        auto input = schema(format);
        input.children = children;
        input.n_children = 1;
        auto copy = clone_schema(&input);
        CHECK(copy->children.size() == 1);
        if (copy->layout.kind == LayoutKind::FixedList) CHECK(copy->layout.list_size == (std::strcmp(format, "+w:0") ? 27 : 0));
    }
    for (const auto format : {"c", "C", "s", "S", "i", "I", "l", "L"}) {
        auto input = schema(format);
        input.dictionary = &leaf;
        CHECK(clone_schema(&input)->dictionary);
    }
}

static void malformed_and_unsupported() {
    for (const auto format : {"vu", "vz", "+vl", "+vL", "+m", "+r", "+ud:0,1", "+us:1,2", "future"}) {
        auto input = schema(format);
        expect(MA_ENOTSUP, [&] { clone_schema(&input); });
    }
    for (const auto format : {"", "w:-1", "w:2147483648", "w:2x", "d:1", "d:0,0", "d:10,0,32", "d:39,0", "d:77,0,256", "d:1,2147483648", "d:1,2,32,4", "tss", "tsx:", "ttx", "+w:-1", "+w:2147483648"}) {
        auto input = schema(format);
        expect(MA_EINVAL, [&] { clone_schema(&input); });
    }
    auto unsupported_decimal = schema("d:1,0,512");
    expect(MA_ENOTSUP, [&] { clone_schema(&unsupported_decimal); });
    auto input = schema("i");
    expect(MA_EINVAL, [&] { clone_schema(nullptr); });
    input.release = nullptr;
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema(nullptr);
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema("i", "\xc0\x80");
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema("i", "\xed\xa0\x80");
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema("i");
    input.n_children = -1;
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input.n_children = 1;
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    ArrowSchema* children[] = {&input};
    input.children = children;
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema("+l");
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input.children = children;
    input.n_children = 1; // self cycle
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema("i");
    input.dictionary = &input;
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    auto value = schema("i");
    input = schema("g");
    input.dictionary = &value;
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input = schema("+s");
    input.n_children = 1;
    ArrowSchema* null_child[] = {nullptr};
    input.children = null_child;
    expect(MA_EINVAL, [&] { clone_schema(&input); });

    // Shared descendants are a DAG, not a cycle: each edge clones independently.
    ArrowSchema* aliases[] = {&value, &value};
    input.children = aliases;
    input.n_children = 2;
    auto copy = clone_schema(&input);
    CHECK(copy->children.size() == 2 && copy->children[0] != copy->children[1]);
}

static void bounds_and_internal_validation() {
    auto input = schema("i");
    std::vector<char> bytes;
    word(bytes, -1);
    input.metadata = bytes.data();
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    bytes.clear(); word(bytes, static_cast<int32_t>(schema_max_metadata_pairs + 1));
    input.metadata = bytes.data();
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    bytes.clear(); word(bytes, 1); word(bytes, -1);
    input.metadata = bytes.data();
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    bytes.clear(); word(bytes, 1); word(bytes, static_cast<int32_t>(schema_max_metadata_bytes));
    input.metadata = bytes.data();
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input.metadata = nullptr;
    std::string huge(schema_max_string_bytes + 1, 'x');
    input.name = huge.c_str();
    expect(MA_EINVAL, [&] { clone_schema(&input); });
    input.name = nullptr;

    std::vector<ArrowSchema> chain(schema_max_depth + 1);
    std::vector<ArrowSchema*> pointers(chain.size());
    for (size_t index = 0; index < chain.size(); ++index) {
        chain[index] = schema(index + 1 == chain.size() ? "i" : "+l");
        if (index + 1 < chain.size()) {
            pointers[index] = &chain[index + 1];
            chain[index].children = &pointers[index];
            chain[index].n_children = 1;
        }
    }
    CHECK(clone_schema(&chain[1])); // exactly 64 levels
    expect(MA_EINVAL, [&] { clone_schema(&chain[0]); });

    auto internal = std::make_shared<Schema>(*clone_schema(&input));
    ArrowSchema output{};
    output.flags = 1234;
    internal->layout.byte_width = 8;
    expect(MA_EINVAL, [&] { export_schema(internal, &output); });
    CHECK(!output.release && output.flags == 1234);
    internal->layout.byte_width = 4;
    internal->metadata = std::vector<char>{1, 0};
    expect(MA_EINVAL, [&] { export_schema(internal, &output); });
    internal->metadata = metadata({});
    internal->metadata->push_back('x');
    expect(MA_EINVAL, [&] { export_schema(internal, &output); });
    internal->metadata.reset();
    internal->name = std::string("a\0b", 3);
    expect(MA_EINVAL, [&] { export_schema(internal, &output); });
    internal->name.reset();
    output.release = source_release;
    expect(MA_EINVAL, [&] { export_schema(internal, &output); });
    CHECK(output.release == source_release && output.flags == 1234);
    output.release = nullptr;
    internal->format = "+s";
    internal->layout = {LayoutKind::Struct};
    internal->children.push_back(internal);
    expect(MA_EINVAL, [&] { export_schema(internal, &output); });
    expect(MA_EINVAL, [&] { equal_schema(*internal, *internal); });
    internal->children.clear(); // break the intentionally invalid shared_ptr cycle
}

static void fork_export_guards() {
    auto input = schema("i");
    ArrowSchema exported{};
    export_schema(clone_schema(&input), &exported);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        expect(MA_ESTATE, [&] { clone_schema(&exported); });
        exported.release(&exported); // inherited state is deliberately not destroyed
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    exported.release(&exported);
    CHECK(!exported.release);
}

int main() {
    exact_clone_and_exports();
    dictionary_move_and_equality();
    supported_formats();
    malformed_and_unsupported();
    bounds_and_internal_validation();
    fork_export_guards();
    std::puts("Native Arrow schema cloning, exact metadata, layouts, bounds and moved ownership passed");
}
