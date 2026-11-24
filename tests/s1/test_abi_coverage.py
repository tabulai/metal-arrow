"""Every exported ma_ function is bound by metal_arrow._ffi.load(), with the
argument count, argument types and result type of its prototype in the public
headers (include/ma.h, include/ma_runtime.h, include/ma_arrow.h), and every
struct those prototypes use has a ctypes layout identical to the C one.

Exports come from nm on the library _ffi.load() loads (MA_LIBRARY,
MA_S1_LIBRARY, the installed copy or .build/s1). Member names, order and types
come from the headers; offsets and sizes from a C compiler, when one exists.
"""
import ctypes as c
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from metal_arrow import _ffi as f  # noqa: E402

INCLUDE = ROOT / "include"
HEADERS = ("ma.h", "ma_runtime.h", "ma_arrow.h")  # the public prototypes
STRUCT_HEADERS = HEADERS + ("ma/arrow_c_abi.h",)

# Exports deliberately left unbound, {symbol: reason}. Every entry must name a
# real export and say why Python must not call it.
ALLOWLIST = {}

# Every struct a public prototype uses, by its C spelling, and its ctypes layout.
STRUCTS = {
    "ma_buffer_view": f.BufferView,
    "ma_context_options": f.Options,
    "ma_memory_info": f.MemoryInfo,
    "ma_import_result": f.ImportResult,
    "ma_execution_info": f.ExecutionInfo,
    "ma_fixed_width_view": f.FixedWidthView,
    "ma_fixed_width_result": f.FixedWidthResult,
    "ma_sort_pairs_result": f.SortPairsResult,
    "ma_coo_result": f.CooResult,
    "ma_coo_to_csr_options": f.CooToCsrOptions,
    "ma_csr_result": f.CsrResult,
    "ma_segment_reduce_options": f.SegmentReduceOptions,
    "ma_arrow_import_options": f.ArrowImportOptions,
    "ma_column_info": f.ColumnInfo,
    "ma_chunked_info": f.ChunkedInfo,
    "ma_table_info": f.TableInfo,
    "ma_sort_key": f.SortKey,
    "ma_predicate_options": f.PredicateOptions,
    "ma_host_view": f.HostView,
    "ma_host_scan_options": f.HostScanOptions,
    "ma_host_rank_options": f.HostRankOptions,
    "ma_expr_node": f.ExprNode,
    "ma_project_options": f.ProjectOptions,
    "ma_top_k_options": f.TopKOptions,
    "ma_agg_spec": f.AggSpec,
    "ma_group_aggregate_options": f.GroupAggregateOptions,
    "ma_join_options": f.JoinOptions,
    "ma_join_indexers_result": f.JoinIndexersResult,
    "ma_factorize_options": f.FactorizeOptions,
    "ma_factorize_result": f.FactorizeResult,
    "ma_table_factorize_result": f.TableFactorizeResult,
    "struct ArrowSchema": f.ArrowSchema,
    "struct ArrowArray": f.ArrowArray,
    "struct ArrowArrayStream": f.ArrowArrayStream,
}
# Python field names that differ from the C member; older bindings keep theirs.
RENAMED = {("ma_context_options", "external_reservation_bytes"): "external"}
SCALARS = {"uint32_t": c.c_uint32, "uint64_t": c.c_uint64, "int64_t": c.c_int64, "int": c.c_int}
RESULTS = {"ma_status": c.c_int, "void": None, "const char*": c.c_char_p}
ENUM_TYPES = (c.c_int, c.c_uint)  # C enums with these values are 32-bit on arm64 and x86-64

PROTOTYPE = re.compile(r"\b(ma_status|void|const\s+char\s*\*)\s*(ma_\w+)\s*\(([^()]*)\)\s*;")
STRUCT = re.compile(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}\s*(\w*)\s*;")
ENUM = re.compile(r"\btypedef\s+enum\s+\w*\s*\{[^{}]*\}\s*(\w+)\s*;")
CALLBACK = re.compile(r"\btypedef\s+[\w\s*]+\(\s*\*\s*(\w+)\s*\)\s*\(")


def source(name):
    """A header with its comments removed."""
    text = re.sub(r"/\*.*?\*/", " ", (INCLUDE / name).read_text(), flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def declared(declaration):
    """(name or None, base type, pointer depth, array length or None) of one
    parameter or member declaration; a function pointer is a pointer to void."""
    function = re.search(r"\(\s*\*\s*(\w+)\s*\)", declaration)
    if function:
        return function.group(1), "void", 1, None
    array = re.search(r"\[\s*(\d+)\s*\]\s*$", declaration)
    text = re.sub(r"\bconst\b", " ", re.sub(r"\[[^\]]*\]\s*$", "", declaration))
    words = re.findall(r"\w+", text)
    if words[0] == "struct":
        base, rest = f"struct {words[1]}", words[2:]
    else:
        base, rest = words[0], words[1:]
    return (rest[-1] if rest else None), base, text.count("*"), (int(array.group(1)) if array else None)


class Headers:
    """Prototypes, struct members, enums and callback typedefs of the headers."""

    def __init__(self):
        self.prototypes, self.structs = {}, {}  # name -> (result, [parameters]); C type -> [members]
        self.enums, self.callbacks = set(), set()
        for name in STRUCT_HEADERS:
            text = source(name)
            if name in HEADERS:
                for result, function, parameters in PROTOTYPE.findall(text):
                    parameters = [" ".join(parameter.split()) for parameter in parameters.split(",")]
                    self.prototypes[function] = (" ".join(result.split()),
                                                 [] if parameters in ([""], ["void"]) else parameters)
            for tag, body, alias in STRUCT.findall(text):
                self.structs[alias or f"struct {tag}"] = [" ".join(member.split()) for member in body.split(";")
                                                          if member.strip()]
            self.enums.update(ENUM.findall(text))
            self.callbacks.update(CALLBACK.findall(text))

    def accepts(self, ctype, base, depth):
        """Whether a ctypes type carries the C type `base` behind `depth` pointers."""
        if base in self.callbacks:
            base, depth = "void", depth + 1
        if depth == 0:
            return ctype in ENUM_TYPES if base in self.enums else ctype is SCALARS.get(base)
        if ctype is c.c_void_p:
            return True  # any data pointer, opaque handle or callback
        if ctype is c.c_char_p:
            return depth == 1 and base == "char"
        if not (isinstance(ctype, type) and issubclass(ctype, c._Pointer)):
            return False
        if depth > 1:
            return self.accepts(ctype._type_, base, depth - 1)
        return ctype._type_ is (STRUCTS.get(base) or SCALARS.get(base))


def exported_functions(path):
    """The ma_ functions a library exports, or None without nm."""
    nm = shutil.which("nm")
    if nm is None:
        return None
    output = subprocess.run([nm, "-gU", str(path)], check=True, capture_output=True, text=True).stdout
    prefix = "_" if sys.platform == "darwin" else ""  # Mach-O symbols carry a leading underscore
    names = set()
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "T" and fields[2].startswith(prefix + "ma_"):
            names.add(fields[2][len(prefix):])
    return names


class ABICoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = f.library_path()
        cls.lib = f.load(cls.path)  # a missing library is a configuration failure, not a skip
        cls.headers = Headers()
        cls.exports = exported_functions(cls.path)

    def require_exports(self):
        if self.exports is None:
            self.skipTest("nm is not available to list the library's exports")
        self.assertTrue(self.exports, f"nm listed no ma_ functions in {self.path}")
        return self.exports

    def test_every_export_is_bound(self):
        exports = self.require_exports()
        unbound = sorted(name for name in exports - set(ALLOWLIST) if getattr(self.lib, name).argtypes is None)
        self.assertEqual(unbound, [], "exports _ffi.load() leaves without argtypes")
        for name in sorted(exports - set(ALLOWLIST)):
            if self.headers.prototypes.get(name, ("",))[0] == "void":  # retain/release
                self.assertIsNone(getattr(self.lib, name).restype, name)

    def test_allowlist_names_exports_with_reasons(self):
        exports = self.require_exports()
        for name, reason in ALLOWLIST.items():
            self.assertIn(name, exports, f"stale allowlist entry {name}")
            self.assertTrue(reason.strip(), f"allowlist entry {name} needs a reason")

    def test_exports_and_prototypes_name_the_same_functions(self):
        exports, declared_names = self.require_exports(), set(self.headers.prototypes)
        self.assertEqual(sorted(exports - declared_names), [], "exports without a public prototype")
        self.assertEqual(sorted(declared_names - exports), [], "public prototypes the library does not export")

    def test_bindings_match_their_prototypes(self):
        self.assertGreater(len(self.headers.prototypes), 0)
        for name, (result, parameters) in sorted(self.headers.prototypes.items()):
            if name in ALLOWLIST:
                continue
            with self.subTest(function=name):
                function = getattr(self.lib, name)
                self.assertIsNotNone(function.argtypes, "unbound")
                self.assertEqual(len(function.argtypes), len(parameters), "argument count")
                self.assertIs(function.restype, RESULTS[result], "result type")
                for index, (argtype, parameter) in enumerate(zip(function.argtypes, parameters)):
                    _, base, depth, _ = declared(parameter)
                    self.assertTrue(self.headers.accepts(argtype, base, depth),
                                    f"argument {index} is {argtype.__name__} for {parameter!r}")

    def test_every_prototype_struct_has_a_layout(self):
        used = {declared(parameter)[1] for _, parameters in self.headers.prototypes.values()
                for parameter in parameters} & set(self.headers.structs)
        self.assertEqual(sorted(used - set(STRUCTS)), [], "structs public prototypes use without a ctypes layout")
        self.assertEqual(sorted(set(STRUCTS) - set(self.headers.structs)), [], "layouts of structs no header defines")

    def test_struct_members_match_the_headers(self):
        for name, layout in STRUCTS.items():
            members = self.headers.structs[name]
            with self.subTest(struct=name):
                self.assertEqual(len(layout._fields_), len(members), "member count")
                for (field, ctype), member in zip(layout._fields_, members):
                    member_name, base, depth, length = declared(member)
                    self.assertEqual(field, RENAMED.get((name, member_name), member_name), "member name or order")
                    if length is not None:
                        self.assertTrue(issubclass(ctype, c.Array) and ctype._length_ == length, member)
                        ctype = ctype._type_
                    self.assertTrue(self.headers.accepts(ctype, base, depth),
                                    f"{field} is {ctype.__name__} for {member!r}")

    def test_struct_layouts_match_the_c_compiler(self):
        compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang")
        if not compiler:
            self.skipTest("no C compiler to read the C layouts")
        lines = ["#include <stddef.h>", "#include <stdio.h>", '#include "ma_arrow.h"', "int main(void) {"]
        for name in STRUCTS:
            lines.append(f'    printf("{name}|%zu\\n", sizeof({name}));')
            for member in self.headers.structs[name]:
                field = declared(member)[0]
                lines.append(f'    printf("{name}|{field}|%zu|%zu\\n", offsetof({name}, {field}), '
                             f'sizeof((({name}*)0)->{field}));')
        lines += ["    return 0;", "}"]
        with tempfile.TemporaryDirectory() as directory:
            program, binary = Path(directory) / "layout.c", Path(directory) / "layout"
            program.write_text("\n".join(lines) + "\n")
            built = subprocess.run([compiler, "-std=c11", f"-I{INCLUDE}", str(program), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            output = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout
        sizes, offsets = {}, {}
        for line in output.splitlines():
            parts = line.split("|")
            if len(parts) == 2:
                sizes[parts[0]] = int(parts[1])
            else:
                offsets[parts[0], parts[1]] = (int(parts[2]), int(parts[3]))
        for name, layout in STRUCTS.items():
            with self.subTest(struct=name):
                self.assertEqual(c.sizeof(layout), sizes[name], "size")
                for (field, _), member in zip(layout._fields_, self.headers.structs[name]):
                    descriptor = getattr(layout, field)
                    self.assertEqual((descriptor.offset, descriptor.size), offsets[name, declared(member)[0]], field)


if __name__ == "__main__":
    unittest.main()
