"""The optional Metal archive follows the dylib and portable kernels work on a miss."""

import ctypes as c
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

if find_spec("polars"):
    import metal_arrow
    from metal_arrow import _ffi
    from metal_arrow._context import get_context


QUERY = """
import sys
from pathlib import Path
import polars as pl
from metal_arrow._context import get_context
from metal_arrow.polars import fused_star_agg

ctx = get_context()
assert ctx.metal and Path(ctx.lib._name).resolve() == Path(sys.argv[1]).resolve()
fact = pl.DataFrame({"customer_id": [0, 1, 4], "amount": [2, 3, 7]})
for region in (5, -10):  # The negative group also exercises a kernel outside the archive.
    dim = pl.DataFrame({"customer_id": [1, 0], "region_id": [region, region]})
    out = fused_star_agg(fact, dim)
    assert out.rows() == [(region, 2, 2, 5), (None, 1, 1, 7)], out
assert ctx.counters()["gpu_dispatches"] >= 4
"""


MAX_STRIPPED_ARCHIVE_BYTES = 8 * 1024 * 1024  # S5b-strip budget (< 8 MiB; ~3.1-3.7 MiB expected)
MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS = 1 << 2


def _probe_metal_archive_hits(archive_path: Path, metallib_path: Path, kernel_names: list[str]) -> dict[str, bool]:
    """Verify binary archive hits against the full metallib using FailOnBinaryArchiveMiss."""
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    metal = c.CDLL("/System/Library/Frameworks/Metal.framework/Metal")

    objc.objc_getClass.argtypes = [c.c_char_p]
    objc.objc_getClass.restype = c.c_void_p
    objc.sel_registerName.argtypes = [c.c_char_p]
    objc.sel_registerName.restype = c.c_void_p
    objc.objc_autoreleasePoolPush.argtypes = []
    objc.objc_autoreleasePoolPush.restype = c.c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [c.c_void_p]
    objc.objc_autoreleasePoolPop.restype = None

    metal.MTLCreateSystemDefaultDevice.argtypes = []
    metal.MTLCreateSystemDefaultDevice.restype = c.c_void_p

    msg_addr = c.cast(objc.objc_msgSend, c.c_void_p).value

    def fn(restype, *argtypes):
        return c.CFUNCTYPE(restype, c.c_void_p, c.c_void_p, *argtypes)(msg_addr)

    send0 = fn(c.c_void_p)
    send_void = fn(None)
    send_cstr = fn(c.c_void_p, c.c_char_p)
    send_obj = fn(c.c_void_p, c.c_void_p)
    send_set_obj = fn(None, c.c_void_p)
    send_url = fn(c.c_void_p, c.c_void_p, c.c_bool)
    send_obj_err = fn(c.c_void_p, c.c_void_p, c.POINTER(c.c_void_p))
    send_pso = fn(c.c_void_p, c.c_void_p, c.c_uint64, c.c_void_p, c.POINTER(c.c_void_p))

    def sel(name):
        return objc.sel_registerName(name.encode())

    def cls(name):
        return objc.objc_getClass(name.encode())

    def ns_str(text):
        return send_cstr(cls("NSString"), sel("stringWithUTF8String:"), text.encode("utf-8"))

    def ns_file_url(p):
        return send_url(cls("NSURL"), sel("fileURLWithPath:isDirectory:"), ns_str(str(p)), False)

    pool = objc.objc_autoreleasePoolPush()
    owned: list[int] = []
    try:
        device = metal.MTLCreateSystemDefaultDevice()
        if not device:
            raise RuntimeError("MTLCreateSystemDefaultDevice returned NULL")
        owned.append(device)

        arc_desc = send0(send0(cls("MTLBinaryArchiveDescriptor"), sel("alloc")), sel("init"))
        owned.append(arc_desc)
        send_set_obj(arc_desc, sel("setUrl:"), ns_file_url(archive_path))
        err = c.c_void_p(0)
        archive_obj = send_obj_err(device, sel("newBinaryArchiveWithDescriptor:error:"), arc_desc, c.byref(err))
        if not archive_obj:
            raise RuntimeError(f"Failed to load MTLBinaryArchive from {archive_path}")
        owned.append(archive_obj)

        err = c.c_void_p(0)
        library_obj = send_obj_err(device, sel("newLibraryWithURL:error:"), ns_file_url(metallib_path), c.byref(err))
        if not library_obj:
            raise RuntimeError(f"Failed to load MTLLibrary from {metallib_path}")
        owned.append(library_obj)

        archives_arr = send_obj(cls("NSArray"), sel("arrayWithObject:"), archive_obj)
        hits: dict[str, bool] = {}
        for name in kernel_names:
            func = send_obj(library_obj, sel("newFunctionWithName:"), ns_str(name))
            if not func:
                raise RuntimeError(f"Kernel {name!r} missing from {metallib_path}")
            owned.append(func)
            pdesc = send0(send0(cls("MTLComputePipelineDescriptor"), sel("alloc")), sel("init"))
            owned.append(pdesc)
            send_set_obj(pdesc, sel("setComputeFunction:"), func)
            send_set_obj(pdesc, sel("setBinaryArchives:"), archives_arr)
            err = c.c_void_p(0)
            pso = send_pso(
                device,
                sel("newComputePipelineStateWithDescriptor:options:reflection:error:"),
                pdesc,
                MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS,
                None,
                c.byref(err),
            )
            if pso:
                owned.append(pso)
                hits[name] = True
            else:
                hits[name] = False
        return hits
    finally:
        for obj in reversed(owned):
            send_void(obj, sel("release"))
        objc.objc_autoreleasePoolPop(pool)


@unittest.skipUnless(find_spec("polars"), "requires Polars")
class PipelineArchiveTests(unittest.TestCase):
    def test_archive_size_descriptor_and_binary_hits(self):
        repo_root = Path(__file__).resolve().parents[2]
        desc_path = repo_root / "cmake" / "RelationalPipelines.mtlp-json"
        desc = json.loads(desc_path.read_text(encoding="utf-8"))
        entries = [
            item["compute_function"].split("#", 1)[1]
            for item in desc["pipelines"]["compute_pipelines"]
        ]
        self.assertIn("ma_lookup_build_dense", entries)
        self.assertIn("ma_star_build_dense", entries)
        self.assertIn("ma_star_i64_dense", entries)
        # Never include ma_single_code_sum_r8_w1 (triggers metal-tt LLVM crash on macos26.4/apple7).
        self.assertNotIn("ma_single_code_sum_r8_w1", entries)

        library = Path(_ffi.library_path()).resolve()
        archive = library.with_name("metal_arrow_pipelines.metalarc")
        if not archive.is_file() or not get_context().metal:
            self.skipTest("requires an archive-enabled Metal build and device")

        size_bytes = archive.stat().st_size
        self.assertGreater(size_bytes, 0)
        self.assertLess(
            size_bytes,
            MAX_STRIPPED_ARCHIVE_BYTES,
            f"stripped .metalarc too large: {size_bytes} bytes (>= {MAX_STRIPPED_ARCHIVE_BYTES})",
        )

        metallib = library.parent / "kernels" / "metal_arrow.metallib"
        if not metallib.is_file():
            self.skipTest(f"requires build-tree metallib at {metallib}")
        probe = _probe_metal_archive_hits(archive, metallib, [*entries, "ma_star_i64_sparse"])
        for name in entries:
            self.assertTrue(probe[name], f"expected binary archive HIT for {name} against full metal_arrow.metallib")
        self.assertFalse(probe["ma_star_i64_sparse"], "unarchived kernel should MISS with FailOnBinaryArchiveMiss")

    def test_relocated_valid_missing_and_corrupt_archives(self):
        library = Path(_ffi.library_path()).resolve()
        archive = library.with_name("metal_arrow_pipelines.metalarc")
        if not archive.is_file() or not get_context().metal:
            self.skipTest("requires an archive-enabled Metal build and device")
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / library.name
            shutil.copyfile(library, target)
            sibling = target.with_name(archive.name)
            env = dict(os.environ, MA_LIBRARY=str(target), PYTHONPATH=str(Path(metal_arrow.__file__).resolve().parents[1]))
            for mode in ("present", "missing", "corrupt"):
                with self.subTest(mode=mode):
                    if mode == "present":
                        shutil.copyfile(archive, sibling)
                    elif mode == "missing":
                        sibling.unlink()
                    else:
                        sibling.write_bytes(b"invalid Metal pipeline archive")
                    result = subprocess.run([sys.executable, "-B", "-c", QUERY, str(target)],
                                            env=env, capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
