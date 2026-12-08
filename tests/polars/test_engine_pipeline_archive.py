"""The optional Metal archive follows the dylib and portable kernels work on a miss."""

from importlib.util import find_spec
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


@unittest.skipUnless(find_spec("polars"), "requires Polars")
class PipelineArchiveTests(unittest.TestCase):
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
