"""Relocated optional archives preserve results and runtime compilation fallback.

MA_PIPELINE_REFERENCE_LIBRARY optionally exercises a previous native build.
MA_PIPELINE_TEST_WHEEL optionally checks the built wheel's archive placement.
Archive hits are checked separately by native tracing, without a production ABI.
"""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

if find_spec("polars"):
    import metal_arrow
    from metal_arrow import _ffi
    from metal_arrow._context import get_context


ARCHIVE_NAME = "metal_arrow_pipelines.metalarc"
QUERY = """
import json
from pathlib import Path
import sys
import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal
from metal_arrow import polars as mp
from metal_arrow._context import get_context

context = get_context()
assert context.metal
assert Path(context.lib._name).resolve() == Path(sys.argv[1]).resolve()

fact = pl.DataFrame({"customer_id": [0, 1, 2, 3, 4, None, 0, 2],
                     "amount": [3, 5, None, -2, 7, 11, 13, 17]},
                    schema={"customer_id": pl.Int64, "amount": pl.Int64})
dim = pl.DataFrame({"customer_id": [3, 0, 2, 1], "region_id": [7, None, 9, 7]},
                   schema={"customer_id": pl.Int64, "region_id": pl.Int64})
expected = (fact.lazy().filter(pl.col("amount") > 0).join(dim.lazy(), on="customer_id", how="left")
            .group_by("region_id").agg(pl.len().alias("rows"), pl.col("amount").count().alias("valid"),
                                      pl.col("amount").sum().alias("revenue"))
            .collect().sort("region_id", nulls_last=True))
with mp.prepare_dimension(dim) as prepared:
    for _ in range(2):
        actual = prepared.fused_star_agg(fact).sort("region_id", nulls_last=True)
        assert_frame_equal(actual, expected, check_exact=True)
assert_frame_equal(mp.fused_star_agg(fact, dim).sort("region_id", nulls_last=True), expected, check_exact=True)

# New cores archive duplicate-membership build/probe pipelines too. Keep the
# relocated old-library control on its previously supported operations.
if hasattr(context.lib, "ma_chunked_membership_i64_with_options"):
    members = pl.DataFrame({"customer_id": [0, 0, 2, None, None]}, schema={"customer_id": pl.Int64})
    for nulls_equal in (False, True):
        admitted = {0, 2, None} if nulls_equal else {0, 2}
        matches = pl.Series([key in admitted for key in fact["customer_id"]], dtype=pl.Boolean)
        for how, selection in (("semi", matches), ("anti", matches.not_())):
            actual = mp.join(fact, members, on="customer_id", how=how,
                             nulls_equal=nulls_equal, execution="gpu")
            assert_frame_equal(actual, fact.filter(selection), check_exact=True)

# These unrelated kernels have no entry in the relational archive.
values = pl.Series("v", [None if i % 9 == 0 else i - 500 for i in range(1025)], dtype=pl.Int64)
count = mp.count_where(values, None, ">", 17, execution="gpu")
assert count == len(values.filter(values > 17))
indices = pl.Series([1024, None, 1, 9, 500], dtype=pl.Int64)
assert_series_equal(mp.take(values, indices, execution="gpu"), values.gather(indices), check_exact=True)
assert context.counters()["gpu_dispatches"] >= 6
print(json.dumps({"rows": expected.rows(), "count": count}))
"""


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class PipelineArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.library = _ffi.library_path().resolve(strict=True)
            cls.archive = cls.library.with_name(ARCHIVE_NAME)
            if not cls.archive.is_file():
                raise unittest.SkipTest("selected build has no optional pipeline archive")
            if not get_context().metal:
                raise unittest.SkipTest("pipeline archives require Metal")
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error

    def run_query(self, library, cwd):
        env = {key: value for key, value in os.environ.items() if not key.startswith(("MA_", "POLARS_"))}
        env.update(MA_LIBRARY=str(library), PYTHONPATH=str(Path(metal_arrow.__file__).resolve().parents[1]),
                   POLARS_MAX_THREADS="4", PYTHONNOUSERSITE="1")
        result = subprocess.run([sys.executable, "-B", "-c", QUERY, str(library)], cwd=cwd, env=env,
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        answer = json.loads(result.stdout)
        self.assertEqual(answer["rows"], [[7, 1, 1, 5], [9, 1, 1, 17], [None, 4, 4, 34]])
        self.assertGreater(answer["count"], 0)

    def relocated_query(self, archive, library=None):
        with tempfile.TemporaryDirectory(prefix="metal-arrow-archive-") as raw:
            root = Path(raw)
            package = root / "package" / "metal_arrow" / "lib"
            package.mkdir(parents=True)
            target = package / "libmetalarrow.dylib"
            shutil.copyfile(library or self.library, target)
            if archive is not None:
                target.with_name(ARCHIVE_NAME).write_bytes(archive)
            cwd = root / "unrelated-working-directory"
            cwd.mkdir()
            self.run_query(target, cwd)

    def test_relocated_library_with_valid_archive(self):
        self.relocated_query(self.archive.read_bytes())

    def test_missing_archive_uses_runtime_compilation(self):
        self.relocated_query(None)

    def test_corrupt_archive_uses_runtime_compilation(self):
        self.relocated_query(b"invalid optional Metal archive\x00" * 32)

    def test_previous_library_ignores_optional_archive(self):
        reference = os.environ.get("MA_PIPELINE_REFERENCE_LIBRARY")
        if not reference:
            self.skipTest("MA_PIPELINE_REFERENCE_LIBRARY names the optional legacy build")
        self.relocated_query(self.archive.read_bytes(), Path(reference).resolve(strict=True))

    def test_wheel_installs_archive_beside_library(self):
        wheel = os.environ.get("MA_PIPELINE_TEST_WHEEL")
        if not wheel:
            self.skipTest("MA_PIPELINE_TEST_WHEEL names the optional packaging artifact")
        prefix = "metal_arrow/lib/"
        with zipfile.ZipFile(wheel) as package, tempfile.TemporaryDirectory(prefix="metal-arrow-wheel-") as raw:
            root = Path(raw)
            library = root / prefix / "libmetalarrow.dylib"
            library.parent.mkdir(parents=True)
            for name in ("libmetalarrow.dylib", ARCHIVE_NAME):
                contents = package.read(prefix + name)
                self.assertTrue(contents, name)
                library.with_name(name).write_bytes(contents)
            self.run_query(library, root)
