"""Optional relational exports keep their public API without native startup."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class PolarsLazyImportTests(unittest.TestCase):
    def run_script(self, code):
        import metal_arrow

        env = {**os.environ, "PYTHONPATH": str(Path(metal_arrow.__file__).resolve().parents[1])}
        prelude = """
            import ctypes
            import polars
            import pyarrow

            def unexpected_load(*args, **kwargs):
                raise AssertionError("adapter import must not load a native library")

            ctypes._dlopen = unexpected_load
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(prelude) + textwrap.dedent(code)],
                                env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_import_is_native_lazy_and_defers_optional_apis(self):
        self.run_script("""
            import sys
            from metal_arrow import polars as mp

            assert "metal_arrow._polars_group" not in sys.modules
            assert "metal_arrow._polars_join" not in sys.modules
            assert {"Aggregate", "group_agg", "join"} <= set(dir(mp))
            assert "metal_arrow._polars_group" not in sys.modules
            assert "metal_arrow._polars_join" not in sys.modules
            assert hasattr(mp, "prepare_dimension")
            assert not hasattr(mp, "missing_export")
        """)

    def test_lazy_exports_keep_identity_introspection_and_pickle(self):
        self.run_script("""
            from concurrent.futures import ThreadPoolExecutor
            import inspect
            import pickle
            from metal_arrow import polars as mp

            # Concurrent first access still returns the objects from the one
            # defining module, including the original frozen dataclass.
            names = ["Aggregate", "group_agg", "join"] * 8
            with ThreadPoolExecutor(max_workers=8) as workers:
                exports = list(workers.map(lambda name: getattr(mp, name), names))
            assert all(value is getattr(mp, name) for name, value in zip(names, exports))
            from metal_arrow.polars import Aggregate, group_agg, join
            from metal_arrow._polars_group import Aggregate as original_aggregate
            from metal_arrow._polars_group import group_agg as original_group_agg
            from metal_arrow._polars_join import join as original_join

            assert Aggregate is original_aggregate
            assert group_agg is original_group_agg
            assert join is original_join
            assert str(inspect.signature(group_agg)) == "(frame, by, aggs, *, execution=None)"
            assert inspect.signature(join) == inspect.signature(original_join)
            aggregate = Aggregate("sum", "amount", "total")
            assert pickle.loads(pickle.dumps(aggregate)) == aggregate
            assert Aggregate.__module__ == "metal_arrow._polars_group"
            assert pickle.loads(pickle.dumps(group_agg)) is group_agg
            assert pickle.loads(pickle.dumps(join)) is join

            namespace = {}
            exec("from metal_arrow.polars import *", namespace)
            assert namespace["Aggregate"] is Aggregate
            assert namespace["group_agg"] is group_agg
            assert namespace["join"] is join
            # Star imports historically included these public imported names.
            assert {"c", "ExitStack", "Integral", "os", "finalize", "pl", "pa", "ma", "get_context"} <= namespace.keys()
            assert set(mp.__all__) == {name for name in vars(mp) if not name.startswith("_")}
        """)


if __name__ == "__main__":
    unittest.main()
