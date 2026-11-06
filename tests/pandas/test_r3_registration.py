"""Verify the R3 hook boundaries and reversible changes to pandas classes."""

from functools import wraps
import inspect
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas.core.groupby.generic import SeriesGroupBy
from pandas.core.reshape.merge import _MergeOperation

import metal_arrow.pandas as mp
from metal_arrow import _ffi
from metal_arrow.pandas import _patch, _routing
from r4_pilot_test_support import staged_pilot


HOOKS = {
    "frame_filter": (pd.DataFrame, "_getitem_bool_array", "ma_table_take"),
    "left_join": (_MergeOperation, "_get_join_indexers", "ma_chunked_left_lookup_i64"),
    "group_sum": (SeriesGroupBy, "sum", "ma_chunked_group_sum_i64"),
}


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        if ((_routing.config.chip, sys.version_info[:3], pa.__version__, np.__version__) != (
                "Apple M4 Max", (3, 13, 3), "20.0.0", "2.5.2") or pd.__version__ not in {"3.0.5", "3.1.1"}):
            self.skipTest("registration oracle uses the qualified M4 Max pandas stack")
        self.enterContext(staged_pilot())
        self.originals = {op: getattr(owner, name) for op, (owner, name, _) in HOOKS.items()}
        self.local = {op: name in vars(owner) for op, (owner, name, _) in HOOKS.items()}

    def check_installation(self, installed):
        status = mp.status()["relational_hooks"]
        self.assertEqual(set(status), set(HOOKS))
        for op, (owner, name, _) in HOOKS.items():
            current = getattr(owner, name)
            if op in installed:
                self.assertEqual(status[op], "installed")
                self.assertIsNot(current, self.originals[op])
                self.assertIs(current.__wrapped__, self.originals[op])
            else:
                self.assertNotEqual(status[op], "installed")
                self.assertIs(current, self.originals[op])

    def check_restored(self):
        self.assertEqual(mp.status()["relational_hooks"], {})
        for op, (owner, name, _) in HOOKS.items():
            self.assertIs(getattr(owner, name), self.originals[op])
            self.assertEqual(name in vars(owner), self.local[op])

    def test_repeated_enable_temporary_disable_and_restore(self):
        for _ in range(2):
            mp.enable()
            self.check_installation(HOOKS)
            wrappers = {op: getattr(owner, name) for op, (owner, name, _) in HOOKS.items()}
            with mp.disabled():
                with mp.disabled():
                    self.assertFalse(mp.status()["enabled"])
                self.assertFalse(mp.status()["enabled"])
            self.assertTrue(mp.status()["enabled"])
            mp.disable()
            mp.enable()
            for op, (owner, name, _) in HOOKS.items():
                self.assertIs(getattr(owner, name), wrappers[op])
            mp.disable(restore=True)
            mp.disable(restore=True)
            self.check_restored()

    def test_unqualified_host_and_each_dependency_patch(self):
        for target, attr, value in [
            (_routing.config, "chip", "unqualified pilot host"),
            (sys, "version_info", (3, 13, 4)),
            (pd, "__version__", "3.0.6"),
            (pd, "__version__", "3.1.0"),
            (pd, "__version__", "3.1.2"),
            (pa, "__version__", "20.0.1"),
            (np, "__version__", "2.5.3"),
        ]:
            with self.subTest(value=value), patch.object(target, attr, value):
                with patch.object(_ffi, "load", side_effect=AssertionError("premature library load")):
                    mp.enable()
                    self.check_installation(set())
                mp.disable(restore=True)
                self.check_restored()

    def test_staging_switch_and_independent_release_selection(self):
        from pandas.core.arrays.arrow.array import ArrowExtensionArray

        legacy = ArrowExtensionArray.take
        other = "3.1.1" if pd.__version__ == "3.0.5" else "3.0.5"
        for flag in (None, "0", "true"):
            with self.subTest(flag=flag), patch.dict(os.environ), patch.object(_patch, "RELEASED_PANDAS", {other}):
                if flag is None:
                    os.environ.pop("MA_PANDAS_R4_PILOT")
                else:
                    os.environ["MA_PANDAS_R4_PILOT"] = flag
                mp.enable()
                self.check_installation(set())
                self.assertEqual(ArrowExtensionArray.take is legacy, pd.__version__ == "3.1.1")
                mp.disable(restore=True)
                self.check_restored()
        with patch.dict(os.environ, MA_PANDAS_R4_PILOT="0"), patch.object(_patch, "RELEASED_PANDAS", {pd.__version__}):
            mp.enable()
            self.check_installation(HOOKS)

    def test_staged_311_legacy_signature_guard(self):
        from pandas.core.arrays.arrow.array import ArrowExtensionArray

        original = ArrowExtensionArray.take
        changed = inspect.signature(original).replace(parameters=[])
        with patch.object(pd, "__version__", "3.1.1"), patch.object(original, "__signature__", changed, create=True):
            mp.enable()
            self.check_installation(set())
            self.assertFalse(mp.status()["installed"])
            self.assertIs(ArrowExtensionArray.take, original)

    def test_unavailable_library_and_individually_missing_native_symbols(self):
        with patch.object(_ffi, "load", side_effect=OSError("library unavailable")):
            mp.enable()
            self.check_installation(set())
        mp.disable(restore=True)
        for op, (_, _, symbol) in HOOKS.items():
            lib = SimpleNamespace(**{s: object() for _, _, s in HOOKS.values() if s != symbol})
            with self.subTest(op=op), patch.object(_ffi, "load", return_value=lib):
                mp.enable()
                self.check_installation(set(HOOKS) - {op})
                self.assertIn(symbol, mp.status()["relational_hooks"][op])
                mp.disable(restore=True)
                self.check_restored()

    def test_drifted_parameter_names_kinds_and_defaults(self):
        for op, original in self.originals.items():
            signature = inspect.signature(original)
            params = list(signature.parameters.values())
            replacements = [
                [params[0].replace(name="changed_self"), *params[1:]],
                [params[0].replace(kind=inspect.Parameter.POSITIONAL_ONLY), *params[1:]],
                [*params[:-1], params[-1].replace(default="changed_default")],
            ]
            if op == "group_sum":
                # 0 compares equal to False, but is a different API default.
                replacements.append([p.replace(default=0) if p.name == "numeric_only" else p for p in params])
            for replacement in replacements:
                changed = signature.replace(parameters=replacement)
                with self.subTest(op=op, signature=str(changed)):
                    with patch.object(original, "__signature__", changed, create=True):
                        mp.enable()
                        self.check_installation(set(HOOKS) - {op})
                    mp.disable(restore=True)
                    self.check_restored()

    def test_foreign_wrappers_survive_install_and_uninstall(self):
        for op, (owner, name, _) in HOOKS.items():
            original = self.originals[op]

            @wraps(original)
            def foreign(*args, **kwargs):
                return original(*args, **kwargs)

            with self.subTest(op=op):
                # An earlier third-party patch may copy the original's module,
                # name and signature. Leave that patch in control of the call.
                with patch.object(owner, name, foreign):
                    mp.enable()
                    self.assertIs(getattr(owner, name), foreign)
                    self.assertNotEqual(mp.status()["relational_hooks"][op], "installed")
                    mp.disable(restore=True)
                    self.assertIs(getattr(owner, name), foreign)
                # A third-party patch may also arrive after our enable().
                mp.enable()
                try:
                    setattr(owner, name, foreign)
                    mp.disable(restore=True)
                    self.assertIs(getattr(owner, name), foreign)
                finally:
                    if self.local[op]:
                        setattr(owner, name, original)
                    else:
                        delattr(owner, name)
                self.check_restored()


if __name__ == "__main__":
    unittest.main()
