"""The kernels of the TPC-H plans compile for the GPUs of the M1 to M4. This needs none of them, only Apple's offline compiler.

Each version of macOS brings a compiler of its own for the last step, from Metal's intermediate code to the GPU's. One of them can
refuse what another accepts, and a plan would only notice when it asks for the kernel.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from metal_arrow import parquet as mp
from metal_arrow._context import get_context

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [ROOT / "src/kernels" / name for name in ("tpch_fused.metal", "zstd_decode.metal", "zstd_text.metal")]
GPUS = {"M1": "g13g", "M1 Max": "g13s", "M1 Ultra": "g13d", "M2": "g14g", "M2 Max": "g14s", "M2 Ultra": "g14d",
        "M3": "g15g", "M3 Max": "g15s", "M3 Ultra": "g15d", "M4": "g16g", "M4 Max": "g16s"}


def xcrun(*arguments):
    return subprocess.run(["xcrun", "-sdk", "macosx", *arguments], capture_output=True, text=True)


@unittest.skipUnless(mp.native_available(), "Only builds with the native Parquet reader contain these kernels")
class KernelsForGpusTest(unittest.TestCase):
    def test_kernels_compile_for_m1_to_m4(self):
        metallib = Path(get_context().lib._name).resolve().parent / "kernels/metal_arrow.metallib"
        if not metallib.exists():
            self.skipTest("the library is not in a build folder with Metal")
        if not shutil.which("xcrun") or xcrun("-find", "metal-tt").returncode:
            self.skipTest("metal-tt is not installed")
        names = [name for source in SOURCES for name in re.findall(r"^kernel void (\w+)\(", source.read_text(), re.MULTILINE)]
        self.assertGreater(len(names), 30)
        # The oldest macOS that the library supports, and the version of the SDK.
        versions = ("15.0", xcrun("--show-sdk-version").stdout.strip())
        with TemporaryDirectory() as folder:
            script = Path(folder) / "kernels.mtlp-json"
            script.write_text(json.dumps({"libraries": {"paths": [{"label": "kernels", "path": metallib.name}]}, "pipelines": {
                "compute_pipelines": [{"compute_function": f"alias:kernels#{name}"} for name in names]}}))

            def compile_for(target):
                version, gpu = target
                return xcrun("metal-tt", "-target", f"air64-apple-macos{version}", "-arch", f"applegpu_{GPUS[gpu]}", "-L", str(metallib.parent),
                             str(script), "-o", str(Path(folder) / f"{version}-{GPUS[gpu]}.metallib"))

            targets = [(version, gpu) for version in dict.fromkeys(versions) for gpu in GPUS]
            with ThreadPoolExecutor(8) as pool:
                for target, result in zip(targets, pool.map(compile_for, targets)):
                    with self.subTest(macos=target[0], gpu=target[1]):
                        self.assertEqual(result.returncode, 0, result.stderr[:2000])


if __name__ == "__main__":
    unittest.main()
