"""Every kernel of the library compiles for the GPUs of the M1 to M4. This needs none of them, only Apple's offline compiler.

Each version of macOS brings a compiler of its own for the last step, from Metal's intermediate code to the GPU's. One of them can
refuse what another accepts, and a route would only notice when it asks for the kernel. The compiler of macOS 26 refused six kernels
of releases 0.1.1 and 0.1.2 for every M1 and M2, so the group-bys that use them raise an error there.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from metal_arrow import _ffi  # noqa: E402

GPUS = {"M1": "g13g", "M1 Max": "g13s", "M1 Ultra": "g13d", "M2": "g14g", "M2 Max": "g14s", "M2 Ultra": "g14d",
        "M3": "g15g", "M3 Max": "g15s", "M3 Ultra": "g15d", "M4": "g16g", "M4 Max": "g16s"}


def xcrun(*arguments):
    return subprocess.run(["xcrun", "-sdk", "macosx", *arguments], capture_output=True, text=True)


class KernelsForGpusTest(unittest.TestCase):
    def test_every_kernel_compiles_for_m1_to_m4(self):
        library = Path(_ffi.library_path()).resolve()
        metallib = library.parent / "kernels/metal_arrow.metallib"
        if not metallib.exists():
            self.skipTest("the library is not in a build folder with Metal")
        if not shutil.which("xcrun") or xcrun("-find", "metal-tt").returncode:
            self.skipTest("metal-tt is not installed")
        # Ask the library itself: builds with the Parquet reader contain more kernels, and macros generate many of the names.
        kernels = re.findall(r" T (\w+)$", xcrun("metal-nm", str(metallib)).stdout, re.MULTILINE)
        self.assertGreater(len(kernels), 500)
        # The oldest macOS that this build supports (15.0 by default, 26.0 in the 0.1.2 wheel), the version of the SDK, and every
        # major version between them from 26 on, such as 26.0 with the SDK of macOS 27. There is no macOS 16 to 25.
        oldest = re.search(r"minos (\S+)", xcrun("vtool", "-show-build", str(library)).stdout)[1]
        sdk = xcrun("--show-sdk-version").stdout.strip()
        first, last = (int(version.split(".")[0]) for version in (oldest, sdk))
        versions = dict.fromkeys((oldest, *(f"{major}.0" for major in range(max(26, first + 1), last)), sdk))

        def refused(version, gpu, names):
            """The kernels that do not compile on their own, each with the compiler's error.

            The error rarely names the kernel, so halve the list. The library asks for one kernel at a time. So a list that fails
            although both halves compile is not a fault of the kernels.
            """
            with TemporaryDirectory() as folder:
                script = Path(folder) / "kernels.mtlp-json"
                script.write_text(json.dumps({
                    "libraries": {"paths": [{"label": "kernels", "path": metallib.name}]},
                    "pipelines": {"compute_pipelines": [{"compute_function": f"alias:kernels#{name}"} for name in names]}}))
                result = xcrun("metal-tt", "-target", f"air64-apple-macos{version}", "-arch", f"applegpu_{GPUS[gpu]}",
                               "-L", str(metallib.parent), str(script), "-o", str(Path(folder) / "kernels.metallib"))
            if not result.returncode:
                return {}
            error = result.stderr[:300].strip() or f"metal-tt ended with status {result.returncode}"
            if "invalid architecture" in error or "not supported for deployment target" in error:
                self.skipTest("this Xcode cannot compile for this GPU and macOS")
            if len(names) == 1:
                return {names[0]: error}
            half = len(names) // 2
            return refused(version, gpu, names[:half]) | refused(version, gpu, names[half:])

        # Eight short lists for each GPU keep all cores busy, and a compiler with a short list needs a quarter of the memory.
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            jobs = {(version, gpu): [pool.submit(refused, version, gpu, kernels[start::8]) for start in range(8)]
                    for version in versions for gpu in GPUS}
            for (version, gpu), parts in jobs.items():
                with self.subTest(macos=version, gpu=gpu):
                    found = {}
                    for part in parts:
                        found.update(part.result())
                    if found:
                        self.fail("\n".join(f"{name}: {error}" for name, error in sorted(found.items())))
        # Last, because pytest before version 9 has no subtests. There, this skip ends the whole test.
        if last < 26:
            with self.subTest(macos="26"):
                self.skipTest("the compiler of macOS 26 needs Xcode 26 or later")


if __name__ == "__main__":
    unittest.main()
