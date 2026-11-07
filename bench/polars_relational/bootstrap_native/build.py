#!/usr/bin/env python3
"""Build the optional benchmark helper; never modify or relink the main core."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*args: str) -> str:
    return subprocess.check_output(args, text=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="build/run native tests with fake devices; no GPU calls")
    parser.add_argument("--trace", action="store_true", help="diagnostic-only corrected-clock native spans")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    library = destination / "libmetalarrow_bootstrap.dylib"
    common = ["xcrun", "clang", "-std=c11", "-O3", "-DNDEBUG", "-fblocks", "-fobjc-exceptions",
              "-fno-objc-arc", "-mmacosx-version-min=15.0", "-Wall", "-Wextra", "-Wpedantic"]
    command = [*common, "-dynamiclib", str(source / "bootstrap.m"), "-framework", "Metal",
               "-framework", "Foundation", "-framework", "CoreFoundation",
               "-Wl,-install_name,@rpath/libmetalarrow_bootstrap.dylib"]
    for name in ("begin", "wait", "release", "policy"):
        command.append(f"-Wl,-exported_symbol,_ma_bootstrap_{name}_v1")
    if args.trace:
        command.append("-DMA_BOOTSTRAP_TRACE=1")
    command.extend(["-o", str(library)])
    with (destination / "build.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    dependencies = output("otool", "-L", str(library))
    header = output("otool", "-hv", str(library))
    symbols = output("nm", "-m", "-u", str(library))
    if "libc++" in dependencies or "BINDS_TO_WEAK" in header or any(
            "weak" in line.lower() for line in symbols.splitlines()):
        raise RuntimeError("C helper unexpectedly acquired a C++ or weak-binding dependency")
    receipt = {
        "purpose": "explicit benchmark helper; production core/package unchanged",
        "trace": args.trace,
        "clock": "mach_absolute_time, mach_timebase_info, unsigned __int128 conversion" if args.trace else None,
        "source_commit": output("git", "-C", str(source), "rev-parse", "HEAD").strip(),
        "source_sha256": {p.name: sha256(p) for p in sorted(source.iterdir()) if p.is_file()},
        "build_argv": command,
        "compiler": output("xcrun", "clang", "--version"),
        "deployment_target": "15.0",
        "platform": platform.platform(),
        "library": str(library), "library_sha256": sha256(library),
        "dependencies": dependencies, "mach_header": header, "undefined_symbols": symbols,
        "exports": output("nm", "-gjU", str(library)).splitlines(),
        "tests": None,
    }
    if args.check:
        executable = destination / "bootstrap_failure_test"
        test_command = [*common, str(source / "failure_test.m"), "-framework", "Foundation",
                        "-framework", "CoreFoundation", "-o", str(executable)]
        with (destination / "test-build.log").open("w") as log:
            subprocess.run(test_command, check=True, stdout=log, stderr=subprocess.STDOUT)
        run = subprocess.run([str(executable)], check=True, text=True, capture_output=True, timeout=30)
        (destination / "test.log").write_text(run.stdout + run.stderr)
        receipt["tests"] = {"build_argv": test_command, "executable_sha256": sha256(executable),
                            "stdout": run.stdout, "stderr": run.stderr, "returncode": run.returncode,
                            "device_calls": "test-only fake public Metal entry points; no GPU"}
    (destination / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"library": str(library), "sha256": sha256(library), "trace": args.trace,
                      "native_checks": args.check}))


if __name__ == "__main__":
    main()
