"""Build the existing graph consumer locally, recording verifiable build inputs.

No installation or source modification. Each invocation uses a fresh build tree.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import uuid

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PARTS = ("CMakeLists.txt", "pyproject.toml", "cmake", "include", "src")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_under(root):
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file()
                  and "__pycache__" not in p.parts and p.suffix != ".pyc")


def source_hashes(source):
    source = Path(source).resolve()
    paths = [p for part in SOURCE_PARTS for p in files_under(source / part)]
    paths += [p for p in files_under(source / "python/metal_graph")
              if p.suffix in (".py", ".pyi") or p.name == "py.typed"]
    return {str(p.relative_to(source)): sha256(p) for p in sorted(set(paths))}


def hashes(paths):
    return {str(p.resolve()): sha256(p) for p in sorted(set(map(Path, paths)))}


def output(command):
    return subprocess.check_output(command, text=True).strip()


def build_config(directory):
    directory = Path(directory)
    paths = [p for p in directory.rglob("*") if p.is_file() and
             (p.name in ("CMakeCache.txt", "compile_commands.json", "Makefile")
              or p.suffix in (".make", ".cmake"))]
    return {str(p.relative_to(directory)): sha256(p) for p in sorted(paths)}


def verify_evidence(path, source, module_path=None, extension_path=None):
    """Fail closed if recorded inputs, package, config or binary no longer match."""
    path, source = Path(path).resolve(), Path(source).resolve()
    evidence = json.loads(path.read_text())
    if evidence.get("schema_version") != 1 or evidence.get("status") != "pass":
        raise ValueError("Graph build evidence is incomplete or failed")
    if Path(evidence["source_root"]).resolve() != source:
        raise ValueError("Graph build evidence refers to another source checkout")
    if evidence["inputs_before"] != evidence["inputs_after"]:
        raise ValueError("Graph inputs changed during the recorded build")
    if evidence["inputs_after"]["source"] != source_hashes(source):
        raise ValueError("Graph source has changed since the recorded build")
    expected_headers = evidence["inputs_after"]["headers"]
    current_headers = hashes(p for root in evidence["header_roots"] for p in files_under(root))
    if not expected_headers or expected_headers != current_headers:
        raise ValueError("Graph build headers no longer match the evidence")
    expected_tools = evidence["inputs_after"]["tools"]
    if not expected_tools or expected_tools != hashes(expected_tools):
        raise ValueError("Graph build tools no longer match the evidence")
    config = evidence["config_before_build"]
    if not config or config != evidence["config_after_build"] or config != build_config(evidence["build_dir"]):
        raise ValueError("Graph build configuration changed")
    package = Path(evidence["python_dir"]) / "metal_graph"
    package_hashes = {str(p.relative_to(package)): sha256(p) for p in files_under(package)
                      if p.suffix in (".py", ".pyi", ".so") or p.name == "py.typed"}
    if package_hashes != evidence["package_files"]:
        raise ValueError("Graph importable package differs from its recorded build")
    for relative, digest in package_hashes.items():
        if Path(relative).suffix in (".py", ".pyi") or relative == "py.typed":
            if evidence["inputs_after"]["source"].get("python/metal_graph/" + relative) != digest:
                raise ValueError("Copied graph Python sources differ from the build source")
    binary = Path(evidence["extension_path"]).resolve()
    if binary.parent != package.resolve() or sha256(binary) != evidence["extension_sha256"]:
        raise ValueError("Graph extension differs from the recorded binary")
    if sha256(evidence["built_extension_path"]) != evidence["extension_sha256"]:
        raise ValueError("Graph packaged extension differs from the linker output")
    if module_path is not None and Path(module_path).resolve() != package.resolve() / "__init__.py":
        raise ValueError("Imported graph module differs from the verified package")
    if extension_path is not None and Path(extension_path).resolve() != binary:
        raise ValueError("Imported graph extension differs from the verified binary")
    return evidence


def build(source, destination, jobs=2):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not (source / "src/runtime/runtime.cpp").is_file():
        raise ValueError(f"Not the expected metal-graph source checkout: {source}")
    if destination == source or source in destination.parents:
        raise ValueError("Build destination must be outside the graph source checkout")
    import nanobind
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = destination / "runs" / f"{stamp}-{uuid.uuid4().hex[:8]}"
    build_dir, python_dir = run / "build", run / "python"
    run.mkdir(parents=True)
    package = python_dir / "metal_graph"
    package.mkdir(parents=True)
    manifest = run / "provenance.json"
    compiler = output(["xcrun", "--find", "clang++"])
    c_compiler = output(["xcrun", "--find", "clang"])
    cmake = shutil.which("cmake")
    make = shutil.which("make")
    if not cmake or not make:
        raise RuntimeError("CMake and make must be installed")
    tool_paths = [Path(sys.executable).resolve(), cmake, make, compiler, c_compiler,
                  output(["xcrun", "--find", "metal"]), output(["xcrun", "--find", "metallib"]),
                  output(["xcrun", "--find", "ld"]), shutil.which("xcrun"), Path(__file__)]
    header_roots = [source / "third_party/metal-cpp", Path(nanobind.__file__).parent,
                    Path(sysconfig.get_path("include"))]
    configure = [cmake, "-S", str(source), "-B", str(build_dir), "-G", "Unix Makefiles",
                 "-DSKBUILD=ON", "-DMG_BUILD_PYTHON=ON", "-DMG_BUILD_TESTS=OFF",
                 "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DCMAKE_OSX_ARCHITECTURES=arm64",
                 "-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                 f"-DCMAKE_CXX_COMPILER={compiler}", f"-DCMAKE_C_COMPILER={c_compiler}",
                 f"-DPython_EXECUTABLE={sys.executable}"]
    compile_command = [cmake, "--build", str(build_dir), "--target", "_core", "--parallel", str(jobs)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    # Explicit flags keep ambient compiler injection out of this reference build.
    for name in ("CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "SDKROOT",
                 "MACOSX_DEPLOYMENT_TARGET", "CMAKE_PREFIX_PATH"):
        env.pop(name, None)
    def snapshot():
        return {"source": source_hashes(source),
                "headers": hashes(p for root in header_roots for p in files_under(root)),
                "tools": hashes(tool_paths)}
    evidence = dict(schema_version=1, status="fail", source_root=str(source),
                    build_dir=str(build_dir), python_dir=str(python_dir),
                    header_roots=[str(root.resolve()) for root in header_roots],
                    created_at=datetime.now(timezone.utc).isoformat(),
                    configure_command=configure, build_command=compile_command,
                    sdk_path=output(["xcrun", "--show-sdk-path"]),
                    sdk_version=output(["xcrun", "--show-sdk-version"]),
                    tool_versions={"cmake": output([cmake, "--version"]),
                                   "compiler": output([compiler, "--version"]),
                                   "metal": output(["xcrun", "metal", "--version"]),
                                   "nanobind": nanobind.__version__, "python": sys.version},
                    builder_sha256=sha256(__file__))
    try:
        evidence["inputs_before"] = snapshot()
        for command, name in ((configure, "configure"), (compile_command, "compile")):
            with (run / f"{name}.log").open("w") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=600)
            if name == "configure":
                evidence["config_before_build"] = build_config(build_dir)
        binaries = list(build_dir.glob("_core*.so"))
        if len(binaries) != 1:
            raise RuntimeError(f"Expected one extension, found {len(binaries)}")
        for p in files_under(source / "python/metal_graph"):
            if p.suffix in (".py", ".pyi") or p.name == "py.typed":
                target = package / p.relative_to(source / "python/metal_graph")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
        extension = package / binaries[0].name
        shutil.copy2(binaries[0], extension)
        evidence.update(inputs_after=snapshot(), config_after_build=build_config(build_dir),
                        built_extension_path=str(binaries[0]), extension_path=str(extension),
                        extension_sha256=sha256(extension),
                        package_files={str(p.relative_to(package)): sha256(p) for p in files_under(package)})
        if evidence["inputs_before"] != evidence["inputs_after"]:
            raise RuntimeError("Source, headers or tools changed during build")
        if evidence["config_before_build"] != evidence["config_after_build"]:
            raise RuntimeError("Generated build configuration changed during build")
        evidence["status"] = "pass"
        manifest.write_text(json.dumps(evidence, indent=2) + "\n")
        verify_evidence(manifest, source)
        # Publish only completed, verified evidence; previous successful runs survive failure.
        temporary = destination / "provenance.json.tmp"
        temporary.write_text(manifest.read_text())
        temporary.replace(destination / "provenance.json")
    except Exception as exc:
        evidence.update(status="fail", error=f"{type(exc).__name__}: {exc}")
        manifest.write_text(json.dumps(evidence, indent=2) + "\n")
        raise
    return destination / "provenance.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "metal-graph")
    parser.add_argument("--output", type=Path, default=ROOT / ".build/s0-graph")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error("--jobs must be 1..16")
    print(build(args.source, args.output, args.jobs))


if __name__ == "__main__":
    main()
