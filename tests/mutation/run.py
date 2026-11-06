"""Mutation testing for metal-arrow: each mutant is one exact text edit to a
source file, and the tests listed with it must notice the edit.

    python3 tests/mutation/run.py --suite tests/mutation/seed.json [--source DIR] [--work DIR]
        [--only ID ...] [--keep] [--jobs N] [--timeout SECONDS] [--fail-fast]

The source tree (default: the checkout holding this script, uncommitted changes
included) is copied once into WORK/src, without .git, .build, .claude,
bench/results and Python caches; WORK defaults to SOURCE/.build/mutation/<suite
name>. One Metal build is configured there (MA_METAL_CPP_DIR from the
environment, else SOURCE/third_party/metal-cpp, else
../metal-graph/third_party/metal-cpp beside the source or beside its main git
checkout). Every test the selected mutants list must pass on the unmutated copy
first, or the run stops. Then, per mutant: `find` must occur exactly once in
`file`; the edit is applied and the copy rebuilt (for kernel mutants, .metal
files and src/kernels headers, every generated kernel file is deleted first so
the metallib is rebuilt from source, and it must change); the listed ctest
tests and Python commands run; the file is restored and rebuilt, and the
compiled artifacts must hash exactly as in the baseline build before the next
mutant starts.

Statuses: KILLED (a listed test failed or timed out), SURVIVED (all passed),
BUILD_FAILED (the mutant does not compile: invalid, not killed) and INVALID
(`find` missing or repeated, a test pattern matching no test, or an edit that
left the compiled artifacts unchanged; a mutant carrying "compile_time": "why"
is exempt, because only a compile-time check such as a static_assert sees it,
and a listed test that builds code against the edit must notice it). A mutant
may carry "equivalent": "why";
a surviving equivalent mutant does not fail the run. Reports go to
WORK/mutation-report.json and .md, per-mutant logs to WORK/logs. Exit status:
0 when every mutant is killed or an argued equivalent survivor, 1 otherwise,
2 when the run cannot start or stops (suite, copy, configure, build, failing
baseline, or a restore that does not reproduce the baseline build). The suite
format and rules are in docs/s1/mutations.md.
"""
import argparse
import dataclasses
import difflib
import fcntl
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# rsync patterns: a leading slash anchors at the source root, a trailing slash
# matches directories only. .claude holds agent worktrees, each a full checkout.
EXCLUDES = [".git", ".build/", "/.claude/", "/bench/results/", "__pycache__/", ".pytest_cache/",
            ".ipynb_checkpoints/", "*.pyc", ".DS_Store"]
COMPILED = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".m", ".mm", ".metal"}
ARTIFACTS = {".o", ".air", ".metallib"}  # deterministic build outputs; the dylib embeds object mtimes
DEFAULT_TIMEOUT = 120
SUITE_KEYS = {"schema", "description", "timeout", "mutants"}
MUTANT_KEYS = {"id", "file", "find", "replace", "tests", "python", "note", "equivalent", "compile_time"}
STATUSES = ("KILLED", "SURVIVED", "BUILD_FAILED", "INVALID", "NOT_RUN")


class SetupError(Exception):
    """The run cannot start or continue; exit status 2."""


@dataclasses.dataclass
class Mutant:
    id: str
    file: str
    find: str
    replace: str
    tests: list
    python: list
    note: str
    equivalent: str = ""
    compile_time: str = ""  # why no compiled artifact changes: a test compiles code against the edit
    status: str = "NOT_RUN"
    reason: str = ""
    seconds: float = 0.0
    build_seconds: float = 0.0
    test_seconds: float = 0.0
    restore_seconds: float = 0.0
    ctest: list = dataclasses.field(default_factory=list)  # test names the patterns select
    failing: list = dataclasses.field(default_factory=list)

    @property
    def kernel(self):
        path = Path(self.file)
        return path.suffix == ".metal" or path.parts[:2] == ("src", "kernels")

    @property
    def compiled(self):
        return Path(self.file).suffix in COMPILED


@dataclasses.dataclass
class Completed:
    code: int
    output: str
    seconds: float
    timed_out: bool


def load_suite(path):
    """Parses and checks a suite: an object with "mutants" (or a bare list of mutants)."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SetupError(f"cannot read suite {path}: {error}") from None
    if isinstance(data, list):
        data = {"mutants": data}
    if not isinstance(data, dict) or not isinstance(data.get("mutants"), list) or not data["mutants"]:
        raise SetupError(f"{path}: expected an object with a non-empty \"mutants\" list")
    problems = [f"unknown suite key {key!r}" for key in sorted(set(data) - SUITE_KEYS)]
    timeout = data.get("timeout", DEFAULT_TIMEOUT)
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        problems.append("\"timeout\" must be a positive number of seconds")
    mutants, seen = [], set()
    for index, entry in enumerate(data["mutants"]):
        where = f"mutant {index}"
        if not isinstance(entry, dict):
            problems.append(f"{where}: expected an object")
            continue
        where = f"mutant {entry.get('id', index)!r}"
        problems += [f"{where}: unknown key {key!r}" for key in sorted(set(entry) - MUTANT_KEYS)]
        for key in ("id", "file", "find", "note"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                problems.append(f"{where}: \"{key}\" must be a non-empty string")
        if not isinstance(entry.get("replace"), str):
            problems.append(f"{where}: \"replace\" must be a string")
        elif entry.get("replace") == entry.get("find"):
            problems.append(f"{where}: \"replace\" equals \"find\"")
        tests, commands = entry.get("tests", []), entry.get("python", [])
        if not isinstance(tests, list) or not all(isinstance(item, str) and item for item in tests):
            problems.append(f"{where}: \"tests\" must be a list of ctest name patterns")
        if not isinstance(commands, list) or not all(
                isinstance(item, str) and item.strip()
                or isinstance(item, list) and item and all(isinstance(part, str) for part in item)
                for item in commands):
            problems.append(f"{where}: \"python\" must be a list of commands (strings or argument lists)")
        if not entry.get("tests") and not entry.get("python"):
            problems.append(f"{where}: lists no tests and no python commands")
        if "equivalent" in entry and (not isinstance(entry["equivalent"], str) or not entry["equivalent"].strip()):
            problems.append(f"{where}: \"equivalent\" must state the argument")
        if "compile_time" in entry and (not isinstance(entry["compile_time"], str)
                                        or not entry["compile_time"].strip()):
            problems.append(f"{where}: \"compile_time\" must say which test compiles against the edit")
        identifier = entry.get("id")
        if isinstance(identifier, str):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identifier):
                problems.append(f"{where}: ids use letters, digits, '_', '.' and '-' (they name log files)")
            if identifier in seen:
                problems.append(f"{where}: duplicate id")
            seen.add(identifier)
        file = entry.get("file")
        if isinstance(file, str) and (Path(file).is_absolute() or ".." in Path(file).parts):
            problems.append(f"{where}: \"file\" must be a path inside the source tree")
        if not any(problem.startswith(where + ":") for problem in problems):
            mutants.append(Mutant(id=identifier, file=file, find=entry["find"], replace=entry["replace"],
                                  tests=list(entry.get("tests", [])), python=list(entry.get("python", [])),
                                  note=entry["note"], equivalent=entry.get("equivalent", ""),
                                  compile_time=entry.get("compile_time", "")))
    if problems:
        raise SetupError(f"{path}:\n  " + "\n  ".join(problems))
    return data, mutants


def occurrences(text, pattern):
    """Overlapping occurrences, so a pattern that overlaps itself counts every match."""
    count, start = 0, text.find(pattern)
    while start != -1:
        count += 1
        start = text.find(pattern, start + 1)
    return count


def cmake_escape(name):
    return re.sub(r"([\^$.\[\]()*+?|\\])", r"\\\1", name)


def digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def run(command, log, cwd=None, env=None, timeout=None):
    """Runs a command with its output in the log; a timeout kills its process group."""
    command = [str(part) for part in command]
    log.write(f"$ {shlex.join(command)}\n")
    log.flush()
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", start_new_session=True)
    def kill():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:  # already gone
            pass

    timed_out = False
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill()
        output, _ = process.communicate()
    except BaseException:
        kill()
        process.wait()
        raise
    seconds = time.monotonic() - started
    log.write(output)
    log.write(f"[exit {process.returncode} after {seconds:.1f} s{', timed out' if timed_out else ''}]\n\n")
    log.flush()
    return Completed(process.returncode, output, seconds, timed_out)


def junit_failures(path):
    """Failing test names from a ctest JUnit file, or None when it is missing. A test
    that did not run (skipped, disabled, missing executable) cannot pass, so it fails."""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError):
        return None
    failing = []
    for case in root.iter("testcase"):
        status, failure, skipped = case.get("status", "run"), case.find("failure"), case.find("skipped")
        if status == "run" and failure is None:
            continue
        detail = failure if failure is not None else skipped
        message = detail.get("message") if detail is not None else None
        failing.append(f"{case.get('name')} ({message or status})")
    return failing


def ctest_failures(output):
    """The 'The following tests FAILED' block of ctest's output."""
    return [f"{match.group(1)} ({match.group(2)})"
            for match in re.finditer(r"^\s*\d+ - (\S+) \(([^)]*)\)\s*$", output, re.MULTILINE)]


def unittest_failures(output):
    """Failing unittest names in order; a test failing in several subtests appears once, with a count."""
    counts = {}
    for match in re.finditer(r"^(FAIL|ERROR): (\S+) \((\S+)\)", output, re.MULTILINE):
        test, where = match.group(2), match.group(3)
        key = (where if where.endswith("." + test) else f"{where}.{test}", match.group(1))
        counts[key] = counts.get(key, 0) + 1
    return [f"{name} ({kind}{f' x{count}' if count > 1 else ''})" for (name, kind), count in counts.items()]


def main_checkout(source):
    """The main checkout of a git worktree, read from its .git file; None otherwise."""
    marker = source / ".git"
    if not marker.is_file():
        return None
    text = marker.read_text().strip()
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    gitdir = gitdir if gitdir.is_absolute() else source / gitdir
    common = gitdir / "commondir"
    common = (gitdir / common.read_text().strip()) if common.is_file() else gitdir.parent.parent
    return common.resolve().parent


def find_metal_cpp(source):
    configured = os.environ.get("MA_METAL_CPP_DIR")
    if configured:
        if not (Path(configured) / "Metal/Metal.hpp").is_file():
            raise SetupError(f"MA_METAL_CPP_DIR={configured} has no Metal/Metal.hpp")
        return Path(configured).resolve()
    candidates = [source / "third_party/metal-cpp", source.parent / "metal-graph/third_party/metal-cpp"]
    main = main_checkout(source)
    if main is not None and main != source:
        candidates.append(main.parent / "metal-graph/third_party/metal-cpp")
    for candidate in candidates:
        if (candidate / "Metal/Metal.hpp").is_file():
            return candidate.resolve()
    raise SetupError("metal-cpp headers not found; set MA_METAL_CPP_DIR (tried "
                     + ", ".join(str(candidate) for candidate in candidates) + ")")


def git(source, *args):
    """A git query about the source tree for the report; None when git cannot answer."""
    try:
        result = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def python_command(command):
    """argv for a suite command; a leading python or python3 is this interpreter."""
    argv = shlex.split(command) if isinstance(command, str) else list(command)
    if argv and argv[0] in ("python", "python3"):
        argv[0] = sys.executable
    return argv


def label(command):
    return command if isinstance(command, str) else shlex.join(command)


def short(items, limit=3):
    return ", ".join(items[:limit]) + (f", +{len(items) - limit} more" if len(items) > limit else "")


class Runner:
    def __init__(self, args):
        self.args = args
        self.source = Path(args.source).resolve()
        if not (self.source / "CMakeLists.txt").is_file():
            raise SetupError(f"{self.source} is not a metal-arrow source tree")
        suite = Path(args.suite)
        if not suite.exists() and (self.source / args.suite).exists():
            suite = self.source / args.suite
        self.suite_path = suite.resolve()
        self.suite, mutants = load_suite(self.suite_path)
        if args.only:
            known = {mutant.id for mutant in mutants}
            unknown = [identifier for identifier in args.only if identifier not in known]
            if unknown:
                raise SetupError("unknown mutant id(s): " + ", ".join(unknown))
            mutants = [mutant for mutant in mutants if mutant.id in args.only]
        self.total = len(self.suite["mutants"])
        self.mutants = mutants
        self.timeout = args.timeout or self.suite.get("timeout", DEFAULT_TIMEOUT)
        self.jobs = args.jobs
        self.work = Path(args.work or self.source / ".build" / "mutation" / self.suite_path.stem).resolve()
        self.copy, self.build, self.logs = self.work / "src", self.work / "build", self.work / "logs"
        self.metal_cpp = None
        self.baseline = {}
        self.baseline_seconds = 0.0
        self.last_build = 0.0
        self.started = datetime.now()
        self.clock = time.monotonic()
        self.lock = None
        self.runnable = 0
        self.open_line = False  # a progress line awaits its result

    # ---- setup -------------------------------------------------------------------

    def say(self, text):
        print(f"mutation: {text}", flush=True)

    def prepare(self):
        if self.source.is_relative_to(self.copy):
            raise SetupError(f"work directory {self.work} would overwrite the source tree")
        if self.copy.is_relative_to(self.source):  # only inside a folder the copy excludes
            parts = self.copy.relative_to(self.source).parts
            if parts[0] not in (".build", ".claude", ".git") and parts[:2] != ("bench", "results"):
                raise SetupError(f"work directory {self.work} lies inside the copied source tree; "
                                 "use a path under .build/ or outside the source")
        # src/, build/ and logs/ are replaced on every run: never inside a folder this runner did not make.
        marker = self.work / ".mutation-work"
        if self.work.exists() and not self.work.is_dir():
            raise SetupError(f"work directory {self.work} is a file")
        if self.work.is_dir() and any(self.work.iterdir()) and not marker.is_file():
            raise SetupError(f"{self.work} is not empty and is not a mutation work directory; "
                             "choose a new or empty --work")
        self.work.mkdir(parents=True, exist_ok=True)
        marker.write_text("tests/mutation/run.py work directory: src/, build/ and logs/ are replaced on every run\n")
        self.lock = open(self.work / ".lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SetupError(f"another mutation run is using {self.work}") from None
        shutil.rmtree(self.logs, ignore_errors=True)
        self.logs.mkdir()
        for name in ("mutation-report.json", "mutation-report.md"):
            (self.work / name).unlink(missing_ok=True)
        self.metal_cpp = find_metal_cpp(self.source)

    def copy_source(self):
        self.say(f"copying {self.source} -> {self.copy}")
        self.copy.mkdir(parents=True, exist_ok=True)
        with open(self.logs / "copy.log", "w") as log:
            if shutil.which("rsync"):
                command = ["rsync", "-a", "--delete"] + [f"--exclude={pattern}" for pattern in EXCLUDES]
                result = run(command + [f"{self.source}/", f"{self.copy}/"], log)
                if result.code != 0:
                    raise SetupError(f"rsync failed (log: {self.logs / 'copy.log'})")
            else:  # the same exclusions, without rsync
                shutil.rmtree(self.copy)
                names = [pattern.strip("/") for pattern in EXCLUDES if not pattern.startswith("/")]
                anchored = {self.source / pattern.strip("/") for pattern in EXCLUDES if pattern.startswith("/")}
                ignore = shutil.ignore_patterns(*names)
                shutil.copytree(self.source, self.copy, symlinks=True,
                                ignore=lambda folder, entries: set(ignore(folder, entries)) | {
                                    entry for entry in entries if Path(folder) / entry in anchored})
                log.write("copied with shutil.copytree\n")

    def configure_and_build(self):
        shutil.rmtree(self.build, ignore_errors=True)  # a fresh build: no state from earlier runs
        self.say(f"metal-cpp {self.metal_cpp}")
        with open(self.logs / "configure.log", "w") as log:
            result = run(["cmake", "-S", self.copy, "-B", self.build, "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
                          "-DMA_ENABLE_METAL=ON", f"-DMA_METAL_CPP_DIR={self.metal_cpp}"], log)
        if result.code != 0:
            raise SetupError(f"configure failed (log: {self.logs / 'configure.log'})")
        self.say(f"configure ok ({result.seconds:.1f} s)")
        with open(self.logs / "build.log", "w") as log:
            ok, seconds, output = self.compile(log)
        if not ok:
            tail = "\n".join(output.splitlines()[-30:])
            raise SetupError(f"build of the unmutated copy failed (log: {self.logs / 'build.log'}):\n{tail}")
        self.say(f"build ok ({seconds:.1f} s)")

    def compile(self, log):
        result = run(["cmake", "--build", self.build, "-j", self.jobs], log, timeout=3600)
        self.last_build = time.time()
        return result.code == 0 and not result.timed_out, result.seconds, result.output

    def resolve_tests(self):
        listing = subprocess.run(["ctest", "--test-dir", str(self.build), "--show-only=json-v1"],
                                 capture_output=True, text=True)
        if listing.returncode != 0:
            raise SetupError(f"ctest cannot list the tests: {listing.stderr.strip()}")
        names = [test["name"] for test in json.loads(listing.stdout).get("tests", [])]
        for mutant in self.mutants:
            selected = []
            for pattern in mutant.tests:
                try:
                    matches = [name for name in names if re.search(pattern, name)]
                except re.error as error:
                    self.invalid(mutant, f"test pattern {pattern!r} is not a regular expression: {error}")
                    break
                if not matches:
                    self.invalid(mutant, f"test pattern {pattern!r} matches no ctest test")
                    break
                selected += [name for name in matches if name not in selected]
            mutant.ctest = selected

    def target_path(self, mutant):
        # The source copy preserves symlinks, including links back to the checkout.
        try:
            path = (self.copy / mutant.file).resolve(strict=True)
        except (OSError, RuntimeError) as error:
            self.invalid(mutant, f"cannot resolve {mutant.file}: {error}")
            return None
        if not path.is_relative_to(self.copy) or not path.is_file():
            self.invalid(mutant, f"{mutant.file} must resolve to a file inside the source copy")
            return None
        return path

    def check_finds(self):
        for mutant in self.mutants:
            path = self.target_path(mutant)
            if path is None:
                continue
            count = occurrences(path.read_bytes(), mutant.find.encode())
            if count != 1:
                self.invalid(mutant, f"find text occurs {count} times in {mutant.file} (must be exactly once)")

    def invalid(self, mutant, reason):
        if mutant.status != "INVALID":
            mutant.status, mutant.reason = "INVALID", reason

    def snapshot(self):
        return {str(path.relative_to(self.build)): digest(path)
                for path in sorted(self.build.rglob("*")) if path.suffix in ARTIFACTS and path.is_file()}

    def changed(self):
        current, baseline = self.snapshot(), self.baseline
        return sorted(name for name in set(current) | set(baseline) if current.get(name) != baseline.get(name))

    def clean_kernels(self):
        """Deletes every generated kernel file, so the next build recompiles the metallib from source."""
        folder = self.build / "kernels"
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file():
                    path.unlink()

    def settle(self):
        # GNU make 3.81 compares whole-second mtimes: an edit must postdate the last build's outputs.
        wait = self.last_build + 1.05 - time.time()
        if wait > 0:
            time.sleep(wait)

    # ---- tests -------------------------------------------------------------------

    def run_ctest(self, names, log, junit):
        command = ["ctest", "--test-dir", self.build, "-R", "^(" + "|".join(map(cmake_escape, names)) + ")$",
                   "--output-on-failure", "--no-tests=error", "--timeout", f"{self.timeout:g}", "-j", self.jobs,
                   "--output-junit", junit]
        if self.args.fail_fast:
            command.append("--stop-on-failure")
        junit.unlink(missing_ok=True)
        result = run(command, log, timeout=self.timeout * (len(names) + 1) + 60)
        if result.timed_out:
            return [f"ctest (no result after {result.seconds:.0f} s)"]
        failing = junit_failures(junit)
        if failing is None:
            failing = ctest_failures(result.output)
        if result.code != 0 and not failing:
            failing = ctest_failures(result.output) or [f"ctest (exit {result.code})"]
        return failing

    def python_env(self):
        library = self.build / "libmetalarrow.dylib"
        env = dict(os.environ, MA_LIBRARY=str(library), MA_S1_LIBRARY=str(library), PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(self.copy / "python"), os.environ.get("PYTHONPATH")]))
        return env

    def run_python(self, command, log):
        result = run(python_command(command), log, cwd=self.copy, env=self.python_env(), timeout=self.timeout)
        if result.timed_out:
            return [f"python: {label(command)} (Timeout)"]
        if result.code == 0:
            return []
        return [f"python: {name}" for name in unittest_failures(result.output)] or [
            f"python: {label(command)} (exit {result.code})"]

    def run_tests(self, names, commands, log, junit):
        failing = self.run_ctest(names, log, junit) if names else []
        for command in commands:
            if failing and self.args.fail_fast:
                break
            failing += self.run_python(command, log)
        return failing

    def run_baseline(self):
        names, commands = [], []
        for mutant in self.mutants:
            names += [name for name in mutant.ctest if name not in names]
            commands += [command for command in mutant.python if command not in commands]
        if not names and not commands:
            return
        started = time.monotonic()
        with open(self.logs / "baseline.log", "w") as log:
            failing = self.run_tests(names, commands, log, self.logs / "baseline.junit.xml")
        self.baseline_seconds = time.monotonic() - started
        if failing:
            raise SetupError("tests fail on the unmutated copy, so they cannot judge mutants: " + ", ".join(failing)
                             + f" (log: {self.logs / 'baseline.log'})")
        self.say(f"baseline ok: {len(names)} ctest tests, {len(commands)} python commands "
                 f"({self.baseline_seconds:.1f} s)")

    # ---- mutants -----------------------------------------------------------------

    def run_mutant(self, mutant, index):
        path = self.target_path(mutant)
        if path is None:
            self.say(f"{mutant.id}: INVALID ({mutant.reason})")
            return
        original = path.read_bytes()
        mutated = original.replace(mutant.find.encode(), mutant.replace.encode(), 1)
        prefix = f"[{index:>2}/{self.runnable}] {mutant.id}"
        print(f"{prefix} ({mutant.file}) ...", end="", flush=True)
        self.open_line = True
        with open(self.logs / f"{mutant.id}.log", "w") as log:
            log.write(f"mutant {mutant.id}: {mutant.note}\n")
            if mutant.equivalent:
                log.write(f"equivalent: {mutant.equivalent}\n")
            log.writelines(difflib.unified_diff(original.decode(errors="replace").splitlines(True),
                                                mutated.decode(errors="replace").splitlines(True),
                                                f"a/{mutant.file}", f"b/{mutant.file}", n=2))
            log.write("\n")
            started = time.monotonic()
            try:
                self.settle()
                path.write_bytes(mutated)
                self.judge(mutant, log)
            except BaseException:
                path.write_bytes(original)  # an interrupted run never leaves the copy mutated
                raise
            finally:
                mutant.seconds = time.monotonic() - started
            try:
                self.settle()  # an interrupt during this wait must restore the file too
            finally:
                path.write_bytes(original)
            self.restore(mutant, log)
        detail = mutant.reason if mutant.status in ("INVALID", "BUILD_FAILED") else short(mutant.failing)
        if mutant.status == "SURVIVED":
            detail = "equivalent: " + mutant.equivalent if mutant.equivalent else f"log: {self.logs / mutant.id}.log"
        print(f" {mutant.status} in {mutant.seconds:.1f} s" + (f" ({detail})" if detail else ""), flush=True)
        self.open_line = False
        if mutant.status == "KILLED" and mutant.equivalent:
            print(f"{prefix}: WARNING: marked equivalent but killed; the equivalence argument is wrong", flush=True)

    def judge(self, mutant, log):
        if mutant.kernel:
            self.clean_kernels()
        ok, mutant.build_seconds, output = self.compile(log)
        if not ok:
            lines = output.replace(f"{self.copy}/", "").splitlines()
            errors = [line.strip() for line in lines if re.search(r"\berror\b:", line)]
            errors += [line.strip() for line in lines if "error" in line.lower()]
            mutant.status, mutant.reason = "BUILD_FAILED", errors[0] if errors else "the build failed"
            return
        changed = self.changed()
        log.write("changed artifacts: " + (", ".join(changed) or "none") + "\n\n")
        if mutant.compile_time:
            log.write(f"compile-time mutant: {mutant.compile_time}\n\n")
        elif mutant.kernel and not any(name.endswith(".metallib") for name in changed):
            self.invalid(mutant, "the metallib did not change: the edit does not reach compiled kernel code")
            return
        elif mutant.compiled and not changed:
            self.invalid(mutant, "no compiled artifact changed: the edited file is not built in this configuration")
            return
        started = time.monotonic()
        mutant.failing = self.run_tests(mutant.ctest, mutant.python, log, self.logs / f"{mutant.id}.junit.xml")
        mutant.test_seconds = time.monotonic() - started
        mutant.status = "KILLED" if mutant.failing else "SURVIVED"

    def restore(self, mutant, log):
        started = time.monotonic()
        log.write("---- restore ----\n")
        if mutant.kernel:
            self.clean_kernels()
        ok, _, _ = self.compile(log)
        mutant.restore_seconds = time.monotonic() - started
        if not ok:
            raise SetupError(f"rebuilding the restored {mutant.file} failed (log: {self.logs / mutant.id}.log)")
        changed = self.changed()
        if changed:
            raise SetupError(f"after restoring {mutant.file}, artifacts differ from the baseline build: "
                             + short(changed, 5))

    # ---- reports -----------------------------------------------------------------

    def summary(self):
        counts = {status: sum(mutant.status == status for mutant in self.mutants) for status in STATUSES}
        counts["equivalent_survivors"] = sum(mutant.status == "SURVIVED" and bool(mutant.equivalent)
                                             for mutant in self.mutants)
        return counts

    def passed(self):
        return all(mutant.status == "KILLED" or mutant.status == "SURVIVED" and mutant.equivalent
                   for mutant in self.mutants)

    def write_reports(self, error=None):
        counts = self.summary()
        commit, dirty = git(self.source, "rev-parse", "HEAD"), git(self.source, "status", "--porcelain")
        report = {
            "suite": str(self.suite_path), "suite_sha256": digest(self.suite_path),
            "description": self.suite.get("description", ""),
            "source": str(self.source), "source_commit": commit.strip() if commit else None,
            "source_dirty": bool(dirty.strip()) if dirty is not None else None,
            "work": str(self.work), "metal_cpp": str(self.metal_cpp) if self.metal_cpp else None,
            "host": f"{platform.platform()} {platform.machine()}", "python": sys.version.split()[0],
            "started": self.started.isoformat(timespec="seconds"),
            "seconds": round(time.monotonic() - self.clock, 1), "jobs": self.jobs, "timeout": self.timeout,
            "baseline_seconds": round(self.baseline_seconds, 1),
            "selected": len(self.mutants), "suite_mutants": self.total, "summary": counts,
            "passed": error is None and self.passed(), "error": error,
            "mutants": [{
                "id": mutant.id, "file": mutant.file, "status": mutant.status, "reason": mutant.reason,
                "seconds": round(mutant.seconds, 1), "build_seconds": round(mutant.build_seconds, 1),
                "test_seconds": round(mutant.test_seconds, 1), "restore_seconds": round(mutant.restore_seconds, 1),
                "failing": mutant.failing, "tests": mutant.ctest, "python": [label(c) for c in mutant.python],
                "note": mutant.note, "equivalent": mutant.equivalent or None,
                "compile_time": mutant.compile_time or None,
                "log": f"logs/{mutant.id}.log" if (self.logs / f"{mutant.id}.log").exists() else None,
            } for mutant in self.mutants],
        }
        (self.work / "mutation-report.json").write_text(json.dumps(report, indent=2) + "\n")

        def cell(text):
            return str(text).replace("|", "\\|").replace("\n", " ")

        verdict = "PASS" if report["passed"] else "FAIL"
        lines = [f"# Mutation report: {self.suite_path.stem}", "",
                 f"Suite `{self.suite_path}` ({len(self.mutants)} of {self.total} mutants), source "
                 f"`{self.source}`" + (f" at {report['source_commit'][:12]}" if report["source_commit"] else "")
                 + (" with uncommitted changes" if report["source_dirty"] else "") + f", started {report['started']}"
                 f", {report['seconds']:.0f} s.", "",
                 f"**{verdict}**: " + ", ".join(f"{counts[status]} {status.lower().replace('_', ' ')}"
                                                for status in STATUSES if counts[status] or status != "NOT_RUN")
                 + (f" ({counts['equivalent_survivors']} argued equivalent)" if counts["equivalent_survivors"] else "")
                 + ".", ""]
        if error:
            lines += [f"The run stopped: {cell(error)}", ""]
        lines += ["| id | file | status | seconds | failing tests |", "|---|---|---|---:|---|"]
        for mutant in self.mutants:
            detail = mutant.reason or ", ".join(mutant.failing)
            if mutant.status == "SURVIVED" and mutant.equivalent:
                detail = "equivalent: " + mutant.equivalent
            lines.append(f"| `{mutant.id}` | `{mutant.file}` | {mutant.status} | {mutant.seconds:.1f} "
                         f"| {cell(detail)} |")
        lines += ["", "## Mutants", ""]
        lines += [f"- `{mutant.id}`: {cell(mutant.note)}" for mutant in self.mutants]
        (self.work / "mutation-report.md").write_text("\n".join(lines) + "\n")

    # ---- driver ------------------------------------------------------------------

    def run(self):
        self.prepare()
        self.say(f"suite {self.suite_path} ({len(self.mutants)} of {self.total} mutants), work {self.work}")
        error, interrupted = None, False
        try:
            self.copy_source()
            self.check_finds()
            self.configure_and_build()
            self.resolve_tests()
            self.run_baseline()
            self.baseline = self.snapshot()
            runnable = [mutant for mutant in self.mutants if mutant.status != "INVALID"]
            self.runnable = len(runnable)
            for mutant in self.mutants:
                if mutant.status == "INVALID":
                    self.say(f"{mutant.id}: INVALID ({mutant.reason})")
            for index, mutant in enumerate(runnable, 1):
                self.run_mutant(mutant, index)
        except SetupError as failure:
            error = str(failure)
        except KeyboardInterrupt:
            error, interrupted = "interrupted", True
        finally:
            if self.open_line:
                print(flush=True)
            self.write_reports(error)
            if not self.args.keep:
                for folder in (self.copy, self.build):
                    shutil.rmtree(folder, ignore_errors=True)
            (self.work / ".lock").unlink(missing_ok=True)
        counts = self.summary()
        self.say(", ".join(f"{counts[status]} {status}" for status in STATUSES if counts[status])
                 + f" in {time.monotonic() - self.clock:.0f} s; report {self.work / 'mutation-report.md'}")
        if self.args.keep:
            self.say(f"kept {self.copy} and {self.build}")
        for mutant in self.mutants:
            if mutant.status == "SURVIVED" and not mutant.equivalent:
                self.say(f"SURVIVED: {mutant.id} ({mutant.file}): no listed test noticed the edit")
        if error:
            print(f"mutation: error: {error}", file=sys.stderr, flush=True)
            return 130 if interrupted else 2
        return 0 if self.passed() else 1


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, help="suite JSON file (see docs/s1/mutations.md)")
    parser.add_argument("--source", default=str(ROOT), help="source tree to copy (default: %(default)s)")
    parser.add_argument("--work", help="work directory (default: SOURCE/.build/mutation/<suite name>)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these mutants")
    parser.add_argument("--keep", action="store_true", help="keep the work copy and its build afterwards")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                        help="build and ctest parallelism (default: %(default)s)")
    parser.add_argument("--timeout", type=float,
                        help=f"seconds per test or Python command (default: the suite's, else {DEFAULT_TIMEOUT})")
    parser.add_argument("--fail-fast", action="store_true", help="stop a mutant's tests at its first failure")
    args = parser.parse_args(argv)
    if args.jobs < 1 or (args.timeout is not None and args.timeout <= 0):
        parser.error("--jobs and --timeout must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return Runner(args).run()
    except SetupError as error:
        print(f"mutation: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
