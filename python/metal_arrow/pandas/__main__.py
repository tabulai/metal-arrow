"""Run a script, module or command with pandas accelerator mode on.

    python -m metal_arrow.pandas [--report] script.py [args ...]
    python -m metal_arrow.pandas [--report] -m module [args ...]
    python -m metal_arrow.pandas [--report] -c "code" [args ...]
    python -m metal_arrow.pandas [--report] - [args ...]    # the program on standard input

The program sees ``sys.argv``, ``sys.path``, ``__file__`` and
``sys.modules["__main__"]`` as if Python had run it directly. ``--report`` (or
``MA_PANDAS_REPORT=1``) prints which calls ran on metal-arrow, and which pandas
ran and why, to standard error when the program ends.
"""
import builtins
import importlib.machinery
import importlib.util
import io
import marshal
import os
import pkgutil
import runpy
import sys
import types

USAGE = "usage: python -m metal_arrow.pandas [--report] (script.py | -m module | -c code | -) [args ...]"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    show_report = os.environ.get("MA_PANDAS_REPORT", "") not in ("", "0")
    while argv and argv[0] in ("--report", "-h", "--help"):
        if argv.pop(0) != "--report":
            print(USAGE)
            print(__doc__.split("\n\n", 2)[2].rstrip())
            return 0
        show_report = True
    if not argv or (argv[0] in ("-m", "-c") and len(argv) < 2):
        print(USAGE, file=sys.stderr)
        return 2

    from . import install, report

    install()
    try:
        return _run_program(argv)
    finally:
        if show_report:
            print(report(), file=sys.stderr)


def _run_program(argv):
    """Run the program the way the interpreter runs it; returns the exit status."""
    if argv[0] == "-m":
        sys.argv = argv[1:]
        _run_module_as_main(argv[1])
        return 0
    if argv[0] in ("-c", "-"):
        _set_path0("")
        if argv[0] == "-c":
            sys.argv = ["-c", *argv[2:]]
            code = compile(argv[1], "<string>", "exec", dont_inherit=True)
            namespace = _new_main(__loader__=importlib.machinery.BuiltinImporter)
        else:
            sys.argv = argv
            code = compile(sys.stdin.buffer.read(), "<stdin>", "exec", dont_inherit=True)
            namespace = _new_main(__loader__=importlib.machinery.BuiltinImporter, __file__="<stdin>",
                                  __cached__=None)
        exec(code, namespace)
        return 0
    sys.argv = argv
    path = os.path.abspath(argv[0])
    if pkgutil.get_importer(path) is not None:
        # A directory or zip file: Python runs the __main__ module inside it.
        _set_path0(path)
        _run_module_as_main("__main__", alter_argv=False)
        return 0
    try:
        with io.open_code(path) as file:
            data = file.read()
    except OSError as error:
        program = (getattr(sys, "orig_argv", None) or [sys.executable])[0]
        print(f"{program}: can't open file {path!r}: [Errno {error.errno}] {error.strerror}", file=sys.stderr)
        return 2
    _set_path0(os.path.dirname(path))
    if data[:4] == importlib.util.MAGIC_NUMBER:
        code, loader = marshal.loads(data[16:]), importlib.machinery.SourcelessFileLoader("__main__", path)
    else:
        code = compile(data, path, "exec", dont_inherit=True)
        loader = importlib.machinery.SourceFileLoader("__main__", path)
    exec(code, _new_main(__file__=path, __cached__=None, __loader__=loader))
    return 0


def _run_module_as_main(name, alter_argv=True):
    """Run a module in a fresh __main__, through the function `python -m` itself calls."""
    _new_main()
    run = getattr(runpy, "_run_module_as_main", None)
    if run is None:  # pragma: no cover - every CPython has it; this keeps a temporary __main__
        if alter_argv:
            runpy.run_module(name, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(sys.path[0], run_name="__main__")
        return
    run(name, alter_argv)


def _new_main(**attributes):
    """A fresh __main__ module for the program, left in sys.modules as Python leaves its own.

    Classes and functions the program defines are then found as __main__.<name>
    by pickle and multiprocessing, also in threads and atexit handlers that run
    after the program's last line."""
    module = types.ModuleType("__main__")
    module.__dict__.update(__builtins__=builtins, **attributes)
    sys.modules["__main__"] = module
    return module.__dict__


def _set_path0(entry):
    """Put first on the import path what Python puts there for this kind of program."""
    if sys.flags.safe_path:
        return
    # For `python -m metal_arrow.pandas` Python put the working directory there.
    if sys.path and sys.path[0] in ("", os.getcwd()):
        sys.path[0] = entry
    else:
        sys.path.insert(0, entry)


if __name__ == "__main__":
    sys.exit(main())
