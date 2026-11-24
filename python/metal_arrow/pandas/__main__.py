"""Run a script, module or command with pandas accelerator mode on.

    python -m metal_arrow.pandas [--report] script.py [args ...]
    python -m metal_arrow.pandas [--report] -m module [args ...]
    python -m metal_arrow.pandas [--report] -c "code" [args ...]

The program sees ``sys.argv`` and ``__main__`` as if Python had run it
directly. ``--report`` (or ``MA_PANDAS_REPORT=1``) prints which calls ran on
metal-arrow, and which pandas ran and why, to standard error when the program
ends.
"""
import os
import runpy
import sys

USAGE = "usage: python -m metal_arrow.pandas [--report] (script.py | -m module | -c code) [args ...]"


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
        if argv[0] == "-m":
            sys.argv = argv[1:]
            runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
        elif argv[0] == "-c":
            sys.argv = ["-c", *argv[2:]]
            exec(compile(argv[1], "<string>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
        else:
            sys.argv = argv
            # Python puts a script's own directory first on the import path.
            directory = os.path.dirname(os.path.abspath(argv[0]))
            if sys.path and sys.path[0] in ("", os.getcwd()):
                sys.path[0] = directory
            else:
                sys.path.insert(0, directory)
            runpy.run_path(argv[0], run_name="__main__")
    finally:
        if show_report:
            print(report(), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
