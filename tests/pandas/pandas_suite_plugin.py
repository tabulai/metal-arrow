"""pytest plugin: run pandas' own tests with metal_arrow.pandas routing every
supported call natively (threshold 0, native errors raise).

    PYTHONPATH=python:tests/pandas python3 -m pytest -p pandas_suite_plugin \
        --pyargs pandas.tests.extension.test_arrow pandas.tests.frame.methods.test_sort_values -q

Compare the pass/fail set with the same command without ``-p pandas_suite_plugin``.
"""


def pytest_configure(config):
    import metal_arrow.pandas as mp
    mp.enable(min_rows=0, strict=True)


def pytest_terminal_summary(terminalreporter):
    import metal_arrow.pandas as mp
    status = mp.status()
    terminalreporter.write_sep("-", "metal_arrow.pandas routing")
    terminalreporter.write_line(f"calls: {status['calls']}")
