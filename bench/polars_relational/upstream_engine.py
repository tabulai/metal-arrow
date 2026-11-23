"""Opt-in pytest plugin for running upstream Polars tests with MetalEngine affinity."""

from collections import Counter

import polars as pl

from metal_arrow.polars import MetalEngine


class _ObservedEngine(MetalEngine):
    def __init__(self):
        super().__init__()
        self.collections = Counter()

    def collect(self, lf, **kwargs):
        try:
            frame = super().collect(lf, **kwargs)
        except Exception:
            self.collections["raised"] += 1
            raise
        if kwargs.get("background"):
            self.collections["background"] += 1
        else:
            self.collections[self.last_execution["backend"]] += 1
        return frame


def pytest_sessionstart(session):
    engine = _ObservedEngine()
    with_config = pl.Config()
    with_config.__enter__()
    session.config.add_cleanup(lambda: with_config.__exit__(None, None, None))
    session.config._metal_arrow_engine = engine
    pl.Config.set_engine_affinity(engine)


def pytest_terminal_summary(terminalreporter):
    counts = terminalreporter.config._metal_arrow_engine.collections
    terminalreporter.write_line(f"Metal Arrow collect calls: {dict(sorted(counts.items()))}")
