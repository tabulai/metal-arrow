"""Run an adapter test with a fresh staged installation, then restore the caller."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import metal_arrow.pandas as mp
from metal_arrow.pandas import _routing


@contextmanager
def staged_pilot():
    installed = mp.status()["installed"]
    saved = deepcopy(vars(_routing.config))
    mp.disable(restore=True)
    try:
        with patch.dict("os.environ", MA_PANDAS_R4_PILOT="1"):
            yield
    finally:
        mp.disable(restore=True)
        if installed:
            mp.enable()
        vars(_routing.config).update(saved)
