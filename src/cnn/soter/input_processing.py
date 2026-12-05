"""Compatibility import for :mod:`src.soter.input_processing`."""

import sys

from src.soter import input_processing as _implementation

sys.modules[__name__] = _implementation
