"""Compatibility import for :mod:`src.soter.model`."""

import sys

from src.soter import model as _implementation

sys.modules[__name__] = _implementation
