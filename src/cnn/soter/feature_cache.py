"""Compatibility import for :mod:`src.soter.feature_cache`."""

import sys

from src.soter import feature_cache as _implementation

sys.modules[__name__] = _implementation
