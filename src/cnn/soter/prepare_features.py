"""Compatibility import for :mod:`src.soter.prepare_features`."""

import sys

from src.soter import prepare_features as _implementation

if __name__ == "__main__":
    _implementation.main(_implementation.parser().parse_args())
else:
    sys.modules[__name__] = _implementation
