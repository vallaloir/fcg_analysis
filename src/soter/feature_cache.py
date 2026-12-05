"""On-demand disk cache for deterministic, frozen SOTER window features.

Only normalized model inputs, relative times, and backbone identity determine
features. Labels, heads, losses and participant split assignments are excluded.
"""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

CACHE_SCHEMA = 1


def _hash_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def backbone_identity(checkpoint, repository):
    """Hash weights/config and local implementation, independent of their paths."""
    checkpoint, source = Path(checkpoint), Path(repository) / "soter"
    if not source.is_dir():
        raise ValueError(f"SOTER source directory not found: {source}")
    return {
        "schema": CACHE_SCHEMA,
        "torch_version": str(torch.__version__),
        "weights": _hash_file(checkpoint / "model.safetensors"),
        "config": _hash_file(checkpoint / "config.json"),
        "source": {
            str(p.relative_to(source)): _hash_file(p)
            for p in sorted(source.rglob("*.py"))
        },
    }


class FrozenFeatureCache:
    """One float32 .npy per encountered window, sharded into hash directories.

    Reads only complete files. Writes atomically so interruption cannot expose
    partial entries. Invalid entries fail explicitly instead of being reused.
    """

    def __init__(self, root, identity):
        self.identity = identity
        namespace = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.directory = Path(root).expanduser().resolve() / namespace
        self.directory.mkdir(parents=True, exist_ok=True)
        metadata = self.directory / "identity.json"
        if not metadata.exists():
            with NamedTemporaryFile(
                mode="w", dir=self.directory, suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
                json.dump(identity, stream, indent=2)
            try:
                os.replace(temporary, metadata)
            finally:
                temporary.unlink(missing_ok=True)
        self.hits = self.misses = self.bytes_written = 0
        self._feature_dim = None

    def _path(self, x, t):
        digest = sha256()
        for array in (x, t):
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(array.tobytes())
        key = digest.hexdigest()
        return self.directory / key[:2] / f"{key}.npy"

    def _validate(self, array, length, path):
        if (
            array.ndim != 2
            or array.shape[0] != length
            or array.shape[1] < 1
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid feature cache entry: {path}")
        if self._feature_dim is not None and array.shape[1] != self._feature_dim:
            raise ValueError(f"Feature dimension mismatch in cache entry: {path}")
        self._feature_dim = array.shape[1]

    def _save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=path.parent, suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
                np.save(stream, value, allow_pickle=False)
            os.replace(temporary, path)
            self.bytes_written += path.stat().st_size
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def get(self, x, t, compute):
        """Return [batch, time, feature] tensors on x.device, computing misses only."""
        if x.ndim != 3 or t.ndim != 2 or x.shape[:2] != t.shape or len(x) == 0:
            raise ValueError(
                "Expected nonempty [batch, time, channels] inputs and [batch, time] times"
            )
        if x.dtype != torch.float32 or t.dtype != torch.float32:
            raise ValueError(
                "Feature caching currently requires float32 inputs and times"
            )
        inputs = x.detach().cpu().contiguous().numpy()
        times = t.detach().cpu().contiguous().numpy()
        values, missing, paths = [None] * len(x), [], []
        for i, (window, relative_time) in enumerate(zip(inputs, times)):
            path = self._path(window, relative_time)
            paths.append(path)
            if path.exists():
                value = np.load(path, allow_pickle=False)
                self._validate(value, x.shape[1], path)
                values[i] = value
                self.hits += 1
            else:
                missing.append(i)
        if missing:
            computed = compute(x[missing], t[missing]).detach().float().cpu().numpy()
            if computed.shape[:2] != (len(missing), x.shape[1]):
                raise ValueError(
                    "Unexpected backbone feature shape while populating cache"
                )
            for i, value in zip(missing, computed):
                self._validate(value, x.shape[1], paths[i])
                self._save(paths[i], value)
                values[i] = value
            self.misses += len(missing)
        return torch.from_numpy(np.stack(values)).to(x.device)

    def stats(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bytes_written": self.bytes_written,
            "directory": str(self.directory),
        }
