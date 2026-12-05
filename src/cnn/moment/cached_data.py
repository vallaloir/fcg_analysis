"""MOMENT subject-cache adapter; no signal preprocessing or backbone inference."""

from pathlib import Path
import numpy as np
import torch
from src.cnn.cached_data import CachedWindows, recording_timing, add_targets


def prepare_inference_subject(row, args):
    """Align cached windows using source timestamps, without reading annotations.

    Component filtering preserves length. Shared preprocessing resamples from the
    rounded native frequency using resample_poly, whose output length is ceil(N*r).
    """
    t0, n_samples = recording_timing(row.signal_csv, args.fs)
    if not 1 <= args.stride <= args.window or args.window % args.patch_size:
        raise ValueError("Invalid window settings")
    starts = np.arange(0, n_samples, args.stride, dtype=int)
    path = Path(args.feature_cache_dir) / f"{int(row.participant_id[3:])}.pt"
    embeddings = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(embeddings, torch.Tensor)
        or embeddings.ndim != 3
        or embeddings.dtype != torch.float32
        or embeddings.shape[:2] != (len(starts), args.window // args.patch_size)
    ):
        raise ValueError(f"{path}: cache does not match recording/window settings")
    limit = getattr(args, "recording_seconds", None)
    if limit is not None:
        n_samples = min(n_samples, int(limit * args.fs))
    valid = np.flatnonzero(starts + args.window <= n_samples)
    if not len(valid):
        raise ValueError("No complete cached windows")
    return dict(
        id=row.participant_id,
        split=row.split,
        feature_file=str(path.resolve()),
        feature_dim=embeddings.shape[2],
        patches=embeddings.shape[1],
        cache_windows=len(starts),
        excluded_tail_windows=len(starts) - len(valid),
        valid=valid,
        starts=starts[valid],
        t0=t0,
        n_samples=int(n_samples),
        fs=args.fs,
    )


def prepare_subject(row, args):
    metadata = dict(vars(args), events=getattr(args, "events", ["S1", "S2"]))
    record = prepare_inference_subject(row, args)
    cached = CachedWindows._features(record["feature_file"])
    for chunk in cached.split(64):
        if not torch.isfinite(chunk).all():
            raise ValueError("Nonfinite cached embeddings")
    return add_targets(record, row, metadata)
