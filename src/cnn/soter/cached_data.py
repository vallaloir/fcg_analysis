"""Read indexed SOTER embeddings directly; never load the frozen backbone."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cnn.cached_data import recording_timing, add_targets


@lru_cache(maxsize=2)
def read_index(directory):
    directory = Path(directory)
    project = Path(__file__).resolve().parents[3]
    if (
        not directory.exists()
        and directory.resolve() == project / "embedding_indexes/soter/cardiac"
    ):
        # Completed checkpoints retain the original index path.
        directory = project / "src/soter/cardiac_embedding_index"
    metadata = json.loads((directory / "metadata.json").read_text())
    table = pd.read_csv(directory / "windows.csv")
    if table.duplicated(["participant_id", "start_sample"]).any():
        raise ValueError("Duplicate indexed windows")
    identity = metadata["backbone_identity"]
    namespace = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    if namespace != metadata["cache_namespace"]:
        raise ValueError("Cache namespace does not match backbone identity")
    return metadata, table


def prepare_inference_subject(row, args, regular_only=False):
    metadata, table = read_index(str(Path(args.feature_index).resolve()))
    settings = metadata["input_settings"]
    for key in ["task", "fs", "window", "stride", "normalization"]:
        if getattr(args, key, None) != settings.get(key):
            raise ValueError(f"Feature index input setting differs: {key}")
    if sorted(getattr(args, "flip_subjects", [])) != sorted(
        settings.get("flip_subjects", [])
    ):
        raise ValueError("Feature index polarity policy differs")
    if (
        getattr(args, "cache_namespace", metadata["cache_namespace"])
        != metadata["cache_namespace"]
    ):
        raise ValueError("Feature index namespace differs from checkpoint")
    table = table.loc[table.participant_id == row.participant_id].sort_values(
        "start_sample"
    )
    requested_limit = getattr(args, "recording_seconds", None)
    indexed_limit = settings.get("recording_seconds")
    if indexed_limit is not None and (
        requested_limit is None or requested_limit > indexed_limit
    ):
        raise ValueError("Requested duration exceeds indexed duration")
    t0, count = recording_timing(
        row.signal_csv, args.fs, getattr(args, "recording_seconds", None)
    )
    if requested_limit is not None:
        table = table.loc[table.start_sample + args.window <= count]
    expected = np.arange(0, count - args.window + 1, args.stride, dtype=int)
    if not len(expected):
        raise ValueError("No complete windows")
    if regular_only:
        table = table.loc[table.start_sample.isin(expected)]
    starts = table.start_sample.to_numpy()
    if not np.issubdtype(starts.dtype, np.integer) or not set(expected) <= set(starts):
        raise ValueError(
            f"{row.participant_id}: missing regular windows in feature index"
        )
    if ((starts < 0) | (starts + args.window > count)).any():
        raise ValueError("Indexed window outside recording coverage")
    if not np.allclose(table.start_time_s, t0 + starts / args.fs, atol=1e-8, rtol=0):
        raise ValueError("Indexed timestamps differ from source recording")
    if not np.allclose(
        table.end_time_s, t0 + (starts + args.window) / args.fs, atol=1e-8, rtol=0
    ):
        raise ValueError("Indexed window ends differ")
    cache = Path(args.feature_cache_dir).resolve()
    if (
        json.loads((cache / metadata["cache_namespace"] / "identity.json").read_text())
        != metadata["backbone_identity"]
    ):
        raise ValueError("Cache identity differs from index")
    paths = []
    for relative in table.embedding_file:
        path = (cache / relative).resolve()
        if not path.is_relative_to(cache) or not path.is_file():
            raise FileNotFoundError(
                f"Missing or invalid cached feature: {relative}; run feature preparation separately"
            )
        paths.append(str(path))
    shape = metadata["feature_shape"]
    if shape[0] != args.window or metadata["feature_dtype"] != "float32":
        raise ValueError("Index feature shape/type differs")
    return dict(
        id=row.participant_id,
        split=row.split,
        starts=starts,
        valid=np.arange(len(starts)),
        feature_files=paths,
        feature_dim=shape[1],
        patches=shape[0],
        fs=args.fs,
        t0=t0,
        n_samples=count,
        cache_windows=len(starts),
        excluded_tail_windows=0,
    )


def prepare_subject(row, args):
    return add_targets(
        prepare_inference_subject(row, args, regular_only=True), row, vars(args)
    )
