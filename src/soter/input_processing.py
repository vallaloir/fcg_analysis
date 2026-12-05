"""Input normalization and subject polarity for SOTER windows."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.enums import Device
from src.foster_config import FOSTERCardiacConfig, FOSTERRespiratoryConfig


def normalize_windows(x, metadata):
    """Normalize [..., time, channels] inputs using the checkpoint's policy.

    Standardization uses only each window's input samples. MinMax scaling uses
    the training-set extrema recorded in metadata.
    """
    x = np.asarray(x, dtype=np.float32)
    method = metadata["normalization"]
    epsilon = metadata.get("normalization_epsilon", 1e-8)
    if method == "window_standardization":
        mean = x.mean(axis=-2, keepdims=True)
        scale = np.maximum(x.std(axis=-2, keepdims=True), epsilon)
        return ((x - mean) / scale).astype(np.float32)
    if method == "global_minmax":
        if metadata.get("minimum") is None or metadata.get("scale") is None:
            raise ValueError("global_minmax requires saved training minimum and scale")
        lo = np.asarray(metadata["minimum"], dtype=np.float32)
        scale = np.asarray(metadata["scale"], dtype=np.float32)
        # Do not clip held-out values outside the training range.
        return ((x - lo) / scale).astype(np.float32)
    raise ValueError(f"Unknown normalization: {method}")


def correct_polarity(signal, participant, flipped_subjects=()):
    """Reverse configured subjects' component sign before input normalization.

    Applies only to signal values; event labels and timestamps are unchanged.
    """
    subject = int(str(participant).removeprefix("sub"))
    return -signal if subject in (flipped_subjects or ()) else signal


def prepare_signal(path, metadata):
    """Shared full-recording preprocessing; requires no label CSV or dataset split."""
    path = Path(path)
    if not path.stem.startswith("sub") or not path.stem[3:].isdigit():
        raise ValueError("Expected a FOSTER filename subXXX.csv")
    if (
        metadata.get("time_col", "Time") != "Time"
        or metadata.get("time_scale", 1.0) != 1.0
    ):
        raise ValueError("Shared FOSTER preprocessing expects native Time in seconds")
    times = pd.read_csv(path, usecols=["Time"], nrows=2).Time.to_numpy(float)
    if len(times) != 2 or not np.isfinite(times).all() or times[1] <= times[0]:
        raise ValueError("Invalid initial recording timestamps")
    config_type = (
        FOSTERCardiacConfig
        if metadata["task"] == "cardiac"
        else FOSTERRespiratoryConfig
    )
    config = config_type(
        fm_patch_size=1,
        parameters_file=metadata["parameters_file"],
        data_dir=str(path.parent),
        device=Device.PZT,
        resampling_frequency=int(metadata["fs"]),
        target_transform=None,
    )
    signal = config.transform(
        int(path.stem[3:]),
        config.parameters_file,
        config.data_dir,
        config.resampling_frequency,
        config.device,
        config.task,
    )
    signal = correct_polarity(
        np.asarray(signal, dtype=np.float32).reshape(-1, 1),
        path.stem,
        metadata.get("flip_subjects", ()),
    )
    limit = metadata.get("recording_seconds")
    if limit is not None:
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Saved recording-seconds must be finite and positive")
        signal = signal[: int(limit * metadata["fs"])]
    if not np.isfinite(signal).all() or len(signal) < metadata["window"]:
        raise ValueError(
            "Recording must contain finite values and at least one full model window"
        )
    starts = list(range(0, len(signal) - metadata["window"] + 1, metadata["stride"]))
    if starts[-1] != len(signal) - metadata["window"]:
        starts.append(
            len(signal) - metadata["window"]
        )  # Real tail samples; no artificial padding.
    return {
        "signal": signal, "starts": np.asarray(starts), "t0": float(times[0]), "fs": metadata["fs"]
    }
