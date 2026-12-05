"""Shared timing, targets, and window datasets for frozen embedding caches."""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.cnn.targets import targets
from src.foster_config import TEST_IDS, TRAIN_IDS, VAL_IDS
from src.soter.prepare_features import make_manifest as _make_manifest


def recording_timing(path, fs, recording_seconds=None):
    times = pd.read_csv(path, usecols=["Time"]).Time.to_numpy(float)
    if len(times) < 2 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected finite increasing recording timestamps")
    native_fs = round(1.0 / (times[1] - times[0]))
    if native_fs < 1 or fs <= 0 or fs != int(fs):
        raise ValueError("Expected positive integer sampling frequencies")
    count = (len(times) * int(fs) + native_fs - 1) // native_fs
    if recording_seconds is not None:
        count = min(count, int(recording_seconds * fs))
    return float(times[0]), count


def add_targets(record, row, metadata):
    labels = pd.read_csv(row.label_csv)
    times = pd.to_numeric(labels.time_s, errors="raise").to_numpy(float) - record["t0"]
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Invalid annotation timestamps")
    limit = record["n_samples"] / metadata["fs"]
    if metadata.get("recording_seconds") is None and (times >= limit).any():
        raise ValueError("Annotations outside recording coverage")
    names = labels.event.astype(str).str.strip().to_numpy()
    events = {
        e: np.sort(times[(names == e) & (times < limit)]) for e in metadata["events"]
    }
    dense = targets(
        np.arange(record["n_samples"]) / metadata["fs"], events, metadata["sigma"]
    )
    record["y"] = torch.from_numpy(
        np.stack([dense[s : s + metadata["window"]] for s in record["starts"]])
    )
    return record


class CachedWindows(Dataset):
    """One cached feature sequence and sample-level target per example."""

    def __init__(self, records):
        self.records = records
        self.index = [
            (r, w)
            for r, record in enumerate(records)
            for w in range(len(record["starts"]))
        ]
        if not self.index:
            raise ValueError("No complete cached windows")

    @staticmethod
    @lru_cache(maxsize=2)
    def _features(path):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    @staticmethod
    def feature(record, window):
        if "feature_files" in record:
            array = np.load(record["feature_files"][window], allow_pickle=False)
            expected = (record["patches"], record["feature_dim"])
            if (
                array.shape != expected
                or array.dtype != np.float32
                or not np.isfinite(array).all()
            ):
                raise ValueError(
                    f"Invalid cached embedding: {record['feature_files'][window]}"
                )
            return torch.from_numpy(array)
        return CachedWindows._features(record["feature_file"])[
            int(record["valid"][window])
        ]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        r, w = self.index[index]
        return self.feature(self.records[r], w), self.records[r]["y"][w]

    def window_info(self, index):
        r, w = self.index[index]
        record = self.records[r]
        return {
            "participant_id": record["id"],
            "start_sample": int(record["starts"][w]),
            "start_time_s": float(record["t0"] + record["starts"][w] / record["fs"]),
        }


def make_manifest(args):
    """Build the shared FOSTER manifest for cached CNN training."""
    return _make_manifest(
        args, groups={"train": list(TRAIN_IDS), "val": list(VAL_IDS), "test": list(TEST_IDS)}
    )
