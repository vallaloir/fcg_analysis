"""Checkpoint-bound score postprocessing and overlap aggregation."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def checkpoint_id(state):
    """Stable across adding postprocessing metadata, but sensitive to head/input changes."""
    keys = [
        "task",
        "events",
        "fs",
        "window",
        "stride",
        "normalization",
        "normalization_epsilon",
        "minimum",
        "scale",
        "feature_dim",
        "width",
        "checkpoint",
    ]
    metadata = state["metadata"]
    identity = {key: metadata.get(key) for key in keys}
    identity["normalization"] = metadata["normalization"]
    identity["normalization_epsilon"] = metadata.get("normalization_epsilon", 1e-8)
    if metadata.get("flip_subjects"):
        identity["flip_subjects"] = sorted(set(metadata["flip_subjects"]))
    if metadata.get("recording_seconds") is not None:
        identity["recording_seconds"] = metadata["recording_seconds"]
    if metadata.get("backbone") == "moment_cached":
        for key in [
            "backbone",
            "patch_size",
            "target_interpolation",
            "expected_polarity_subjects",
        ]:
            identity[key] = metadata.get(key)
    if metadata.get("backbone") == "soter_cached":
        identity["cache_namespace"] = metadata["cache_namespace"]
        identity["backbone"] = "soter_cached"
    digest = sha256(json.dumps(identity, sort_keys=True).encode())
    for name, value in sorted(state["head_state_dict"].items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def postprocessing_config(state, method, parameters, calibration=None):
    config = dict(
        schema=1,
        method=method,
        events=state["metadata"]["events"],
        parameters=dict(parameters),
        checkpoint_id=checkpoint_id(state),
        aggregation="positive Hann probability averaging, floor 0.05",
    )
    if calibration is not None:
        config["calibration"] = calibration
    validate_postprocessing(config)
    return config


def validate_postprocessing(config):
    if config.get("method") not in ["independent", "sound_then_margin"]:
        raise ValueError(
            "Postprocessing method must be independent or sound_then_margin"
        )
    events, p = config["events"], config["parameters"]
    if len(set(events)) != len(events) or not events:
        raise ValueError("Postprocessing events must be distinct and nonempty")
    for key in ["separation", "smoothing_ms"]:
        value = p.get(key, 0.0)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["method"] == "sound_then_margin":
        if len(events) != 2 or not -1 <= p["margin_cutoff"] <= 1:
            raise ValueError("Margin decoding needs two events and a cutoff in [-1, 1]")
        thresholds = [p["sound_threshold"]]
    else:
        thresholds = [p["class_thresholds"][event] for event in events]
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in thresholds):
        raise ValueError("Score thresholds must be finite and in [0, 1]")


def find_event_peaks(
    time_s, scores, fs, threshold=0.5, separation=0.15, smoothing_ms=0.0
):
    """Score-only peak detection, including peaks at recording endpoints."""
    scores = np.asarray(scores)
    time_s = np.asarray(time_s)
    if (
        scores.ndim != 2
        or len(scores) != len(time_s)
        or not len(scores)
        or not np.isfinite(scores).all()
        or not np.isfinite(time_s).all()
        or not np.isfinite(fs)
        or fs <= 0
        or (np.diff(time_s) <= 0).any()
    ):
        raise ValueError("Expected finite ordered timestamps and scores [time, events]")
    if (
        not 0 <= threshold <= 1
        or not np.isfinite(separation)
        or separation < 0
        or not np.isfinite(smoothing_ms)
        or smoothing_ms < 0
    ):
        raise ValueError("Invalid peak-decoding settings")
    if smoothing_ms:
        scores = gaussian_filter1d(
            scores, smoothing_ms * fs / 1000, axis=0, mode="nearest"
        )
    decoded = []
    for k in range(scores.shape[1]):
        padded = np.pad(scores[:, k], (1, 1), constant_values=-np.inf)
        peaks, _ = find_peaks(
            padded, height=threshold, distance=max(1, int(np.ceil(separation * fs)))
        )
        peaks = peaks - 1
        decoded.append((time_s[peaks], scores[peaks, k]))
    return decoded


def sound_candidates(time_s, scores, fs, threshold, separation, smoothing_ms=0.0):
    """Label-free candidate detection; scores and time samples are the only inputs."""
    if scores.shape[1] != 2:
        raise ValueError("Two-stage classification requires exactly two event channels")
    times, confidence = find_event_peaks(
        time_s,
        scores.max(axis=1, keepdims=True),
        fs,
        threshold,
        separation,
        smoothing_ms,
    )[0]
    indices = np.searchsorted(time_s, times)
    # Classification uses channel values at the detected candidate, not a ground-truth neighborhood.
    margin = scores[indices, 0] - scores[indices, 1]
    return pd.DataFrame(dict(time_s=times, score=confidence, margin=margin))


def scores_to_events(time_s, scores, fs, config):
    """Predict time_s/event/score/margin without accessing annotations."""
    validate_postprocessing(config)
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != len(config["events"]):
        raise ValueError("Score channels must match the saved event order")
    p, events = config["parameters"], config["events"]
    separation, smoothing = p.get("separation", 0.15), p.get("smoothing_ms", 0.0)
    rows = []
    if config["method"] == "sound_then_margin":
        candidates = sound_candidates(
            time_s, scores, fs, p["sound_threshold"], separation, smoothing
        )
        candidates["event"] = np.where(
            candidates.margin >= p["margin_cutoff"], events[0], events[1]
        )
        rows = candidates.to_dict("records")
    else:
        for k, event in enumerate(events):
            times, strength = find_event_peaks(
                time_s,
                scores[:, k : k + 1],
                fs,
                p["class_thresholds"][event],
                separation,
                smoothing,
            )[0]
            rows.extend(
                dict(time_s=t, event=event, score=s, margin=np.nan)
                for t, s in zip(times, strength)
            )
    return (
        pd.DataFrame(rows, columns=["time_s", "event", "score", "margin"])
        .sort_values(["time_s", "event"], kind="stable")
        .reset_index(drop=True)
    )


def window_weights(length):
    """Positive Hann taper; endpoints retain coverage at recording boundaries."""
    return np.maximum(np.hanning(length), 0.05)


def merge_scores(probability, starts, weights=None):
    """Weighted overlap averaging of [windows, time, event] scores."""
    probability = np.asarray(probability)
    starts = np.asarray(starts, dtype=int)
    if probability.ndim != 3 or len(starts) != len(probability) or not len(starts):
        raise ValueError("Expected nonempty scores [windows, time, events] and starts")
    if not np.isfinite(probability).all():
        raise ValueError("Window values must be finite")
    length = probability.shape[1]
    weights = window_weights(length) if weights is None else np.asarray(weights)
    if weights.shape != (length,) or (weights <= 0).any():
        raise ValueError("Weights must be positive, one per time sample")
    origin = int(starts.min())
    size = int(starts.max()) + length - origin
    total = np.zeros((size, probability.shape[-1]), dtype=np.float64)
    coverage = np.zeros(size, dtype=np.float64)
    for p, start in zip(probability, starts):
        sl = slice(start - origin, start - origin + length)
        total[sl] += p * weights[:, None]
        coverage[sl] += weights
    if (coverage == 0).any():
        raise ValueError("Selected windows leave uncovered samples")
    return origin, (total / coverage[:, None]).astype(np.float32)


def load_postprocessing(state, config_path):
    """Read an explicit frozen policy and verify its head/input binding."""
    policy = json.loads(Path(config_path).read_text())
    if not isinstance(policy, dict):
        raise ValueError("Postprocessing config must contain a policy object")
    if (
        policy.get("checkpoint_id") != checkpoint_id(state)
        or policy.get("events") != state["metadata"]["events"]
    ):
        raise ValueError(
            "Postprocessing does not match the head weights, event order, or input configuration"
        )
    validate_postprocessing(policy)
    return policy
