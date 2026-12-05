"""Gaussian event targets shared by dense temporal heads."""

import numpy as np
import pandas as pd

from src.preprocessing import make_windows_for


class GaussianTargetTransform:
    """Dense targets supplied through FOSTERDataset's target_transform hook.

    The shared dataset owns signal preprocessing and windowing. This callback
    keeps annotation positions precise and includes Gaussian tails across window
    boundaries.
    """

    def __init__(self, row, sigma, recording_seconds=None):
        self.row, self.sigma = row, sigma
        self.recording_seconds = recording_seconds

    def __call__(
        self,
        subject,
        labels_dir,
        task,
        n_samples,
        fs,
        window_in_s,
        overlap,
        fm_patch_size,
        get_no_event_tensordict=None,
    ):
        frame = pd.read_csv(self.row.signal_csv, usecols=["Time"], nrows=2)
        raw_t = frame.Time.to_numpy(float)
        if len(raw_t) != 2 or not np.isfinite(raw_t).all() or raw_t[1] <= raw_t[0]:
            raise ValueError(f"{self.row.signal_csv}: invalid initial timestamps")
        t0 = raw_t[0]
        labels = pd.read_csv(self.row.label_csv)
        if not {"time_s", "event"} <= set(labels.columns):
            raise ValueError(f"{self.row.label_csv}: expected time_s,event")
        times = pd.to_numeric(labels.time_s, errors="raise").to_numpy(float)
        if not np.isfinite(times).all():
            raise ValueError("Nonfinite annotation timestamp")
        # The last resampled sample can fall just short of the last annotation.
        if ((times < t0) | (times >= t0 + n_samples / fs)).any():
            raise ValueError(
                "Labels outside signal time range: check seconds and time origin"
            )
        names = labels.event.astype(str).str.strip().to_numpy()
        events = {e: np.sort(times[names == e] - t0) for e in task.value}
        if self.recording_seconds is not None:
            events = {e: ev[ev < self.recording_seconds] for e, ev in events.items()}
        window = int(window_in_s * fs)
        overlap_samples = int(overlap * window_in_s * fs)
        step = window - overlap_samples
        # Generate on the full resampled recording before slicing: nearby events
        # outside a window still contribute their Gaussian tails inside it.
        y = targets(np.arange(n_samples) / fs, events, self.sigma)
        windowed_y = np.stack(
            [
                make_windows_for(y[:, k], window, overlap_samples)
                for k in range(len(task.value))
            ],
            axis=-1,
        )
        starts = np.arange(0, n_samples, step)
        return dict(
            y=windowed_y,
            starts=starts,
            n_samples=n_samples,
            t0=t0,
            counts={e: len(ev) for e, ev in events.items()},
        )


def targets(t, events, sigma):
    """Independent Gaussian heatmaps; tails truncated at 4 sigma.
    Events outside a window still contribute tails near its boundaries.
    """
    y = np.zeros((len(t), len(events)), dtype=np.float32)
    if not len(t):
        return y
    radius = 4 * sigma
    # A tiny tolerance makes the cutoff stable after subtracting a nonzero
    # recording time origin. Work only near each event, even on long recordings.
    tolerance = 1e-9 * sigma
    for k, ev in enumerate(events.values()):
        nearby = ev[
            (ev >= t[0] - radius - tolerance) & (ev <= t[-1] + radius + tolerance)
        ]
        for event_time in nearby:
            start = np.searchsorted(t, event_time - radius - tolerance)
            stop = np.searchsorted(t, event_time + radius + tolerance, side="right")
            z = (t[start:stop] - event_time) / sigma
            g = np.exp(-0.5 * z * z)
            g[np.abs(z) > 4 + 1e-9] = 0
            y[start:stop, k] = np.maximum(y[start:stop, k], g)
    return y
