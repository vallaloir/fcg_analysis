"""Springer HSMM heart-sound segmentation (S1/S2 onsets) from a PCG.

Ported from alveos data_store ``physiology/dsp/cardiac.py`` (decode) and
``physiology/features/passive/{cardiac,respiration}.py`` (windowing, merge).
No quality gating: every detected onset is kept.
"""

from fractions import Fraction

import numpy as np
from numba import njit
from scipy.signal import (
    butter,
    correlate,
    filtfilt,
    find_peaks,
    hilbert,
    resample_poly,
    sosfiltfilt,
)

TARGET_FS = 200.0
FEATURE_FS = 50.0
BAND_HZ = (20.0, 99.0)
HR_RANGE_BPM = (45.0, 180.0)
WINDOW_S = 60.0
STEP_S = 5.0
# Decodes of overlapping windows place the same onset this close together.
BEAT_MERGE_S = 0.06
# A beat found by under half of the decodes covering it is one window's error.
BEAT_MIN_SUPPORT = 0.5


def _finite(value: object) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.isclose(fs_in, fs_out):
        return x.copy()
    ratio = Fraction(float(fs_out) / float(fs_in)).limit_denominator(10_000)
    return resample_poly(x, ratio.numerator, ratio.denominator)


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = float(np.nanstd(x))
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(x)
    return (x - np.nanmean(x)) / sd


def _bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    nyquist = 0.5 * float(fs)
    hi = min(BAND_HZ[1], 0.98 * nyquist)
    if BAND_HZ[0] >= hi:
        raise ValueError(
            f"cardiac input sample rate {fs:g} Hz is too low for the "
            f"{BAND_HZ[0]:g}-{BAND_HZ[1]:g} Hz PIEZO 3 band"
        )
    sos = butter(
        4,
        [BAND_HZ[0] / nyquist, hi / nyquist],
        btype="bandpass",
        output="sos",
    )
    return sosfiltfilt(sos, x)


def _schmidt_spike_removal(x: np.ndarray, fs: float) -> np.ndarray:
    """Suppress isolated PCG spikes using the Schmidt/Springer procedure."""
    x = np.asarray(x, dtype=float).copy()
    frame_n = max(1, round(float(fs) / 2.0))
    if len(x) < frame_n:
        return x
    while True:
        n_frames = len(x) // frame_n
        if n_frames == 0:
            return x
        frames = x[: n_frames * frame_n].reshape(n_frames, frame_n)
        max_abs = np.max(np.abs(frames), axis=1)
        median_max = float(np.median(max_abs))
        if median_max <= 0.0 or not np.any(max_abs > 3.0 * median_max):
            return x
        frame_idx = int(np.argmax(max_abs))
        frame = frames[frame_idx]
        spike_idx = int(np.argmax(np.abs(frame)))
        crossings = np.flatnonzero(np.abs(np.diff(np.sign(frame))) > 1)
        before = crossings[crossings < spike_idx]
        after = crossings[crossings >= spike_idx]
        start = int(before[-1] + 1) if len(before) else 0
        stop = int(after[0] + 1) if len(after) else len(frame)
        offset = frame_idx * frame_n
        x[offset + start : offset + stop] = 0.0


def _springer_envelope(
    signal_200hz: np.ndarray,
    feature_fs: float = FEATURE_FS,
) -> np.ndarray:
    eps = np.finfo(float).eps
    analytic = np.abs(hilbert(np.asarray(signal_200hz, dtype=float)))
    b, a = butter(1, 8.0 / (TARGET_FS / 2.0), btype="low")
    envelope = np.exp(filtfilt(b, a, np.log(np.maximum(analytic, eps))))
    return _normalise(_resample(envelope, TARGET_FS, feature_fs))


def _springer_heart_rate(
    signal_200hz: np.ndarray,
    min_hr: float = HR_RANGE_BPM[0],
    max_hr: float = HR_RANGE_BPM[1],
) -> tuple[float, float]:
    """Return Springer's autocorrelation HR and systolic-time estimates."""
    y = _schmidt_spike_removal(signal_200hz, TARGET_FS)
    y = np.abs(y - np.mean(y))
    if len(y) < int(2 * TARGET_FS) or np.allclose(y, 0.0):
        return float("nan"), float("nan")
    ac = correlate(y, y, mode="full", method="fft")[len(y) - 1 :]
    if ac[0] > 0.0:
        ac = ac / ac[0]
    min_lag = max(1, round(60.0 * TARGET_FS / max_hr))
    max_lag = min(len(ac) - 1, round(60.0 * TARGET_FS / min_hr))
    if max_lag <= min_lag:
        return float("nan"), float("nan")
    cut = ac[min_lag:max_lag]
    peaks, properties = find_peaks(
        cut,
        width=max(1, round(0.02 * TARGET_FS)),
        prominence=0.03,
    )
    if len(peaks):
        lag = min_lag + int(peaks[np.argmax(properties["prominences"])])
    else:
        lag = min_lag + int(np.argmax(cut))
    heart_rate = float(np.clip(60.0 / (lag / TARGET_FS), min_hr, max_hr))
    beat_s = 60.0 / heart_rate
    min_sys = round(0.10 * TARGET_FS)
    max_sys = min(len(ac) - 1, round(0.50 * beat_s * TARGET_FS))
    if max_sys > min_sys:
        systolic = (min_sys + int(np.argmax(ac[min_sys:max_sys]))) / TARGET_FS
    else:
        systolic = min(0.30, 0.45 * beat_s)
    systolic = float(np.clip(systolic, 0.10, 0.50 * beat_s))
    return heart_rate, systolic


def _duration_priors(
    heart_rate: float,
    systolic_time: float,
    feature_fs: float = FEATURE_FS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s1_mean, s1_std = 0.122 * feature_fs, 0.022 * feature_fs
    s2_mean, s2_std = 0.094 * feature_fs, 0.022 * feature_fs
    systole_mean = max(1.0, systolic_time * feature_fs - s1_mean)
    diastole_mean = max(
        1.0,
        ((60.0 / heart_rate) - systolic_time - 0.094) * feature_fs,
    )
    systole_std = 0.025 * feature_fs
    diastole_std = 0.07 * diastole_mean + 0.006 * feature_fs
    means = np.array([s1_mean, systole_mean, s2_mean, diastole_mean])
    stds = np.maximum(np.array([s1_std, systole_std, s2_std, diastole_std]), 0.5)
    mins = np.array(
        [
            max(s1_mean - 3 * s1_std, feature_fs / 50.0),
            max(systole_mean - 3 * systole_std, 1.0),
            max(s2_mean - 3 * s2_std, feature_fs / 50.0),
            max(diastole_mean - 3 * diastole_std, 1.0),
        ]
    )
    maxs = np.array(
        [
            s1_mean + 3 * s1_std,
            systole_mean + 5 * systole_std,
            s2_mean + 3 * s2_std,
            diastole_mean + 3 * diastole_std,
        ]
    )
    return means, stds, mins.astype(int), np.ceil(maxs).astype(int)


def _observation_log_probs(envelope: np.ndarray) -> np.ndarray:
    z = np.clip(_normalise(envelope), -4.0, 4.0)
    loud = -np.logaddexp(0.0, -1.8 * z)
    quiet = -np.logaddexp(0.0, 1.8 * z)
    return np.column_stack([loud, quiet, loud, quiet])


# Do not change the association or the tie-breaking (first duration wins).
@njit
def _hsmm_viterbi_kernel(
    prefix: np.ndarray,
    initial: np.ndarray,
    duration_values: np.ndarray,
    duration_scores: np.ndarray,
    duration_counts: np.ndarray,
) -> np.ndarray:
    n = prefix.shape[0] - 1
    n_states = prefix.shape[1]
    score = np.full((n + 1, n_states), -np.inf)
    back_t = np.full((n + 1, n_states), -1)
    back_state = np.full((n + 1, n_states), -1)
    for stop in range(1, n + 1):
        for state in range(n_states):
            previous = (state - 1) % n_states
            best_score = -np.inf
            best_start = -1
            best_prev = -1
            found = False
            n_dur = int(duration_counts[state])
            for d_idx in range(n_dur):
                start = stop - int(duration_values[state, d_idx])
                if start < 0:
                    continue
                if start == 0:
                    prior = initial[state]
                    prev_for_back = -1
                else:
                    prior = score[start, previous]
                    prev_for_back = previous
                candidate = (
                    (duration_scores[state, d_idx] + prefix[stop, state])
                    - prefix[start, state]
                ) + prior
                if (not found) or candidate > best_score:
                    best_score = candidate
                    best_start = start
                    best_prev = prev_for_back
                    found = True
            if found:
                score[stop, state] = best_score
                back_t[stop, state] = best_start
                back_state[stop, state] = best_prev
    state = 0
    best = score[n, 0]
    for next_state in range(1, n_states):
        if score[n, next_state] > best:
            best = score[n, next_state]
            state = next_state
    states = np.zeros(n, dtype=np.int64)
    stop = n
    while stop > 0 and state >= 0:
        start = int(back_t[stop, state])
        if start < 0:
            break
        states[start:stop] = state + 1
        state = int(back_state[stop, state])
        stop = start
    return states


def _hsmm_viterbi(
    observations: np.ndarray,
    heart_rate: float,
    systolic_time: float,
    feature_fs: float = FEATURE_FS,
) -> np.ndarray:
    observations = np.ascontiguousarray(observations, dtype=np.float64)
    _, n_states = observations.shape
    means, stds, mins, maxs = _duration_priors(heart_rate, systolic_time, feature_fs)
    max_beat_frames = max(1, round((60.0 / heart_rate) * feature_fs))
    maxs = np.minimum(maxs, max_beat_frames)
    duration_counts = np.empty(n_states, dtype=np.int64)
    los = np.empty(n_states, dtype=np.int64)
    for state in range(n_states):
        lo = max(1, int(mins[state]))
        hi = max(lo, int(maxs[state]))
        los[state] = lo
        duration_counts[state] = hi - lo + 1
    max_n_dur = int(np.max(duration_counts)) if n_states else 0
    duration_values = np.zeros((n_states, max_n_dur), dtype=np.int64)
    duration_scores = np.zeros((n_states, max_n_dur), dtype=np.float64)
    for state in range(n_states):
        values = np.arange(
            int(los[state]), int(los[state]) + int(duration_counts[state])
        )
        duration_values[state, : len(values)] = values
        duration_scores[state, : len(values)] = -0.5 * (
            (values - means[state]) / stds[state]
        ) ** 2 - np.log(stds[state])
    prefix = np.ascontiguousarray(
        np.vstack([np.zeros((1, n_states)), np.cumsum(observations, axis=0)]),
        dtype=np.float64,
    )
    initial = np.log(np.full(n_states, 1.0 / n_states, dtype=np.float64))
    return _hsmm_viterbi_kernel(
        prefix,
        initial,
        duration_values,
        duration_scores,
        duration_counts,
    )


def _state_onsets(states: np.ndarray, state: int) -> np.ndarray:
    """Feature-grid indices where the decode enters ``state``."""
    states = np.asarray(states, dtype=int)
    if not len(states):
        return np.empty(0, dtype=int)
    return np.flatnonzero((states == state) & np.r_[True, states[1:] != states[:-1]])


def _refine_onsets(
    onset_idx: np.ndarray,
    envelope: np.ndarray,
    feature_fs: float = FEATURE_FS,
) -> np.ndarray:
    """Onset times in seconds, interpolated off the feature grid.

    An onset is the envelope's steepest rise into the state, so its sub-sample
    position is the vertex of a parabola through the three first-difference
    samples centred on it, taken only where concave and clipped to half a
    sample either side.
    """
    envelope = np.asarray(envelope, dtype=float)
    onset_idx = np.asarray(onset_idx, dtype=int)
    if not len(onset_idx) or len(envelope) < 3:
        return onset_idx.astype(float) / feature_fs
    slope = np.diff(envelope, prepend=envelope[:1])
    refined = onset_idx.astype(float)
    interior = (onset_idx > 0) & (onset_idx < len(slope) - 1)
    idx = onset_idx[interior]
    if len(idx):
        before, at, after = slope[idx - 1], slope[idx], slope[idx + 1]
        curvature = before - 2.0 * at + after
        usable = curvature < 0.0
        delta = np.zeros(len(idx), dtype=float)
        delta[usable] = 0.5 * (before[usable] - after[usable]) / curvature[usable]
        refined[interior] = idx + np.clip(delta, -0.5, 0.5)
    return refined / feature_fs


def _decode(signal_200hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S1 and S2 onsets, seconds from the start of one 200 Hz window."""
    processed = _bandpass(np.asarray(signal_200hz, dtype=float), TARGET_FS)
    processed = processed - np.nanmean(processed)
    processed = _schmidt_spike_removal(processed, TARGET_FS)
    envelope = _springer_envelope(processed)
    heart_rate, systolic_time = _springer_heart_rate(processed)
    if not (_finite(heart_rate) and _finite(systolic_time)):
        return np.empty(0), np.empty(0)
    states = _hsmm_viterbi(_observation_log_probs(envelope), heart_rate, systolic_time)
    return (
        _refine_onsets(_state_onsets(states, 1), envelope),
        _refine_onsets(_state_onsets(states, 3), envelope),
    )


def _merge_landmarks(
    times_s: np.ndarray,
    context: np.ndarray,
    window_ends_s: list[float],
    keep_s: float,
    tol: float = BEAT_MERGE_S,
    min_support: float = BEAT_MIN_SUPPORT,
) -> np.ndarray:
    """One time per landmark, from the copies overlapping contexts detected.

    ``context`` names the context each copy came from; ``window_ends_s`` is the
    end of every context's keep window, which spans the ``keep_s`` before it.
    Sorted copies closer than ``tol`` to the running landmark fold into it by
    averaging. A landmark survives when the distinct contexts that found it make
    up at least ``min_support`` of the contexts whose keep window covers it.
    """
    if not len(times_s):
        return np.array([], dtype=float)
    order = np.argsort(times_s, kind="stable")
    xs = np.asarray(times_s, dtype=float)[order]
    owners = np.asarray(context)[order]
    keep, found = [xs[0]], [{owners[0]}]
    for x, owner in zip(xs[1:], owners[1:]):
        if x - keep[-1] > tol:
            keep.append(x)
            found.append({owner})
        else:
            keep[-1] = 0.5 * (keep[-1] + x)
            found[-1].add(owner)
    keep = np.asarray(keep, dtype=float)
    ends = np.sort(np.asarray(window_ends_s, dtype=float))
    covering = np.searchsorted(ends, keep + keep_s, side="right") - np.searchsorted(
        ends, keep, side="right"
    )
    support = np.array([len(f) for f in found]) / np.maximum(covering, 1)
    return keep[support >= min_support]


def segment(pcg: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Springer HSMM S1/S2 onsets of a PCG.

    The signal is resampled to 200 Hz once, then decoded in 60 s windows every
    5 s (a final remainder of at least half a step gets its own window); each
    window's onsets are offset to recording time and merged across the windows
    that found them. A recording shorter than 60 s has no window.

    Parameters
    ----------
    pcg : np.ndarray
        1-D phonocardiogram.
    fs : float
        Sampling rate of ``pcg`` in Hz.

    Returns
    -------
    s1_onsets_s, s2_onsets_s : np.ndarray
        Sorted onset times in seconds from the start of ``pcg``.
    """
    signal = _resample(np.asarray(pcg, dtype=float).reshape(-1), fs, TARGET_FS)
    n = len(signal)
    window_n = round(WINDOW_S * TARGET_FS)
    step_n = round(STEP_S * TARGET_FS)
    ends = list(range(window_n, n + 1, step_n))
    if ends and n - ends[-1] >= step_n / 2.0:
        ends.append(n)

    times: tuple[list, list] = ([], [])
    owners: tuple[list, list] = ([], [])
    decoded_ends = []
    for k, end in enumerate(ends):
        start = max(0, end - window_n)
        t1 = end / TARGET_FS
        t0 = max(0.0, t1 - (end - start) / TARGET_FS)
        try:
            onsets = _decode(signal[start:end])
        except (ValueError, FloatingPointError):
            continue
        decoded_ends.append(t1)
        for kind, o in enumerate(onsets):
            times[kind].append(t0 + o)
            owners[kind].append(np.full(len(o), k))

    if not decoded_ends:
        return np.empty(0), np.empty(0)
    s1, s2 = (
        _merge_landmarks(
            np.concatenate(times[kind]),
            np.concatenate(owners[kind]),
            decoded_ends,
            window_n / TARGET_FS,
        )
        for kind in (0, 1)
    )
    return s1, s2


if __name__ == "__main__":
    fs, duration_s = 200.0, 60.0
    time_s = np.arange(int(fs * duration_s)) / fs
    pcg = np.zeros_like(time_s)
    for beat_s in np.arange(0.5, duration_s - 0.5, 1.0):
        for offset_s, amplitude, width_s, freq_hz in (
            (0.00, 1.00, 0.035, 42.0),
            (0.32, 0.65, 0.030, 55.0),
        ):
            center_s = beat_s + offset_s
            pcg += (
                amplitude
                * np.exp(-0.5 * ((time_s - center_s) / width_s) ** 2)
                * np.sin(2.0 * np.pi * freq_hz * (time_s - center_s))
            )
    s1, s2 = segment(pcg, fs)
    print(len(s1), len(s2), np.median(np.diff(s1)))
    assert abs(len(s1) - 60) <= 2 and abs(len(s2) - 60) <= 2
    assert abs(np.median(np.diff(s1)) - 1.0) < 0.02
    assert np.all(np.diff(s1) > 0) and np.all(np.diff(s2) > 0)
    print("ok")
