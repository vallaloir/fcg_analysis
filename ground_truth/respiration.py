"""Breath onset detection from a raw respiration (piezo force) signal.

Ported from the alveos data_store live respiration features, with the 1 Hz
lowpass replaced by the Savitzky-Golay filter the FOSTER authors apply to ERB.
"""

from fractions import Fraction

import numpy as np
from scipy.signal import find_peaks, resample_poly

from ground_truth.springer import _merge_landmarks
from src.preprocessing import _sgfiltdec

RESP_FS = 100.0  # processing rate (Hz)
SG_ORDER = 21  # as the FOSTER authors, who use 21 for every subject
# FOSTER's per-subject frames (8-18 s) are tuned for FCG respiration extraction and
# shift ERB extrema by up to 0.4 s; 4 s keeps labels within ~0.01 s of the raw extrema.
SG_FRAME_S = 4.0
BREATH_MIN_S = 1.5  # shortest plausible breath-to-breath interval
PEAK_PROMINENCE = 0.25  # required prominence, as a fraction of the window IQR
WINDOW_S = 45  # alveos live_orchestrator.py: detection window and step
STEP_S = 5
# Filtering is global, so the same extremum has the same index in every window.
MERGE_TOL_S = 0.1
IQR_FLOOR = 0.5  # window IQR is floored at this fraction of the median window IQR
MIN_SUPPORT = 0.5  # share of the windows covering an extremum that must find it


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if np.isclose(fs_in, fs_out):
        return x.copy()
    ratio = Fraction(fs_out / fs_in).limit_denominator(10_000)
    return resample_poly(x, ratio.numerator, ratio.denominator)


def _process_signal(x: np.ndarray, fs: float) -> np.ndarray:
    """Savitzky-Golay filter at the native rate, resample to RESP_FS, remove the mean."""
    x = _sgfiltdec(x, fs, SG_ORDER, SG_FRAME_S)
    x = _resample(x, fs, RESP_FS)
    return x - np.nanmean(x)


def _iqr(x: np.ndarray) -> float:
    return float(np.subtract(*np.percentile(x, [75, 25])))


def _find_extrema(
    x: np.ndarray, fs: float, iqr: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (peak_idx, trough_idx), prominence scaled off ``iqr``."""
    if not np.isfinite(iqr) or iqr <= 0:
        # flat signal: no scale to set a threshold from, so no breaths
        return np.array([], dtype=int), np.array([], dtype=int)
    kwargs = {
        "distance": max(1, round(BREATH_MIN_S * fs)),
        "prominence": PEAK_PROMINENCE * iqr,
    }
    peaks, _ = find_peaks(x, **kwargs)
    troughs, _ = find_peaks(-x, **kwargs)
    return peaks, troughs


def _windowed_extrema(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(peak_s, trough_s): extrema found in at least MIN_SUPPORT of their windows."""
    win, step = round(WINDOW_S * fs), round(STEP_S * fs)
    starts = list(range(0, len(x) - win + 1, step))
    if not starts or starts[-1] != len(x) - win:
        starts.append(
            max(0, len(x) - win)
        )  # tail window; also the only one if x < 45 s
    segs = [x[start : start + win] for start in starts]
    iqrs = np.array([_iqr(seg) for seg in segs])
    # ponytail: this IQR floor is not in alveos. It guards breath-hold-dominated windows,
    # whose near-zero IQR lets filter ringing through. Ceiling: it can miss breaths
    # shallower than ~12% (PEAK_PROMINENCE * IQR_FLOOR) of the typical window IQR.
    floor = IQR_FLOOR * np.median(iqrs)
    times: tuple[list, list] = ([], [])
    owners: tuple[list, list] = ([], [])
    ends_s = []
    for k, (start, seg) in enumerate(zip(starts, segs)):
        ends_s.append((start + len(seg)) / fs)
        for kind, idx in enumerate(_find_extrema(seg, fs, max(iqrs[k], floor))):
            times[kind].append((start + idx) / fs)
            owners[kind].append(np.full(len(idx), k))
    peaks, troughs = (
        _merge_landmarks(
            np.concatenate(times[kind]),
            np.concatenate(owners[kind]),
            ends_s,
            WINDOW_S,
            tol=MERGE_TOL_S,
            min_support=MIN_SUPPORT,
        )
        for kind in (0, 1)
    )
    return peaks, troughs


def breaths(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Inspiration and expiration onsets of a raw respiration recording.

    Inspiration onset is a trough of the filtered signal; expiration onset is
    the first peak after it, provided it comes before the next trough.

    Parameters
    ----------
    x : np.ndarray
        Raw respiration signal.
    fs : float
        Sampling rate of ``x`` in Hz.

    Returns
    -------
    insp_onsets_s, exp_onsets_s : np.ndarray
        Onset times in seconds from the signal start, sorted and of equal
        length (paired by index). ``exp_onsets_s`` is NaN where no peak
        follows a trough before the next one.
    """
    # The signal is filtered once, as the FOSTER authors filter ERB, so there are
    # no window-edge artefacts. As in the alveos live detector, extrema are then
    # found in 45 s windows every 5 s (plus one ending at the signal end), so the
    # IQR-based prominence follows the local breath depth instead of a global IQR
    # inflated by breath-holds. Peaks and troughs are each kept when half the
    # windows covering them agree.
    signal = _process_signal(np.asarray(x, dtype=float), fs)
    peaks, troughs = _windowed_extrema(signal, RESP_FS)
    if not len(troughs):
        return np.array([]), np.array([])
    following = np.r_[troughs[1:], np.inf]
    first = np.searchsorted(peaks, troughs, side="right")
    has_peak = np.searchsorted(peaks, following, side="left") > first
    peak = np.r_[peaks, 0][first]  # pad so a missing peak indexes safely
    return troughs, np.where(has_peak, peak, np.nan)


if __name__ == "__main__":
    fs = 208.0
    t = np.arange(int(80 * fs)) / fs
    insp, exp = breaths(np.sin(2 * np.pi * 0.25 * t), fs)  # 15 bpm, troughs at 3 + 4k s
    assert abs(np.median(np.diff(insp)) - 4.0) < 0.05
    assert np.all(np.abs(insp - (3 + 4 * np.round((insp - 3) / 4))) < 0.1)
    ok = np.isfinite(exp)
    assert ok.sum() > 10 and np.allclose(exp[ok] - insp[ok], 2.0, atol=0.1)
    flat_insp, flat_exp = breaths(np.zeros(int(30 * fs)), fs)
    assert len(flat_insp) == 0 and len(flat_exp) == 0

    # 60 s deep breathing, 30 s breath-hold, 60 s shallow breathing (15 bpm throughout)
    def sine(seconds: float, amplitude: float) -> np.ndarray:
        return amplitude * np.sin(2 * np.pi * 0.25 * np.arange(int(seconds * fs)) / fs)

    insp, exp = breaths(np.r_[sine(60, 1), np.zeros(int(30 * fs)), sine(60, 0.2)], fs)
    # shallow breaths survive the deep ones' IQR
    assert abs(np.sum(insp > 90) - 15) <= 1, insp
    # nothing inside the hold
    assert not np.any((insp > 60) & (insp < 90)), insp
    assert not np.any((exp > 60) & (exp < 90)), exp
    print("ok")
