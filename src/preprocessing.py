"""File containing the preprocessing as close as possible to MATLAB code
provided by FOSTER authors. It also contains the implementations for windowing
and resampling the signal or formatting the labels as required."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, oaconvolve, resample_poly
from tensordict import TensorDict
from torch import tensor
from torch.nn.functional import pad

from src.enums import Device, Task


def preprocess_subject(
    subject: int,
    params_filename: str,
    data_dir: str,
    resampling_freq: int,
    device: Device,
    task: Task,
) -> np.array:
    """Preprocess subject data as closely as possible to MATLAB with necessary
    adaptations to output the single, relevant signal with correct resampling.

    PARAMS
    ------
    subject : int
        Subject ID number for which signal should be extracted
    params_filename : str
        File path to Excel with Savitzky-Golay filter parameters
    data_dir : str
        Directory where data is stored
    resampling_freq : int
        Output frequency desired to which the signal should be resampled
    device : Device
        Device from which the signal should be extracted (PZT or PVDF)
    task : Task
        Task (cardiac or respiratory) for which the signal should be extracted

    RETURN
    ------
    Resampled array for heart sounds (HS) or respiratory (FRG) signal
    according to task from piezoelectric (PZT) or PVDF according to device
    """
    # Validate subject exists
    sg_params = pd.read_excel(params_filename)
    try:
        subject_row = np.where(sg_params["#ID sub"].values == subject)[0][0]
    except IndexError:
        raise AttributeError(f"The subject {subject} cannot be found.")

    # Extract parameters for Savitzki-Golay filter
    sg_order = sg_params.at[subject_row, "SG ord"]
    sg_frame_length = sg_params.at[subject_row, "SG fram"]

    # Read subject data and preprocess the required signal only
    data = pd.read_csv(f"{data_dir}/sub{subject:03}.csv")
    s_freq = round(1.0 / (data.loc[1, "Time"] - data.loc[0, "Time"]))
    signal = extract_FCG_components(
        data[device.value], s_freq, sg_order, sg_frame_length, task
    )

    # Resample to desired frequency
    resampled_signal = resample_poly(signal, resampling_freq, s_freq, axis=0)

    return resampled_signal


def make_windows_for(
    data: np.array, window_in_samples: int, stride_in_samples: int
) -> np.array:
    """Generates the necessary windows with the specified overlap from the
    provided data.

    PARAMS
    ------
    data : np.array
        Single type of data in a 1-D
    window_in_samples : int
        Number of samples in a window
    stride_in_samples : int
        Number of samples overlapping between windows

    RETURN
    ------
    Array of chronological windows with the required overlap
    """
    first_idx_of_window = np.arange(
        0, len(data), window_in_samples - stride_in_samples
    )[:, None]
    n_windows = first_idx_of_window.shape[0]
    window_idxs = np.minimum(
        np.array([np.arange(window_in_samples) for _ in range(n_windows)])
        + first_idx_of_window,
        len(data) - 1,
    )
    windows = np.take_along_axis(data.reshape(-1, 1), window_idxs, 0)
    return windows


def preprocess_labels(
    subject: int,
    labels_dir: str,
    task: Task,
    n_samples: int,
    s_freq: int,
    window_in_s: float,
    stride: float,
) -> tuple[list[np.array], list[np.array]]:
    """Extracts the window indices and the sample indices within the window
    for the required task and subject with a separate array per label type.

    PARAMS
    ------
    subject : int
        Subject ID number for which signal should be extracted
    labels_dir : str
        Directory where labels are stored
    task : Task
        Task for which the labels should be extracted
    n_samples : int
        Total number of samples in the resampled signal
    s_freq : int
        Resampling frequency
    window_in_s : float
        Number of seconds in a window
    stride : float
        Percentage that should overlap with previous window

    RETURN
    ------
    Two lists of arrays containing the window indices at which an event occurs
    and the indices within the window at which it occurs, respectively.
    Within each list the different events of the task are sorted according to
    the order of the list in the Task definition
    """
    all_label_data = pd.read_csv(f"{labels_dir}/sub{subject:03}.csv")
    window_size = window_in_s * s_freq
    first_idx_of_window = np.arange(
        0, n_samples, int(window_size - stride * window_size)
    )[None, :]
    all_window_idxs, all_event_idxs_from_window_start = [], []
    for label in task.value:
        label_data = all_label_data.loc[all_label_data.event == label, :]
        event_sample_idxs = np.array(label_data.time_s * s_freq)[:, None]
        event_idx_from_window_start = event_sample_idxs - first_idx_of_window
        event_idx_mask = np.where(
            (0 <= event_idx_from_window_start)
            & (event_idx_from_window_start < window_size)
        )
        event_idx_from_window_start = event_idx_from_window_start[
            *event_idx_mask
        ].astype(int)
        all_event_idxs_from_window_start.append(event_idx_from_window_start)
        all_window_idxs.append(event_idx_mask[1])
    return all_window_idxs, all_event_idxs_from_window_start


def preprocess_labels2(
    subject: int,
    labels_dir: str,
    task: Task,
    n_samples: int,
    s_freq: int,
    window_in_s: float,
    stride: float,
    fm_patch_size: int,
    get_no_event_tensordict: Callable[[], TensorDict],
) -> list[TensorDict]:
    """Preprocesses labels and returns a list with as many TensorDicts as
    windows. Each TensorDict contains a 'labels' tensor with the classes of
    the events occurring in that window or the no_event class if none occurs
    or less than the maximum. The 'times' tensor contains the time at which
    the event of that type occurs (i.e. labels and times are aligned).

    PARAMS
    ------
    subject : int
        Value of the subject ID without 0 padding
    labels_dir: str
        Path to the directory containing the groundtruth labels
    task: Task
        Task indicating what type of task it is
    n_samples: int
        Number of samples in the signal for the subject
    s_freq: int
        Sampling frequency in Hz
    window_in_s: float
        Number of seconds in a window
    stride: float
        Percentage of the window that should overlap with next
    fm_patch_size: int
        Patch size of the foundation model in samples
    get_no_event_tensordict: Callable[[], TensorDict]
        Function to generate a TensorDict containing no_event events,
        as many as expected possible at most in the window

    RETURN
    ------
    List of TensorDicts with the events that occurred in each window or
    no_event / None, respectively for labels and times. All have the same
    number of events between windows, the assumed maximum possible for the
    window length, and if less occurred, it is filled with no_event events.
    """
    all_label_data = pd.read_csv(f"{labels_dir}/sub{subject:03}.csv")
    window_size = window_in_s * s_freq
    first_idx_of_window = np.arange(
        0, n_samples, int(window_size - stride * window_size)
    )[None, :]
    label_data = all_label_data.loc[np.isin(all_label_data.event, task.value), :]
    event_sample_idxs = np.array(label_data.time_s * s_freq)[:, None]
    event_idx_from_window_start = event_sample_idxs - first_idx_of_window
    event_idx_mask = np.where(
        (0 <= event_idx_from_window_start) & (event_idx_from_window_start < window_size)
    )
    event_idx_from_window_start = event_idx_from_window_start[*event_idx_mask].astype(
        int
    )
    window_idxs = event_idx_mask[1]
    windows_shape = first_idx_of_window.flatten().shape
    targets = [get_no_event_tensordict() for _ in range(windows_shape[0])]
    n_possible_events_in_window = targets[0]["labels"].shape[0]
    no_event_class = targets[0]["labels"][0]
    unique_window_idxs, indices = np.unique(window_idxs, return_index=True)
    events_in_windows = np.split(
        list(
            zip(
                label_data.event.map(task.value.index).values,
                event_idx_from_window_start,
            )
        ),
        indices[1:],  # First index is always 0 and np.split starts with [:first_idx]
    )
    for i, events_in_window in zip(unique_window_idxs, events_in_windows):
        targets[i] = TensorDict(
            {
                "labels": pad(
                    tensor(events_in_window[:, 0].flatten()),
                    [0, n_possible_events_in_window - events_in_window.shape[0]],
                    value=no_event_class,
                ),
                "times": pad(
                    tensor(
                        (events_in_window[:, 1].flatten() // fm_patch_size)
                        / ((window_size - 1) // fm_patch_size)
                    ),
                    [0, n_possible_events_in_window - events_in_window.shape[0]],
                    value=None,
                ).float(),
            }
        )
    return targets


# AUXILIARY FUNCTIONS
def extract_FCG_components(
    data: pd.Series, s_freq: float, SG_order: int, SG_frame_length: int, task: Task
) -> np.array:
    """Extracts the FCG components of the signal. It is the Python equivalent
    of the FOSTER MATLAB function:
    FCG_components = FCG_components_extraction(FCGraw,fs,SG_ord,SG_flen)
    Adapted to output a single signal for heart sounds or respiration
    according to task.

    PARAMS
    ------
    data : pd.Series
        Column with the data for the device to extract the signal
    s_freq : float
        Sampling frequency of the data
    SG_order : int
        Order for the Savitzky-Golay filter for the subject
    SG_frame_length : int
        Frame length for the Savitzky-Golay filter for the subject
    task : Task
        Whether the respiratory or the heart sounds should be extracted

    RETURNS
    -------
    Desired signal
    """
    # Remove power line interferences and its harmonics
    fcg = _filter_50hz_harmonics(data, s_freq)

    # Savitzky-Golay filter to extract respiratory signal (Force Respirogram, FRG)
    frg = _sgfiltdec(fcg, s_freq, SG_order, SG_frame_length)

    if task == Task.Respiratory:
        return frg

    # Subtraction of FRG from the raw signal to extract the cardiac FCG signal
    pc = fcg - frg

    # Extraction of cardiac components via band-pass filters
    b_s, a_s = butter(2, [30, 200], btype="bandpass", fs=s_freq)
    HS_FCG = filtfilt(b_s, a_s, pc)

    return HS_FCG


## ChatGPT conversion
def _sgfiltdec(s, t, order, frame_length_in_seconds) -> np.array:
    """TODO"""
    s = np.asarray(s)
    t = np.asarray(t)

    if t.size > 1:
        s_freq = 1.0 / (t[1] - t[0])
    else:
        s_freq = float(t)
        t = np.arange(len(s)) / s_freq

    # MATLAB:
    # framelength = floor(framelengthseconds*ceil(fs/10)/2)*2+1;
    framelength = np.floor(frame_length_in_seconds * np.ceil(s_freq / 10) / 2) * 2 + 1
    framelength = int(framelength)

    # MATLAB: s(1:10:end)
    s_dec = s[::10]
    t_dec = t[::10]

    # MATLAB sgolayfilt operates down the first dimension.
    filtered_signal_decimated = _s_golay_filter_matlab(s_dec, order, framelength)

    # Interpolate back to original time points
    if s.ndim == 1:
        filtered_signal = np.interp(t, t_dec, filtered_signal_decimated)

        # MATLAB's interp1 gives NaN outside the interpolation range,
        # then the code replaces NaNs with the last valid value.
        filtered_signal[t > t_dec[-1]] = filtered_signal_decimated[-1]

    else:
        filtered_signal = np.column_stack(
            [
                np.interp(t, t_dec, filtered_signal_decimated[:, i])
                for i in range(s_dec.shape[1])
            ]
        )

        filtered_signal[t > t_dec[-1], :] = filtered_signal_decimated[-1, :]

    return filtered_signal.T


def _s_golay_filter_matlab(x, order, frame_length) -> np.array:
    """
    Close numerical reproduction of MATLAB's sgolayfilt(x, order, frame_length).

    Assumes:
        - unweighted SG filter
        - filtering along axis 0
        - x is 1-D or 2-D (columns are independent signals)
    """
    x = np.asarray(x, dtype=np.float64)

    if x.ndim == 1:
        x2 = x[:, None]
        squeeze = True
    elif x.ndim == 2:
        x2 = x
        squeeze = False
    else:
        raise ValueError("x must be 1-D or 2-D")

    n = x2.shape[0]
    m = (frame_length - 1) // 2

    if frame_length % 2 != 1:
        raise ValueError("frame_length must be odd")

    if order >= frame_length:
        raise ValueError("order must be smaller than frame_length")

    if n < frame_length:
        raise ValueError(
            f"Signal length ({n}) must be >= frame_length ({frame_length})"
        )

    # MATLAB sgolay:
    #
    # H = [1 x x^2 ... x^order]
    #
    # with x = -m ... +m
    xgrid = np.arange(-m, m + 1, dtype=np.float64)

    H = np.vander(xgrid, N=order + 1, increasing=True)

    # MATLAB uses economy QR:
    #
    # H = Q R
    #
    # and B = Q Q'
    Q, R = np.linalg.qr(H, mode="reduced")

    # ------------------------------------------------------------
    # Central / steady-state portion
    # ------------------------------------------------------------

    # MATLAB:
    #
    # steady = conv(x, B(m+1,:), 'same')
    #
    # MATLAB's B(m+1,:) corresponds to Q[m] @ Q.T
    coeff = Q[m] @ Q.T

    # Convolution is along axis 0.
    #
    # scipy's convolution convention is equivalent to MATLAB conv
    # when using the same coefficient ordering. oaconvolve gives the same
    # "same" output as a direct convolution (to ~1e-14 of the signal range),
    # in under a second instead of minutes for the multi-thousand-tap kernels.
    y = oaconvolve(x2, coeff[:, None], mode="same", axes=0)

    # ------------------------------------------------------------
    # Beginning transient
    # ------------------------------------------------------------

    # MATLAB:
    #
    # ybeg = B(1:m,:) * x(1:frame_length)
    #
    # Instead of explicitly constructing B = Q @ Q.T, do:
    #
    # B[:m] @ x_window
    # = Q[:m] @ Q.T @ x_window

    x_begin = x2[:frame_length]

    tmp_begin = Q.T @ x_begin
    y_begin = Q[:m] @ tmp_begin

    y[:m] = y_begin

    # ------------------------------------------------------------
    # Ending transient
    # ------------------------------------------------------------

    # MATLAB:
    #
    # yend = B(frame_length-m+1:frame_length,:) ...
    #        * x(n-frame_length+1:n)

    x_end = x2[-frame_length:]

    tmp_end = Q.T @ x_end
    y_end = Q[-m:] @ tmp_end

    y[-m:] = y_end

    if squeeze:
        return y[:, 0]

    return y


## ChatGPT conversion of rmv50harmonics
def _filter_50hz_harmonics(
    signal: np.array,
    s_freq: int,
    max_freq: int = 300,
    bandwidth: int = 2,
    attenuation: int = -10,
) -> np.array:
    """
    Removes the 50-Hz harmonics of a signal. It is the Python equivalent of
    the FOSTER MATLAB function:
        sf = rmv50harmonics(s, fs, fmax, bwHz, AdB)

    Parameters
    ----------
    signal : np.array
        Signal for which 50-Hz harmonics should be removed
    s_freq : int
        Sampling frequency of the signal
    max_freq : int
        Maximum frequency to remove harmonics
    bandwitdh : int
        Bandwidth
    attenuation : int
        Attenuation in dB at which the bandwidth is specified

    Returns
    -------
    filtered_signal : np.array
        Filtered signal without the 50Hz frequency or its harmonics
    """

    freqs_to_remove = np.arange(50, max_freq + 1, 50)
    filtered_signal = np.asarray(signal, dtype=float).copy()

    for freq in freqs_to_remove:
        b, a = _iirnotch_matlab(freq, s_freq, bandwidth, attenuation)
        filtered_signal = filtfilt(b, a, filtered_signal)

    return filtered_signal


## ChatGPT conversion from iirnotch code from MATLAB (documented, fixed, and tested)
def _iirnotch_matlab(f, fs, bwHz, AdB) -> tuple[np.array, np.array]:
    """
    Obtains the coefficients for the required IIR filter. It reproduces
    MATLAB's code from FOSTER preprocessing in rmv50harmonics:
        [b, a] = iirnotch(f/(fs/2), bwHz/(fs/2), AdB)

    Parameters
    ----------
    f : float
        Notch frequency in Hz
    bwHz : float
        Bandwidth in Hz
    fs : float
        Sampling frequency in Hz
    AdB : float, optional
        Attenuation in dB at which the bandwidth is specified.
        MATLAB uses abs(AdB)

    Returns
    -------
    b, a : ndarray
        Numerator and denominator coefficients.
    """

    # Equivalent to MATLAB's notchpeakargchk()
    Ab = abs(AdB)

    # Normalize by Nyquist, exactly as in MATLAB call
    Wo = f / (fs / 2)
    BW = bwHz / (fs / 2)

    # Equivalent to secondorderNotch()
    BW = BW * np.pi
    Wo = Wo * np.pi

    Gb = 10 ** (-Ab / 20)
    beta = np.sqrt(1 - Gb**2) / Gb * np.tan(BW / 2)
    gain = 1 / (1 + beta)

    b = gain * np.array([1, -2 * np.cos(Wo), 1])
    a = np.array([1, -2 * gain * np.cos(Wo), 2 * gain - 1])

    return b, a


# For easier testing as script
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "subject",
        type=int,
        help="The number of the subject to be preprocessed without trailing 0s",
    )
    parser.add_argument(
        "params_filepath",
        type=str,
        help="Path to the file with the parameters, i.e. Info_SG_foster.xlsx",
    )
    parser.add_argument(
        "data_dir",
        type=str,
        help="Path to the data directory",
    )
    args = parser.parse_args()
    print(**args)

    preprocess_subject(args.subject, args.params_filepath, args.data_dir)
