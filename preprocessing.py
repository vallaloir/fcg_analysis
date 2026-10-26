"""File containing the preprocessing as close as possible to MATLAB code
provided by FOSTER authors."""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, oaconvolve


def preprocess_subject(subject: int, params_filename: str, data_dir: str) -> None:
    # Validate subject exists
    sg_params = pd.read_excel(params_filename)
    try:
        subject_row = np.where(sg_params["#ID sub"].values == subject)[0][0]
    except IndexError:
        raise AttributeError(f"The subject {subject} cannot be found.")

    # Extract parameters for Savitzki-Golay filter
    sg_order = sg_params.at[subject_row, "SG ord"]
    sg_frame_length = sg_params.at[subject_row, "SG fram"]

    # Read subject data and preprocess it
    data = pd.read_csv(f"{data_dir}/sub{subject:03}.csv")
    s_freq = round(1.0 / (data.loc[1, "Time"] - data.loc[0, "Time"]))
    lf_pzt, hf_pzt, dhf_pzt, hs_pzt, frg_pzt = extract_FCG_components(
        data.PZT, s_freq, sg_order, sg_frame_length
    )
    lf_pvdf, hf_pvdf, dhf_pvdf, hs_pvdf, frg_pvdf = extract_FCG_components(
        data.PVDF, s_freq, sg_order, sg_frame_length
    )

    # For plotting if wanted
    # for signal, name in [
    #     (lf_pzt, "LF_PZT"),
    #     (hf_pzt, "HF_PZT"),
    #     (dhf_pzt, "dHF_PZT"),
    #     (hs_pzt, "HS_PZT"),
    #     (frg_pzt, "FRG_PZT"),
    #     (lf_pvdf, "LF_PVDF"),
    #     (hf_pvdf, "HF_PVDF"),
    #     (dhf_pvdf, "dHF_PVDF"),
    #     (hs_pvdf, "HS_PVDF"),
    #     (frg_pvdf, "FRG_PVDF"),
    # ]:
    #     sns.lineplot(data.iloc[:100000], x="Time", y=signal[:100000])
    #     plt.savefig(f"figures/{name}.png")
    #     plt.close()

    return (
        lf_pzt,
        hf_pzt,
        dhf_pzt,
        hs_pzt,
        frg_pzt,
        lf_pvdf,
        hf_pvdf,
        dhf_pvdf,
        hs_pvdf,
        frg_pvdf,
    )


# AUXILIARY FUNCTIONS
def extract_FCG_components(
    data: pd.Series, s_freq: float, SG_order: int, SG_frame_length: int
) -> tuple[np.array, np.array, np.array, np.array]:
    """Extracts the FCG components of the signal. It is the Python equivalent of the FOSTER MATLAB function:
    FCG_components = FCG_components_extraction(FCGraw,fs,SG_ord,SG_flen)

    Parameters
    ----------
    TODO

    Returns
    -------
    """
    # Remove power line interferences and its harmonics
    fcg = _filter_50hz_harmonics(data, s_freq)

    # Savitzky-Golay filter to extract respiratory signal (Force Respirogram, FRG)
    frg = _sgfiltdec(fcg, s_freq, SG_order, SG_frame_length)

    # Subtraction of FRG from the raw signal to extract the cardiac FCG signal
    pc = fcg - frg

    # Extraction of cardiac components via band-pass filters
    b_lf, a_lf = butter(2, [0.5, 6], btype="bandpass", fs=s_freq)
    b_hf, a_hf = butter(2, [7, 30], btype="bandpass", fs=s_freq)
    b_s, a_s = butter(2, [30, 200], btype="bandpass", fs=s_freq)

    LF_FCG = filtfilt(b_lf, a_lf, pc)
    HF_FCG = filtfilt(b_hf, a_hf, pc)
    dHF_FCG = np.r_[0, np.diff(HF_FCG)]
    HS_FCG = filtfilt(b_s, a_s, pc)

    return LF_FCG, HF_FCG, dHF_FCG, HS_FCG, frg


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
