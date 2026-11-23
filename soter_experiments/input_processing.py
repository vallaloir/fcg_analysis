"""Input normalization and subject polarity for SOTER windows."""
import numpy as np

def normalize_windows(x, metadata):
    """Normalize [..., time, channels] inputs using the checkpoint's policy.

    Older checkpoints without a policy use their saved training-set MinMax
    statistics. Standardization uses only each window's input samples.
    """
    x = np.asarray(x, dtype=np.float32)
    method = metadata.get('normalization', 'global_minmax')
    epsilon = metadata.get('normalization_epsilon', 1e-8)
    if method == 'window_standardization':
        mean = x.mean(axis=-2, keepdims=True)
        scale = np.maximum(x.std(axis=-2, keepdims=True), epsilon)
        return ((x-mean)/scale).astype(np.float32)
    if method == 'global_minmax':
        if metadata.get('minimum') is None or metadata.get('scale') is None:
            raise ValueError('global_minmax requires saved training minimum and scale')
        lo = np.asarray(metadata['minimum'], dtype=np.float32)
        scale = np.asarray(metadata['scale'], dtype=np.float32)
        # Do not clip held-out values outside the training range.
        return ((x-lo)/scale).astype(np.float32)
    raise ValueError(f'Unknown normalization: {method}')


def correct_polarity(signal, participant, flipped_subjects=()):
    """Reverse configured subjects' component sign before input normalization.

    Applies only to signal values; event labels and timestamps are unchanged.
    """
    subject = int(str(participant).removeprefix('sub'))
    return -signal if subject in (flipped_subjects or ()) else signal
