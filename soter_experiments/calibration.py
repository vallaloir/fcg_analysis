"""Fit cardiac sound thresholds and class margins from validation scores."""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from soter_experiments.postprocessing import sound_candidates
from src.event_evaluation import match_events


def calibrate_postprocessing(clips, tolerance=.05, separation=.15, smoothing_ms=0.,
                      threshold_grid=None, margin_grid=None):
    """Select a gate by mean-subject sound F1 and a margin by balanced class accuracy."""
    if not clips or len(clips[0]['events']) != 2:
        raise ValueError('Calibration needs clips with two event types')
    events = clips[0]['events']
    thresholds = np.asarray(threshold_grid if threshold_grid is not None else np.round(np.arange(.2, .91, .05), 2))
    margins = np.asarray(margin_grid if margin_grid is not None else np.linspace(-1, 1, 201))
    if (not len(thresholds) or not np.isfinite(thresholds).all() or (thresholds < 0).any()
            or (thresholds > 1).any() or not len(margins) or not np.isfinite(margins).all()):
        raise ValueError('Invalid calibration grids')
    trials = []
    for threshold in thresholds:
        counts = defaultdict(lambda: np.zeros(3, dtype=int))
        for clip in clips:
            if clip['events'] != events or clip['scores'].shape[0] != 1:
                raise ValueError('Calibrate one checkpoint at a time with consistent event order')
            candidates = staged_events(clip, clip['scores'][0], threshold, 0., separation, smoothing_ms)
            counts[clip['participant']] += _counts(candidates.time_s.to_numpy(), _truth(clip).time_s.to_numpy(), tolerance)[:3]
        scores = [_f1(*v) for v in counts.values()]
        if np.isfinite(scores).any():
            trials.append(dict(threshold=float(threshold), mean_subject_sound_f1=float(np.nanmean(scores))))
    if not trials:
        raise ValueError('No sound-event support in calibration clips')
    gate = max(trials, key=lambda r: (r['mean_subject_sound_f1'], -abs(r['threshold']-.5)))['threshold']
    paired = []
    for clip in clips:
        candidates = staged_events(clip, clip['scores'][0], gate, 0., separation, smoothing_ms)
        truth = _truth(clip)
        pairs = match_events(candidates.time_s.to_numpy(), truth.time_s.to_numpy(), tolerance)
        paired.extend(_conditional_classes(candidates, truth, pairs))
    if not paired or set(r['true_event'] for r in paired) != set(events):
        raise ValueError('Margin calibration needs matched candidates from both classes; add calibration clips')
    paired = pd.DataFrame(paired)
    choices = []
    for cutoff in margins:
        predicted = np.where(paired.margin >= cutoff, events[0], events[1])
        accuracy = np.mean([np.mean(predicted[paired.true_event == event] == event) for event in events])
        choices.append((float(accuracy), float(cutoff)))
    accuracy, cutoff = max(choices, key=lambda v: (v[0], -abs(v[1])))
    parameters = dict(sound_threshold=gate, margin_cutoff=cutoff,
                      separation=separation, smoothing_ms=smoothing_ms)
    report = dict(matched_candidates=len(paired), balanced_class_accuracy=accuracy,
                  matching_tolerance_seconds=tolerance)
    return parameters, pd.DataFrame(trials), report

def _truth(clip):
    begin, end = clip['bounds']
    labels = clip['labels']
    return labels.loc[labels.event.isin(clip['events']) & (labels.time_s >= begin)
                      & (labels.time_s < end), ['time_s', 'event']].sort_values('time_s', kind='stable')

def staged_events(clip, scores, gate, margin_cutoff, separation, smoothing_ms):
    candidates = sound_candidates(clip['time_s'], scores, clip['fs'], gate, separation, smoothing_ms)
    begin, end = clip['bounds']
    candidates = candidates.loc[(candidates.time_s >= begin) & (candidates.time_s < end)].copy()
    candidates['event'] = np.where(candidates.margin >= margin_cutoff, clip['events'][0], clip['events'][1])
    return candidates[['time_s', 'event', 'score', 'margin']]

def _counts(predicted, actual, tolerance):
    pairs = match_events(predicted, actual, tolerance)
    return len(pairs), len(predicted)-len(pairs), len(actual)-len(pairs), pairs

def _f1(tp, fp, fn):
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan

def _conditional_classes(predicted, truth, pairs):
    # Recover rows without reusing a prediction or annotation; duplicates use stable row order.
    pred_at, true_at = defaultdict(deque), defaultdict(deque)
    for row in predicted.itertuples():
        pred_at[float(row.time_s)].append(row)
    for row in truth.itertuples():
        true_at[float(row.time_s)].append(row)
    rows = []
    for p, a in pairs:
        prediction, annotation = pred_at[p].popleft(), true_at[a].popleft()
        rows.append(dict(prediction_s=p, annotation_s=a, error_ms=1000*(p-a),
                         true_event=annotation.event, predicted_event=prediction.event,
                         margin=prediction.margin, correct=prediction.event == annotation.event))
    return rows
