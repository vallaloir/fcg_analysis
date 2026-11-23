"""Validation calibration and post-training export of timestamp postprocessing."""
from collections import defaultdict, deque
import json
import numpy as np
import pandas as pd
import torch
from soter_experiments.postprocessing import find_event_peaks, postprocessing_config, scores_to_events
from soter_experiments.inference import validation_clips
from src.event_evaluation import match_events, evaluate_timestamps


def assert_disjoint(calibration, evaluation):
    for a in calibration:
        for b in evaluation:
            if a['participant'] == b['participant'] and max(a['bounds'][0], b['bounds'][0]) < min(a['bounds'][1], b['bounds'][1]):
                raise ValueError('Calibration and evaluation intervals overlap')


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

def sound_candidates(time_s, scores, fs, threshold, separation, smoothing_ms=0.):
    """Label-free candidate detection; scores and time samples are the only inputs."""
    if scores.shape[1] != 2:
        raise ValueError('Two-stage classification requires exactly two event channels')
    times, confidence = find_event_peaks(time_s, scores.max(axis=1, keepdims=True), fs,
                                     threshold, separation, smoothing_ms)[0]
    indices = np.searchsorted(time_s, times)
    # Classification uses channel values at the detected candidate, not a ground-truth neighborhood.
    margin = scores[indices, 0]-scores[indices, 1]
    return pd.DataFrame(dict(time_s=times, score=confidence, margin=margin))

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
def finalize_training(out, args, metadata, records, manifest, backbone, head):
    """Calibrate postprocessing for the best head, bind it, and export held-out clip metrics."""
    state = torch.load(out/'best_head.pt', map_location='cpu', weights_only=True)
    mode = args.postprocessing_mode
    policy = None
    if mode == 'independent':
        threshold = .5 if args.postprocessing_threshold is None else args.postprocessing_threshold
        policy = postprocessing_config(state, mode, dict(class_thresholds=dict.fromkeys(metadata['events'], threshold),
                                separation=args.postprocessing_separation_ms/1000, smoothing_ms=0.),
                                calibration=dict(source='explicit independent thresholds; not calibrated'))
    elif mode == 'sound_then_margin':
        starts = args.postprocessing_calibration_starts+args.postprocessing_evaluation_starts
        previous_threads = torch.get_num_threads()
        try:
            if str(args.device) == 'cpu':
                torch.set_num_threads(args.postprocessing_cpu_threads)
            clips = validation_clips(backbone, head, metadata, records, manifest, starts,
                                     args.postprocessing_segment_seconds, args.device, args.postprocessing_batch_size)
        finally:
            torch.set_num_threads(previous_threads)
        calibration = [c for c in clips if c['offset'] in args.postprocessing_calibration_starts]
        evaluation = [c for c in clips if c['offset'] in args.postprocessing_evaluation_starts]
        assert_disjoint(calibration, evaluation)
        if args.postprocessing_margin_cutoff is None:
            parameters, search, fit = calibrate_postprocessing(calibration,
                tolerance=args.postprocessing_tolerance_ms/1000, separation=args.postprocessing_separation_ms/1000,
                threshold_grid=None if args.postprocessing_threshold is None else [args.postprocessing_threshold])
            search.to_csv(out/'decoder_calibration_search.csv', index=False)
        else:
            parameters = dict(sound_threshold=.5 if args.postprocessing_threshold is None else args.postprocessing_threshold,
                              margin_cutoff=args.postprocessing_margin_cutoff,
                              separation=args.postprocessing_separation_ms/1000, smoothing_ms=0.)
            fit = dict(source='explicit manual postprocessing settings')
        fit.update(calibration_starts=args.postprocessing_calibration_starts,
                   evaluation_starts=args.postprocessing_evaluation_starts,
                   segment_seconds=args.postprocessing_segment_seconds,
                   participants=[r['id'] for r in records if r['split'] == 'val'],
                   matching_tolerance_seconds=args.postprocessing_tolerance_ms/1000,
                   scope='temporal validation clips; not independent test performance')
        policy = postprocessing_config(state, mode, parameters, calibration=fit)
        metric_rows, predicted_rows, error_rows = [], [], []
        for clip in evaluation:
            predicted = scores_to_events(clip['time_s'], clip['scores'][0], clip['fs'], policy)
            predicted = predicted.loc[(predicted.time_s >= clip['bounds'][0]) & (predicted.time_s < clip['bounds'][1])]
            metrics, errors = evaluate_timestamps(predicted, clip['labels'], metadata['events'],
                                                  args.postprocessing_tolerance_ms/1000, clip['bounds'])
            for table, output in [(metrics, metric_rows), (predicted, predicted_rows), (errors, error_rows)]:
                output.append(table.assign(participant_id=clip['participant'], offset=clip['offset']))
        for tables, filename in [(metric_rows, 'decoder_evaluation.csv'),
                                 (predicted_rows, 'decoder_predictions.csv'), (error_rows, 'decoder_timing_errors.csv')]:
            if tables:
                pd.concat(tables, ignore_index=True).to_csv(out/filename, index=False)
    metadata['decoder'] = policy
    state['metadata'] = metadata
    torch.save(state, out/'best_head.pt')
    (out/'config.json').write_text(json.dumps(metadata, indent=2))
    if policy is not None:
        (out/'decoder.json').write_text(json.dumps(policy, indent=2))
        print(f'Saved checkpoint-bound {mode} postprocessing to {out / "decoder.json"}', flush=True)
    else:
        (out/'decoder.json').unlink(missing_ok=True)
