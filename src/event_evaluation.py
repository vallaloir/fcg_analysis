"""Model-independent timestamp matching and metrics; no inference or calibration."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.evaluation_config import EvaluationConfig


def evaluate_predictions(
    predicted: pd.DataFrame,
    labels: pd.DataFrame,
    config: EvaluationConfig,
) -> dict[str, pd.DataFrame]:
    """Evaluate predicted events against ground-truth annotations.

    Args:
        predicted: One row per detection. Required columns: participant_id
            (str, e.g. "sub009"), event (str), time_s (numeric seconds on the
            original recording time axis). Extra columns, such as score, are ignored.
        labels: Ground-truth events with the same required columns and time axis.
        config: Task, subject selection, intervals, and matching tolerance.

    Returns:
        A dictionary of DataFrames:
        - per_subject: participant_id, event, tp, fp, fn, precision, recall, f1.
        - pooled: event and the same counts/metrics pooled across subjects.
        - macro: event, precision, recall, f1 averaged across subjects.
        - timing_errors: event, prediction_s, annotation_s, error_ms, participant_id.
          Error is prediction minus annotation; positive means a late prediction.
        With config.include_mae, metric tables also contain mae_ms, calculated
        only from same-class matches within tolerance. No matches gives NaN.
        Pooled MAE weights every match equally; macro MAE averages defined
        subject MAEs equally. Misses and false positives do not enter MAE.
        Undefined metrics are NaN and omitted from the corresponding macro mean.

    Both tables require participant_id (subXXX), event, time_s. Prediction score
    and any model-specific columns are optional and ignored. All subjects in the
    configured split are evaluated, including those with no predictions.
    Callers must supply annotations and inference coverage for every configured
    subject/interval; missing predictions are counted as misses, never skipped.

    Model adapters convert outputs to recording timestamps before evaluation.
    See the README for future MOMENT/DETR adapter requirements.
    """
    participants = {f'sub{s:03d}' for s in config.subject_ids}
    for table in (predicted, labels):
        if not {'participant_id', 'event', 'time_s'} <= set(table.columns):
            raise ValueError('Expected participant_id, event, time_s columns')
        if not np.isfinite(table.time_s.to_numpy(float)).all():
            raise ValueError('Event timestamps must be finite')
        if not set(table.event) <= set(config.events):
            raise ValueError('Unknown event type for evaluation task')
        if not set(table.participant_id) <= participants:
            raise ValueError('Participant IDs must belong to the configured subjects; select subsets explicitly')
    rows, errors = [], []
    for subject in config.subject_ids:
        participant = f'sub{subject:03d}'
        p = predicted.loc[predicted.participant_id == participant]
        a = labels.loc[labels.participant_id == participant]
        for bounds in config.intervals if config.intervals is not None else (None,):
            metrics, timing = evaluate_timestamps(p, a, config.events,
                                                  config.tolerance_ms / 1000, bounds)
            rows.append(metrics.assign(participant_id=participant))
            errors.append(timing.assign(participant_id=participant))
    nonempty_errors = [table for table in errors if not table.empty]
    timing = (pd.concat(nonempty_errors, ignore_index=True) if nonempty_errors
              else pd.DataFrame(columns=['event', 'prediction_s', 'annotation_s', 'error_ms', 'participant_id']))
    summary = evaluation_summary(pd.concat(rows, ignore_index=True),
                                 timing if config.include_mae else None)
    return dict(**summary, timing_errors=timing)


def evaluate_recording(
    predicted: pd.DataFrame,
    labels: pd.DataFrame,
    config: EvaluationConfig,
) -> dict[str, pd.DataFrame]:
    """Evaluate one explicitly selected subject; return evaluate_predictions tables.

    Inputs require event and time_s columns. participant_id may be omitted;
    it is filled from config.subjects. Existing IDs must match the selection.
    """
    if len(config.subject_ids) != 1:
        raise ValueError('Recording evaluation requires exactly one configured subject')
    participant = f'sub{config.subject_ids[0]:03d}'
    tables = []
    for table in (predicted, labels):
        table = table.copy()
        if 'participant_id' not in table:
            table['participant_id'] = participant
        tables.append(table)
    return evaluate_predictions(*tables, config)


def evaluation_summary(
    metrics: pd.DataFrame,
    timing_errors: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Pool intervals before subject averages; optionally add matched-event MAE.

    timing_errors must contain the matched event, participant_id, and error_ms
    rows for these metrics. Pooled MAE is computed from individual errors,
    rather than averaging interval or subject MAEs. Empty groups remain NaN.
    """
    per_subject = summarize_metrics(metrics, ('participant_id', 'event'))
    pooled = summarize_metrics(per_subject, ('event',))
    columns = ['precision', 'recall', 'f1']
    if timing_errors is not None:
        errors = timing_errors.assign(mae_ms=timing_errors.error_ms.astype(float).abs())
        for table, by in [(per_subject, ['participant_id', 'event']), (pooled, ['event'])]:
            means = errors.groupby(by, as_index=False)['mae_ms'].mean()
            merged = table.merge(means, on=by, how='left', validate='one_to_one')
            table['mae_ms'] = merged.mae_ms.to_numpy()
        columns.append('mae_ms')
    return dict(per_subject=per_subject, pooled=pooled,
                macro=per_subject.groupby('event', as_index=False)[columns].mean())

def evaluate_timestamps(
    predicted: pd.DataFrame,
    labels: pd.DataFrame,
    events: Sequence[str],
    tolerance: float = .05,
    bounds: Sequence[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match one recording's event/time_s tables; return metrics and timing errors.

    tolerance is in seconds; bounds is an optional [begin, end) pair in recording
    seconds. Labels are never shifted. Use evaluate_recording for input validation.
    """
    predicted, labels = predicted.copy(), labels.copy()
    if bounds is not None:
        begin, end = bounds
        predicted = predicted.loc[(predicted.time_s >= begin) & (predicted.time_s < end)]
        labels = labels.loc[(labels.time_s >= begin) & (labels.time_s < end)]
    rows, errors = [], []
    for event in events:
        p = predicted.loc[predicted.event == event, 'time_s'].to_numpy(float)
        a = labels.loc[labels.event == event, 'time_s'].to_numpy(float)
        pairs = match_events(p, a, tolerance)
        tp, fp, fn = len(pairs), len(p)-len(pairs), len(a)-len(pairs)
        rows.append(dict(event=event, tp=tp, fp=fp, fn=fn))
        errors.extend(dict(event=event, prediction_s=p, annotation_s=a, error_ms=1000*(p-a)) for p, a in pairs)
    return summarize_metrics(pd.DataFrame(rows), ('event',)), pd.DataFrame(errors, columns=['event', 'prediction_s', 'annotation_s', 'error_ms'])

def match_events(predicted, actual, tolerance):
    """One-to-one matches: maximize count, then minimize total absolute timing error."""
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError('Tolerance must be finite and nonnegative')
    p, a = np.sort(np.asarray(predicted, dtype=float)), np.sort(np.asarray(actual, dtype=float))
    if not np.isfinite(p).all() or not np.isfinite(a).all():
        raise ValueError('Event timestamps must be finite')
    count = np.zeros((len(p)+1, len(a)+1), dtype=int)
    cost = np.zeros_like(count, dtype=float)
    action = np.zeros_like(count, dtype=np.uint8)
    for i in range(1, len(p)+1):
        for j in range(1, len(a)+1):
            options = [(count[i-1, j], cost[i-1, j], 1),
                       (count[i, j-1], cost[i, j-1], 2)]
            error = abs(p[i-1]-a[j-1])
            if error <= tolerance+1e-12:
                options.append((count[i-1, j-1]+1, cost[i-1, j-1]+error, 3))
            count[i, j], cost[i, j], action[i, j] = max(options, key=lambda o: (o[0], -o[1]))
    i, j, pairs = len(p), len(a), []
    while i and j:
        choice = action[i, j]
        if choice == 3:
            pairs.append((p[i-1], a[j-1]))
            i -= 1
            j -= 1
        elif choice == 1:
            i -= 1
        else:
            j -= 1
    return list(reversed(pairs))

def summarize_metrics(
    metrics: pd.DataFrame,
    by: Sequence[str] = ('run', 'event'),
) -> pd.DataFrame:
    """Sum tp/fp/fn by grouping columns and calculate precision, recall, and F1."""
    out = metrics.groupby(list(by), as_index=False)[['tp', 'fp', 'fn']].sum()
    out['precision'] = out.tp/(out.tp+out.fp).replace(0, np.nan)
    out['recall'] = out.tp/(out.tp+out.fn).replace(0, np.nan)
    out['f1'] = 2*out.tp/(2*out.tp+out.fp+out.fn).replace(0, np.nan)
    # No predictions but present annotations implies zero precision/F1.
    out.loc[(out.tp+out.fp == 0) & (out.fn > 0), 'precision'] = 0.
    return out
