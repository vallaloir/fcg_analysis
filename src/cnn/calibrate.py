"""Calibrate a cached-feature CNN using validation recordings only."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.cnn.head import TemporalHead
from src.cnn.moment.cached_data import prepare_inference_subject as prepare_subject
from src.cnn.predict import score_record
from src.cnn.postprocessing import sound_candidates
from src.event_evaluation import match_events
from src.cnn.postprocessing import checkpoint_id, postprocessing_config


def calibrate_postprocessing(
    clips,
    tolerance=0.05,
    separation=0.15,
    smoothing_ms=0.0,
    threshold_grid=None,
    margin_grid=None,
):
    """Select a gate by mean-subject sound F1 and a margin by balanced class accuracy."""
    if not clips or len(clips[0]["events"]) != 2:
        raise ValueError("Calibration needs clips with two event types")
    events = clips[0]["events"]
    thresholds = np.asarray(
        threshold_grid
        if threshold_grid is not None
        else np.round(np.arange(0.2, 0.91, 0.05), 2)
    )
    margins = np.asarray(
        margin_grid if margin_grid is not None else np.linspace(-1, 1, 201)
    )
    if (
        not len(thresholds)
        or not np.isfinite(thresholds).all()
        or (thresholds < 0).any()
        or (thresholds > 1).any()
        or not len(margins)
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Invalid calibration grids")
    trials = []
    for threshold in thresholds:
        counts = defaultdict(lambda: np.zeros(3, dtype=int))
        for clip in clips:
            if clip["events"] != events or clip["scores"].shape[0] != 1:
                raise ValueError(
                    "Calibrate one checkpoint at a time with consistent event order"
                )
            candidates = staged_events(
                clip, clip["scores"][0], threshold, 0.0, separation, smoothing_ms
            )
            counts[clip["participant"]] += _counts(
                candidates.time_s.to_numpy(), _truth(clip).time_s.to_numpy(), tolerance
            )[:3]
        scores = [_f1(*v) for v in counts.values()]
        if np.isfinite(scores).any():
            trials.append(
                dict(
                    threshold=float(threshold),
                    mean_subject_sound_f1=float(np.nanmean(scores)),
                )
            )
    if not trials:
        raise ValueError("No sound-event support in calibration clips")
    gate = max(
        trials, key=lambda r: (r["mean_subject_sound_f1"], -abs(r["threshold"] - 0.5))
    )["threshold"]
    paired = []
    for clip in clips:
        candidates = staged_events(
            clip, clip["scores"][0], gate, 0.0, separation, smoothing_ms
        )
        truth = _truth(clip)
        pairs = match_events(
            candidates.time_s.to_numpy(), truth.time_s.to_numpy(), tolerance
        )
        paired.extend(_conditional_classes(candidates, truth, pairs))
    if not paired or set(r["true_event"] for r in paired) != set(events):
        raise ValueError(
            "Margin calibration needs matched candidates from both classes; add calibration clips"
        )
    paired = pd.DataFrame(paired)
    choices = []
    for cutoff in margins:
        predicted = np.where(paired.margin >= cutoff, events[0], events[1])
        accuracy = np.mean(
            [
                np.mean(predicted[paired.true_event == event] == event)
                for event in events
            ]
        )
        choices.append((float(accuracy), float(cutoff)))
    accuracy, cutoff = max(choices, key=lambda v: (v[0], -abs(v[1])))
    parameters = dict(
        sound_threshold=gate,
        margin_cutoff=cutoff,
        separation=separation,
        smoothing_ms=smoothing_ms,
    )
    report = dict(
        matched_candidates=len(paired),
        balanced_class_accuracy=accuracy,
        matching_tolerance_seconds=tolerance,
    )
    return parameters, pd.DataFrame(trials), report


def _truth(clip):
    begin, end = clip["bounds"]
    labels = clip["labels"]
    return labels.loc[
        labels.event.isin(clip["events"])
        & (labels.time_s >= begin)
        & (labels.time_s < end),
        ["time_s", "event"],
    ].sort_values("time_s", kind="stable")


def staged_events(clip, scores, gate, margin_cutoff, separation, smoothing_ms):
    candidates = sound_candidates(
        clip["time_s"], scores, clip["fs"], gate, separation, smoothing_ms
    )
    begin, end = clip["bounds"]
    candidates = candidates.loc[
        (candidates.time_s >= begin) & (candidates.time_s < end)
    ].copy()
    candidates["event"] = np.where(
        candidates.margin >= margin_cutoff, clip["events"][0], clip["events"][1]
    )
    return candidates[["time_s", "event", "score", "margin"]]


def _counts(predicted, actual, tolerance):
    pairs = match_events(predicted, actual, tolerance)
    return len(pairs), len(predicted) - len(pairs), len(actual) - len(pairs), pairs


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan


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
        rows.append(
            dict(
                prediction_s=p,
                annotation_s=a,
                error_ms=1000 * (p - a),
                true_event=annotation.event,
                predicted_event=prediction.event,
                margin=prediction.margin,
                correct=prediction.event == annotation.event,
            )
        )
    return rows


def calibration_bounds(intervals, begin, end):
    """Convert nonoverlapping relative clips to covered absolute [begin, end) bounds."""
    if intervals is None:
        return [(begin, end)]
    bounds = sorted((begin + start, begin + stop) for start, stop in intervals)
    previous_end = begin
    for start, stop in bounds:
        if (
            not np.isfinite([start, stop]).all()
            or stop <= start
            or start < previous_end
            or stop > end
        ):
            raise ValueError(
                "Calibration intervals must be finite, nonempty, disjoint, and within each recording"
            )
        previous_end = stop
    if not bounds:
        raise ValueError("Specify at least one calibration interval")
    return bounds


def main(args):
    if (
        args.batch_size < 1
        or not np.isfinite(args.tolerance_ms)
        or args.tolerance_ms < 0
    ):
        raise ValueError("Batch size must be positive and tolerance finite/nonnegative")
    run = Path(args.run).resolve()
    state = torch.load(run / "best_head.pt", map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    if (
        metadata.get("backbone") not in ("soter_cached", "moment_cached")
        or len(metadata["events"]) != 2
    ):
        raise ValueError("Expected a cached two-event CNN checkpoint")
    manifest = pd.read_csv(run / "manifest.csv")
    rows = manifest.loc[manifest.split == "val"]
    if rows.empty or rows.participant_id.duplicated().any():
        raise ValueError("Expected unique saved validation subjects")
    out = Path(args.out) if args.out else run / "calibration"
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    execution = SimpleNamespace(**metadata)
    prepare = prepare_subject
    if metadata.get("backbone") == "soter_cached":
        from src.cnn.soter.cached_data import prepare_inference_subject

        prepare = prepare_inference_subject
    if args.feature_cache_dir is not None:
        execution.feature_cache_dir = args.feature_cache_dir
    if args.feature_index is not None:
        execution.feature_index = args.feature_index
    torch.set_num_threads(1)
    device = torch.device(args.device)
    head = TemporalHead(
        metadata["feature_dim"], len(metadata["events"]), metadata["width"]
    ).to(device)
    head.load_state_dict(state["head_state_dict"])
    head.eval()
    out.mkdir(parents=True)
    clips = []
    coverage = []
    for row in rows.itertuples(index=False):
        print(f"Calibration scoring: {row.participant_id}", flush=True)
        record = prepare(row, execution)
        if record["feature_dim"] != metadata["feature_dim"]:
            raise ValueError("Cache feature dimension differs from checkpoint")
        begin = record["t0"] + record["starts"][0] / metadata["fs"]
        covered_end = (
            record["t0"] + (record["starts"][-1] + metadata["window"]) / metadata["fs"]
        )
        recording_end = record["t0"] + record["n_samples"] / metadata["fs"]
        labels = pd.read_csv(row.label_csv)
        labels["event"] = labels.event.astype(str).str.strip()
        labels["time_s"] = pd.to_numeric(labels.time_s, errors="raise")
        if not np.isfinite(labels.time_s).all():
            raise ValueError("Nonfinite annotations")
        print(
            f"  complete coverage: {begin:g}–{covered_end:g} s; "
            f"uncovered tail: {recording_end - covered_end:.3f} s",
            flush=True,
        )
        for index, bounds in enumerate(
            calibration_bounds(args.interval, record["t0"], covered_end)
        ):
            scored = score_record(
                record, head, metadata, device, args.batch_size, bounds
            )
            path = out / f"{row.participant_id}_clip{index:03d}_scores.npz"
            np.savez_compressed(
                path,
                **scored,
                events=np.array(metadata["events"]),
                checkpoint_id=np.array(checkpoint_id(state)),
            )
            clips.append(
                dict(
                    scored,
                    scores=scored["scores"][None],
                    labels=labels,
                    events=metadata["events"],
                    participant=row.participant_id,
                )
            )
            coverage.append(
                dict(
                    participant_id=row.participant_id,
                    begin=bounds[0],
                    end=bounds[1],
                    recording_end=recording_end,
                    uncovered_tail_seconds=recording_end - covered_end,
                    complete_windows=len(record["valid"]),
                    excluded_tail_windows=record["excluded_tail_windows"],
                    scores_file=str(path.resolve()),
                    label_csv=str(row.label_csv),
                )
            )
    print("Fitting shared sound threshold and class margin", flush=True)
    parameters, search, fit = calibrate_postprocessing(
        clips, tolerance=args.tolerance_ms / 1000, separation=0.15, smoothing_ms=0.0
    )
    fit.update(
        source="complete validation-window coverage"
        if args.interval is None
        else "validation intervals",
        recordings=coverage,
        window_policy="complete windows only; no padded or shifted windows",
        threshold_grid=np.round(np.arange(0.2, 0.91, 0.05), 2).tolist(),
        margin_grid=np.linspace(-1, 1, 201).tolist(),
        scope="Validation fitting data; not independent evaluation performance",
    )
    policy = postprocessing_config(state, "sound_then_margin", parameters, fit)
    search.to_csv(out / "threshold_search.csv", index=False)
    (out / "postprocessing.json").write_text(json.dumps(policy, indent=2) + "\n")
    (out / "report.json").write_text(
        json.dumps(
            dict(
                run=str(run),
                checkpoint_epoch=state["epoch"],
                checkpoint_id=checkpoint_id(state),
                backbone=metadata["backbone"],
                split="val",
                recordings=coverage,
                parameters=parameters,
                intervals=args.interval,
                tolerance_ms=args.tolerance_ms,
                feature_cache_dir=str(Path(execution.feature_cache_dir).resolve()),
                window_policy=fit["window_policy"],
                rule="gate: mean-subject sound F1; margin: balanced accuracy on matched candidates",
                scope=fit["scope"],
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out / 'postprocessing.json'}: {parameters}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--feature-cache-dir", help="Override saved cache location")
    p.add_argument("--feature-index", help="Override saved SOTER index location")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--tolerance-ms", type=float, default=50.0)
    p.add_argument(
        "--interval",
        type=float,
        nargs=2,
        action="append",
        metavar=("START", "END"),
        help="Disjoint clips relative to recording start; default: all complete-window coverage",
    )
    p.add_argument("--out", help="New output directory; default RUN/calibration")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
