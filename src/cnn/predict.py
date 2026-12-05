"""Predict timestamps from cached features and a frozen CNN policy."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.cnn.head import TemporalHead
from src.cnn.moment.cached_data import prepare_inference_subject
from src.cnn.cached_data import CachedWindows
from src.cnn.head import dense_logits
from src.cnn.postprocessing import merge_scores
from src.cnn.postprocessing import checkpoint_id, load_postprocessing, scores_to_events
from src.enums import Phase, Task
from src.evaluation_config import EvaluationConfig
from src.event_evaluation import evaluate_recording, evaluation_summary


def score_record(record, head, metadata, device, batch_size=2, bounds=None):
    """Use complete windows only; bounds must stay inside their actual coverage."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    fs, length = metadata["fs"], metadata["window"]
    starts = np.asarray(record["starts"], dtype=int)
    if not len(starts) or (np.diff(starts) <= 0).any():
        raise ValueError("Expected ordered complete window starts")
    if (starts + length > record["n_samples"]).any():
        raise ValueError("Padded windows cannot enter cached scoring")
    begin = record["t0"] + starts[0] / fs
    end = record["t0"] + (starts[-1] + length) / fs
    bounds = [begin, end] if bounds is None else list(bounds)
    if (
        not np.isfinite(bounds).all()
        or bounds[1] <= bounds[0]
        or bounds[0] < begin
        or bounds[1] > end
    ):
        raise ValueError("Requested interval exceeds complete-window coverage")
    a, b = (np.asarray(bounds) - record["t0"]) * fs
    selected = np.flatnonzero((starts < b + length) & (starts + length > a - length))
    probability = []
    head.eval()
    with torch.inference_mode():
        for i in range(0, len(selected), batch_size):
            ids = selected[i : i + batch_size]
            h = torch.stack([CachedWindows.feature(record, j) for j in ids]).to(device)
            if h.shape[1:] != (
                length // metadata.get("patch_size", 1),
                metadata["feature_dim"],
            ):
                raise ValueError("Cached feature shape differs from checkpoint")
            if not torch.isfinite(h).all():
                raise ValueError("Nonfinite cached features")
            probability.append(dense_logits(head, h, length).sigmoid().cpu().numpy())
    origin, merged = merge_scores(np.concatenate(probability), starts[selected])
    return dict(
        time_s=record["t0"] + (origin + np.arange(len(merged))) / fs,
        scores=merged,
        bounds=np.asarray(bounds),
        fs=fs,
    )


def main(args):
    if (
        args.batch_size < 1
        or not np.isfinite(args.tolerance_ms)
        or args.tolerance_ms < 0
        or not np.isfinite(args.start_seconds)
        or args.start_seconds < 0
        or (
            args.duration_seconds is not None
            and (not np.isfinite(args.duration_seconds) or args.duration_seconds <= 0)
        )
    ):
        raise ValueError("Invalid batch size, tolerance, or interval")
    run = Path(args.run).resolve()
    state = torch.load(run / "best_head.pt", map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    if metadata.get("backbone") not in ("moment_cached", "soter_cached"):
        raise ValueError("Expected a cached MOMENT cardiac CNN")
    policy = load_postprocessing(state, args.postprocessing_config)
    rows = pd.read_csv(run / "manifest.csv")
    if rows.participant_id.duplicated().any():
        raise ValueError("Saved manifest subjects must be unique")
    rows = rows.loc[rows.split == args.split]
    if args.subjects:
        requested = {f"sub{s:03d}" for s in args.subjects}
        if not requested <= set(rows.participant_id):
            raise ValueError("Subjects must belong to selected saved split")
        rows = rows.loc[rows.participant_id.isin(requested)]
    if rows.empty:
        raise ValueError("No subjects selected")
    out = Path(args.out) if args.out else run / "predictions"
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    execution = SimpleNamespace(**metadata)
    prepare = prepare_inference_subject
    if metadata["backbone"] == "soter_cached":
        from src.cnn.soter.cached_data import prepare_inference_subject as prepare
    if args.feature_cache_dir:
        execution.feature_cache_dir = args.feature_cache_dir
    if args.feature_index:
        execution.feature_index = args.feature_index
    torch.set_num_threads(1)
    device = torch.device(args.device)
    head = TemporalHead(
        metadata["feature_dim"], len(metadata["events"]), metadata["width"]
    ).to(device)
    head.load_state_dict(state["head_state_dict"])
    out.mkdir(parents=True)
    predictions, metrics, errors, coverage = [], [], [], []
    for row in rows.itertuples(index=False):
        print(f"Predicting {row.participant_id}", flush=True)
        record = prepare(row, execution)
        end_coverage = (
            record["t0"] + (record["starts"][-1] + metadata["window"]) / metadata["fs"]
        )
        begin = record["t0"] + args.start_seconds
        end = (
            end_coverage
            if args.duration_seconds is None
            else begin + args.duration_seconds
        )
        scored = score_record(
            record, head, metadata, device, args.batch_size, [begin, end]
        )
        predicted = scores_to_events(
            scored["time_s"], scored["scores"], metadata["fs"], policy
        )
        predicted = predicted.loc[
            (predicted.time_s >= begin) & (predicted.time_s < end)
        ]
        predictions.append(predicted.assign(participant_id=row.participant_id))
        score_file = (
            out / f"{row.participant_id}_scores.npz" if args.save_scores else None
        )
        if score_file:
            np.savez_compressed(
                score_file,
                **scored,
                events=np.array(metadata["events"]),
                checkpoint_id=np.array(checkpoint_id(state)),
            )
        if args.evaluate:
            labels = pd.read_csv(row.label_csv)
            labels["event"] = labels.event.astype(str).str.strip()
            result = evaluate_recording(
                predicted,
                labels.loc[labels.event.isin(metadata["events"])],
                EvaluationConfig(
                    task=Task.Cardiac
                    if metadata["task"] == "cardiac"
                    else Task.Respiratory,
                    phase={
                        "train": Phase.Train,
                        "val": Phase.Validation,
                        "test": Phase.Test,
                    }[args.split],
                    subjects=(int(row.participant_id[3:]),),
                    intervals=((begin, end),),
                    tolerance_ms=args.tolerance_ms,
                    include_mae=args.include_mae,
                ),
            )
            metrics.append(result["per_subject"])
            errors.append(result["timing_errors"])
        coverage.append(
            dict(
                participant_id=row.participant_id,
                begin=begin,
                end=end,
                recording_begin=record["t0"],
                recording_end=record["t0"] + record["n_samples"] / metadata["fs"],
                uncovered_tail_seconds=(
                    record["n_samples"] - record["starts"][-1] - metadata["window"]
                )
                / metadata["fs"],
                complete_windows=len(record["valid"]),
                excluded_tail_windows=record["excluded_tail_windows"],
                signal_csv=str(row.signal_csv),
                label_csv=str(row.label_csv) if args.evaluate else None,
                scores_file=str(score_file.resolve()) if score_file else None,
            )
        )
    pd.concat(predictions, ignore_index=True).to_csv(out / "events.csv", index=False)
    if metrics:
        nonempty = [e for e in errors if not e.empty]
        timing = pd.concat(nonempty, ignore_index=True) if nonempty else errors[0]
        summary = evaluation_summary(
            pd.concat(metrics, ignore_index=True), timing if args.include_mae else None
        )
        for key, name in [
            ("per_subject", "event_metrics"),
            ("pooled", "pooled_metrics"),
            ("macro", "macro_subject_metrics"),
        ]:
            summary[key].to_csv(out / f"{name}.csv", index=False)
        timing.to_csv(out / "timing_errors.csv", index=False)
    (out / "report.json").write_text(
        json.dumps(
            dict(
                run=str(run),
                split=args.split,
                checkpoint_id=checkpoint_id(state),
                checkpoint_epoch=state["epoch"],
                postprocessing=policy,
                postprocessing_config=str(Path(args.postprocessing_config).resolve()),
                recordings=coverage,
                evaluated=args.evaluate,
                include_mae=bool(args.evaluate and args.include_mae),
                tolerance_ms=args.tolerance_ms if args.evaluate else None,
                window_policy="complete windows only; no padded or shifted windows",
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Saved predictions to {out}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--postprocessing-config", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--subjects", type=int, nargs="+")
    p.add_argument("--start-seconds", type=float, default=0.0)
    p.add_argument("--duration-seconds", type=float)
    p.add_argument("--feature-cache-dir")
    p.add_argument("--feature-index")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--save-scores", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--include-mae", action="store_true")
    p.add_argument("--tolerance-ms", type=float, default=50.0)
    p.add_argument("--out")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
