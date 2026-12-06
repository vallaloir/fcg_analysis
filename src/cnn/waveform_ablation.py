"""Train and evaluate a CNN directly on preprocessed cardiac FCG windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from src.cnn.cached_data import add_targets, make_manifest
from src.cnn.calibrate import calibrate_postprocessing, staged_events
from src.cnn.head import TemporalHead
from src.cnn.postprocessing import merge_scores
from src.cnn.train import run_epoch
from src.event_evaluation import evaluate_timestamps, evaluation_summary
from src.foster_config import SUBJECTS_TO_BE_INVERTED
from src.soter.input_processing import normalize_windows, prepare_signal


def main(out, device_name, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device(device_name)
    started = perf_counter()
    out.mkdir(parents=True)
    settings = dict(
        task="cardiac",
        fs=1000,
        window=512,
        stride=256,
        sigma=0.02,
        events=["S1", "S2"],
        parameters_file="Info_SG_foster.xlsx",
        recording_seconds=None,
        normalization="window_standardization",
        flip_subjects=SUBJECTS_TO_BE_INVERTED,
    )
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                settings,
                seed=seed,
                epochs=30,
                patience=5,
                batch_size=64,
                width=64,
                lr=0.001,
                positive_weight=5.0,
                device=str(device),
            ),
            indent=2,
        )
    )
    manifest = make_manifest(
        SimpleNamespace(
            data_dir="FOSTER/FOSTER_dataset_CSV",
            labels_dir="ground_truth/labels_reviewed",
        )
    )
    manifest.to_csv(out / "manifest.csv", index=False)
    groups = {s: [] for s in ("train", "val", "test")}
    for row in manifest.itertuples(index=False):
        r = prepare_signal(row.signal_csv, settings)
        r["n_samples"] = len(r["signal"])
        x = torch.from_numpy(
            normalize_windows(
                np.stack([r["signal"][s : s + 512] for s in r["starts"]]), settings
            )
        )
        dataset = (
            TensorDataset(x, add_targets(r, row, settings)["y"])
            if row.split != "test"
            else None
        )
        groups[row.split].append((row, r, x, dataset))
        print("Prepared", row.participant_id, flush=True)
    head = TemporalHead(1, 2).to(device)
    # Single-channel windows are already standardized.
    head.norm = torch.nn.Identity()
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    loaders = {
        s: DataLoader(
            ConcatDataset([a[3] for a in groups[s]]), 64, shuffle=s == "train"
        )
        for s in ("train", "val")
    }
    best = float("inf")
    history = []
    best_epoch = 0
    for epoch in range(1, 31):
        train = run_epoch(head, loaders["train"], device, 5.0, optimizer=opt)
        val = run_epoch(head, loaders["val"], device, 5.0)
        history.append(
            dict(
                epoch=epoch,
                train_loss=train,
                val_loss=val,
                elapsed_seconds=perf_counter() - started,
            )
        )
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(epoch, train, val, flush=True)
        if val < best:
            best = val
            best_epoch = epoch
            torch.save(head.state_dict(), out / "best_head.pt")
        if epoch - best_epoch >= 5:
            break
    (out / "training_summary.json").write_text(
        json.dumps(
            dict(
                best_epoch=best_epoch,
                epochs_completed=epoch,
                best_val_loss=best,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
        )
    )
    print("Calibrating best epoch", best_epoch, flush=True)
    head.load_state_dict(
        torch.load(out / "best_head.pt", map_location=device, weights_only=True)
    )
    head.eval()

    def score(split):
        for row, r, x, _ in groups[split]:
            with torch.inference_mode():
                probs = torch.cat(
                    [head(chunk.to(device)).sigmoid().cpu() for chunk in x.split(64)]
                ).numpy()
            origin, scores = merge_scores(probs, r["starts"])
            time = r["t0"] + (origin + np.arange(len(scores))) / 1000
            yield dict(
                participant=row.participant_id,
                labels=pd.read_csv(row.label_csv),
                scores=scores[None],
                fs=1000,
                events=settings["events"],
                bounds=(time[0], time[0] + len(time) / 1000),
                time_s=time,
            )

    params, search, fit = calibrate_postprocessing(list(score("val")))
    (out / "postprocessing.json").write_text(json.dumps(params, indent=2))
    search.to_csv(out / "threshold_search.csv", index=False)
    (out / "calibration_summary.json").write_text(json.dumps(fit, indent=2))
    print("Evaluating held-out test subjects", flush=True)
    metrics, errors = [], []
    for clip in score("test"):
        pred = staged_events(
            clip,
            clip["scores"][0],
            params["sound_threshold"],
            params["margin_cutoff"],
            params["separation"],
            params["smoothing_ms"],
        )
        m, e = evaluate_timestamps(
            pred, clip["labels"], clip["events"], bounds=clip["bounds"]
        )
        metrics.append(m.assign(participant_id=clip["participant"]))
        errors.append(e.assign(participant_id=clip["participant"]))
    for key, table in evaluation_summary(pd.concat(metrics), pd.concat(errors)).items():
        table.to_csv(out / f"{key}.csv", index=False)
    (out / "completion.json").write_text(
        json.dumps(dict(elapsed_seconds=perf_counter() - started), indent=2)
    )
    print((out / "pooled.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.out, args.device, args.seed)
