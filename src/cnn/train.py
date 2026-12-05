"""Train a temporal CNN on indexed SOTER or subject-level MOMENT caches only."""

import argparse
import json
import math
import random
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.foster_config import TRAIN_IDS, VAL_IDS, TEST_IDS, SUBJECTS_TO_BE_INVERTED
from src.cnn.head import TemporalHead, heatmap_loss
from src.cnn.cached_data import CachedWindows, make_manifest
from src.cnn.soter.cached_data import read_index
from src.cnn.head import dense_logits


class EarlyStopping:
    """Stop after patience consecutive epochs without a strictly lower loss.

    A patience of zero disables stopping, while retaining best-epoch tracking.
    """

    def __init__(self, patience=5):
        if patience < 0:
            raise ValueError("patience must be nonnegative")
        self.patience = patience
        self.best_loss = float("inf")
        self.best_epoch = None
        self.bad_epochs = 0

    def update(self, loss, epoch):
        if not math.isfinite(loss):
            raise ValueError("Validation loss must be finite")
        improved = loss < self.best_loss
        if improved:
            self.best_loss, self.best_epoch = loss, epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self):
        return self.patience > 0 and self.bad_epochs >= self.patience

    def report(self, epoch):
        return dict(
            epochs_completed=epoch,
            best_epoch=self.best_epoch,
            best_val_loss=self.best_loss,
            patience=self.patience,
            stop_reason="early_stopping" if self.should_stop else "max_epochs",
        )


def run_epoch(head, loader, device, positive_weight, max_batches=0, optimizer=None):
    head.train(optimizer is not None)
    total = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch, (features, target) in enumerate(loader):
            if max_batches and batch >= max_batches:
                break
            features, target = features.to(device), target.to(device)
            logits = dense_logits(head, features, target.shape[1])
            loss = heatmap_loss(logits, target, positive_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(features)
            count += len(features)
    return total / count


def main(args):
    args.events = (
        ["S1", "S2"] if args.task == "cardiac" else ["inspiration", "expiration"]
    )
    if args.backbone == "moment" and args.task != "cardiac":
        raise ValueError("The supplied MOMENT cache supports cardiac events only")
    if args.fs is None:
        args.fs = 1000 if args.task == "cardiac" else 20
    if args.sigma is None:
        args.sigma = 0.020 if args.task == "cardiac" else 0.100
    if args.backbone == "soter" and not args.feature_index:
        raise ValueError(
            "SOTER training requires --feature-index; prepare embeddings first"
        )
    if args.backbone == "soter":
        args.patch_size = 1
    args.patience = getattr(args, "patience", 5)
    stopping = EarlyStopping(args.patience)
    started = time.perf_counter()
    if not np.isfinite([args.sigma, args.lr, args.positive_weight]).all():
        raise ValueError("Training parameters must be finite")
    if args.task == "cardiac" and args.fs <= 400:
        raise ValueError(
            "HS_PZT extends to 200 Hz; use a sampling frequency above 400 Hz"
        )
    if (
        min(
            args.fs,
            args.window,
            args.stride,
            args.patch_size,
            args.batch_size,
            args.epochs,
            args.width,
            args.sigma,
            args.lr,
            args.positive_weight,
        )
        <= 0
        or args.stride > args.window
        or args.max_batches < 0
    ):
        raise ValueError("Invalid training/window settings")
    if args.window % args.patch_size:
        raise ValueError("Window must be divisible by patch size")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Use a new run directory: {out}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    groups = dict(train=list(TRAIN_IDS), val=list(VAL_IDS), test=list(TEST_IDS))
    manifest = make_manifest(args)
    selected = manifest.loc[manifest.split.isin(["train", "val"])]
    if args.backbone == "soter":
        from src.cnn.soter.cached_data import prepare_subject

        index_metadata, _ = read_index(str(Path(args.feature_index).resolve()))
        settings = index_metadata["input_settings"]
        for name, value in settings.items():
            if name in ["task", "fs", "window", "stride", "normalization"]:
                if getattr(args, name, None) != value:
                    raise ValueError(f"Feature index differs from requested {name}")
        args.flip_subjects = list(SUBJECTS_TO_BE_INVERTED)
    else:
        from src.cnn.moment.cached_data import prepare_subject
    records = []
    for number, row in enumerate(selected.itertuples(index=False), 1):
        record = prepare_subject(row, args)
        records.append(record)
        print(
            f"Prepared {row.participant_id} ({number}/{len(selected)}): {len(record['starts'])} complete windows; "
            f"{record['excluded_tail_windows']} padded tail windows excluded",
            flush=True,
        )
    if len({r["feature_dim"] for r in records}) != 1:
        raise ValueError("Inconsistent feature dimensions")
    datasets = {
        s: CachedWindows([r for r in records if r["split"] == s])
        for s in ["train", "val"]
    }
    validation = datasets["val"]
    if args.max_batches and len(validation) > args.max_batches * args.batch_size:
        validation = Subset(
            validation,
            np.linspace(
                0, len(validation) - 1, args.max_batches * args.batch_size, dtype=int
            ).tolist(),
        )
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=args.batch_size, shuffle=True, num_workers=0
        ),
        "val": DataLoader(
            validation, batch_size=args.batch_size, shuffle=False, num_workers=0
        ),
    }
    for split, ds in datasets.items():
        print(f"{split}: {len(ds)} windows", flush=True)
    head = TemporalHead(records[0]["feature_dim"], len(args.events), args.width).to(
        device
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    metadata = dict(
        vars(args),
        events=args.events,
        feature_dim=records[0]["feature_dim"],
        backbone=args.backbone + "_cached",
        target_interpolation="linear logits to sample grid, align_corners=False",
        participants={
            s: manifest.loc[manifest.split == s, "participant_id"].tolist()
            for s in groups
        },
    )
    if args.backbone == "soter":
        metadata.update(
            {
                k: v
                for k, v in index_metadata["input_settings"].items()
                if k not in ["preprocessing", "recording_seconds"]
            }
        )
        metadata.update(
            cache_namespace=index_metadata["cache_namespace"],
            backbone_identity=index_metadata["backbone_identity"],
        )
    else:
        metadata.update(
            normalization="already represented in supplied embeddings",
            supplied_cache_provenance="Original input preprocessing requires provider confirmation",
            expected_polarity_subjects=list(SUBJECTS_TO_BE_INVERTED),
        )
    out.mkdir(parents=True)
    manifest.to_csv(out / "manifest.csv", index=False)
    (out / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.DataFrame(
        [
            dict(
                participant_id=r["id"],
                split=r["split"],
                feature_file=r.get("feature_file", "indexed .npy files"),
                cache_windows=r["cache_windows"],
                complete_windows=len(r["valid"]),
                excluded_tail_windows=r["excluded_tail_windows"],
                patches=r["patches"],
            )
            for r in records
        ]
    ).to_csv(out / "cache_alignment.csv", index=False)
    history = []
    for epoch in range(1, args.epochs + 1):
        tick = time.perf_counter()
        train = run_epoch(
            head,
            loaders["train"],
            device,
            args.positive_weight,
            args.max_batches,
            optimizer,
        )
        train_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        val = run_epoch(
            head, loaders["val"], device, args.positive_weight, args.max_batches
        )
        val_seconds = time.perf_counter() - tick
        history.append(
            dict(
                epoch=epoch,
                train_loss=train,
                val_loss=val,
                train_seconds=train_seconds,
                val_seconds=val_seconds,
                elapsed_seconds=time.perf_counter() - started,
            )
        )
        if stopping.update(val, epoch):
            torch.save(
                dict(
                    head_state_dict=head.state_dict(),
                    metadata=metadata,
                    epoch=epoch,
                    val_loss=val,
                ),
                out / "best_head.pt",
            )
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(
            f"epoch {epoch}: train={train:.5f}, val={val:.5f}; {train_seconds + val_seconds:.1f}s",
            flush=True,
        )
        (out / "training_summary.json").write_text(
            json.dumps(stopping.report(epoch), indent=2)
        )
        if stopping.should_stop:
            print(
                f"Early stopping after epoch {epoch}; best epoch {stopping.best_epoch}",
                flush=True,
            )
            break
    state = torch.load(out / "best_head.pt", map_location=device, weights_only=True)
    head.load_state_dict(state["head_state_dict"])
    head.eval()
    features, target = next(iter(loaders["val"]))
    with torch.no_grad():
        probability = (
            dense_logits(head, features.to(device), args.window)
            .sigmoid()[0]
            .cpu()
            .numpy()
        )
    info = datasets["val"].window_info(
        validation.indices[0] if isinstance(validation, Subset) else 0
    )
    preview = dict(time_s=info["start_time_s"] + np.arange(args.window) / args.fs)
    for k, event in enumerate(metadata["events"]):
        preview[f"target_{event}"] = target[0, :, k].numpy()
        preview[f"prob_{event}"] = probability[:, k]
    pd.DataFrame(preview).to_csv(out / "val_window_preview.csv", index=False)
    (out / "val_window_info.json").write_text(json.dumps(info) + "\n")
    print(f"Saved best epoch {state['epoch']} to {out}", flush=True)


def parser(backbone=None):
    p = argparse.ArgumentParser(description=__doc__)
    if backbone:
        p.set_defaults(backbone=backbone)
    else:
        p.add_argument("--backbone", choices=["soter", "moment"], required=True)
    p.add_argument(
        "--feature-index",
        help="SOTER index directory containing windows.csv and metadata.json",
    )
    p.add_argument("--task", choices=["cardiac", "respiration"], default="cardiac")
    p.add_argument(
        "--normalization",
        choices=["window_standardization", "global_minmax"],
        default="window_standardization",
        help="Must match SOTER index; no input rescaling during head training",
    )
    p.add_argument(
        "--first-300-sec",
        action="store_const",
        const=300.0,
        default=None,
        dest="recording_seconds",
    )
    p.add_argument(
        "--feature-cache-dir",
        required=True,
    )
    p.add_argument("--data-dir", default=str(ROOT / "FOSTER/FOSTER_dataset_CSV"))
    p.add_argument("--labels-dir", default=str(ROOT / "ground_truth/labels_reviewed"))
    p.add_argument("--fs", type=int)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=1 if backbone == "soter" else 8)
    p.add_argument("--sigma", type=float)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop after this many epochs without lower validation loss; 0 disables",
    )
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--positive-weight", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
