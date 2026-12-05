"""Prepare indexed frozen SOTER features for downstream event heads.

Existing cache entries are reused. Only this command may compute missing features.
No annotation files are read; test subjects require explicit split selection.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.foster_config import SUBJECTS_TO_BE_INVERTED, TEST_IDS, TRAIN_IDS, VAL_IDS
from src.soter.feature_cache import FrozenFeatureCache, backbone_identity
from src.soter.input_processing import normalize_windows, prepare_signal
from src.soter.model import features, load_backbone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "cardiac": {"events": ["S1", "S2"], "fs": 1000.0, "sigma": 0.020},
    "respiration": {"events": ["inspiration", "expiration"], "fs": 20.0, "sigma": 0.100},
}


def make_manifest(args, *, groups=None):
    """Use the shared subject lists without local split or exclusion overrides."""
    if groups is None:
        groups = {"train": list(TRAIN_IDS), "val": list(VAL_IDS), "test": list(TEST_IDS)}
    all_ids = [subject for ids in groups.values() for subject in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Shared subject lists must be unique and disjoint")
    if not groups["train"] or not groups["val"]:
        raise ValueError("Shared config must contain training and validation subjects")
    data_dir, labels_dir = (
        Path(args.data_dir).resolve(),
        Path(args.labels_dir).resolve(),
    )
    rows = []
    for split, ids in groups.items():
        for subject in ids:
            filename = f"sub{subject:03d}.csv"
            rows.append(
                {
                    "participant_id": f"sub{subject:03d}",
                    "signal_csv": str(data_dir / filename),
                    "label_csv": str(labels_dir / filename),
                    "split": split,
                }
            )
    manifest = pd.DataFrame(
        rows, columns=["participant_id", "signal_csv", "label_csv", "split"]
    )
    return manifest


def main(args):
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Use a new feature-index directory: {out}")
    if args.batch_size < 1 or not 1 <= args.stride <= args.window <= 512:
        raise ValueError("Require positive batch size and 1 <= stride <= window <= 512")
    fs = args.fs or TASKS[args.task]["fs"]
    settings = {
        "task": args.task,
        "fs": fs,
        "window": args.window,
        "stride": args.stride,
        "recording_seconds": 300.0 if args.first_300_sec else None,
        "normalization": "window_standardization",
        "normalization_epsilon": 1e-8,
        "minimum": None,
        "scale": None,
        "flip_subjects": list(SUBJECTS_TO_BE_INVERTED),
        "parameters_file": str(Path(args.parameters_file).resolve()),
    }
    if args.settings:
        supplied = json.loads(Path(args.settings).read_text())
        supplied = supplied.get("input_settings", supplied)
        settings.update(supplied)
        settings["parameters_file"] = str(Path(args.parameters_file).resolve())
    if (
        not 1 <= settings["stride"] <= settings["window"] <= 512
        or settings["fs"] <= 0
        or settings["fs"] != int(settings["fs"])
        or (settings["task"] == "cardiac" and settings["fs"] <= 400)
    ):
        raise ValueError("Invalid feature input settings")
    identity = backbone_identity(args.checkpoint, args.soter_repo)
    cache = FrozenFeatureCache(args.feature_cache_dir, identity)
    namespace = cache.directory.name
    manifest = make_manifest(args)
    rows = manifest.loc[manifest.split.isin(args.split)]
    device = torch.device(args.device)
    torch.set_num_threads(1)
    backbone = None

    def compute(x, t):
        nonlocal backbone
        if args.read_only:
            raise FileNotFoundError(
                "Feature missing in read-only preparation; rerun without --read-only to extract it"
            )
        if backbone is None:
            backbone = load_backbone(
                SimpleNamespace(
                    soter_repo=args.soter_repo,
                    checkpoint=args.checkpoint,
                    feature_cache_dir=None,
                ),
                device,
            )
        return features(backbone, x, t)

    index = []
    shape = None
    for row in rows.itertuples(index=False):
        record = prepare_signal(row.signal_csv, settings)
        starts = record["starts"]
        relative = (
            torch.arange(settings["window"], dtype=torch.float32) / settings["fs"]
        )
        for i in range(0, len(starts), args.batch_size):
            batch_starts = starts[i : i + args.batch_size]
            x = normalize_windows(
                np.stack(
                    [record["signal"][s : s + settings["window"]] for s in batch_starts]
                ),
                settings,
            )
            x = torch.from_numpy(x).to(device)
            t = relative.expand(len(x), -1).to(device)
            h = cache.get(x, t, compute)
            shape = list(h.shape[1:])
            for j, start in enumerate(batch_starts):
                path = cache._path(x[j].cpu().numpy(), t[j].cpu().numpy())
                index.append(
                    {
                        "window_id": f"{row.participant_id}_{start:09d}",
                        "participant_id": row.participant_id,
                        "split": row.split,
                        "start_sample": int(start),
                        "start_time_s": record["t0"] + start / settings["fs"],
                        "end_time_s": record["t0"]
                        + (start + settings["window"]) / settings["fs"],
                        "embedding_file": str(
                            path.relative_to(Path(args.feature_cache_dir).resolve())
                        ),
                    }
                )
            if i == 0 or i + args.batch_size >= len(starts) or i % 200 == 0:
                print(
                    f"{row.participant_id}: prepared {min(i + args.batch_size, len(starts))}/{len(starts)} windows",
                    flush=True,
                )
    out.mkdir(parents=True)
    pd.DataFrame(index).to_csv(out / "windows.csv", index=False)
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "backbone_identity": identity,
                "cache_namespace": namespace,
                "feature_shape": shape,
                "feature_dtype": "float32",
                "input_settings": settings,
                "window_selection": "complete regular grid plus end-aligned inference window; training selects regular grid",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved feature index to {out}; {cache.stats()}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soter-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--feature-cache-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--split", nargs="+", choices=["train", "val", "test"], default=["train", "val"]
    )
    p.add_argument(
        "--data-dir", default=str(PROJECT_ROOT / "FOSTER/FOSTER_dataset_CSV")
    )
    p.add_argument(
        "--labels-dir", default=str(PROJECT_ROOT / "ground_truth/labels_reviewed")
    )
    p.add_argument(
        "--parameters-file", default=str(PROJECT_ROOT / "Info_SG_foster.xlsx")
    )
    p.add_argument("--task", choices=TASKS, default="cardiac")
    p.add_argument("--fs", type=int)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--first-300-sec", action="store_true")
    p.add_argument(
        "--settings",
        help="Optional saved input-settings JSON; use for saved MinMax parameters",
    )
    p.add_argument(
        "--read-only",
        action="store_true",
        help="Verify/index existing embeddings; never compute misses",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=2)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
