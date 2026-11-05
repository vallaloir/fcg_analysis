"""Write ground-truth S1/S2 and breath onset labels for the FOSTER dataset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ground_truth import respiration, springer
from src.preprocessing import _filter_50hz_harmonics


def _rate_per_min(onsets_s: np.ndarray) -> float:
    return 60 / np.median(np.diff(onsets_s)) if len(onsets_s) > 1 else float("nan")


def _onsets(labels: pd.DataFrame, event: str) -> np.ndarray:
    return labels.loc[labels["event"] == event, "time_s"].to_numpy()


def make_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["Time", "PCG", "ERB"])
    t0 = df["Time"].iloc[0]
    fs = round(1 / (df["Time"].iloc[1] - t0))

    pcg = df["PCG"].to_numpy(float)
    pcg = _filter_50hz_harmonics(pcg - pcg.mean(), fs)
    s1, s2 = springer.segment(pcg, fs)

    erb = df["ERB"].to_numpy(float)  # rises on inspiration, as breaths() expects
    insp, exp = respiration.breaths(erb - erb.mean(), fs)
    # an inspiration with no expiration is an orphan trough before the true onset
    keep = ~np.isnan(exp)
    insp, exp = insp[keep], exp[keep]

    events = [("S1", s1), ("S2", s2), ("inspiration", insp), ("expiration", exp)]
    labels = pd.DataFrame(
        {
            "time_s": np.concatenate([t + t0 for _, t in events]),
            "event": np.repeat([e for e, _ in events], [len(t) for _, t in events]),
        }
    )
    return labels.sort_values("time_s", kind="stable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="FOSTER/FOSTER_dataset_CSV")
    parser.add_argument("--out-dir", default="ground_truth/labels")
    parser.add_argument("--subjects", type=int, nargs="+", default=range(1, 41))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in args.subjects:
        labels = make_labels(Path(args.data_dir) / f"sub{sub:03d}.csv")
        labels.to_csv(out_dir / f"sub{sub:03d}.csv", index=False, float_format="%.4f")
        n = labels["event"].value_counts()
        print(
            f"sub{sub:03d} S1={n.get('S1', 0)} S2={n.get('S2', 0)} "
            f"insp={n.get('inspiration', 0)} exp={n.get('expiration', 0)} "
            f"HR={_rate_per_min(_onsets(labels, 'S1')):.1f} bpm "
            f"RR={_rate_per_min(_onsets(labels, 'inspiration')):.1f} br/min",
            flush=True,
        )


if __name__ == "__main__":
    main()
