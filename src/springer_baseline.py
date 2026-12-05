"""Signal-processing baseline: Springer HSMM on the PZT heart-sound component.

Also scores the uncorrected PCG auto labels against the reviewed labels, as a
measure of how much manual review changed them (not a competing method).

    uv run python -m src.springer_baseline --phase test
"""
import argparse
from pathlib import Path

import pandas as pd

from ground_truth import springer
from src.enums import Device, Phase, Task
from src.evaluation_config import EvaluationConfig
from src.event_evaluation import evaluate_predictions
from src.foster_config import TEST_IDS, TRAIN_IDS, VAL_IDS
from src.preprocessing import preprocess_subject

FS = 1000  # same rate the learned models receive


def read_labels(directory: Path, subject: int) -> pd.DataFrame:
    labels = pd.read_csv(directory / f'sub{subject:03d}.csv')
    labels = labels.loc[labels.event.isin(Task.Cardiac.value)]
    return labels.assign(participant_id=f'sub{subject:03d}')


def predict(subject: int, data_dir: Path, params: Path) -> pd.DataFrame:
    hs = preprocess_subject(subject, str(params), str(data_dir), FS, Device.PZT, Task.Cardiac)
    t0 = pd.read_csv(data_dir / f'sub{subject:03d}.csv', nrows=1).Time.iloc[0]
    s1, s2 = springer.segment(hs, FS)
    rows = [(t0 + t, event) for event, onsets in (('S1', s1), ('S2', s2)) for t in onsets]
    return pd.DataFrame(rows, columns=['time_s', 'event']).assign(participant_id=f'sub{subject:03d}')


def save(results: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(out / f'{name}.csv', index=False)
    print(out.name, '\n', results['pooled'].round(3).to_string(index=False), '\n')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['train', 'validation', 'test', 'all'], default='test')
    p.add_argument('--data-dir', type=Path, default=Path('FOSTER/FOSTER_dataset_CSV'))
    p.add_argument('--params', type=Path, default=Path('Info_SG_foster.xlsx'))
    p.add_argument('--out', type=Path, default=Path('results/springer_baseline'))
    p.add_argument('--tolerance-ms', type=float, default=50.)
    args = p.parse_args()

    # 'all' = every included subject (train+val+test); the baseline fits nothing, so no leakage.
    subjects = tuple(TRAIN_IDS + VAL_IDS + TEST_IDS) if args.phase == 'all' else None
    phase = Phase.Test if args.phase == 'all' else Phase[args.phase.capitalize()]
    config = EvaluationConfig(phase=phase, subjects=subjects, tolerance_ms=args.tolerance_ms, include_mae=True)
    reviewed = pd.concat([read_labels(Path('ground_truth/labels_reviewed'), s) for s in config.subject_ids])
    predicted = pd.concat([predict(s, args.data_dir, args.params) for s in config.subject_ids])
    args.out.mkdir(parents=True, exist_ok=True)
    predicted.to_csv(args.out / f'predictions_{args.phase}.csv', index=False)
    save(evaluate_predictions(predicted, reviewed, config), args.out / f'fcg_{args.phase}')

    auto = pd.concat([read_labels(Path('ground_truth/labels'), s) for s in config.subject_ids])
    save(evaluate_predictions(auto, reviewed, config), args.out / f'pcg_auto_vs_reviewed_{args.phase}')


if __name__ == '__main__':
    main()
