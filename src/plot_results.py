"""Comparison figures for any results folder written with the shared evaluator.

    uv run python -m src.plot_results "Springer=results/springer_baseline/fcg_test" \
        "SOTER CNN=runs/cnn/cardiac/soter_cnn/seed_42/test" --out results/figures

For your own figures: `metrics, errors = load({...})` gives tidy tables with a `method` column.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# The same evaluator tables are saved under different names by each pipeline.
PER_SUBJECT = ('per_subject.csv', 'event_metrics.csv', 'per_subject_test.csv')  # springer, cnn, detr
TIMING = ('timing_errors.csv', 'timing_errors_test.csv')


def _find(folder: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f'{folder} has none of {names}')


def load(methods: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-subject metrics and per-event timing errors for each method folder."""
    metrics = pd.concat(pd.read_csv(_find(Path(d), PER_SUBJECT)).assign(method=m) for m, d in methods.items())
    errors = pd.concat(pd.read_csv(_find(Path(d), TIMING)).assign(method=m) for m, d in methods.items())
    return metrics, errors


def plot_f1(metrics: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.6 + 1.4 * metrics.method.nunique(), 4))
    sns.boxplot(metrics, x='method', y='f1', hue='event', fliersize=0, ax=ax)
    sns.stripplot(metrics, x='method', y='f1', hue='event', dodge=True, palette='dark:0.2', size=3, legend=False, ax=ax)
    ax.set(xlabel='', ylabel='F1 per subject', ylim=(min(0.5, metrics.f1.min() - 0.05), 1.01))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_timing(errors: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.6 + 1.4 * errors.method.nunique(), 4))
    sns.boxplot(errors, x='method', y='error_ms', hue='event', fliersize=1, ax=ax)
    ax.axhline(0, color='0.5', linewidth=0.8, zorder=0)
    ax.set(xlabel='', ylabel='Prediction − reference (ms), matched events')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('methods', nargs='+', help='label=folder, one per method')
    p.add_argument('--out', type=Path, default=Path('results/figures'))
    args = p.parse_args()
    metrics, errors = load(dict(m.split('=', 1) for m in args.methods))
    args.out.mkdir(parents=True, exist_ok=True)
    plot_f1(metrics, args.out / 'f1_per_subject.png')
    plot_timing(errors, args.out / 'timing_errors.png')
    print('wrote', *sorted(args.out.glob('*.png')))


if __name__ == '__main__':
    main()
