"""F1 per SNR decile of the test blocks, one line per method.

Reads the outputs of `signal_quality.py` (block_snr_all.csv and block_scores_*.csv).
Only seed 42 is plotted (see main); other seeds stay in the score files.

    .venv/bin/python -m src.plot_snr
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.foster_config import TEST_IDS


# method -> (legend label, colour, line style): colour = backbone, line = head.
STYLE = {
    'springer': ('Springer HSMM', '#0b0b0b', '-'),
    'moment_cnn': ('MOMENT + CNN', '#2a78d6', '-'),
    'soter_cnn': ('SOTER + CNN', '#eb6834', '-'),
    'moment_detr': ('MOMENT + DETR', '#2a78d6', '--'),
    'soter_detr': ('SOTER + DETR', '#eb6834', '--'),
}


def f1(t: pd.DataFrame) -> pd.Series:
    return 2 * t.tp / (2 * t.tp + t.fp + t.fn)


def plot(scores: pd.DataFrame, snr: pd.DataFrame, path: Path, bins: int = 10) -> None:
    b = snr.loc[snr.participant_id.isin([f'sub{s:03d}' for s in TEST_IDS]) & snr.snr_db.notna()].copy()
    b['bin'] = pd.qcut(b.snr_db, bins, labels=False)
    x = b.groupby('bin').snr_db.median()
    t = scores.merge(b[['participant_id', 'block_start', 'bin']], on=['participant_id', 'block_start'])
    t['method'] = t.model.str.replace(r'_s\d+$', '', regex=True)
    per_model = t.groupby(['method', 'model', 'event', 'bin'])[['tp', 'fp', 'fn']].sum()
    g = f1(per_model).groupby(['method', 'event', 'bin']).agg(['mean', 'std']).fillna(0)
    fig, (h, *axes) = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[1].sharey(axes[0])
    # Grey/black, not the method colours: train/val vs test is a different identity.
    rest = snr.loc[~snr.participant_id.isin(b.participant_id) & snr.snr_db.notna(), 'snr_db']
    both = pd.concat([rest, b.snr_db])
    # ponytail: 0.2-99.8 percentile range; a handful of outlier blocks would otherwise stretch the axis.
    edges = np.linspace(*both.quantile([0.002, 0.998]), 40)
    h.hist(rest, edges, density=True, color='#c9c8c1', label=f'train/val ({len(rest)} blocks)')
    h.hist(b.snr_db, edges, density=True, histtype='step', color='#0b0b0b', linewidth=1.5,
           label=f'test ({len(b)} blocks)')
    h.set(title='Block SNR distribution', xlabel='Block SNR (dB)', ylabel='Density')
    h.set_ylim(top=h.get_ylim()[1] * 1.3)  # headroom for the legend
    h.legend(frameon=False, loc='upper left', fontsize=9)
    h.spines[['top', 'right']].set_visible(False)
    for ax, event in zip(axes, ('S1', 'S2')):
        for m in sorted(set(t.method), key=list(STYLE).index):
            label, colour, line = STYLE[m]
            r = g.loc[(m, event)]
            ax.plot(x, r['mean'], marker='o', markersize=3.5, linestyle=line, color=colour, label=label)
            ax.fill_between(x, r['mean'] - r['std'], r['mean'] + r['std'], color=colour, alpha=0.2, linewidth=0)
        ax.set(title=event, xlabel='Block SNR (dB), median of each decile')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e6e5e0', linewidth=0.6)
    axes[0].set_ylabel('F1 (pooled, test subjects)')
    fig.suptitle('FCG detection vs signal quality (test subjects, 5 s blocks)')
    fig.tight_layout(rect=(0, 0.07, 1, 1))  # room for the shared legend row
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--dir', type=Path, default=Path('results/signal_quality'))
    args = p.parse_args()
    cols = ['participant_id', 'block_start', 'model', 'event', 'tp', 'fp', 'fn']
    scores = pd.concat(pd.read_csv(f)[cols] for f in sorted(args.dir.glob('block_scores_*.csv')))
    scores = scores.drop_duplicates(['participant_id', 'block_start', 'model', 'event'])  # springer is in both files
    # Seed 42 only; unseeded names (springer, soter_detr) are single runs, soter_detr also seed 42.
    scores = scores.loc[~scores.model.str.contains(r'_s\d+$') | scores.model.str.endswith('_s42')]
    plot(scores, pd.read_csv(args.dir / 'block_snr_all.csv'), args.dir / 'f1_vs_snr_test.png')


if __name__ == '__main__':
    main()
