"""Label each 5 s block good/bad by FCG SNR, and score every model on each class.

Reads the outputs of `signal_quality.py --phase all --predictions name=csv ...`
(block_snr_all.csv, block_scores_all.csv). The threshold is the BAD_QUANTILE of
training-subject block SNR, so validation/test subjects never influence it.

    .venv/bin/python -m src.quality_labels
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.foster_config import TEST_IDS, TRAIN_IDS, VAL_IDS

# ponytail: fixed quantile. Springer F1 rises steadily with SNR (no sharp knee),
# so "bottom 20% of training blocks" is a convention; revisit if the paper needs a fitted cut.
BAD_QUANTILE = 0.2
SPLIT = {f'sub{s:03d}': name for name, ids in (('train', TRAIN_IDS), ('validation', VAL_IDS), ('test', TEST_IDS))
         for s in ids}


def f1(t: pd.DataFrame) -> pd.Series:
    return 2 * t.tp / (2 * t.tp + t.fp + t.fn)


def label(snr: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """quality = good / bad / unknown (fewer than 2 labelled beats, no SNR)."""
    threshold = snr.loc[snr.participant_id.map(SPLIT) == 'train', 'snr_db'].quantile(BAD_QUANTILE)
    quality = (snr.snr_db >= threshold).map({True: 'good', False: 'bad'}).where(snr.snr_db.notna(), 'unknown')
    return snr.assign(split=snr.participant_id.map(SPLIT), quality=quality), threshold


def by_quality(scores: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """Pooled precision/recall/F1 per model, split, quality and event."""
    t = scores.merge(blocks[['participant_id', 'block_start', 'split', 'quality']], on=['participant_id', 'block_start'])
    out = t.groupby(['model', 'split', 'quality', 'event'], as_index=False)[['tp', 'fp', 'fn']].sum()
    out['blocks'] = t.groupby(['model', 'split', 'quality', 'event']).size().to_numpy()
    return out.assign(precision=out.tp / (out.tp + out.fp), recall=out.tp / (out.tp + out.fn), f1=f1(out))


def plot(scores: pd.DataFrame, blocks: pd.DataFrame, threshold: float, path: Path, model: str = 'springer') -> None:
    """Pooled F1 per SNR decile of the training blocks, S1 and S2, with the bad/good cutoff."""
    t = scores.loc[scores.model == model].merge(blocks, on=['participant_id', 'block_start'], suffixes=('', '_b'))
    t = t.loc[(t.split == 'train') & t.snr_db.notna()]
    t['bin'] = pd.qcut(t.snr_db, 10)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for event, colour in (('S1', '#2a78d6'), ('S2', '#eb6834')):
        g = t.loc[t.event == event].groupby('bin', observed=True)
        ax.plot(g.snr_db.median(), f1(g[['tp', 'fp', 'fn']].sum()), 'o-', color=colour, label=event)
    ax.axvline(threshold, color='0.2', linestyle='--', linewidth=1)
    ax.text(threshold, ax.get_ylim()[0], f' bad < {threshold:.1f} dB\n (bottom {BAD_QUANTILE:.0%})',
            va='bottom', fontsize=8)
    ax.set(xlabel='Block SNR (dB), median of each decile', ylabel=f'{model.capitalize()} F1 (pooled)',
           title='FCG detection vs signal quality (training subjects, 5 s blocks)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e6e5e0', linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--dir', type=Path, default=Path('results/signal_quality'))
    args = p.parse_args()
    blocks, threshold = label(pd.read_csv(args.dir / 'block_snr_all.csv'))
    scores = pd.read_csv(args.dir / 'block_scores_all.csv')[['participant_id', 'block_start', 'model', 'event',
                                                             'tp', 'fp', 'fn']]
    blocks.to_csv(args.dir / 'block_quality_all.csv', index=False)
    summary = by_quality(scores, blocks)
    summary.to_csv(args.dir / 'scores_by_quality.csv', index=False)
    plot(scores, blocks, threshold, args.dir / 'f1_vs_snr.png')
    print(f'threshold {threshold:.2f} dB\n', blocks.groupby(['split', 'quality']).size().unstack(), '\n',
          summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
