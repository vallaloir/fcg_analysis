"""FCG signal quality per 5 s block, and per-block detection scores.

SNR (dB) = power of the heart-sound component inside labelled S1/S2 segments
over its power in the systole/diastole between them. Labels are onsets only, so
segments get Springer's mean S1/S2 durations (sound_mask).
Murmurs count as noise. Each model's onsets are scored on the same blocks, so
every method is compared on identical stretches whatever its internal windows.

    uv run python -m src.signal_quality --phase all \
        --predictions springer=results/springer_baseline/predictions_all.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.enums import Device, Phase, Task
from src.event_evaluation import evaluate_timestamps
from src.foster_config import TEST_IDS, TRAIN_IDS, VAL_IDS
from src.preprocessing import preprocess_subject
from src.springer_baseline import FS, read_labels

BLOCK_S = 5.0
SOUND_S = {'S1': 0.122, 'S2': 0.094}  # Springer's mean S1/S2 durations
MAX_GAP_S = 2.0  # onsets further apart are a missed beat: gap left unlabelled
MIN_BEATS = 2  # fewer labelled S1s in a block: no SNR (NaN), block still scored


def sound_mask(onsets, n, fs):
    """Per sample: 1 = S1/S2, 0 = systole/diastole, -1 = unlabelled.

    Each sound lasts its mean duration (cut at the next onset). The rest of the
    way to the next onset is an interval only if that onset is the other sound
    and within MAX_GAP_S; otherwise (missed label, long gap) it is -1.
    """
    events = sorted((t, e) for e in ('S1', 'S2') for t in onsets[e])
    y = np.full(n, -1, np.int8)
    for (t, e), (t_next, e_next) in zip(events, events[1:] + [(n / fs, None)]):
        a, stop = max(round(t * fs), 0), min(round(t_next * fs), n)
        b = min(a + round(SOUND_S[e] * fs), stop)
        if e_next not in (None, e) and t_next - t <= MAX_GAP_S:
            y[b:stop] = 0
        y[a:b] = 1
    return y


def block_snr(hs, t0, labels, fs=FS, block_s=BLOCK_S):
    """One row per full block: block_start, block_end (recording s), n_s1, n_s2, snr_db."""
    onsets = {e: labels.loc[labels.event == e, 'time_s'].to_numpy(float) - t0 for e in ('S1', 'S2')}
    mask = sound_mask(onsets, len(hs), fs)
    n = round(block_s * fs)
    rows = []
    for start in range(0, len(hs) - n + 1, n):  # trailing partial block dropped
        x, y = hs[start:start + n], mask[start:start + n]
        sound, gap = x[y == 1], x[y == 0]
        begin = t0 + start / fs
        n_s1 = int(((onsets['S1'] >= start / fs) & (onsets['S1'] < (start + n) / fs)).sum())
        n_s2 = int(((onsets['S2'] >= start / fs) & (onsets['S2'] < (start + n) / fs)).sum())
        snr = (10 * np.log10(np.mean(sound ** 2) / np.mean(gap ** 2))
               if n_s1 >= MIN_BEATS and len(sound) and len(gap) else np.nan)
        rows.append(dict(block_start=begin, block_end=begin + block_s, n_s1=n_s1, n_s2=n_s2, snr_db=snr))
    return pd.DataFrame(rows)


def block_scores(predicted, labels, blocks, tolerance=.05):
    """tp/fp/fn/precision/recall/f1 per block and event, for one recording."""
    tables = [evaluate_timestamps(predicted, labels, Task.Cardiac.value, tolerance,
                                  (b.block_start, b.block_end))[0].assign(block_start=b.block_start)
              for b in blocks.itertuples()]
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['train', 'validation', 'test', 'all'], default='test')
    p.add_argument('--predictions', nargs='*', default=[], metavar='NAME=CSV',
                   help='prediction tables (participant_id, event, time_s), e.g. springer=results/...csv')
    p.add_argument('--data-dir', type=Path, default=Path('FOSTER/FOSTER_dataset_CSV'))
    p.add_argument('--params', type=Path, default=Path('Info_SG_foster.xlsx'))
    p.add_argument('--labels', type=Path, default=Path('ground_truth/labels_reviewed'))
    p.add_argument('--out', type=Path, default=Path('results/signal_quality'))
    p.add_argument('--tolerance-ms', type=float, default=50.)
    args = p.parse_args()

    ids = {'train': TRAIN_IDS, 'validation': VAL_IDS, 'test': TEST_IDS,
           'all': TRAIN_IDS + VAL_IDS + TEST_IDS}[args.phase]
    models = {name: pd.read_csv(path) for name, path in (s.split('=', 1) for s in args.predictions)}
    snr, scores = [], []
    for subject in ids:
        participant = f'sub{subject:03d}'
        hs = preprocess_subject(subject, str(args.params), str(args.data_dir), FS, Device.PZT, Task.Cardiac)
        t0 = pd.read_csv(args.data_dir / f'{participant}.csv', nrows=1).Time.iloc[0]
        labels = read_labels(args.labels, subject)
        blocks = block_snr(np.asarray(hs, float), t0, labels).assign(participant_id=participant)
        snr.append(blocks)
        for name, predicted in models.items():
            mine = predicted.loc[predicted.participant_id == participant]
            scores.append(block_scores(mine, labels, blocks, args.tolerance_ms / 1000)
                          .assign(participant_id=participant, model=name))
        print(participant, f'{blocks.snr_db.median():.1f} dB median, {blocks.snr_db.isna().sum()} NaN blocks')
    args.out.mkdir(parents=True, exist_ok=True)
    snr = pd.concat(snr, ignore_index=True)
    snr.to_csv(args.out / f'block_snr_{args.phase}.csv', index=False)
    if scores:
        merged = pd.concat(scores, ignore_index=True).merge(snr, on=['participant_id', 'block_start'])
        merged.to_csv(args.out / f'block_scores_{args.phase}.csv', index=False)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        main()
        sys.exit()
    # Self-check: same beats, noise 10x louder in the second block -> 20 dB lower SNR.
    fs, rng = FS, np.random.default_rng(0)
    s1 = np.arange(0.5, 20, 0.8)
    labels = pd.DataFrame(dict(time_s=np.r_[s1, s1 + 0.3], event=['S1'] * len(s1) + ['S2'] * len(s1)))
    mask = sound_mask({'S1': s1, 'S2': s1 + 0.3}, 20 * fs, fs)
    assert mask[int(0.55 * fs)] == 1 and mask[int(0.7 * fs)] == 0 and mask[int(0.2 * fs)] == -1
    hs = (mask == 1) * np.sin(np.arange(20 * fs) * 0.3)
    hs += rng.normal(0, 0.01, len(hs)) * np.r_[np.ones(10 * fs), np.full(10 * fs, 10.)]
    blocks = block_snr(hs, 0.0, labels, fs, block_s=10)
    assert len(blocks) == 2 and blocks.snr_db.iloc[0] - blocks.snr_db.iloc[1] > 15, blocks
    perfect = block_scores(labels, labels, blocks)
    assert (perfect.f1 == 1).all() and (perfect.tp > 0).all()
    print(blocks.round(1).to_string(index=False), '\nok')
