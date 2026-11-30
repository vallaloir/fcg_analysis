"""Fit cardiac postprocessing on validation recordings or selected time intervals.

Writes a checkpoint-bound policy and reusable scores; never modifies the head or
its existing postprocessing. A saved recording-duration limit is respected.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from soter_experiments.calibration import calibrate_postprocessing
from soter_experiments.inference import score_windows
from src.temporal_head import TemporalHead
from soter_experiments.model import load_backbone
from soter_experiments.postprocessing import checkpoint_id, postprocessing_config
from soter_experiments.input_processing import prepare_signal


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, help='Saved head, input settings, and subject manifest')
    p.add_argument('--feature-cache-dir', help='Reusable frozen SOTER feature cache')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--tolerance-ms', type=float, default=50.)
    p.add_argument('--interval', type=float, nargs=2, action='append', metavar=('START', 'END'),
                   help='Repeat for disjoint clips, in seconds from recording start; default: full recordings')
    p.add_argument('--out', help='New output directory; default RUN/calibration')
    return p


def calibration_bounds(intervals, begin, end):
    """Convert nonoverlapping relative clips to covered absolute [begin, end) bounds."""
    if intervals is None:
        return [(begin, end)]
    bounds = sorted((begin + start, begin + stop) for start, stop in intervals)
    previous_end = begin
    for start, stop in bounds:
        if (not np.isfinite([start, stop]).all() or stop <= start or start < previous_end
                or stop > end):
            raise ValueError('Calibration intervals must be finite, nonempty, disjoint, and within each recording')
        previous_end = stop
    if not bounds:
        raise ValueError('Specify at least one calibration interval')
    return bounds


def main(args):
    if args.batch_size < 1 or not np.isfinite(args.tolerance_ms) or args.tolerance_ms < 0:
        raise ValueError('Batch size must be positive and tolerance finite/nonnegative')
    run = Path(args.run).resolve()
    state = torch.load(run/'best_head.pt', map_location='cpu', weights_only=True)
    metadata = state['metadata']
    if metadata['task'] != 'cardiac' or metadata['events'] != ['S1', 'S2']:
        raise ValueError('Standalone calibration currently supports cardiac S1/S2 sound_then_margin only')
    manifest = pd.read_csv(run/'manifest.csv')
    rows = manifest.loc[manifest.split == 'val']
    if rows.empty or rows.participant_id.duplicated().any():
        raise ValueError('Expected unique validation subjects in saved manifest')
    # Only saved validation rows are used, regardless of current shared split.
    for row in rows.itertuples(index=False):
        for path in [row.signal_csv, row.label_csv]:
            if not Path(path).is_file():
                raise FileNotFoundError(f'Saved validation input not found: {path}')
    out = Path(args.out) if args.out else run/'calibration'
    if out.exists():
        raise FileExistsError(f'Use a new calibration output directory: {out}')
    device = torch.device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(1)
    execution = SimpleNamespace(**metadata)
    execution.feature_cache_dir = args.feature_cache_dir
    backbone = load_backbone(execution, device)
    head = TemporalHead(metadata['feature_dim'], len(metadata['events']), metadata['width']).to(device)
    head.load_state_dict(state['head_state_dict'])
    head.eval()
    out.mkdir(parents=True, exist_ok=False)
    clips, coverage = [], []
    for row in rows.itertuples(index=False):
        print(f'Calibration scoring: {row.participant_id}', flush=True)
        record = prepare_signal(row.signal_csv, metadata)
        begin = record['t0']
        end = begin + len(record['signal'])/metadata['fs']
        labels = pd.read_csv(row.label_csv)
        labels['event'] = labels.event.astype(str).str.strip()
        if not np.isfinite(pd.to_numeric(labels.time_s, errors='raise')).all():
            raise ValueError('Nonfinite calibration annotation times')
        for index, bounds in enumerate(calibration_bounds(args.interval, begin, end)):
            print(f'  interval {bounds[0]:g}–{bounds[1]:g} s', flush=True)
            scored = score_windows(backbone, head, metadata, record['starts'],
                lambda ids: np.stack([record['signal'][s:s+metadata['window']] for s in record['starts'][ids]]),
                begin, device, bounds, args.batch_size)
            score_file = out/f'{row.participant_id}_clip{index:03d}_scores.npz'
            np.savez_compressed(score_file, **scored, events=np.array(metadata['events']),
                                checkpoint_id=np.array(checkpoint_id(state)))
            clips.append(dict(scored, scores=scored['scores'][None], labels=labels,
                              events=metadata['events'], participant=row.participant_id))
            coverage.append(dict(participant_id=row.participant_id, begin=bounds[0], end=bounds[1],
                                 scores_file=str(score_file.resolve()),
                                 signal_csv=str(row.signal_csv), label_csv=str(row.label_csv)))
    # Candidate separation and smoothing are fixed; only the gate and class cutoff are fitted.
    print('Fitting sound threshold and class margin on validation recordings', flush=True)
    parameters, search, fit = calibrate_postprocessing(clips, tolerance=args.tolerance_ms/1000,
                                                       separation=.15, smoothing_ms=0.)
    fit.update(source='full validation recordings' if args.interval is None else 'validation intervals', recordings=coverage,
               recording_seconds=metadata.get('recording_seconds'),
               threshold_grid=np.round(np.arange(.2, .91, .05), 2).tolist(),
               margin_grid=np.linspace(-1, 1, 201).tolist(),
               scope='validation fitting data; not independent evaluation performance')
    policy = postprocessing_config(state, 'sound_then_margin', parameters, fit)
    search.to_csv(out/'threshold_search.csv', index=False)
    (out/'postprocessing.json').write_text(json.dumps(policy, indent=2)+'\n')
    cache = getattr(backbone, 'feature_cache', None)
    (out/'report.json').write_text(json.dumps(dict(
        run=str(run), checkpoint_epoch=state['epoch'], checkpoint_id=checkpoint_id(state),
        split='val', recordings=coverage, parameters=parameters,
        intervals=args.interval,
        tolerance_ms=args.tolerance_ms, recording_seconds=metadata.get('recording_seconds'),
        feature_cache=cache.stats() if cache is not None else None,
        score_aggregation='positive Hann probability averaging, floor 0.05',
        rule='gate: mean-subject sound F1; margin: balanced accuracy on matched sound candidates',
        scope='Calibration only; prediction/evaluation load this frozen policy without fitting'), indent=2)+'\n')
    print(f'Saved calibrated policy to {out / "postprocessing.json"}: {parameters}', flush=True)


if __name__ == '__main__':
    main(parser().parse_args())
