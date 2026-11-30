"""Evaluate a saved head on every full validation window; no training or timestamp postprocessing."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from soter_experiments.postprocessing import checkpoint_id
from src.temporal_head import TemporalHead
from soter_experiments.model import features, load_backbone
from soter_experiments.train_temporal_head import Windows, heatmap_loss, read_record
from soter_experiments.input_processing import normalize_windows


def main(args):
    began = time.perf_counter()
    run = Path(args.run).resolve()
    state = torch.load(run/'best_head.pt', map_location='cpu', weights_only=True)
    metadata = state['metadata']
    device = torch.device(args.device or metadata.get('device', 'cpu'))
    if args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError('Batch size and CPU threads must be positive')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable in this environment; run from your Mac terminal or explicitly select --device cpu')
    if device.type == 'cpu':
        torch.set_num_threads(args.cpu_threads)
    rows = pd.read_csv(run/'manifest.csv')
    rows = rows.loc[rows.split == 'val']
    if rows.empty:
        raise ValueError('Saved manifest contains no validation subjects')
    subjects = getattr(args, 'subjects', None)
    if subjects:
        requested = {f'sub{s:03d}' for s in subjects}
        if not requested <= set(rows.participant_id):
            raise ValueError('Requested subjects must belong to the saved validation split')
        rows = rows.loc[rows.participant_id.isin(requested)]
    backbone_args = SimpleNamespace(**metadata)
    backbone_args.feature_cache_dir = getattr(args, 'feature_cache_dir', None)
    backbone = load_backbone(backbone_args, device)
    head = TemporalHead(metadata['feature_dim'], len(metadata['events']), metadata['width']).to(device)
    head.load_state_dict(state['head_state_dict'])
    backbone.eval()
    head.eval()
    folder = 'full_validation_loss' if not subjects else 'full_validation_loss_' + '_'.join(f'sub{s:03d}' for s in sorted(set(subjects)))
    out = Path(args.out) if args.out else run/folder
    out.mkdir(parents=True, exist_ok=True)
    results = []
    print(f'Evaluating best epoch {state["epoch"]} on ALL validation windows, device={device}', flush=True)
    for row in rows.itertuples(index=False):
        started = time.perf_counter()
        record = read_record(row, SimpleNamespace(**dict(metadata, flip_subjects=metadata.get('flip_subjects', []))))
        record['x'] = normalize_windows(record['x'], metadata)
        loader = DataLoader(Windows([record]), batch_size=args.batch_size, shuffle=False)
        print(f'{row.participant_id}: {len(loader.dataset)} windows, {len(loader)} batches', flush=True)
        total, count = 0., 0
        with torch.inference_mode():
            for i, (x, t, y) in enumerate(loader, 1):
                logits = head(features(backbone, x.to(device), t.to(device)))
                loss = heatmap_loss(logits, y.to(device), metadata.get('positive_weight', 5.))
                value = loss.item()
                if not np.isfinite(value):
                    raise ValueError('Nonfinite validation loss')
                total += value * len(x)
                count += len(x)
                if i == 1 or i % 100 == 0 or i == len(loader):
                    elapsed = time.perf_counter()-started
                    eta = elapsed/i*(len(loader)-i)
                    print(f'  {i}/{len(loader)} batches; loss={total/count:.6f}; elapsed={elapsed/60:.1f} min; ETA={eta/60:.1f} min', flush=True)
        results.append(dict(participant_id=row.participant_id, windows=count,
                            val_loss=total/count, elapsed_seconds=time.perf_counter()-started))
        pd.DataFrame(results).to_csv(out/'per_subject.csv', index=False)
    total_windows = sum(r['windows'] for r in results)
    full_loss = sum(r['windows']*r['val_loss'] for r in results)/total_windows
    history = pd.read_csv(run/'history.csv')
    selected = history.loc[history.epoch == state['epoch']]
    report = dict(checkpoint_id=checkpoint_id(state), checkpoint_epoch=int(state['epoch']),
                  scope='All full windows from selected validation subjects, including overlap; no postprocessing',
                  all_validation_subjects=not bool(subjects),
                  device=str(device), batch_size=args.batch_size,
                  positive_weight=metadata.get('positive_weight', 5.),
                  full_val_loss=full_loss, windows=total_windows,
                  mean_subject_val_loss=float(np.mean([r['val_loss'] for r in results])),
                  original_subset_val_loss=float(selected.val_loss.iloc[0]) if len(selected) else None,
                  original_max_batches=metadata.get('max_batches', 0),
                  participants=[r['participant_id'] for r in results],
                  elapsed_seconds=time.perf_counter()-began)
    cache = getattr(backbone, 'feature_cache', None)
    if cache is not None:
        report['feature_cache'] = cache.stats()
    (out/'report.json').write_text(json.dumps(report, indent=2))
    print(f'Full validation loss: {full_loss:.6f}; {total_windows} windows. Saved to {out}', flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--subjects', type=int, nargs='+', help='Only these saved validation subject IDs; default: all')
    p.add_argument('--feature-cache-dir', help='Opt-in reusable frozen SOTER feature cache')
    p.add_argument('--device', help='Default: saved training device')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--cpu-threads', type=int, default=1)
    p.add_argument('--out')
    return p


if __name__ == '__main__':
    main(parser().parse_args())
