"""Frozen SOTER + temporal Conv1d head for reviewed FOSTER event timestamps.
Uses the shared FOSTER train/validation/test IDs and dataset polarity policy.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

# Support both direct script execution and importing as a module.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.enums import Device, Phase, Task
from src.foster_config import (
    TRAIN_IDS, VAL_IDS, TEST_IDS, SUBJECTS_TO_BE_INVERTED,
    FOSTERCardiacConfig, FOSTERRespiratoryConfig,
)
from src.foster_dataset import FOSTERDataset
from src.preprocessing import make_windows_for
from soter_experiments.model import TemporalHead, features, load_backbone
from soter_experiments.input_processing import normalize_windows, correct_polarity

TASKS = {
    'cardiac': dict(events=['S1', 'S2'], component='HS_PZT', fs=1000., sigma=.020),
    'respiration': dict(events=['inspiration', 'expiration'], component='FRG_PZT', fs=20., sigma=.100),
}


class GaussianTargetTransform:
    """SOTER targets supplied through FOSTERDataset's target_transform hook.

    The shared dataset owns signal preprocessing and windowing. This callback
    keeps annotation positions precise and includes Gaussian tails across window
    boundaries, independently of MOMENT's patch-quantized target representation.
    """
    def __init__(self, row, sigma, recording_seconds=None):
        self.row, self.sigma = row, sigma
        self.recording_seconds = recording_seconds

    def __call__(self, subject, labels_dir, task, n_samples, fs,
                 window_in_s, overlap, fm_patch_size, get_no_event_tensordict=None):
        frame = pd.read_csv(self.row.signal_csv, usecols=['Time'], nrows=2)
        raw_t = frame.Time.to_numpy(float)
        if len(raw_t) != 2 or not np.isfinite(raw_t).all() or raw_t[1] <= raw_t[0]:
            raise ValueError(f'{self.row.signal_csv}: invalid initial timestamps')
        t0 = raw_t[0]
        labels = pd.read_csv(self.row.label_csv)
        if not {'time_s', 'event'} <= set(labels.columns):
            raise ValueError(f'{self.row.label_csv}: expected time_s,event')
        times = pd.to_numeric(labels.time_s, errors='raise').to_numpy(float)
        if not np.isfinite(times).all():
            raise ValueError('Nonfinite annotation timestamp')
        # The last resampled sample can fall just short of the last annotation.
        if ((times < t0) | (times >= t0 + n_samples / fs)).any():
            raise ValueError('Labels outside signal time range: check seconds and time origin')
        names = labels.event.astype(str).str.strip().to_numpy()
        events = {e: np.sort(times[names == e] - t0) for e in task.value}
        if self.recording_seconds is not None:
            events = {e: ev[ev < self.recording_seconds] for e, ev in events.items()}
        window = int(window_in_s * fs)
        overlap_samples = int(overlap * window_in_s * fs)
        step = window - overlap_samples
        # Generate on the full resampled recording before slicing: nearby events
        # outside a window still contribute their Gaussian tails inside it.
        y = targets(np.arange(n_samples) / fs, events, self.sigma)
        windowed_y = np.stack([
            make_windows_for(y[:, k], window, overlap_samples)
            for k in range(len(task.value))
        ], axis=-1)
        starts = np.arange(0, n_samples, step)
        return dict(y=windowed_y, starts=starts, n_samples=n_samples, t0=t0,
                    counts={e: len(ev) for e, ev in events.items()})


def read_record(row, args):
    """Adapt one shared dataset record to SOTER windows and Gaussian targets."""
    participant = str(row.participant_id)
    if not participant.startswith('sub') or not participant[3:].isdigit():
        raise ValueError(f'Expected FOSTER participant_id subXXX, got {participant!r}')
    subject = int(participant[3:])
    if args.task == 'cardiac' and args.fs <= 400:
        raise ValueError('HS_PZT extends to 200 Hz; use --fs greater than 400 Hz')
    signal_path = Path(row.signal_csv)
    if signal_path.name != f'sub{subject:03d}.csv':
        raise ValueError('Shared FOSTERDataset requires signal filenames subXXX.csv')
    config_type = FOSTERCardiacConfig if args.task == 'cardiac' else FOSTERRespiratoryConfig
    config = config_type(
        fm_patch_size=1,  # Unused by our Gaussian target transform.
        parameters_file=args.parameters_file,
        data_dir=str(signal_path.parent),
        labels=str(Path(row.label_csv).parent),
        device=Device.PZT,
        resampling_frequency=int(args.fs),
        window_in_s=args.window / args.fs,
        overlap=1 - args.stride / args.window,
        target_transform=GaussianTargetTransform(row, args.sigma, getattr(args, 'recording_seconds', None)),
    )
    # Guard floating-point conversion to the shared duration/overlap convention.
    window = int(config.window_in_s * config.resampling_frequency)
    overlap = int(config.overlap * config.window_in_s * config.resampling_frequency)
    if window != args.window or window - overlap != args.stride:
        raise ValueError('Window/stride cannot be represented exactly by shared windowing')
    phase = {'train': Phase.Train, 'val': Phase.Validation, 'test': Phase.Test}[row.split]
    dataset = FOSTERDataset(config, phase)
    # Respect this manifest, including saved runs with an earlier subject split.
    # New training manifests always come from the shared config.
    dataset.ids = [subject]
    dataset.len = 1
    windows, annotations, loaded_subject = dataset[0]
    if loaded_subject != subject:
        raise ValueError(f'Expected subject {subject}, dataset returned {loaded_subject}')
    if windows.shape != annotations['y'].shape[:2]:
        raise ValueError(f'{participant}: signal/target window shape mismatch')
    if not np.isfinite(windows).all():
        raise ValueError(f'{participant}: nonfinite preprocessed signal')
    # Shared windowing fills incomplete tails with the last sample. Exclude
    # those windows so artificial samples never enter SOTER or the loss.
    valid = annotations['starts'] + args.window <= annotations['n_samples']
    recording_seconds = getattr(args, 'recording_seconds', None)
    if recording_seconds is not None:
        if not np.isfinite(recording_seconds) or recording_seconds <= 0:
            raise ValueError('recording-seconds must be finite and positive')
        valid &= annotations['starts'] + args.window <= int(recording_seconds * args.fs)
    if not valid.any():
        raise ValueError(f'{participant}: no full windows within recording limit; decrease window length')
    # The shared dataset already applied today's polarity policy. Reconcile
    # older checkpoints to their saved policy instead of flipping twice.
    desired_flips = set(getattr(args, 'flip_subjects', SUBJECTS_TO_BE_INVERTED))
    adjustment = desired_flips.symmetric_difference(SUBJECTS_TO_BE_INVERTED)
    return dict(id=participant, split=row.split,
                x=correct_polarity(windows[valid].astype(np.float32), subject, adjustment)[..., None],
                y=annotations['y'][valid], starts=annotations['starts'][valid],
                t0=annotations['t0'], counts=annotations['counts'], fs=args.fs)


def targets(t, events, sigma):
    """Independent Gaussian heatmaps; tails truncated at 4 sigma.
    Events outside a window still contribute tails near its boundaries.
    """
    y = np.zeros((len(t), len(events)), dtype=np.float32)
    if not len(t):
        return y
    radius = 4 * sigma
    # A tiny tolerance makes the cutoff stable after subtracting a nonzero
    # recording time origin. Work only near each event, even on long recordings.
    tolerance = 1e-9 * sigma
    for k, ev in enumerate(events.values()):
        nearby = ev[(ev >= t[0] - radius - tolerance)
                    & (ev <= t[-1] + radius + tolerance)]
        for event_time in nearby:
            start = np.searchsorted(t, event_time - radius - tolerance)
            stop = np.searchsorted(t, event_time + radius + tolerance, side='right')
            z = (t[start:stop] - event_time) / sigma
            g = np.exp(-.5 * z*z)
            g[np.abs(z) > 4 + 1e-9] = 0
            y[start:stop, k] = np.maximum(y[start:stop, k], g)
    return y


class Windows(Dataset):
    """Expose cached subject windows as individual SOTER training examples."""
    def __init__(self, records):
        self.records = records
        self.index = [(r, w) for r, rec in enumerate(records)
                      for w in range(len(rec['x']))]
        if not self.index:
            raise ValueError('No full windows; decrease window length')
        rec = records[0]
        self.times = torch.arange(rec['x'].shape[1], dtype=torch.float32) / rec['fs']

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        r, w = self.index[i]
        rec = self.records[r]
        x = rec['x'][w]
        # Relative regularly spaced times suffice for the SOTER backbone.
        return (torch.from_numpy(x.copy()), self.times,
                torch.from_numpy(rec['y'][w].copy()))

    def window_info(self, i):
        r, w = self.index[i]
        rec = self.records[r]
        return dict(participant_id=rec['id'], start_sample=int(rec['starts'][w]),
                    start_time_s=float(rec['t0'] + rec['starts'][w] / rec['fs']))


def heatmap_loss(logits, y, positive_weight=5.):
    # Soft-label BCE; weight the positive term, not whole positive neighborhoods.
    return nn.functional.binary_cross_entropy_with_logits(
        logits, y, pos_weight=logits.new_full((y.shape[-1],), positive_weight))


def run_epoch(backbone, head, loader, device, optimizer=None, max_batches=0, positive_weight=5.):
    head.train(optimizer is not None)
    backbone.eval()
    total, count = 0., 0
    for i, (x, t, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, t, y = x.to(device), t.to(device), y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = head(features(backbone, x, t))
            loss = heatmap_loss(logits, y, positive_weight)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.)
                optimizer.step()
        total += loss.item()*x.shape[0]
        count += x.shape[0]
    return total/count


def make_manifest(args):
    """Use the shared subject lists without local split or exclusion overrides."""
    groups = dict(train=list(TRAIN_IDS), val=list(VAL_IDS), test=list(TEST_IDS))
    all_ids = [subject for ids in groups.values() for subject in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Shared subject lists must be unique and disjoint')
    if not groups['train'] or not groups['val']:
        raise ValueError('Shared config must contain training and validation subjects')
    data_dir, labels_dir = Path(args.data_dir).resolve(), Path(args.labels_dir).resolve()
    rows = []
    for split, ids in groups.items():
        for subject in ids:
            filename = f'sub{subject:03d}.csv'
            rows.append(dict(participant_id=f'sub{subject:03d}',
                             signal_csv=str(data_dir / filename),
                             label_csv=str(labels_dir / filename), split=split))
    manifest = pd.DataFrame(rows, columns=['participant_id', 'signal_csv', 'label_csv', 'split'])
    return manifest


def main(args):
    began = time.perf_counter()
    if args.recording_seconds not in (None, 300.):
        raise ValueError('Training supports full recordings or the first 300 seconds')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.postprocessing_mode == 'auto':
        args.postprocessing_mode = 'sound_then_margin' if args.task == 'cardiac' else 'independent'
    validate_postprocessing_plan(args, [])
    manifest = make_manifest(args)
    # Save the current shared policy so later inference reproduces these inputs.
    args.flip_subjects = list(SUBJECTS_TO_BE_INVERTED)
    for split in ['train', 'val', 'test']:
        print(f"{split} subjects: {manifest.loc[manifest.split == split, 'participant_id'].tolist()}")
    # Test recordings are never loaded or used for normalization/model selection.
    args.parameters_file = str(Path(args.parameters_file).resolve())
    records = []
    selected = manifest.loc[manifest.split != 'test']
    for i, row in enumerate(selected.itertuples(), 1):
        started = time.perf_counter()
        records.append(read_record(row, args))
        print(f'Prepared {row.participant_id} ({i}/{len(selected)}) in {time.perf_counter()-started:.1f}s', flush=True)
    validate_postprocessing_plan(args, records)
    normalization = dict(normalization=args.normalization, normalization_epsilon=1e-8,
                         minimum=None, scale=None)
    if args.normalization == 'global_minmax':
        training = [r for r in records if r['split'] == 'train']
        lo = np.min(np.stack([r['x'].min(axis=(0, 1)) for r in training]), axis=0)
        hi = np.max(np.stack([r['x'].max(axis=(0, 1)) for r in training]), axis=0)
        normalization.update(minimum=lo.tolist(), scale=np.maximum(hi-lo, 1e-8).tolist())
    for r in records:
        r['x'] = normalize_windows(r['x'], normalization)
    print(f'Input normalization: {args.normalization}')
    for split in ['train', 'val']:
        counts = {e: sum(r['counts'][e] for r in records if r['split'] == split) for e in args.events}
        print(f'{split} annotation counts: {counts}')
        if any(n == 0 for n in counts.values()):
            raise ValueError(f'{split}: a selected event type has no labels')
    ds = {s: Windows([r for r in records if r['split']==s])
          for s in ['train', 'val']}
    validation = ds['val']
    if args.max_batches and len(validation) > args.max_batches * args.batch_size:
        # Fixed coverage across the validation recordings, rather than a prefix
        # of the first participant. Reuse the same subset at every epoch.
        indices = np.linspace(0, len(validation)-1,
                              args.max_batches * args.batch_size, dtype=int).tolist()
        validation = Subset(validation, indices)
    loaders = {
        'train': DataLoader(ds['train'], batch_size=args.batch_size, shuffle=True, num_workers=0),
        'val': DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    for split, loader in loaders.items():
        batches = min(len(loader), args.max_batches) if args.max_batches else len(loader)
        print(f'{split}: {len(ds[split])} available windows, {batches} batches per epoch')
    backbone = load_backbone(args, device)
    x, t, _ = next(iter(loaders['train']))
    h = features(backbone, x.to(device), t.to(device))
    print(f'SOTER features {tuple(h.shape)}; window={args.window/args.fs:.3f} seconds')
    head = TemporalHead(h.shape[-1], len(args.events), args.width).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(vars(args), **normalization, time_col='Time', time_scale=1., feature_dim=h.shape[-1],
                    preprocessing=dict(source='src.foster_dataset.FOSTERDataset',
                                       target_transform='GaussianTargetTransform',
                                       incomplete_windows='excluded',
                                       component=TASKS[args.task]['component'],
                                       parameters_file=args.parameters_file),
                    participants={s: manifest.loc[manifest.split==s, 'participant_id'].tolist()
                                  for s in ['train','val','test']})
    (out/'config.json').write_text(json.dumps(metadata, indent=2))
    manifest.to_csv(out/'manifest.csv', index=False)
    best = float('inf')
    history = []
    for epoch in range(1, args.epochs+1):
        started = time.perf_counter()
        train = run_epoch(backbone, head, loaders['train'], device, optimizer,
                          args.max_batches, args.positive_weight)
        train_seconds = time.perf_counter()-started
        started = time.perf_counter()
        val = run_epoch(backbone, head, loaders['val'], device, None,
                        args.max_batches, args.positive_weight)
        val_seconds = time.perf_counter()-started
        cache = getattr(backbone, 'feature_cache', None)
        if cache is not None:
            print(f'  cache hits={cache.hits}, misses={cache.misses}', flush=True)
            (out/'feature_cache_stats.json').write_text(json.dumps(cache.stats(), indent=2))
        history.append(dict(epoch=epoch, train_loss=train, val_loss=val,
                            train_seconds=train_seconds, val_seconds=val_seconds,
                            elapsed_seconds=time.perf_counter()-began))
        print(f'epoch {epoch}: train={train:.5f}, val={val:.5f}; {train_seconds+val_seconds:.1f}s', flush=True)
        if val < best:
            best = val
            torch.save({'head_state_dict': head.state_dict(), 'metadata': metadata,
                        'epoch': epoch, 'val_loss': val}, out/'best_head.pt')
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
    state = torch.load(out/'best_head.pt', map_location=device, weights_only=True)
    head.load_state_dict(state['head_state_dict'])
    save_preview(backbone, head, loaders['val'], ds['val'], device, args, out)
    from soter_experiments.calibration import finalize_training
    finalize_training(out, args, metadata, records, manifest, backbone, head)
    cache = getattr(backbone, 'feature_cache', None)
    if cache is not None:
        (out/'feature_cache_stats.json').write_text(json.dumps(cache.stats(), indent=2))
    print(f'Saved run to {out}; total elapsed {time.perf_counter()-began:.1f}s', flush=True)


def validate_postprocessing_plan(args, records):
    if args.postprocessing_mode == 'none':
        return
    if (args.postprocessing_batch_size < 1 or args.postprocessing_cpu_threads < 1 or not np.isfinite(args.postprocessing_tolerance_ms)
            or args.postprocessing_tolerance_ms < 0 or not np.isfinite(args.postprocessing_separation_ms)
            or args.postprocessing_separation_ms < 0):
        raise ValueError('Invalid postprocessing batch size, tolerance, or separation')
    if args.postprocessing_threshold is not None and not 0 <= args.postprocessing_threshold <= 1:
        raise ValueError('Postprocessing threshold must be in [0, 1]')
    if args.postprocessing_margin_cutoff is not None and not -1 <= args.postprocessing_margin_cutoff <= 1:
        raise ValueError('Postprocessing margin must be in [-1, 1]')
    if args.postprocessing_mode == 'independent' and args.postprocessing_margin_cutoff is not None:
        raise ValueError('A margin cutoff requires sound_then_margin postprocessing')
    if args.postprocessing_mode != 'sound_then_margin':
        return
    starts = args.postprocessing_calibration_starts+args.postprocessing_evaluation_starts
    duration = args.postprocessing_segment_seconds
    if not args.postprocessing_calibration_starts or duration <= 0 or not np.isfinite(duration):
        raise ValueError('Postprocessing calibration needs intervals with positive finite duration')
    if any(s < 0 or not np.isfinite(s) for s in starts):
        raise ValueError('Postprocessing interval offsets must be finite and nonnegative')
    limit = getattr(args, 'recording_seconds', None)
    if limit is not None and max(starts)+duration > limit:
        raise ValueError('Postprocessing intervals must stay within recording-seconds')
    ordered = sorted(starts)
    if any(a+duration > b for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Postprocessing calibration/evaluation intervals must not overlap')
    for record in records:
        if record['split'] == 'val' and max(starts)+duration > (record['starts'][-1]+record['x'].shape[1])/record['fs']:
            raise ValueError(f'{record["id"]}: postprocessing intervals exceed the recording; adjust starts or use --postprocessing-mode none')


def save_preview(backbone, head, loader, dataset, device, args, out):
    """Save one validation window from the best checkpoint for inspection."""
    head.eval()
    x, t, y = next(iter(loader))
    with torch.no_grad():
        p = head(features(backbone, x.to(device), t.to(device))).sigmoid().cpu().numpy()
    selected = loader.dataset
    index = selected.indices[0] if isinstance(selected, Subset) else 0
    info = dataset.window_info(index)
    preview = {'time_s': info['start_time_s'] + np.arange(args.window) / args.fs}
    for k, event in enumerate(args.events):
        preview[f'target_{event}'] = y[0,:,k].numpy()
        preview[f'prob_{event}'] = p[0,:,k]
    pd.DataFrame(preview).to_csv(out/'val_window_preview.csv', index=False)
    (out/'val_window_info.json').write_text(json.dumps(info))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default=str(PROJECT_ROOT / 'FOSTER/FOSTER_dataset_CSV'))
    p.add_argument('--labels-dir', default=str(PROJECT_ROOT / 'ground_truth/labels_reviewed'))
    p.add_argument('--feature-cache-dir', help='Opt-in disk cache for frozen SOTER features; shared across runs')
    p.add_argument('--soter-repo')
    p.add_argument('--checkpoint', help='Local directory containing config.json and model.safetensors')
    p.add_argument('--task', choices=TASKS, default='cardiac')
    p.add_argument('--parameters-file', default=str(PROJECT_ROOT / 'Info_SG_foster.xlsx'),
                   help='FOSTER subject-specific Savitzky-Golay parameters')
    for key in ['fs', 'sigma']:
        p.add_argument('--'+key, type=float)
    p.add_argument('--first-300-sec', action='store_const', const=300., default=None,
                   dest='recording_seconds',
                   help='Use the first 300 seconds for training/validation; default: full recordings')
    p.add_argument('--window', type=int, default=512)
    p.add_argument('--stride', type=int, default=256, help='Step between window starts, in samples')
    p.add_argument('--normalization', choices=['global_minmax', 'window_standardization'],
                   default='global_minmax', help='Input scaling; saved with the checkpoint')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--max-batches', type=int, default=0, help='Limit each epoch/split for pipeline checks; 0 = all')
    p.add_argument('--positive-weight', type=float, default=5.)
    p.add_argument('--postprocessing-mode', choices=['auto', 'sound_then_margin', 'independent', 'none'], default='auto',
                   help='auto: calibrate cardiac gate/margin; independent thresholds for respiration')
    p.add_argument('--postprocessing-calibration-starts', type=float, nargs='+', default=[30., 120.])
    p.add_argument('--postprocessing-evaluation-starts', type=float, nargs='*', default=[240.])
    p.add_argument('--postprocessing-segment-seconds', type=float, default=3.)
    p.add_argument('--postprocessing-batch-size', type=int, default=1)
    p.add_argument('--postprocessing-cpu-threads', type=int, default=1)
    p.add_argument('--postprocessing-threshold', type=float, help='Fix the gate/independent threshold instead of searching it')
    p.add_argument('--postprocessing-margin-cutoff', type=float, help='Explicit manual margin; otherwise recalibrate for this head')
    p.add_argument('--postprocessing-separation-ms', type=float, default=150.)
    p.add_argument('--postprocessing-tolerance-ms', type=float, default=50., help='Calibration/evaluation matching tolerance only')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default='runs/cardiac_debug')
    return p


if __name__ == '__main__':
    p = parser()
    a = p.parse_args()
    if not all([a.soter_repo, a.checkpoint]):
        p.error('--soter-repo and --checkpoint are required')
    defaults = TASKS[a.task]
    a.events = defaults['events']
    for name in ['fs', 'sigma']:
        if getattr(a, name) is None:
            setattr(a, name, defaults[name])
    if not np.isfinite(a.fs) or a.fs != int(a.fs):
        p.error('Shared FOSTERDataset requires an integer sampling rate')
    if not 1 <= a.stride <= a.window <= 512:
        p.error('Starter requires 1 <= stride <= window <= 512')
    if min(a.epochs, a.batch_size, a.sigma, a.fs, a.width, a.lr, a.positive_weight) <= 0 or a.max_batches < 0:
        p.error('Training parameters must be positive; max-batches must be nonnegative')
    main(a)
