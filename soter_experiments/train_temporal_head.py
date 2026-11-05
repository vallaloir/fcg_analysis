"""Frozen SOTER + temporal Conv1d head for reviewed FOSTER event timestamps.
See README.md. Run --smoke-test without SOTER or FOSTER data.
"""
from __future__ import annotations
import argparse
from fractions import Fraction
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Support both direct script execution and importing as a module.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.preprocessing import extract_FCG_components

TASKS = {
    'cardiac': dict(events=['S1', 'S2'], component='HS_PZT', fs=1000., sigma=.020),
    'respiration': dict(events=['inspiration', 'expiration'], component='FRG_PZT', fs=20., sigma=.100),
}


def read_record(row, args, sg_params):
    """Extract FOSTER PZT components, then resample on the original time axis."""
    participant = str(row.participant_id)
    if not participant.startswith('sub') or not participant[3:].isdigit():
        raise ValueError(f'Expected FOSTER participant_id subXXX, got {participant!r}')
    params = sg_params.loc[sg_params['#ID sub'] == int(participant[3:])]
    if len(params) != 1:
        raise ValueError(f'{participant}: expected exactly one row in {args.parameters_file}')
    sg_order = int(params.iloc[0]['SG ord'])
    sg_frame = float(params.iloc[0]['SG fram'])
    frame = pd.read_csv(row.signal_csv, usecols=[args.time_col, 'PZT'])
    t = frame[args.time_col].to_numpy(dtype=np.float64) * args.time_scale
    x = frame['PZT'].to_numpy(dtype=np.float64)
    if len(t) < 10 or not np.isfinite(t).all() or not np.isfinite(x).all():
        raise ValueError(f'{row.signal_csv}: short/nonfinite recording; clean it first')
    dt = np.diff(t)
    if (dt <= 0).any():
        raise ValueError(f'{row.signal_csv}: time must strictly increase')
    raw_fs = 1 / np.median(dt)
    if np.max(np.abs(dt - 1 / raw_fs)) > .05 / raw_fs:
        raise ValueError('This starter expects regular sampling; handle gaps first')
    if raw_fs <= 600:
        raise ValueError('FOSTER preprocessing requires native sampling above 600 Hz (300 Hz notch)')
    if args.task == 'cardiac' and args.fs <= 400:
        raise ValueError('HS_PZT extends to 200 Hz; use --fs greater than 400 Hz')
    # Same extraction and rounded native rate as preprocess_subject(), but only
    # read/process PZT. Keep preprocessing.py unchanged and avoid a second bandpass.
    components = extract_FCG_components(x, round(raw_fs), sg_order, sg_frame)
    x = components[3 if args.task == 'cardiac' else 4][:, None]
    if x.shape != (len(t), 1) or not np.isfinite(x).all():
        raise ValueError(f'{participant}: invalid {TASKS[args.task]["component"]} output')
    ratio = Fraction(args.fs / raw_fs).limit_denominator(100000)
    actual_fs = raw_fs * ratio.numerator / ratio.denominator
    if abs(actual_fs - args.fs) > 1e-5 * args.fs:
        raise ValueError('Could not obtain requested resampling rate')
    x = resample_poly(x, ratio.numerator, ratio.denominator, axis=0)
    t_new = t[0] + np.arange(len(x)) / actual_fs
    keep = t_new <= t[-1]
    x, t_new = x[keep].astype(np.float32), t_new[keep]
    labels = pd.read_csv(row.label_csv)
    if not {'time_s', 'event'} <= set(labels.columns):
        raise ValueError(f'{row.label_csv}: expected time_s,event')
    labels['event'] = labels.event.astype(str).str.strip()
    times = pd.to_numeric(labels.time_s, errors='raise').to_numpy(float)
    if not np.isfinite(times).all():
        raise ValueError('Nonfinite annotation timestamp')
    if ((times < t[0]) | (times > t[-1])).any():
        raise ValueError('Labels outside signal time range: check seconds and time origin')
    unknown = set(labels.event) - {'S1', 'S2', 'inspiration', 'expiration'}
    if unknown:
        print(f'Ignoring other event types in {row.label_csv}: {sorted(unknown)}')
    events = {e: np.sort(times[labels.event.to_numpy() == e]) for e in args.events}
    return dict(id=participant, split=row.split, x=x, t=t_new, events=events,
                sg_order=sg_order, sg_frame_seconds=sg_frame)


def targets(t, events, sigma):
    """Independent Gaussian heatmaps; tails truncated at 4 sigma.
    Events outside a window still contribute tails near its boundaries.
    """
    y = np.zeros((len(t), len(events)), dtype=np.float32)
    for k, ev in enumerate(events.values()):
        nearby = ev[(ev >= t[0] - 4*sigma) & (ev <= t[-1] + 4*sigma)]
        for event_time in nearby:
            z = (t - event_time) / sigma
            g = np.exp(-.5 * z*z)
            g[np.abs(z) > 4] = 0
            y[:, k] = np.maximum(y[:, k], g)
    return y


class Windows(Dataset):
    def __init__(self, records, window, stride, sigma):
        self.records, self.window, self.sigma = records, window, sigma
        self.index = []
        for r, record in enumerate(records):
            starts = list(range(0, len(record['t']) - window + 1, stride))
            # Add one full window to cover the recording tail, without padding.
            if starts and starts[-1] != len(record['t']) - window:
                starts.append(len(record['t']) - window)
            self.index.extend((r, start) for start in starts)
        if not self.index:
            raise ValueError('No full windows; decrease window length')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        r, start = self.index[i]
        rec = self.records[r]
        sl = slice(start, start+self.window)
        t = rec['t'][sl]
        return (torch.from_numpy(rec['x'][sl].copy()),
                torch.tensor(t, dtype=torch.float32),
                torch.from_numpy(targets(t, rec['events'], self.sigma)))


class TemporalHead(nn.Module):
    """[B,T,C*H] -> independent event logits [B,T,K]. No temporal pooling."""
    def __init__(self, feature_dim, n_events, width=64):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.net = nn.Sequential(
            nn.Conv1d(feature_dim, width, 1), nn.GELU(),
            nn.Conv1d(width, width, 7, padding=3), nn.GELU(),
            nn.Dropout(.1), nn.Conv1d(width, n_events, 1),
        )

    def forward(self, features):
        return self.net(self.norm(features).transpose(1, 2)).transpose(1, 2)


def load_backbone(args, device):
    # This follows the official repository loader, not a guessed AutoModel API.
    sys.path.insert(0, str(Path(args.soter_repo).resolve()))
    from safetensors.torch import load_file
    from soter.models.modeling_soter import SoterConfig, SoterForPrediction
    config = SoterConfig.from_pretrained(args.checkpoint)
    model = SoterForPrediction(config)
    model.load_state_dict(load_file(str(Path(args.checkpoint) / 'model.safetensors')), strict=True)
    backbone = model.model.to(device)
    backbone.requires_grad_(False)
    backbone.eval()
    return backbone


def features(backbone, x, t):
    # .model returns [batch, time, input_channel, hidden]. Prediction .logits
    # are future signal values, so they are not used for event detection.
    with torch.no_grad():
        h = backbone(input_ids=x, time_values=t,
                     attention_mask=torch.ones_like(t, dtype=torch.long),
                     use_cache=False, return_dict=True).last_hidden_state
    if h.ndim != 4 or h.shape[:3] != x.shape:
        raise ValueError(f'Unexpected SOTER feature shape {tuple(h.shape)}; input {tuple(x.shape)}')
    return h.flatten(start_dim=2).detach()  # concatenate channels, preserve time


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


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    manifest_path = Path(args.manifest).resolve()
    manifest = pd.read_csv(manifest_path, dtype={'participant_id': str})
    required = {'participant_id', 'signal_csv', 'label_csv', 'split'}
    if not required <= set(manifest.columns) or manifest[list(required)].isna().any().any():
        raise ValueError(f'Manifest requires nonempty {sorted(required)}')
    if not set(manifest.split) <= {'train', 'val', 'test'}:
        raise ValueError('split must be train, val, or test')
    if manifest.groupby('participant_id').split.nunique().max() != 1:
        raise ValueError('Participant leakage across splits')
    if not {'train', 'val'} <= set(manifest.split):
        raise ValueError('Provide at least one training and one validation participant')
    for col in ['signal_csv', 'label_csv']:
        manifest[col] = manifest[col].map(lambda p: str((manifest_path.parent / p).resolve()))
        if manifest[col].duplicated().any():
            raise ValueError(f'Duplicate {col} in manifest')
    # No test recording is loaded or used for normalization/checkpoint selection.
    args.parameters_file = str(Path(args.parameters_file).resolve())
    sg_params = pd.read_excel(args.parameters_file)
    records = [read_record(row, args, sg_params) for row in manifest.itertuples() if row.split != 'test']
    training = [r for r in records if r['split'] == 'train']
    lo = np.min(np.stack([r['x'].min(axis=0) for r in training]), axis=0)
    hi = np.max(np.stack([r['x'].max(axis=0) for r in training]), axis=0)
    scale = np.maximum(hi-lo, 1e-8)
    for r in records:
        r['x'] = ((r['x']-lo)/scale).astype(np.float32)
    # No clipping: held-out values may legitimately exceed the training range.
    for split in ['train', 'val']:
        counts = {e: sum(len(r['events'][e]) for r in records if r['split'] == split) for e in args.events}
        print(f'{split} annotation counts: {counts}')
        if any(n == 0 for n in counts.values()):
            raise ValueError(f'{split}: a selected event type has no labels')
    ds = {s: Windows([r for r in records if r['split']==s], args.window, args.stride, args.sigma)
          for s in ['train', 'val']}
    loaders = {s: DataLoader(d, batch_size=args.batch_size, shuffle=(s=='train'), num_workers=0)
               for s, d in ds.items()}
    backbone = load_backbone(args, device)
    x, t, _ = next(iter(loaders['train']))
    h = features(backbone, x.to(device), t.to(device))
    print(f'SOTER features {tuple(h.shape)}; window={args.window/args.fs:.3f} seconds')
    head = TemporalHead(h.shape[-1], len(args.events), args.width).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.01)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(vars(args), minimum=lo.tolist(), scale=scale.tolist(), feature_dim=h.shape[-1],
                    preprocessing=dict(source='preprocessing.extract_FCG_components',
                                       component=TASKS[args.task]['component'],
                                       subject_parameters={r['id']: dict(order=r['sg_order'],
                                           frame_seconds=r['sg_frame_seconds']) for r in records}),
                    participants={s: manifest.loc[manifest.split==s, 'participant_id'].tolist()
                                  for s in ['train','val','test']})
    (out/'config.json').write_text(json.dumps(metadata, indent=2))
    manifest.to_csv(out/'manifest.csv', index=False)
    best = float('inf')
    history = []
    for epoch in range(1, args.epochs+1):
        train = run_epoch(backbone, head, loaders['train'], device, optimizer,
                          args.max_batches, args.positive_weight)
        val = run_epoch(backbone, head, loaders['val'], device, None,
                        args.max_batches, args.positive_weight)
        history.append(dict(epoch=epoch, train_loss=train, val_loss=val))
        print(f'epoch {epoch}: train={train:.5f}, val={val:.5f}')
        if val < best:
            best = val
            torch.save({'head_state_dict': head.state_dict(), 'metadata': metadata,
                        'epoch': epoch, 'val_loss': val}, out/'best_head.pt')
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
    state = torch.load(out/'best_head.pt', map_location=device, weights_only=True)
    head.load_state_dict(state['head_state_dict'])
    head.eval()
    x, t, y = next(iter(loaders['val']))
    with torch.no_grad():
        p = head(features(backbone, x.to(device), t.to(device))).sigmoid().cpu().numpy()
    preview = {'time_s': t[0].numpy()}
    for k, event in enumerate(args.events):
        preview[f'target_{event}'] = y[0,:,k].numpy()
        preview[f'prob_{event}'] = p[0,:,k]
    pd.DataFrame(preview).to_csv(out/'val_window_preview.csv', index=False)
    (out/'val_window_info.json').write_text(json.dumps({'participant_id': ds['val'].records[0]['id']}))
    print(f'Saved best head and one validation-window probability preview to {out}')


def smoke_test():
    """Synthetic verification only: alignment, shapes, frozen encoder, learning."""
    from types import SimpleNamespace
    class FakeBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(1, 8)
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.proj(input_ids.unsqueeze(-1)))
    torch.manual_seed(0)
    torch.set_num_threads(1)
    t = np.arange(512)/1000
    events = {'S1': np.array([.100]), 'S2': np.array([.300])}
    y = targets(t, events, .020)
    assert y[100,0] == 1 and y[300,1] == 1
    assert targets(t[100:200], events, .020)[0,0] == 1
    rec = dict(id='synthetic', split='train', t=t, x=y[:, :1].copy(), events=events)
    ds = Windows([rec], 256, 128, .020)
    assert len(ds) == 3
    backbone = FakeBackbone().requires_grad_(False).eval()
    x = torch.tensor(y).unsqueeze(0)
    times = torch.tensor(t, dtype=torch.float32).unsqueeze(0)
    target = torch.tensor(y).unsqueeze(0)
    head = TemporalHead(16, 2, width=16)
    optim = torch.optim.Adam(head.parameters(), lr=.01)
    h = features(backbone, x, times)
    assert h.shape == (1,512,16)
    head.eval()
    initial = heatmap_loss(head(h), target).item()
    for _ in range(60):
        optim.zero_grad()
        loss = heatmap_loss(head(h), target)
        loss.backward()
        optim.step()
    final = heatmap_loss(head(h), target).item()
    assert final < initial * .7, (initial, final)
    assert all(p.grad is None for p in backbone.parameters())
    assert torch.isfinite(head(h)).all()
    print(f'PASS synthetic alignment / windowing / feature shape / frozen backbone / learning: {initial:.4f} -> {final:.4f}')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--manifest')
    p.add_argument('--soter-repo')
    p.add_argument('--checkpoint', help='Local directory containing config.json and model.safetensors')
    p.add_argument('--task', choices=TASKS, default='cardiac')
    p.add_argument('--parameters-file', default=str(PROJECT_ROOT / 'Info_SG_foster.xlsx'),
                   help='FOSTER subject-specific Savitzky-Golay parameters')
    p.add_argument('--time-col', default='Time')
    p.add_argument('--time-scale', type=float, default=1., help='Multiply raw Time to get seconds; labels already use seconds')
    for key in ['fs', 'sigma']:
        p.add_argument('--'+key, type=float)
    p.add_argument('--window', type=int, default=512)
    p.add_argument('--stride', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--max-batches', type=int, default=0, help='Limit each epoch/split for pipeline checks; 0 = all')
    p.add_argument('--positive-weight', type=float, default=5.)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default='runs/cardiac_debug')
    return p


if __name__ == '__main__':
    p = parser()
    a = p.parse_args()
    if a.smoke_test:
        smoke_test()
    else:
        if not all([a.manifest, a.soter_repo, a.checkpoint]):
            p.error('--manifest, --soter-repo, and --checkpoint are required')
        defaults = TASKS[a.task]
        a.events = defaults['events']
        for name in ['fs', 'sigma']:
            if getattr(a, name) is None:
                setattr(a, name, defaults[name])
        if not 1 <= a.stride <= a.window <= 512:
            p.error('Starter requires 1 <= stride <= window <= 512')
        if min(a.epochs, a.batch_size, a.sigma, a.fs, a.width, a.lr, a.positive_weight) <= 0 or a.max_batches < 0:
            p.error('Training parameters must be positive; max-batches must be nonnegative')
        main(a)
