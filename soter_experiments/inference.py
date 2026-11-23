"""Window scoring and validation clips for frozen SOTER inference."""
import numpy as np
import pandas as pd
import torch
from soter_experiments.input_processing import normalize_windows
from soter_experiments.model import features
from soter_experiments.postprocessing import merge_scores

def score_windows(backbone, head, metadata, starts, get_windows, t0, device,
                  bounds, batch_size=1, normalized=False):
    """Score and merge full windows surrounding an absolute-time interval."""
    if batch_size < 1:
        raise ValueError('Inference batch size must be positive')
    fs, length = metadata['fs'], metadata['window']
    begin, end = bounds
    if not np.isfinite([begin, end]).all() or end <= begin:
        raise ValueError('Prediction interval must be finite and nonempty')
    a, b = (begin-t0)*fs, (end-t0)*fs
    if a < starts[0]-1e-6 or b > starts[-1]+length+1e-6:
        raise ValueError('Prediction interval exceeds real full-window coverage')
    ids = np.flatnonzero((starts < b+length) & (starts+length > a-length))
    probability = []
    t = torch.arange(length, dtype=torch.float32, device=device)/fs
    head.eval()
    for i in range(0, len(ids), batch_size):
        selected = ids[i:i+batch_size]
        x = get_windows(selected)
        if not normalized:
            x = normalize_windows(x, metadata)
        xb = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
        h = features(backbone, xb, t.unsqueeze(0).expand(len(xb), -1))
        with torch.no_grad():
            probability.append(head(h).sigmoid().cpu().numpy())
        if i == 0 or (i+batch_size) % 50 == 0 or i+batch_size >= len(ids):
            print(f'  predicted {min(i+batch_size, len(ids))}/{len(ids)} windows', flush=True)
    origin, merged = merge_scores(np.concatenate(probability), starts[ids])
    return dict(time_s=t0+(origin+np.arange(len(merged)))/fs, scores=merged,
                bounds=np.asarray(bounds), fs=fs)


def validation_clips(backbone, head, metadata, records, manifest, starts, duration,
                     device, batch_size=1):
    """Only validation records; their model inputs were already normalized by training."""
    clips = []
    for record in records:
        if record['split'] != 'val':
            continue
        row = manifest.loc[manifest.participant_id == record['id']].iloc[0]
        labels = pd.read_csv(row.label_csv)
        labels['event'] = labels.event.astype(str).str.strip()
        for offset in starts:
            bounds = [record['t0']+offset, record['t0']+offset+duration]
            print(f'Postprocessing validation: {record["id"]}, offset {offset:g}s', flush=True)
            scored = score_windows(backbone, head, metadata, record['starts'],
                                   lambda ids: record['x'][ids], record['t0'], device,
                                   bounds, batch_size, normalized=True)
            clips.append(dict(scored, scores=scored['scores'][None], events=metadata['events'],
                              labels=labels, participant=record['id'], offset=offset))
    return clips
