"""Predict labelled timestamps from a saved head and its associated postprocessing settings."""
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
from src.enums import Device, Phase, Task
from src.evaluation_config import EvaluationConfig
from src.foster_config import FOSTERCardiacConfig, FOSTERRespiratoryConfig
from soter_experiments.postprocessing import (
    checkpoint_id, scores_to_events, validate_postprocessing,
)
from soter_experiments.model import TemporalHead, load_backbone
from src.event_evaluation import evaluate_recording, evaluation_summary
from soter_experiments.input_processing import correct_polarity
from soter_experiments.inference import score_windows


def load_postprocessing(state, run, config_path=None):
    """Load a frozen checkpoint-bound policy; never fit at prediction."""
    policy = (json.loads(Path(config_path).read_text()) if config_path is not None
              else state['metadata'].get('decoder'))
    if policy is None and (Path(run)/'decoder.json').exists():
        policy = json.loads((Path(run)/'decoder.json').read_text())
    if policy is None:
        raise ValueError('This run has no saved postprocessing settings; use a calibrated run')
    if policy['checkpoint_id'] != checkpoint_id(state) or policy['events'] != state['metadata']['events']:
        raise ValueError('Postprocessing does not match the head weights, event order, or input configuration')
    validate_postprocessing(policy)
    return policy


def prepare_signal(path, metadata):
    """Shared full-recording preprocessing; requires no label CSV or dataset split."""
    path = Path(path)
    if not path.stem.startswith('sub') or not path.stem[3:].isdigit():
        raise ValueError('Expected a FOSTER filename subXXX.csv')
    if metadata.get('time_col', 'Time') != 'Time' or metadata.get('time_scale', 1.) != 1.:
        raise ValueError('Shared FOSTER preprocessing expects native Time in seconds')
    times = pd.read_csv(path, usecols=['Time'], nrows=2).Time.to_numpy(float)
    if len(times) != 2 or not np.isfinite(times).all() or times[1] <= times[0]:
        raise ValueError('Invalid initial recording timestamps')
    config_type = FOSTERCardiacConfig if metadata['task'] == 'cardiac' else FOSTERRespiratoryConfig
    config = config_type(fm_patch_size=1, parameters_file=metadata['parameters_file'],
                         data_dir=str(path.parent), device=Device.PZT,
                         resampling_frequency=int(metadata['fs']), target_transform=None)
    signal = config.transform(int(path.stem[3:]), config.parameters_file, config.data_dir,
                              config.resampling_frequency, config.device, config.task)
    signal = correct_polarity(np.asarray(signal, dtype=np.float32).reshape(-1, 1),
                              path.stem, metadata.get('flip_subjects', ()))
    limit = metadata.get('recording_seconds')
    if limit is not None:
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('Saved recording-seconds must be finite and positive')
        signal = signal[:int(limit * metadata['fs'])]
    if not np.isfinite(signal).all() or len(signal) < metadata['window']:
        raise ValueError('Recording must contain finite values and at least one full model window')
    starts = list(range(0, len(signal)-metadata['window']+1, metadata['stride']))
    if starts[-1] != len(signal)-metadata['window']:
        starts.append(len(signal)-metadata['window'])  # Real tail samples; no artificial padding.
    return dict(signal=signal, starts=np.asarray(starts), t0=float(times[0]), fs=metadata['fs'])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, help='Run containing the saved head, manifest, and postprocessing')
    p.add_argument('--postprocessing-config', help='Separately calibrated, checkpoint-bound policy JSON')
    selection = p.add_argument_group('Data selection')
    selection.add_argument('--split', choices=['val', 'test', 'train'], default='val')
    selection.add_argument('--subjects', type=int, nargs='+', help='Optional subject IDs from the selected saved split')
    selection.add_argument('--start-seconds', type=float, default=0.)
    selection.add_argument('--duration-seconds', type=float, help='Default: all remaining eligible recording time')
    execution = p.add_argument_group('Execution')
    execution.add_argument('--feature-cache-dir', help='Opt-in reusable frozen SOTER feature cache')
    execution.add_argument('--device', default='cpu')
    execution.add_argument('--batch-size', type=int, default=1)
    output = p.add_argument_group('Evaluation and output')
    output.add_argument('--save-scores', action='store_true')
    output.add_argument('--evaluate', action='store_true', help='Read annotations for event evaluation')
    output.add_argument('--tolerance-ms', type=float, default=50.)
    output.add_argument('--include-mae', action='store_true', help='With --evaluate, add timing MAE for matched events')
    output.add_argument('--out', help='Default: RUN/predictions')
    return p


def main(args):
    run = Path(args.run).resolve()
    state = torch.load(run/'best_head.pt', map_location='cpu', weights_only=True)
    metadata = state['metadata']
    policy = load_postprocessing(state, run, getattr(args, 'postprocessing_config', None))
    if (not np.isfinite(args.start_seconds) or args.start_seconds < 0 or
            (args.duration_seconds is not None and
             (not np.isfinite(args.duration_seconds) or args.duration_seconds <= 0))):
        raise ValueError('Start must be finite/nonnegative and duration finite/positive')
    manifest = pd.read_csv(run/'manifest.csv')
    manifest = manifest.loc[manifest.split == args.split]
    if args.subjects:
        requested = {f'sub{s:03d}' for s in args.subjects}
        if not requested <= set(manifest.participant_id):
            raise ValueError('Requested subjects are not in the selected saved split')
        manifest = manifest.loc[manifest.participant_id.isin(requested)]
    rows = list(manifest.itertuples(index=False))
    if not rows:
        raise ValueError('No recordings selected')
    device = torch.device(args.device)
    if args.batch_size < 1 or not np.isfinite(args.tolerance_ms) or args.tolerance_ms < 0:
        raise ValueError('Batch size must be positive and tolerance finite/nonnegative')
    if device.type == 'cpu':
        torch.set_num_threads(1)
    backbone_args = SimpleNamespace(**metadata)
    backbone_args.feature_cache_dir = args.feature_cache_dir
    backbone = load_backbone(backbone_args, device)
    head = TemporalHead(metadata['feature_dim'], len(metadata['events']), metadata['width']).to(device)
    head.load_state_dict(state['head_state_dict'])
    out = Path(args.out) if args.out else run/'predictions'
    out.mkdir(parents=True, exist_ok=True)
    all_events, all_metrics, all_errors, reports = [], [], [], []
    for row in rows:
        print(f'Predicting {row.participant_id}', flush=True)
        record = prepare_signal(row.signal_csv, metadata)
        begin = record['t0']+args.start_seconds
        end = record['t0']+len(record['signal'])/metadata['fs'] if args.duration_seconds is None else begin+args.duration_seconds
        scored = score_windows(backbone, head, metadata, record['starts'],
                               lambda ids: np.stack([record['signal'][s:s+metadata['window']] for s in record['starts'][ids]]),
                               record['t0'], device, [begin, end], args.batch_size)
        predicted = scores_to_events(scored['time_s'], scored['scores'], metadata['fs'], policy)
        predicted = predicted.loc[(predicted.time_s >= begin) & (predicted.time_s < end)]
        all_events.append(predicted.assign(participant_id=row.participant_id))
        score_file = out/f'{row.participant_id}_scores.npz' if args.save_scores else None
        if score_file is not None:
            np.savez_compressed(score_file, **scored,
                                events=np.array(metadata['events']), checkpoint_id=np.array(checkpoint_id(state)))
        if args.evaluate:
            labels = pd.read_csv(row.label_csv)
            labels['event'] = labels.event.astype(str).str.strip()
            evaluation = EvaluationConfig(
                task=Task.Cardiac if metadata['task'] == 'cardiac' else Task.Respiratory,
                phase={'train': Phase.Train, 'val': Phase.Validation, 'test': Phase.Test}[args.split],
                subjects=(int(row.participant_id.removeprefix('sub')),),
                tolerance_ms=args.tolerance_ms, intervals=((begin, end),),
                include_mae=getattr(args, 'include_mae', False))
            labels = labels.loc[labels.event.isin(evaluation.events)]
            result = evaluate_recording(predicted, labels, evaluation)
            all_metrics.append(result['per_subject'])
            all_errors.append(result['timing_errors'])
        reports.append(dict(participant_id=row.participant_id, signal_csv=str(row.signal_csv), begin=begin, end=end,
                            label_csv=str(row.label_csv) if args.evaluate else None,
                            scores_file=str(score_file.resolve()) if score_file is not None else None))
    pd.concat(all_events, ignore_index=True).to_csv(out/'events.csv', index=False)
    if all_metrics:
        nonempty_errors = [table for table in all_errors if not table.empty]
        errors = pd.concat(nonempty_errors, ignore_index=True) if nonempty_errors else all_errors[0]
        summary = evaluation_summary(pd.concat(all_metrics, ignore_index=True),
                                     errors if getattr(args, 'include_mae', False) else None)
        for key, filename in [('per_subject', 'event_metrics.csv'), ('pooled', 'pooled_metrics.csv'),
                              ('macro', 'macro_subject_metrics.csv')]:
            summary[key].to_csv(out/filename, index=False)
        errors.to_csv(out/'timing_errors.csv', index=False)
    else:
        (out/'event_metrics.csv').unlink(missing_ok=True)
        (out/'pooled_metrics.csv').unlink(missing_ok=True)
        (out/'macro_subject_metrics.csv').unlink(missing_ok=True)
        (out/'timing_errors.csv').unlink(missing_ok=True)
    (out/'report.json').write_text(json.dumps(dict(run=str(run), checkpoint_epoch=state['epoch'], decoder=policy,
        postprocessing_config=str(Path(args.postprocessing_config).resolve()) if getattr(args, 'postprocessing_config', None) else None,
        recordings=reports, evaluated=args.evaluate, tolerance_ms=args.tolerance_ms if args.evaluate else None,
        include_mae=bool(args.evaluate and getattr(args, 'include_mae', False)),
        feature_cache=getattr(backbone, 'feature_cache', None).stats() if getattr(backbone, 'feature_cache', None) is not None else None), indent=2))
    print(f'Saved predicted timestamps to {out / "events.csv"}')


if __name__ == '__main__':
    main(parser().parse_args())
