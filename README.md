# ANALYSING FORCECARDIOGRAPHY TIME-SERIES WITH FOUNDATION MODELS

## HOW TO RUN

1. Download `uv`. Instructions: https://docs.astral.sh/uv/getting-started/installation/.
2. Run `uv sync` to get the expected environment.
3. Run `uv run <filename> <param1> <param2> ... <param n>` to run a given file.


MOMENT and SOTER require incompatible Transformers versions, so their dependencies are in mutually exclusive groups. Select the environment with `uv sync --group moment` or `uv sync --group soter`, and include the same group when running model-specific code:

```bash
uv run --group moment python <filename> <arguments>
uv run --group soter python <filename> <arguments>
```

## GROUND-TRUTH LABELS

Onset labels for the FOSTER recordings (`S1`, `S2`, `inspiration`, `expiration`): generated automatically, then checked by hand in a review tool. Run every command below from the repo root.

### Data

- Put the FOSTER CSVs in `FOSTER/FOSTER_dataset_CSV/sub001.csv` ... `sub040.csv`.
- Each file is sampled at 10 kHz, with columns `Time,ECG,PVDF,PZT,ACC,PCG,ERB`.
- `FOSTER/` is gitignored and is never committed.

### Generating labels

```bash
uv run python -m ground_truth.make_labels
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | `FOSTER/FOSTER_dataset_CSV` | where the `subXXX.csv` files are |
| `--out-dir` | `ground_truth/labels` | where the labels are written |
| `--subjects` | `1 ... 40` | subjects to process, e.g. `--subjects 3 7 12` |

Output is `ground_truth/labels/subXXX.csv` with columns `time_s,event`. `event` is `S1`, `S2`, `inspiration` or `expiration`; `time_s` is in seconds on the CSV `Time` axis, with 4 decimals.

### How the labels are made

Heart sounds, from PCG:

- Mean removal and a 50 Hz harmonic notch (from `preprocessing.py`).
- Resample to 200 Hz.
- Springer HSMM segmentation, ported from alveos data_store `cardiac.py` into `ground_truth/springer.py`, run on 60 s windows every 5 s.
- Onsets found in at least 50% of their covering windows are kept.

Breathing, from ERB (it rises on inspiration):

- The alveos live breath detector, ported into `ground_truth/respiration.py`. Its signal chain is: Savitzky-Golay filter at the native rate, resample to 100 Hz, mean removal.
- The Savitzky-Golay filter is the one the FOSTER authors apply to ERB (`sgfiltdec` in their demo, `_sgfiltdec` in `preprocessing.py`): order 21 and a fixed 4 s frame for every subject, not their per-subject frames (8 to 18 s), which are tuned for FCG respiration extraction and shift the ERB extrema by up to 0.4 s. It replaces a 1 Hz lowpass, which shifted the extrema of asymmetric breaths earlier.
- Extrema are found on 45 s windows every 5 s, with prominence 0.25 x the window IQR, floored at 0.5 x the median window IQR.
- A trough is an inspiration onset and the next peak is the expiration onset. Unpaired troughs are dropped.

There is no signal-quality gating: every detected event is labelled, so some subjects need manual review. Each module has a synthetic self-check:

```bash
uv run python -m ground_truth.springer
uv run python -m ground_truth.respiration
```

### Reviewing labels

```bash
uv run python -m ground_truth.review
```

Then open http://127.0.0.1:8765 (a browser tab also opens by itself). Flags: `--port N` (default 8765) and `--no-browser`.

- "Address already in use" means another instance is still running: stop it or pass `--port`.
- The first open of a subject builds a display cache in `FOSTER/review_cache/` (gitignored). Reading the CSV takes about 2 s and the page warns it can take up to a minute; later opens are fast.

**Per recording**, two steps (switch with `Tab`):

1. Breathing: ERB with inspiration/expiration marks, with optional PZT and raw-ERB overlays.
2. Heart sounds: PCG with S1/S2 onsets and systole (S1 to the next S2) shaded, with optional ECG and Springer-envelope overlays.

`Enter` marks the current step done and advances: from step 1 to step 2, from step 2 to the next subject with a pending step.

**Issue flags** (marks drawn red or amber, count in the top bar, `J` jumps between them):

- Same event twice in a row: inspiration to inspiration, expiration to expiration, S1 to S1, S2 to S2.
- S1-S1 interval more than 30% off the median of its +/-10 neighbouring intervals (heart step only).

**Keyboard and mouse:**

| Input | Action |
| --- | --- |
| Wheel | Zoom around the cursor (a horizontal swipe pans) |
| Drag background | Pan |
| `F` or double-click | Fit the whole recording |
| Click a mark | Select it (within 6 px); `Esc` or a click on empty space deselects |
| Drag a mark | Move it |
| `Left` / `Right` | Move the selected mark by 10 ms; `Shift` 100 ms; `Alt` 1 ms |
| `I` / `O` | Breathing: add inspiration / expiration, snapped to the nearest ERB trough / peak within 0.5 s; `Shift` = no snap |
| `1` / `2` | Heart sounds: add S1 / S2 |
| `X` or `Delete` | Delete the selected mark |
| `Z` | Undo (up to 50 edits) |
| `J` / `Shift+J` | Jump to the next / previous issue (wraps around) |
| `Tab` | Switch between the two steps |
| `Enter` | Mark the step done and advance |
| `U` | Set the step back to pending |
| `N` / `P` | Next / previous subject |
| `M` | Breathing: toggle the PZT overlay |
| `R` | Breathing: toggle the raw (unfiltered) ERB overlay, on the same scale as the processed ERB |
| `C` | Heart sounds: toggle the ECG panel (on by default) |
| `E` | Heart sounds: toggle the Springer envelope |

Added marks go at the mouse position, or at the centre of the view if the pointer is off the plot.

**Saving:**

- Every edit autosaves a full snapshot to `ground_truth/labels_reviewed/subXXX.csv`, in the same format as the auto labels. Marking a step done on an untouched subject copies its auto labels there first.
- Review status goes to `ground_truth/labels_reviewed/status.json`; subjects with no entry are pending for both steps:

  ```json
  {"sub001": {"respiration": "done", "heart": "pending", "updated": "2026-10-25T14:03:11+03:00"}}
  ```

- Auto labels in `ground_truth/labels/` are never modified, and rerunning `make_labels` overwrites only `labels/`.
- Downstream code should use `labels_reviewed/subXXX.csv` when it exists, and fall back to `labels/subXXX.csv` otherwise.

## SHARED TIMESTAMP EVALUATION

[EvaluationConfig](src/evaluation_config.py) defines the task, split, matching tolerance (default ±50 ms), and evaluation intervals. By default, `intervals=None` evaluates full supplied recordings without time filtering; supply complete predictions and ground-truth annotations. Optional intervals use original recording timestamps and are half-open: `[begin, end)`. For the first five minutes, explicitly use `(recording_start, recording_start + 300)`. Subject membership comes from the shared lists in [foster_config.py](src/foster_config.py). Annotations are the ground-truth event labels and timestamps.

[event_evaluation.py](src/event_evaluation.py) evaluates model-independent tables with columns `participant_id` (`subXXX`), `event`, and `time_s`. Prediction scores are optional. It matches predictions to annotations separately for each subject and event, maximizing the number of one-to-one matches within tolerance, then minimizing total absolute timing error. Duplicate detections count as false positives; unmatched annotations count as false negatives. Tolerance affects evaluation only, never predicted timestamps.

```mermaid
flowchart TD
    A[Model-specific inference] --> B[Model-specific postprocessing]
    B --> C[Prediction timestamp table]
    C --> F[Shared timestamp matching]
    D[Annotations] --> F
    E[Evaluation config: events, subjects, intervals, tolerance] --> F
    F --> G[Metrics and timing errors]
```

`evaluate_predictions(predictions, annotations, config)` returns per-subject/event metrics, pooled precision/recall/F1, their average across subjects, and signed timing errors in milliseconds. Undefined recall/F1 for subjects without reference events are excluded from the corresponding average. Supply complete inference coverage and annotations for every configured subject/interval: subjects with no predictions are still evaluated. This function does not run inference, load labels, or fit thresholds.

Set `EvaluationConfig(include_mae=True)` to also include `mae_ms` in the per-subject, pooled, and macro metric tables. MAE is the mean absolute timestamp error of correctly matched, same-class events within the configured tolerance; it excludes misses and false positives, so report it alongside precision/recall/F1. No matches gives NaN. Pooled MAE averages all matched events; macro MAE averages subject MAEs, excluding undefined values. For SOTER prediction, use `--evaluate --include-mae`. Other heads can use the same option after converting their predictions to the shared timestamp table format.

SOTER uses `evaluate_recording` for each recording and the shared aggregation functions for its summary exports. The run's saved manifest selects subjects; prediction bounds and `--tolerance-ms` define the evaluation interval and tolerance. `EvaluationConfig(subjects=(11, 32))` explicitly selects subjects, including assignments saved with a checkpoint; otherwise the shared split is used. Rows for other subject IDs are rejected. Use `evaluate_predictions` to evaluate complete exported tables. Postprocessing calibration is model-specific and uses the same timestamp matcher.

A future MOMENT/DETR adapter should convert query class IDs to event names and window-relative times to original recording timestamps, reject no-event queries, and handle confidence filtering and overlapping-window duplicates using validation-selected settings. It can then supply the same table to the shared evaluator. This adapter is not implemented. Calibration and reported evaluation intervals should be separate; test data must not tune postprocessing.

## SOTER EXPERIMENTS

The pipeline uses shared FOSTER signal preprocessing and windowing, trains a temporal CNN on frozen SOTER features, and calibrates postprocessing to turn channel scores into labelled timestamps.

- `model.py`: frozen SOTER loading/feature extraction and the temporal CNN head, independent of FOSTER.
- `feature_cache.py`: reusable on-demand disk caching of frozen features.
- `input_processing.py`: window normalization and signal polarity correction.
- `inference.py`: window scoring, overlap averaging, and validation clip preparation.
- `train_temporal_head.py`: dataset adapter, Gaussian targets, normalization, head training, and post-training postprocessing calibration.
- `postprocessing.py`: overlap averaging, score-to-timestamp conversion, and binding postprocessing settings to a checkpoint.
- `calibration.py`: cardiac sound-gate/class-margin selection and post-training export of postprocessing settings.
- `predict_temporal_head.py`: label-free recording inference and optional annotation-based evaluation.
- `inspect.ipynb`: lightweight viewer for saved losses, postprocessing settings, and predictions.

Both tasks use PZT. Cardiac inputs are HS_PZT (30–200 Hz), resampled to 1 kHz, with S1/S2 targets. Respiratory inputs are FRG_PZT at 20 Hz, with inspiration/expiration targets. Default windows contain 512 samples, with a 256-sample step: 0.512 s for cardiac and 25.6 s for respiration.

### Setup

Clone SOTER separately and obtain the pretrained files:

```bash
git clone https://github.com/SII-fkchen/SOTER.git /path/to/SOTER
uv sync --group soter
uv run --group soter hf download SII-fkchen/SOTER config.json model.safetensors
```

Use the downloaded directory as `--checkpoint` and the clone root as `--soter-repo`.

### Train and calibrate a new head

Training uses `TRAIN_IDS`, `VAL_IDS`, and `TEST_IDS` from [foster_config.py](src/foster_config.py), which also defines subject exclusions and signal polarity. The configured split has 24 training, 5 validation and 5 reserved test subjects. Each run saves its subject assignments and inversion list for reproducibility. The seed controls initialization and training shuffling.

`--data-dir` defaults to `FOSTER/FOSTER_dataset_CSV`, `--labels-dir` to `ground_truth/labels_reviewed`, and `--parameters-file` to the repository spreadsheet. Override the data directory if your recordings are directly under `FOSTER_dataset_CSV/`.

The loss is weighted soft-label BCE, with `--positive-weight 5` by default. `--normalization window_standardization` standardizes each window/channel using its own samples and an SD floor of `1e-8`. The CLI default, `global_minmax`, fits per-channel extrema on training data only. Inference uses the checkpoint's saved normalization.

Example cardiac training command (replace the repository and checkpoint paths):

```bash
uv run --group soter python -u soter_experiments/train_temporal_head.py \
  --soter-repo /path/to/SOTER \
  --checkpoint /path/to/downloaded/checkpoint \
  --task cardiac --normalization window_standardization \
  --seed 42 --epochs 8 --max-batches 300 --batch-size 2 \
  --device mps --out soter_experiments/runs/cardiac_run
```

Use `--device cpu` for CPU execution. Omit `--max-batches` to process every eligible window per epoch.

Training has two recording modes: full recordings by default, or `--first-300-sec` to use only complete windows within the first 300 seconds of each recording. Annotations beyond the limit are excluded from targets. Calibration and evaluation clips must fit inside the selected duration. Prediction start/duration options remain available for inspecting shorter clips.

The duration is saved with the checkpoint and used by full-loss evaluation and prediction. Shared component preprocessing runs on the full recording before window selection; source CSVs are not modified.

After selecting the best validation-loss head, the default cardiac postprocessing:

1. Predicts validation intervals at offsets 30 s and 120 s (3 s each).
2. Selects the sound threshold and S1-minus-S2 score-margin cutoff from those intervals.
3. Freezes the settings and evaluates offset 240 s (3 s).
4. Saves `decoder.json`, includes it in `best_head.pt` metadata, and writes decoded validation timestamps and event metrics.

These later intervals are held out from postprocessing calibration, but remain validation data used in model development. They are not independent test performance. Calibration/evaluation intervals must be disjoint and fit inside the recordings; those constraints are checked before training. Customize them with `--postprocessing-calibration-starts`, `--postprocessing-evaluation-starts`, and `--postprocessing-segment-seconds`.

`--postprocessing-mode auto` selects margin calibration for cardiac tasks and independent peak detection for respiration. Independent mode uses a fixed threshold of 0.5 (or `--postprocessing-threshold`) for each event; it does not fit thresholds or run post-training clip evaluation. Use prediction with `--evaluate` to assess respiratory timestamps. `--postprocessing-mode none` skips postprocessing. For cardiac margin mode, `--postprocessing-threshold` fixes the gate and `--postprocessing-margin-cutoff` supplies a manual margin; otherwise these settings are fitted on validation clips.

Calibration adds an inference pass after training; `--max-batches` caps the head-training/validation loops, not those configured postprocessing intervals. `--postprocessing-batch-size 1` limits inference memory. CPU decoding uses one thread by default (`--postprocessing-cpu-threads`). Epoch durations and elapsed time are saved in `history.csv`; preprocessing progress is printed per subject. Shared files and test recordings are not modified or used for calibration.

### Standalone cardiac calibration

Calibration fits the sound-detection threshold and S1/S2 assignment cutoff for a saved cardiac head. It runs independently of training and evaluation. Train with `--postprocessing-mode none` to skip calibration during training, then run:

```bash
uv run --group soter python -u -m soter_experiments.calibrate_temporal_head \
  --run soter_experiments/runs/cardiac_run \
  --feature-cache-dir soter_experiments/feature_cache \
  --device cpu --batch-size 2
```

This command selects only validation subjects from the saved manifest and uses each full eligible recording, respecting the checkpoint's first-300-second limit if present. Input paths and SOTER settings come from the checkpoint/manifest. It fits the sound threshold (0.20–0.90, step 0.05) by mean-subject sound F1, then the S1-minus-S2 cutoff (−1 to 1, step 0.01) by balanced class accuracy among matched sounds. Matching tolerance defaults to ±50 ms. Separation stays at 150 ms and smoothing is disabled.

Output defaults to `RUN/calibration_full_validation/`; the directory must not already exist. Use `--out` to choose another destination. It contains:

- `postprocessing.json`: fitted parameters, calibration coverage and search grids, and an identifier binding the policy to the head and input configuration.
- `threshold_search.csv`: candidate thresholds and their mean-subject sound F1.
- `subXXX_scores.npz`: recording-level scores for each calibration subject.
- `report.json`: checkpoint, selected recordings, fitted parameters, and cache statistics.

The checkpoint and its embedded policy are not modified. Calibration fit statistics describe the fitting data, not independent evaluation performance. Test subjects are never used for fitting.

Load the resulting frozen policy explicitly for final test evaluation:

```bash
uv run --group soter python -u -m soter_experiments.predict_temporal_head \
  --run soter_experiments/runs/cardiac_run \
  --postprocessing-config soter_experiments/runs/cardiac_run/calibration_full_validation/postprocessing.json \
  --split test --evaluate --include-mae --save-scores \
  --feature-cache-dir soter_experiments/feature_cache \
  --device cpu --batch-size 2 \
  --out soter_experiments/runs/cardiac_run/test_evaluation
```

Prediction verifies that the policy matches the saved head/input configuration and never refits it. Omit `--postprocessing-config` to use the policy embedded in the run, if available. Changing the policy file does not require retraining or changing embeddings.

### Polarity correction

The shared dataset multiplies signals from `SUBJECTS_TO_BE_INVERTED` by −1 before windowing. Each checkpoint saves this polarity policy as `flip_subjects`, which prediction and loss evaluation use to reproduce its inputs. Gaussian target generation and normalization are configured by the SOTER pipeline.

Postprocessing consists of peak detection and score-based event assignment. Its saved settings use the `decoder` metadata key and `decoder.json` filename.

### Predict labelled timestamps

Prediction requires a policy saved with the run or supplied through `--postprocessing-config`. For a run with embedded postprocessing:

```bash
uv run --group soter python -u -m soter_experiments.predict_temporal_head \
  --run soter_experiments/runs/cardiac_run \
  --subjects 11 --start-seconds 240 --duration-seconds 3 \
  --save-scores --evaluate
```

Omit start/duration limits to predict through all eligible recording time. Selection uses the run's saved manifest and defaults to validation; test evaluation requires explicit `--split test`. Predictions need no labels; `--evaluate` explicitly reads annotations from the manifest. CPU inference uses one thread internally.

Windows use the saved normalization and real samples, including an additional full window covering the recording tail. Overlapping probabilities are Hann-weighted with a 0.05 weight floor. The two-stage postprocessing finds peaks in the maximum channel score, then assigns S1 when the channel-score difference reaches the saved margin; otherwise S2. Thresholds, separation, optional smoothing, and event order are configurable. Evaluation tolerance (`--tolerance-ms`, default 50 ms) only affects matching, never predictions or timestamp adjustment.

Output defaults to `RUN/predictions/`:

- `events.csv`: participant ID, original recording timestamp, assigned event, sound score, and class margin.
- `pooled_metrics.csv` with `--evaluate`: event metrics computed from counts pooled across selected subjects.
- `macro_subject_metrics.csv` with `--evaluate`: event precision/recall/F1 averaged across selected subjects.
- `report.json`: exact checkpoint/postprocessing settings and selected intervals.
- `subXXX_scores.npz` when requested: scores for later plots without rerunning SOTER.
- `event_metrics.csv` with `--evaluate`: same-class, one-to-one event matching within tolerance.
- `timing_errors.csv` with `--evaluate`: matched prediction/annotation times and signed errors in milliseconds.

Prediction checks that saved postprocessing settings match the head weights, input settings, and event order. Keep the calibrated checkpoint and saved manifest together in the run directory.

### Cache frozen SOTER features

Add this flag to training, prediction, or full-loss evaluation to enable a reusable cache:

```bash
--feature-cache-dir soter_experiments/runs/feature_cache
```

Caching is opt-in. The first encounter with a window runs SOTER and atomically saves its float32 features; subsequent encounters read them from disk and run the current head. There is no mandatory full-dataset extraction before a pilot starts. Use the same cache folder across experiments. Training prints cumulative hit/miss counts each epoch and saves `feature_cache_stats.json`; prediction/evaluation include statistics in their reports. Prediction/evaluation require the flag explicitly, even if training used caching.

Cache identity hashes pretrained weights, configuration, SOTER source code, and the PyTorch version. Individual keys hash the actual normalized window values and relative sample times. Changing normalization, polarity, windowing, signal values, or sampling changes the affected input keys. Labels, targets, head weights, postprocessing settings, and split membership are not cached, so these can change without discarding compatible features. Features remain meaningful only for the frozen backbone; cache use rejects a trainable or training-mode backbone. An `identity.json` describes each namespace. Cross-device floating-point results can differ slightly; a cache reuses the stored float32 output rather than promising bitwise equivalence to recomputing on a different backend.

Each 512-sample window with 384 features occupies approximately **0.79 MB** (`512 × 384 × 4` bytes plus a small header). Allow disk space for the number of unique windows processed; the cache has no automatic eviction or compression. Signal preprocessing runs when a command starts. Cache files live under ignored `runs/` when using the example path. Capped shuffled training can encounter new windows each epoch; fixed validation windows can reuse features after their first pass.

Cached embeddings have shape `[batch, samples, features]`; this is a feature cache, separate from `--save-scores`, which saves the current head's probabilities. Saving probabilities remains the lightest way to revisit plots/postprocessing settings for an already predicted interval.

### Full validation loss without retraining

Evaluate the saved best head on every full validation window, using its saved polarity correction, normalization, Gaussian targets, and positive loss weight:

```bash
uv run --group soter python -u -m soter_experiments.evaluate_loss \
  --run soter_experiments/runs/cardiac_run \
  --device mps --batch-size 2
```

There is no batch cap or postprocessing in this evaluation. Overlapping windows contribute as they do in training loss. It reads only validation subjects and does not change the checkpoint. Progress includes per-subject window counts and estimated remaining time. Results are written to `RUN/full_validation_loss/per_subject.csv` and `report.json`; the latter includes the original subset loss for the same checkpoint. Full validation is a development assessment, not independent test performance.

Use `--subjects 11 32` to evaluate selected validation subjects. Selected-subject passes use a separate output folder. Keep the checkpoint and its saved manifest to reproduce the evaluation.

### Inspect saved results

Set `RUN_DIR` and `PREDICTION_DIR` in `inspect.ipynb`, restart the kernel, and run its cells. The viewer reads saved losses, calibrated postprocessing settings, timestamps, and optional scores. It requires a run containing calibrated postprocessing and performs no fitting or model inference.


## MOMENT EXPERIMENTS

The MOMENT pipeline uses FCG component extraction from [preprocessing.py](src/preprocessing.py) and the shared FOSTER dataset and configuration. The `get_dataset_loaders` function sets model-specific windowing parameters and creates training, validation, and test loaders from the shared subject lists.

[moment_pipeline.py](src/moment_experiments/moment_pipeline.py) trains a DETR head on MOMENT features, with sample-level features when `upsample=True` and patch-level features otherwise. The entry point configures the cardiac task and a frozen backbone, and runs training and validation loops. Model and task settings are configured in the entry point.

`src/moment_experiments/detr_head.py` defines the functionality for the DETR head, including a backbone model (`MomentBackbone` for now). The DETR head is based on a thin transformer architecture (2 encoder/postprocessing layers and 3 queries) with a classification and a temporal head. The classification head is a single linear layer to classify the detected events, it can predict up to $\lfloor\frac{0.3}{\text{s in window}}\rfloor + 1$ for the cardiac task, which by default is 2. 0.3 is considered as an upper limit for heart rate (i.e. 200 bpm). The temporal head is a MLP with a final sigmoid layer that predicts the normalised sample of the event classified by the classification head as a ratio between 0 and 1, with 1 corresponding to the last sample in the window.

`src/moment_experiments/moment_backbone.py` is now focused on MOMENT but it could easily be made generalisable to allow any foundation model. It may need adjustments in the forward method in that case. It allows to define whether the frozen model should be used or not and caches the embeddings in the first case, since it is not possible to obtain MOMENT embeddings on a CPU (even if using the frozen model only). It is also possible to define whether the returned embeddings are just at the patch level (8 samples in the case of MOMENT) or at sample level with the `upsample` parameter.

### Run a pipeline check

```bash
uv run --group moment python -m src.moment_experiments.moment_pipeline
```

## FOR CONTRIBUTORS

Install the recommended Ruff extension (charliermarsh.ruff) for linting and formatting and it is set so that it does it automatically on save.

Run `uv add <package>` to install a new package and `uv remove <package>` to uninstall it.

For model-specific dependencies, use `uv add --group soter <package>` or `uv add --group moment <package>`. Keep shared dependencies in the main project dependencies.
