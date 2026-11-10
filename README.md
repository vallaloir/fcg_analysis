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

## SOTER EXPERIMENTS

> **Prototype:** this is an initial training pipeline. It imports component extraction from `preprocessing.py`; manifest loading and windowing remain specific to this experiment.

`soter_experiments/train_temporal_head.py` trains a small 1D CNN on frozen SOTER temporal features to predict event scores at each sample. Both tasks use PZT only and call `extract_FCG_components` from the unchanged `preprocessing.py`, using each participant's Savitzky–Golay parameters from `Info_SG_foster.xlsx`:

- `--task cardiac`: select `HS_PZT` (30–200 Hz heart-sound component), then resample to 1 kHz.
- `--task respiration`: select `FRG_PZT` (the extracted force respirogram), then resample to 20 Hz.

Extraction runs at the native sampling rate, including the shared 50 Hz harmonic removal. Polyphase resampling provides anti-alias filtering and retains the original timestamp origin for label alignment. No additional task-specific bandpass is applied. Training-only MinMax normalization follows resampling, and overlapping 512-sample windows use Gaussian targets centred on the event timestamps. At the default rates, each window spans 0.512 seconds for cardiac and 25.6 seconds for respiration.

Use `--parameters-file` to override the spreadsheet (default: the repository's `Info_SG_foster.xlsx`), and `--fs` to override the output sampling rate (cardiac requires greater than 400 Hz). The former `--channels`, `--low`, and `--high` options are removed: the sensor is PZT and filtering is defined by the shared extraction function. Run metadata records the selected component and subject-specific smoothing parameters.

This is an initial training scaffold: it saves a head checkpoint, loss history, run configuration, and a prediction preview. Full-recording prediction aggregation and event-level evaluation are not yet implemented.

### Setup

Clone the SOTER source separately and download its pretrained checkpoint:

```bash
git clone https://github.com/SII-fkchen/SOTER.git /path/to/SOTER

uv sync --group soter
uv run --group soter hf download SII-fkchen/SOTER \
  config.json model.safetensors
```

The download command prints the cached checkpoint directory. Use that directory for `--checkpoint`, and the cloned repository root for `--soter-repo`.

### Manifest

Create `soter_experiments/manifest.csv` with one row per recording:

```csv
participant_id,signal_csv,label_csv,split
sub003,../FOSTER_dataset_CSV/sub003.csv,../ground_truth/labels_reviewed/sub003.csv,train
sub004,../FOSTER_dataset_CSV/sub004.csv,../ground_truth/labels_reviewed/sub004.csv,train
sub040,../FOSTER_dataset_CSV/sub040.csv,../ground_truth/labels_reviewed/sub040.csv,val
```

Paths are relative to the manifest. Participants must not appear in multiple splits. The example split is for debugging only.

### Run a pipeline check

```bash
uv run --group soter python soter_experiments/train_temporal_head.py \
  --manifest soter_experiments/manifest.csv \
  --soter-repo /path/to/SOTER \
  --checkpoint /path/to/cached/checkpoint \
  --task cardiac \
  --epochs 2 \
  --max-batches 5 \
  --batch-size 2 \
  --device cpu \
  --out soter_experiments/runs/cardiac_debug
```

Remove `--max-batches` to process all available windows. Keep downloaded checkpoints and generated run outputs out of Git.

## MOMENT EXPERIMENTS

This is a training pipeline for time-series foundation models, right now only MOMENT. It imports FCG component extraction from `src/preprocessing.py` and uses the designed datasets and data loaders. The latter are specific for each task and device as defined in `src/foster_config.py`, even if it could be overwritten in `moment_pipeline.py` within the `get_dataset_loaders` function.

`src/moment_experiments/moment_pipeline.py` trains a DETR head on frozen (or not) MOMENT patch features to predict event scores at each sample (if `upsample=True` when initialising the model) or patch (if `upsample=False`). Now it is hard-coded for the cardiac task, but it will be an argument to be passed when running it. For now it only implements a single step for the whole training dataset. Further extensions should include a validation set and multiple steps.

`src/moment_experiments/detr_head.py` defines the functionality for the DETR head, including a backbone model (`MomentBackbone` for now). The DETR head is based on a thin transformer architecture (2 encoder/decoder layers and 3 queries) with a classification and a temporal head. The classification head is a single linear layer to classify the detected events, it can predict up to $\lfloor\frac{0.3}{\text{s in window}}\rfloor + 1$ for the cardiac task, which by default is 2. 0.3 is considered as an upper limit for heart rate (i.e. 200 bpm). The temporal head is a MLP with a final sigmoid layer that predicts the normalised sample of the event classified by the classification head as a ratio between 0 and 1, with 1 corresponding to the last sample in the window.

`src/moment_experiments/moment_backbone.py` is now focused on MOMENT but it could easily be made generalisable to allow any foundation model. It may need adjustments in the forward method in that case. It allows to define whether the frozen model should be used or not and caches the embeddings in the first case, since it is not possible to obtain MOMENT embeddings on a CPU (even if using the frozen model only). It is also possible to define whether the returned embeddings are just at the patch level (8 samples in the case of MOMENT) or at sample level with the `upsample` parameter.

### Run a pipeline check

```bash
uv run --group moment python -m src.moment_experiments.moment_pipeline
```

## FOR CONTRIBUTORS

Install the recommended Ruff extension (charliermarsh.ruff) for linting and formatting and it is set so that it does it automatically on save.

Run `uv add <package>` to install a new package and `uv remove <package>` to uninstall it.

For model-specific dependencies, use `uv add --group soter <package>` or `uv add --group moment <package>`. Keep shared dependencies in the main project dependencies.
