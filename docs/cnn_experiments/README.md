# CNN experiments

Run commands from the repository root. Install dependencies with `uv sync`.
If the Python version pinned by the project is not installed, select an available
interpreter explicitly: for example, `uv sync --python 3.11.10` and
`uv run --python 3.11.10 --group soter python ...`.
The cache-only CNN needs base dependencies; the examples use the optional `soter`
group so the same environment can also extract SOTER features. The `moment` and
`soter` groups require different Transformers versions and cannot be combined.

## Inputs

- Source recordings: `FOSTER/FOSTER_dataset_CSV/subXXX.csv`.
- Reviewed annotations: `ground_truth/labels_reviewed/subXXX.csv`.
- SOTER cache: `soter_experiments/feature_cache/`, with the tracked
  [window index](../../embedding_indexes/soter/cardiac/).
- MOMENT cache: `moment_experiments/feature_cache/0.512s_0.5/`.

The shared [configuration](../../src/foster_config.py) selects subjects and signal
polarity. Existing embeddings already include their original preprocessing;
training reads cached features and source timestamps, without running a foundation
model. SOTER input settings must match the index. Missing embeddings are errors.
Override `--data-dir`, `--labels-dir`, or cache/index paths for another installation.

## Training plan

Run each command independently. The six runs use full recordings and all complete
training windows, with 512 samples at 1 kHz, 256-sample stride, Gaussian sigma
20 ms, width 64, batch size 2, AdamW learning rate 0.001, and positive BCE weight 5.
Early stopping selects the lowest validation loss, with a maximum of 30 epochs and
patience 5. The learning rate is fixed. Test data is not used for training or
calibration. Keep the code revision and subject split fixed across all runs.

### SOTER

```bash
uv run --group soter python -u -m src.cnn.train --backbone soter \
  --feature-index embedding_indexes/soter/cardiac \
  --feature-cache-dir soter_experiments/feature_cache \
  --normalization window_standardization --patch-size 1 \
  --window 512 --stride 256 --epochs 30 --patience 5 --batch-size 2 \
  --lr 0.001 --positive-weight 5 --width 64 --seed 42 --device mps \
  --out runs/cnn/cardiac/soter_cnn/seed_42

uv run --group soter python -u -m src.cnn.train --backbone soter \
  --feature-index embedding_indexes/soter/cardiac \
  --feature-cache-dir soter_experiments/feature_cache \
  --normalization window_standardization --patch-size 1 \
  --window 512 --stride 256 --epochs 30 --patience 5 --batch-size 2 \
  --lr 0.001 --positive-weight 5 --width 64 --seed 43 --device mps \
  --out runs/cnn/cardiac/soter_cnn/seed_43

uv run --group soter python -u -m src.cnn.train --backbone soter \
  --feature-index embedding_indexes/soter/cardiac \
  --feature-cache-dir soter_experiments/feature_cache \
  --normalization window_standardization --patch-size 1 \
  --window 512 --stride 256 --epochs 30 --patience 5 --batch-size 2 \
  --lr 0.001 --positive-weight 5 --width 64 --seed 44 --device mps \
  --out runs/cnn/cardiac/soter_cnn/seed_44

```

### MOMENT

```bash
uv run --group soter python -u -m src.cnn.train --backbone moment \
  --feature-cache-dir moment_experiments/feature_cache/0.512s_0.5 \
  --patch-size 8 \
  --window 512 --stride 256 --epochs 30 --patience 5 --batch-size 2 \
  --lr 0.001 --positive-weight 5 --width 64 --seed 42 --device mps \
  --out runs/cnn/cardiac/moment_cnn/seed_42

uv run --group soter python -u -m src.cnn.train --backbone moment \
  --feature-cache-dir moment_experiments/feature_cache/0.512s_0.5 \
  --patch-size 8 \
  --window 512 --stride 256 --epochs 30 --patience 5 --batch-size 2 \
  --lr 0.001 --positive-weight 5 --width 64 --seed 43 --device mps \
  --out runs/cnn/cardiac/moment_cnn/seed_43

uv run --group soter python -u -m src.cnn.train --backbone moment \
  --feature-cache-dir moment_experiments/feature_cache/0.512s_0.5 \
  --patch-size 8 \
  --window 512 --stride 256 --epochs 30 --patience 5 --batch-size 2 \
  --lr 0.001 --positive-weight 5 --width 64 --seed 44 --device mps \
  --out runs/cnn/cardiac/moment_cnn/seed_44

```

## Calibration and test evaluation

After training, repeat these commands for each saved run, changing `RUN`.
Calibration fits the sound threshold and class margin on complete validation
coverage. Test prediction applies the frozen checkpoint and saved policy.

```bash
RUN=runs/cnn/cardiac/soter_cnn/seed_42

uv run --group soter python -u -m src.cnn.calibrate --run "$RUN" --device mps

uv run --group soter python -u -m src.cnn.predict --run "$RUN" \
  --postprocessing-config "$RUN/calibration/postprocessing.json" \
  --split test --evaluate --include-mae --save-scores --device mps \
  --out "$RUN/test_evaluation"
```

Use a new output directory for each run or evaluation. `--device cpu`, `mps`, or
`cuda` selects execution hardware. `--max-batches N` is available for small checks;
omit it for final training. `--first-300-sec` restricts eligible windows to the
first 300 seconds; omit it for the full-recording plan above.

Prediction supports `--subjects`, `--start-seconds`, and `--duration-seconds` for
inspection clips. Omit them for final full-coverage evaluation. `--feature-cache-dir`
and SOTER's `--feature-index` override saved feature locations. `--evaluate` reads
annotations; prediction without it needs no labels.

## Report the six runs

For each backbone, report every seed and mean ± sample standard deviation (ddof=1)
across the three seeds. Keep pooled and subject-macro metrics separate, and report
S1/S2 individually. Match predictions within ±50 ms using the shared evaluator.
MAE includes only correctly matched events and must accompany precision/recall/F1.

A comparison notebook can read the saved CSVs without rerunning inference. Check
that settings, subject splits, checkpoint-policy identities, and eligible coverage
are consistent across seeds. Retain all seeds; do not select a seed using test F1.
This measures training-seed variability with a fixed split, not cross-validation
or uncertainty across subject splits.

## Prepare SOTER embeddings when needed

Skip this step when a compatible cache and index already exist. Only preparation
requires the pretrained repository/checkpoint and the `soter` dependency group.

```bash
uv run --group soter python -u -m src.cnn.soter.prepare_features \
  --soter-repo /path/to/SOTER --checkpoint /path/to/pretrained/checkpoint \
  --feature-cache-dir soter_experiments/feature_cache \
  --split train val --device mps --out runs/feature_indexes/soter_train_val
```

The command preprocesses source signals, reuses cached embeddings, computes misses,
and exports a window index. It does not read annotation files. Test subjects must
be selected explicitly with `--split test`, or include all three splits for a
combined index. `--read-only` verifies/indexes existing features without computing
misses. `--settings` accepts saved input settings, including training-fitted MinMax
parameters when relevant. Head training never rescales the stored embeddings.

## Other entry point

The independent DETR pipeline is [src/detr_pipeline.py](../../src/detr_pipeline.py).
Its arguments select the backbone, windowing, head dimensions, seed, and evaluation
phase. Inspect its CLI with:

```bash
uv run --group moment python -m src.detr_pipeline --help
```

DETR cache locations are configured in its backbone/pipeline code; the CNN commands
above do not configure or launch DETR.
