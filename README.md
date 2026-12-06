# Forcecardiography with foundation models

This course project studies cardiac event detection from forcecardiography (FCG)
using frozen SOTER and MOMENT representations with CNN and DETR-style heads.
Reference events are PCG-derived S1/S2 onsets generated with an HSMM and manually
reviewed. Respiratory annotation and SOTER experiments are also supported.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Run `uv sync`. The project pins Python 3.11.18 in `.python-version`; if your
   uv cannot install that version, run `export UV_PYTHON=3.11` first so both
   `uv sync` and `uv run` use any 3.11 (tested with 3.11.17).
3. Run any module from the repository root by its dotted path, without `.py`:
   `uv run python -m src.plot_snr --help`.

MOMENT and SOTER need incompatible Transformers versions, so their dependencies
are in mutually exclusive groups. Pass the same group to `uv sync` and `uv run`
when running model-specific code (`uv run --group moment ...` or
`uv run --group soter ...`). Everything else, including CNN training from
cached embeddings, needs only the base dependencies.

## Data

Raw recordings, embedding caches, and large DETR checkpoints are not in Git:

| What | Where to get it | Put it in |
| --- | --- | --- |
| FOSTER dataset (CSV recordings, CC BY) | OSF, [doi:10.17605/OSF.IO/3U6YB](https://doi.org/10.17605/OSF.IO/3U6YB) | `FOSTER/FOSTER_dataset_CSV/subXXX.csv` |
| SOTER embeddings (>40 GB) | [Google Drive](https://drive.google.com/drive/folders/1wXpUf0JtCuu9ztsutJ9mjT_WhpCZC6ac), see the [embedding index README](src/soter/cardiac_embedding_index/README.md); or regenerate (step 2, ~12 h) | CNN: `soter_experiments/feature_cache/`; DETR: `.soter_cache/feature_cache/` |
| MOMENT embeddings | [Google Drive](https://drive.google.com/file/d/1iwuVUyWjh5nkFtL7F-cuSOVnRM9sOvlP/view?usp=drive_link); or regenerate (step 2) | CNN: `moment_experiments/feature_cache/0.512s_0.5/`; DETR: `.frozen_moment_cache_0.512s_0.5/` |
| Best DETR checkpoints | [Google Drive](https://drive.google.com/drive/folders/14LBSt4rSXYdzZ1lmK9ek4SHcEwInm1ia?usp=drive_link) | `saved_models/<model_type>/detr/` |

The CNN and DETR code read embeddings from different default folders, so to run
both heads, copy or symlink the cache into both locations (or pass
`--feature-cache-dir` to the CNN commands).

Recordings contain `Time,ECG,PVDF,PZT,ACC,PCG,ERB`; annotations use `time_s,event`.

## Reproducing the report

Every saved output below is committed. Step 8 regenerates the figures from
committed files alone; step 7 additionally needs the FOSTER data; steps 1–6
retrain or re-evaluate. Full CNN commands are in the
[experiment guide](docs/cnn_experiments/README.md); DETR flags are listed by
`uv run python -m src.detr_pipeline --help` (best settings in step 4).

**Run logs.** No stdout logs are kept. The per-run files serve as the run logs:
`config.json`/`settings.json` (arguments), `history.csv` (per-epoch losses),
`training_summary.json`, `calibration/report.json` and `threshold_search.csv`,
and the evaluation CSVs/JSON listed in the table below.

1. **Ground truth labels** (PCG → HSMM, then manual review):
   `uv run python -m ground_truth.make_labels` → `ground_truth/labels/`;
   `uv run python -m ground_truth.review` → `ground_truth/labels_reviewed/`.
2. **Embeddings:** SOTER via `src.soter.prepare_features` (experiment guide);
   MOMENT embeddings are generated on first DETR run if missing.
3. **CNN heads** (SOTER, MOMENT; seeds 42–44): `src.cnn.train`, then
   `src.cnn.calibrate`, then `src.cnn.predict --split test --evaluate`
   (experiment guide) → `runs/cnn/cardiac/{soter,moment}_cnn/seed_*/`.
4. **DETR heads** (best config; seeds 42, 1000, 487398):
   ```bash
   uv run --group moment python -m src.detr_pipeline --model-type moment --use-tpe \
     --hidden-dim 384 --no-event-weight 0.1 --time-weight 15 \
     --window-duration 0.512 --overlap 0.5 --seed 42
   uv run --group moment python -m src.detr_pipeline --model-type moment \
     --evaluate Test --model <timestamp_step>
   ```
   Use `--model-type soter` for SOTER+DETR and `--model-type none --hidden-dim 8`
   for the ablation; each run's settings are in `runs/pooled_results_per_run.csv`
   → `runs/detr/cardiac/{moment,soter,none}_detr/model_<timestamp_step>/`.
5. **Ablations:** waveform CNN via `src.cnn.waveform_ablation` (experiment guide);
   DETR without embeddings via `--model-type none` (step 4).
6. **Signal-processing baseline:**
   `uv run python -m src.springer_baseline --phase test` (and `--phase all`).
7. **Signal quality / SNR scores:**
   ```bash
   uv run python -m src.signal_quality --phase all \
     --predictions springer=results/springer_baseline/predictions_all.csv
   C=runs/cnn/cardiac; D=runs/detr/cardiac
   uv run python -m src.signal_quality --phase test --predictions \
     springer=results/springer_baseline/predictions_test.csv \
     soter_cnn_s42=$C/soter_cnn/seed_42/test_evaluation/events.csv \
     soter_cnn_s43=$C/soter_cnn/seed_43/test_evaluation/events.csv \
     soter_cnn_s44=$C/soter_cnn/seed_44/test_evaluation/events.csv \
     moment_cnn_s42=$C/moment_cnn/seed_42/test_evaluation/events.csv \
     moment_cnn_s43=$C/moment_cnn/seed_43/test_evaluation/events.csv \
     moment_cnn_s44=$C/moment_cnn/seed_44/test_evaluation/events.csv \
     moment_detr_s42=$D/moment_detr/model_20261204_121825_19/events.csv \
     moment_detr_s1000=$D/moment_detr/model_20261204_151408_16/events.csv \
     moment_detr_s487398=$D/moment_detr/model_20261204_162151_18/events.csv \
     soter_detr=$D/soter_detr/model_20261205_174033_18/events.csv
   ```
8. **Figures:**
   `uv run python -m src.plot_model_comparison` and `uv run python -m src.plot_snr`.

### Report result → command → saved output

| Report item | Produced by | Saved output |
| --- | --- | --- |
| Fig. 1, best model metrics | step 8, `src.plot_model_comparison` | `results/model_comparison/metrics_for_best_models.png` (data: `runs/pooled_results_per_run.csv`) |
| Fig. 2, F1 vs SNR | steps 7–8, `src.signal_quality` + `src.plot_snr` | `results/signal_quality/f1_vs_snr_test.png`, `block_*.csv` |
| HSMM baseline numbers | step 6, `src.springer_baseline` | `results/springer_baseline/fcg_test/pooled.csv` |
| CNN test metrics (mean ± SD) | step 3 | `runs/cnn/cardiac/{soter,moment}_cnn/summary/mean_std_metrics.csv` |
| CNN calibration thresholds/margins | step 3, `src.cnn.calibrate` | `runs/cnn/cardiac/*_cnn/seed_*/calibration/postprocessing.json` |
| CNN ablation (waveform input) | step 5 | `runs/cnn/cardiac/waveform_cnn/summary/pooled_mean_std.csv` |
| DETR test metrics and ablation | step 4 | `runs/pooled_results_per_run.csv`, `runs/detr/cardiac/*/model_*/pooled_test.csv` |
| DETR fine-tuning (TLW, NECW, dims, TPE, upsampling) | step 4 with varied flags; plots from step 8 | `runs/pooled_results_per_run.csv` (validation rows), `results/model_comparison/metrics_for_{temporal_weight,no_event,hidden_dim,upsample_tpe}.png` |

## Project layout

| Location | Purpose |
| --- | --- |
| [src/foster_config.py](src/foster_config.py) | Shared subject splits, task settings, and polarity policy |
| [src/foster_dataset.py](src/foster_dataset.py), [preprocessing.py](src/preprocessing.py) | Component preprocessing and windowing |
| [src/soter/](src/soter/) | Shared frozen SOTER feature extraction for CNN and DETR heads |
| [src/cnn/](src/cnn/README.md) | CNN training, calibration, and prediction from cached embeddings or FCG waveforms |
| [src/detr/](src/detr/), [detr_pipeline.py](src/detr_pipeline.py) | DETR-style head and pipeline |
| [ground_truth/](ground_truth/README.md) | Annotation generation and review |
| [src/soter/cardiac_embedding_index/](src/soter/cardiac_embedding_index/README.md) | Shared SOTER embedding index; arrays distributed separately |
| [runs/](runs/README.md) | Saved experiment outputs included with the submission |

See the [experiment guide](docs/cnn_experiments/README.md) for the training plan,
individual commands, calibration, evaluation, and reporting.

## SOTER and temporal CNN

The [SOTER extractor](src/soter/prepare_features.py) turns overlapping FCG windows into frozen embeddings for downstream models. The
[cardiac embedding index](src/soter/cardiac_embedding_index/README.md) maps each window to its cached embedding.

The [temporal CNN](src/cnn/README.md) learns to detect S1 and S2 onsets from cached SOTER or MOMENT embeddings. The workflow trains the CNN head, calibrates its event detection settings on validation subjects, and evaluates the saved checkpoint and settings on held-out test subjects.

## DETR pipeline

The [DETR pipeline](src/detr_pipeline.py) learns to detect S1 and S2 onsets from cached SOTER and MOMENT embeddings or generates MOMENT embeddings if not present. The workflow trains the DETR head evaluating them on validation subjects, and stores the best model weights and metadata based on sum of S1 and S2 macro F1 on validation subjects. It can also just evaluate the saved model on validation, train, or test subjects. More detailed instructions and information on the head can be found in the [DETR README.md](src/detr/README.md).

## Respiratory event detection (future work)

The repository includes respiratory preprocessing and tools to generate and
review inspiration and expiration annotations. SOTER feature preparation and
CNN training also expose a respiratory task option. The reported CNN experiments
focus on cardiac S1/S2 detection. These respiratory components provide a starting
point for future experiments on breathing onset detection.

## Evaluation

[The shared evaluator](src/event_evaluation.py) accepts prediction and annotation
DataFrames with columns `participant_id`, `event`, and `time_s`. Matching is
one-to-one within each subject and class, maximizing matches within tolerance and
then minimizing absolute timing error. The default tolerance is ±50 ms.

Report precision, recall, and F1 separately for S1/S2, both pooled across events and
averaged equally across subjects. Optional MAE measures absolute timing error in
milliseconds among correctly matched events only; misses and false positives are
excluded. Test subjects are reserved for evaluation after model and postprocessing
settings are fixed. [EvaluationConfig](src/evaluation_config.py) controls subjects,
events, tolerance, and optional half-open intervals on the original time axis.

## Contributions

- **Anna Moskvina:** SOTER embeddings, SOTER+CNN, MOMENT+CNN (using cached embeddings), evaluation code.
- **Antonia Schroff:** Manual review tool and ground truth label creation, signal processing baseline, SNR evaluation.
- **Anna Valldeoriola Cardó:** MOMENT embeddings, preprocessing, MOMENT+DETR, SOTER+DETR (using cached embeddings), model comparison plots.
- **AI usage**: AI was used differently across team members: Anna VC minimised AI usage, while Anna M used it in this work mainly as a coding assistant for efficient coding, debugging and repository management. The review app for ground truth creation was  We planned, reviewed and ran everything ourselves.