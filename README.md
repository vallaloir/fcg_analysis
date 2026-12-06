# Forcecardiography with foundation models

This course project studies cardiac event detection from forcecardiography (FCG)
using frozen SOTER and MOMENT representations with CNN and DETR-style heads.
Reference events are PCG-derived S1/S2 onsets generated with an HSMM and manually
reviewed. Respiratory annotation and SOTER experiments are also supported.

## HOW TO RUN

1. Download `uv`. Instructions: https://docs.astral.sh/uv/getting-started/installation/.
2. Run `uv sync` to get the expected environment.
3. Run `uv run python -m <dot-separate file path from top directory without .py> <param1> <param2> ... <param n>` to run a given file.


MOMENT and SOTER require incompatible Transformers versions, so their dependencies are in mutually exclusive groups. Select the environment with `uv sync --group moment` or `uv sync --group soter`, and include the same group when running model-specific code:

```bash
uv run --group moment python -m <dot-separate file path from top directory without .py> <arguments>
uv run --group soter python -m <dot-separate file path from top directory without .py> <arguments>
```

## Setup and data

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
`uv sync`. Put FOSTER recordings in `FOSTER/FOSTER_dataset_CSV/subXXX.csv`.
Recordings contain `Time,ECG,PVDF,PZT,ACC,PCG,ERB`; annotations use `time_s,event`.
Raw recordings and downloaded embedding caches are not included in Git.

The optional `soter` and `moment` dependency groups use incompatible Transformers
versions; select one group at a time. Cached CNN training needs only base dependencies.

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
