# Forcecardiography with foundation models

This course project studies cardiac event detection from forcecardiography (FCG)
using frozen SOTER and MOMENT representations with CNN and DETR-style heads.
Reference events are PCG-derived S1/S2 onsets generated with an HSMM and manually
reviewed. Respiratory annotation and SOTER experiments are also supported.

## HOW TO RUN

1. Download `uv`. Instructions: https://docs.astral.sh/uv/getting-started/installation/.
2. Run `uv sync` to get the expected environment.
3. Run `uv run <filename> <param1> <param2> ... <param n>` to run a given file.


MOMENT and SOTER require incompatible Transformers versions, so their dependencies are in mutually exclusive groups. Select the environment with `uv sync --group moment` or `uv sync --group soter`, and include the same group when running model-specific code:

```bash
uv run --group moment python <filename> <arguments>
uv run --group soter python <filename> <arguments>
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
| [src/cnn/](src/cnn/README.md) | Cache-only CNN training, calibration, and prediction |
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

## MOMENT EXPERIMENTS

The MOMENT pipeline uses FCG component extraction from [preprocessing.py](src/preprocessing.py) and the shared FOSTER dataset and configuration. The `get_dataset_loaders` function sets model-specific windowing parameters and creates training, validation, and test loaders from the shared subject lists.

[moment_pipeline.py](src/moment_experiments/moment_pipeline.py) trains a DETR head on MOMENT features, with sample-level features when `upsample=True` and patch-level features otherwise. The entry point configures the cardiac task and a frozen backbone, and runs training and validation loops. Model and task settings are configured in the entry point.

`src/moment_experiments/detr_head.py` defines the functionality for the DETR head, including a backbone model (`MomentBackbone` for now). The DETR head is based on a thin transformer architecture (2 encoder/postprocessing layers and 3 queries) with a classification and a temporal head. The classification head is a single linear layer to classify the detected events, it can predict up to $\lfloor\frac{0.3}{\text{s in window}}\rfloor + 1$ for the cardiac task, which by default is 2. 0.3 is considered as an upper limit for heart rate (i.e. 200 bpm). The temporal head is a MLP with a final sigmoid layer that predicts the normalised sample of the event classified by the classification head as a ratio between 0 and 1, with 1 corresponding to the last sample in the window.

`src/moment_experiments/moment_backbone.py` is now focused on MOMENT but it could easily be made generalisable to allow any foundation model. It may need adjustments in the forward method in that case. It allows to define whether the frozen model should be used or not and caches the embeddings in the first case, since it is not possible to obtain MOMENT embeddings on a CPU (even if using the frozen model only). It is also possible to define whether the returned embeddings are just at the patch level (8 samples in the case of MOMENT) or at sample level with the `upsample` parameter.

### Run a pipeline check

```bash
uv run --group moment python -m src.moment_experiments.moment_pipeline
```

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

## FOR CONTRIBUTORS

Install the recommended Ruff extension (charliermarsh.ruff) for linting and formatting and it is set so that it does it automatically on save.

Run `uv add <package>` to install a new package and `uv remove <package>` to uninstall it.

For model-specific dependencies, use `uv add --group soter <package>` or `uv add --group moment <package>`. Keep shared dependencies in the main project dependencies.
