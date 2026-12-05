# Forcecardiography with foundation models

This course project studies cardiac event detection from forcecardiography (FCG)
using frozen SOTER and MOMENT representations with CNN and DETR-style heads.
Reference events are PCG-derived S1/S2 onsets generated with an HSMM and manually
reviewed. Respiratory annotation and SOTER experiments are also supported.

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
| [src/cnn/](src/cnn/README.md) | Cache-only CNN training, calibration, and prediction |
| [src/detr/](src/detr/), [detr_pipeline.py](src/detr_pipeline.py) | DETR-style head and pipeline |
| [ground_truth/](ground_truth/README.md) | Annotation generation and review |
| [embedding_indexes/soter/cardiac/](embedding_indexes/soter/cardiac/README.md) | Shared SOTER embedding index; arrays distributed separately |
| [runs/](runs/README.md) | Saved experiment outputs included with the submission |

See the [experiment guide](docs/cnn_experiments/README.md) for the training plan,
individual commands, calibration, evaluation, and reporting.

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
