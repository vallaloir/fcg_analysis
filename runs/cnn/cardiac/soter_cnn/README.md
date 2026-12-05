# SOTER + CNN cardiac results

Three independent runs (seeds 42, 43, 44), with full recordings, frozen SOTER
embeddings, and a trained temporal CNN. Checkpoints were selected by validation
loss; postprocessing was calibrated separately on validation subjects. Test events
use ±50 ms matching. MAE includes correctly matched events only.

## Pooled test results

Mean ± sample standard deviation across the three seeds:

| Event | F1 | Matched-event MAE (ms) |
| --- | --- | --- |
| S1 | 0.9431 ± 0.0079 | 17.3771 ± 1.4612 |
| S2 | 0.9344 ± 0.0072 | 15.2298 ± 0.1640 |

Individual metrics and subject-macro summaries are in `summary/`; each seed folder
contains its head, configuration, subject manifest, history, calibration policy,
and evaluation tables. Dense score arrays (`*.npz`) are kept locally and omitted
from Git. Reports retain their original local score paths. Recreating those arrays
requires source recordings and the external embedding cache.

## Reproduction reference

These runs were completed with the project at revision
`2fa135312faa60e7a89fb7e4f51f5c3383107b4a`. They predate validation-label corrections
for sub008 and sub024 in `87bd548`. Use the annotation files from the reproduction
revision to reproduce training/validation selection and calibration exactly.
The incoming correction did not change the five test-subject annotation files.
The saved results and policies are retained as originally produced.

See the [experiment guide](../../../../docs/cnn_experiments/README.md) for commands.
