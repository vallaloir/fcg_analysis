# MOMENT + CNN cardiac results

Three independent runs (seeds 42, 43, 44), with full recordings, frozen MOMENT
embeddings, and a trained temporal CNN. Checkpoints were selected by validation
loss; postprocessing was calibrated separately on validation subjects. Test events
use ±50 ms matching. MAE includes correctly matched events only.

## Pooled test results

Mean ± sample standard deviation (ddof=1) across the three seeds:

| Event | F1 | Matched-event MAE (ms) |
| --- | --- | --- |
| S1 | 0.9557 ± 0.0027 | 15.7573 ± 1.0716 |
| S2 | 0.9380 ± 0.0054 | 13.6927 ± 1.0569 |

Individual metrics and subject-macro summaries are in `summary/`; each seed folder
contains its head, configuration, subject manifest, history, calibration policy,
and evaluation tables. Summary CSVs retain precision, recall, F1, and MAE separately
for each event and averaging method. All runs use identical settings apart from
seed and output path, and identical test subjects and evaluated intervals.

Dense score arrays (`*.npz`) are kept locally and omitted from Git. Reports retain
their original local score paths. Recreating those arrays requires source recordings
and the external embedding cache.

## Reproduction reference

The code inspected during evaluation and summary generation was at revision
`8fcfaf8e9a2a567b853a6a2de1d75a00976e9d18`. This is a working-tree reference;
the saved training artifacts do not record a training-time Git revision. Unlike
the earlier SOTER runs, this revision includes the validation-label corrections
for sub008 and sub024. See the SOTER results README for its annotation reference.
The supplied MOMENT cache preprocessing provenance still requires provider
confirmation, as recorded in each run configuration.

See the [experiment guide](../../../../docs/cnn_experiments/README.md) for commands.
