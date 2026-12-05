# Saved runs

This directory is trackable for the project submission. Final CNN runs use:

```text
cnn/cardiac/
  soter_cnn/seed_42/   seed_43/   seed_44/
  moment_cnn/seed_42/  seed_43/   seed_44/
```

Keep each run's `best_head.pt`, `config.json`, `manifest.csv`, `history.csv`,
`training_summary.json`, calibration policy/search results, and evaluation CSVs.
The small head checkpoint permits reuse without retraining. Optional saved score
arrays support detailed prediction inspection but increase repository size.

Downloaded foundation-model weights, raw recordings, and embedding caches remain
outside this folder and ignored by Git. Include only completed submission runs;
use the ignored local experiment folders for temporary checks. Commands are in
the [experiment guide](../docs/cnn_experiments/README.md).
