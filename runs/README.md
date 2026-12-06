# Saved runs

This directory is trackable for the project submission. Final CNN runs use:

- [SOTER CNN](cnn/cardiac/soter_cnn/README.md) (seeds 42, 43, and 44)
- [MOMENT CNN](cnn/cardiac/moment_cnn/README.md) (seeds 42, 43, and 44)
- [Waveform CNN baseline](cnn/cardiac/waveform_cnn/) (seeds 42, 43, and 44)

Keep each run's `best_head.pt`, `config.json`, `manifest.csv`, `history.csv`,
`training_summary.json`, calibration policy/search results, and evaluation CSVs.
The small head checkpoint permits reuse without retraining. Optional saved score
arrays support detailed prediction inspection but increase repository size.

Downloaded foundation-model weights, raw recordings, and embedding caches remain
outside this folder and ignored by Git. Include only completed submission runs;
use the ignored local experiment folders for temporary checks. Commands are in
the [experiment guide](../docs/cnn_experiments/README.md).

Final DETR runs use:
```text
detr/cardiac/
  soter_detr/model_{run version}
  moment_detr/seed_{run version}
```

It allows to see the result of each run (which can also be found in
`pooled_results_per_run.csv` more cleanly) and also the best models contain the
`events.csv` with the predicted events from that model for the test set. The
best DETR models are distributed via
[Google Drive](https://drive.google.com/drive/folders/14LBSt4rSXYdzZ1lmK9ek4SHcEwInm1ia?usp=drive_link)
since some are too large otherwise.
