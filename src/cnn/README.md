# Temporal CNN

A shared CNN detects event onsets from frozen SOTER or MOMENT embeddings.
Training, calibration, and prediction read existing caches; they do not load a
foundation model or compute missing embeddings. SOTER extraction is a separate step.

```text
Cached embeddings → CNN event scores → overlap averaging → event timestamps
```

| Module | Responsibility |
| --- | --- |
| [train.py](train.py) | Training, validation-loss early stopping, best checkpoint |
| [head.py](head.py) | LayerNorm, feature projection, temporal convolution, BCE loss |
| [cached_data.py](cached_data.py) | Shared cache dataset and timing/target alignment |
| [targets.py](targets.py) | Sample-level Gaussian event targets |
| [calibrate.py](calibrate.py) | Validation-only sound-threshold and class-margin fitting |
| [predict.py](predict.py) | Cached-window scoring and optional timestamp evaluation |
| [postprocessing.py](postprocessing.py) | Hann merging, peak detection, event assignment |
| [soter/](soter/) | CNN adapter for indexed SOTER arrays |
| [../soter/](../soter/) | Shared frozen SOTER extraction, preprocessing, and disk cache |
| [moment/](moment/README.md) | Subject-tensor cache adapter |

The head projects each embedding to 64 features with a kernel-1 convolution, then
uses a kernel-7 temporal convolution and two output channels. MOMENT patch logits
are linearly interpolated to the sample grid. With the matched 512-sample cardiac
windows, SOTER has 512 feature positions and MOMENT has 64; the same kernel therefore
spans different physical durations.

Overlapping probabilities use Hann weights with floor 0.05. Cardiac postprocessing
detects peaks in the maximum channel score, then assigns S1 when `S1_score − S2_score`
reaches the calibrated cutoff, otherwise S2. Default separation is 150 ms, with no
smoothing. Calibration fits validation data only and saves a checkpoint-bound policy.

See the [experiment guide](../../docs/cnn_experiments/README.md) for commands and
the manual six-run plan. [Run outputs](../../runs/README.md) include settings,
splits, checkpoints, histories, policies, and evaluation tables. Shared FOSTER
preprocessing and timestamp evaluation remain outside this package.
