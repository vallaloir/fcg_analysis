# MOMENT cache adapter

The CNN reads one `<subject_id>.pt` float32 tensor per subject, shaped
`[windows, patch_positions, 1024]`. The matched cardiac cache uses 512 samples at
1 kHz, 256-sample stride, and eight-sample patches: 64 feature positions per window.
Window settings must match the supplied cache; changing arguments does not
regenerate embeddings.

Source timestamps determine resampled recording length and window alignment.
Padded tail windows are excluded, and evaluation excludes uncovered tails.
Embeddings are not flipped or signal-standardized again. Record their generation
settings with the dataset: matching shapes alone cannot verify preprocessing.

The adapter uses memory-mapped tensors and needs no MOMENT installation or model
weights. CNN training and inference are shared with SOTER. See the
[experiment guide](../../../docs/cnn_experiments/README.md) for commands.
