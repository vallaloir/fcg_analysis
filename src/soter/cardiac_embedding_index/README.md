# Cardiac SOTER embedding index

An index of 58,056 frozen embeddings: 40,820 training windows (24 subjects),
8,278 validation windows (5 subjects), and 8,958 test windows (5 subjects).
The index is tracked in Git; embedding arrays are distributed separately through
[Google Drive](https://drive.google.com/drive/folders/1wXpUf0JtCuu9ztsutJ9mjT_WhpCZC6ac).

| File | Contents |
| --- | --- |
| `windows.csv` | Subject, split, start/end times, and cache-relative embedding path |
| `window_events.csv` | Event classes and relative positions per window |
| `metadata.json` | Input settings, backbone identity, and time/class conventions |
| `subject_counts.csv` | Window counts per subject |

Inputs are HS_PZT at 1 kHz, with 512-sample windows and 256-sample stride.
Polarity correction and per-window standardization precede extraction.
Each float32 embedding has shape `[512, 384]`; do not flip or rescale it again.
Preserve the namespace/subdirectory structure when downloading the cache.
The shared extractor is `python -m src.soter.prepare_features`; its output is
independent of the downstream CNN or DETR head. See the
[preparation commands](../../../docs/cnn_experiments/README.md#prepare-soter-embeddings-when-needed).

```python
from pathlib import Path
import numpy as np
import pandas as pd

index = Path('src/soter/cardiac_embedding_index')
cache = Path('/path/to/feature_cache')
row = pd.read_csv(index / 'windows.csv').iloc[0]
embedding = np.load(cache / row.embedding_file, allow_pickle=False)
```

Classes are S1=0 and S2=1. Event positions are relative time divided by 0.512 s.
Windows are half-open; event-free windows have no rows in `window_events.csv`.
Overlapping windows may contain the same event. CNN targets are generated from
annotations; DETR can use the exported window events with its own no-event class.

Training/validation use complete regular-grid windows. Test windows may include a
final end-aligned window; use the stored starts. Reserved test IDs are 025, 015,
027, 030, 038. Keep subject splits separate and do not tune on test labels.
