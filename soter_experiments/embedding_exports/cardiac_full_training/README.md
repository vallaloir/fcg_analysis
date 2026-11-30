# Cardiac SOTER embedding index

An index of 58,056 cached windows: 40,820 from 24 training subjects, 8,278 from
5 validation subjects, and 8,958 from 5 test subjects. Test targets are for final
evaluation only. The embedding arrays are shared separately.

Download the [feature cache from Google Drive](https://drive.google.com/drive/folders/1wXpUf0JtCuu9ztsutJ9mjT_WhpCZC6ac).

| File | Contents |
| --- | --- |
| windows.csv | Subject, split, window positions, and embedding path |
| window_events.csv | Event classes and positions within each window |
| metadata.json | Input settings, backbone identity, and time conventions |
| subject_counts.csv | Expected and found windows per subject |

Inputs are HS_PZT at 1,000 Hz, 512-sample windows with a 256-sample step. Polarity
correction and per-window standardization were applied before feature extraction.
Each float32 embedding has shape `[512, 384]`. Do not flip or normalize it again.

## Load an example

Set the two paths for your computer. Embedding paths are relative to the cache
root, including the namespace directory; preserve that structure when copying it.

```python
from pathlib import Path
import numpy as np
import pandas as pd
import torch

export = Path('soter_experiments/embedding_exports/cardiac_full_training')
cache = Path('/path/to/feature_cache')
windows = pd.read_csv(export / 'windows.csv')
events = pd.read_csv(export / 'window_events.csv')

row = windows.loc[windows.split == 'train'].iloc[0]
embedding = torch.from_numpy(
    np.load(cache / row.embedding_file, allow_pickle=False)
)  # [512, 384]
targets = events.loc[events.window_id == row.window_id]
classes = torch.tensor(targets.class_id.to_numpy(), dtype=torch.long)
positions = torch.tensor(targets.position.to_numpy(), dtype=torch.float32)
```

Classes are S1=0 and S2=1. `position` is relative time divided by the 0.512-second
window duration. Windows include their start and exclude their end. Event-free
windows have no target rows; overlapping windows can contain the same event.
DETR defines its own no-event class and target collation.

Pass the embeddings to your projection/DETR head. No raw recordings, SOTER weights,
or original CNN head are needed. Keep the supplied subject splits separate.

Test subjects are 025, 015, 027, 030, and 038. Their windows follow prediction
selection, including a final end-aligned window where needed; train/validation
windows follow the regular grid. Use the supplied start positions rather than
assuming every adjacent window is exactly 256 samples apart.

This export requires the updated cache containing all 58,056 arrays. If sharing
through the download link, ensure that copy also includes the test entries.
