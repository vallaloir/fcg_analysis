# Ground-truth events

Annotations are generated automatically and reviewed manually. Cardiac S1/S2
onsets come from PCG; respiratory inspiration/expiration onsets come from ERB.
Each annotation CSV contains `time_s,event`, on the source recording's `Time` axis.
Reviewed files are stored in `labels_reviewed/subXXX.csv`.

## Generate and review

Run from the repository root with recordings under
`FOSTER/FOSTER_dataset_CSV/subXXX.csv`:

```bash
uv run python -m ground_truth.make_labels
uv run python -m ground_truth.review
```

Generation accepts `--data-dir`, `--out-dir`, and `--subjects`. Automatic outputs
are written to `ground_truth/labels/`. Review opens `http://127.0.0.1:8765`;
`--port` and `--no-browser` configure the server. Reviewed edits autosave to
`labels_reviewed/`, and completion status is recorded in `status.json` there.
Generating labels does not overwrite reviewed annotations.

## Methods

- Cardiac: mean removal and 50 Hz harmonic rejection, resampling to 200 Hz, and
  Springer HSMM segmentation on 60-second windows every 5 seconds. Onsets supported
  by at least half of their covering windows are retained.
- Respiratory: Savitzky–Golay filtering at the native rate (order 21, four-second
  frame), resampling to 100 Hz, and mean removal. Extrema are detected on overlapping
  45-second windows; troughs mark inspiration and following peaks mark expiration.
  The detector uses prominence relative to window IQR.

There is no automatic signal-quality gating; manual review is required.

## Review controls

| Control | Action |
| --- | --- |
| Wheel / drag background | Zoom / pan |
| `F` or double-click | Fit recording |
| Click / drag a mark | Select / move an annotation |
| Arrow keys | Move selected annotation; Shift/Alt change step size |
| `I` / `O` | Add inspiration / expiration |
| `1` / `2` | Add S1 / S2 |
| `Delete` / `Z` | Delete / undo |
| `Tab` / `Enter` | Switch review step / mark step complete |
| `N` / `P` / `J` | Next subject / previous subject / next flagged issue |

The review tool flags repeated event classes and unusual cardiac intervals.
Display caches under `FOSTER/` are local and ignored by Git.
