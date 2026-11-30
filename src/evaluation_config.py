"""Evaluation policy, independent of model inputs and calibration settings."""
from dataclasses import dataclass
import math

from src.enums import Phase, Task


@dataclass(frozen=True)
class EvaluationConfig:
    task: Task = Task.Cardiac
    phase: Phase = Phase.Validation
    tolerance_ms: float = 50.
    # Explicit IDs support subsets and the subject split saved with a checkpoint.
    subjects: tuple[int, ...] | None = None
    # Absolute timestamps in the original recording's time axis; end is excluded.
    # Use (recording_start, recording_start + 300) for its first five minutes.
    # None evaluates the full supplied recording; callers must provide full coverage.
    intervals: tuple[tuple[float, float], ...] | None = None
    # Timing MAE uses only same-class matches within tolerance, in milliseconds.
    include_mae: bool = False

    def __post_init__(self):
        if not isinstance(self.task, Task) or not isinstance(self.phase, Phase):
            raise ValueError('Use Task and Phase enum values')
        if not math.isfinite(self.tolerance_ms) or self.tolerance_ms < 0:
            raise ValueError('Tolerance must be finite and nonnegative')
        if self.subjects is not None and (not self.subjects or
                len(set(self.subjects)) != len(self.subjects) or
                any(type(s) is not int or s < 1 for s in self.subjects)):
            raise ValueError('Subjects must be distinct positive integer IDs')
        if self.intervals is None:
            return
        if not self.intervals:
            raise ValueError('Specify at least one evaluation interval')
        previous_end = -math.inf
        for begin, end in sorted(self.intervals):
            if not math.isfinite(begin) or not math.isfinite(end) or end <= begin or begin < previous_end:
                raise ValueError('Intervals must be finite, nonempty, and nonoverlapping')
            previous_end = end

    @property
    def events(self):
        return self.task.value

    @property
    def subject_ids(self):
        if self.subjects is not None:
            return self.subjects
        from src.foster_config import TRAIN_IDS, VAL_IDS, TEST_IDS
        return tuple({Phase.Train: TRAIN_IDS, Phase.Validation: VAL_IDS, Phase.Test: TEST_IDS}[self.phase])
