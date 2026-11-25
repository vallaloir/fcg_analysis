from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from tensordict import TensorDict

from src.enums import Device, Task
from src.preprocessing import (
    make_windows_for,
    preprocess_labels,
    preprocess_subject,
)

SUBJECTS_TO_BE_INVERTED = [4, 6, 7, 9, 11, 20, 21, 22, 23, 24, 25, 35, 37]
TRAIN_IDS = [
    21,
    13,
    28,
    7,
    # 6,  # Excluded: problematic polarity consistency.
    20,
    # 39,  # Excluded: low signal quality.
    # 37,  # Excluded: problematic polarity consistency.
    3,
    17,
    36,
    18,
    31,
    2,
    14,
    35,
    4,
    10,
    12,
    40,
    26,
    16,
    9,
    # 1,  # Excluded: low signal quality.
    34,
    22,
    5,
    33,
]
VAL_IDS = [11, 8, 32, 23, 24]  # Excluded: 19 and 29 (low signal quality).
TEST_IDS = [25, 15, 27, 30, 38]


@dataclass
class FOSTERConfig:
    fm_patch_size: int
    parameters_file: str = "Info_SG_foster.xlsx"
    data_dir: str = "FOSTER/FOSTER_dataset_CSV"
    labels: str = "ground_truth/labels_reviewed"
    transform: Callable[[int, str, str, int, Device, Task], np.array] | None = (
        preprocess_subject
    )
    make_windows: Callable[[np.array, int, int], np.array] = make_windows_for
    target_transform: (
        Callable[
            [int, str, Task, int, int, float, float, int, Callable[[], TensorDict]],
            list[TensorDict],
        ]
        | None
    ) = preprocess_labels
    device: Device = Device.PZT
    window_in_s: float = 0.512
    overlap: float = 0.5  # Expected to be [0, 1)
    resampling_frequency: int = 1000  # Hz


@dataclass
class FOSTERCardiacConfig(FOSTERConfig):
    task: Task = Task.Cardiac


@dataclass
class FOSTERRespiratoryConfig(FOSTERConfig):
    task: Task = Task.Respiratory
    resampling_frequency = 20
