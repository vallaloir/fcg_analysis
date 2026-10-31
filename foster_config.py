from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from preprocessing import preprocess_subject

TRAIN_IDS = [
    21,
    # 23,
    13,
    28,
    7,
    29,
    24,
    32,
    # 8,
    6,
    20,
    # 39,
    37,
    3,
    17,
    19,
    # 36,
    11,
    18,
    31,
    2,
    14,
    # 35,
    4,
    10,
    12,
    40,
    26,
    16,
    9,
    1,
    34,
    22,
    5,
    33,
]
TEST_IDS = [25, 15, 27, 30, 38]


@dataclass
class FOSTERConfig:
    parameters_file: str = "Info_SG_foster.xlsx"
    data_dir: str = "FOSTER/FOSTER_dataset_CSV"
    labels: str = "ground_truth/labels_reviewed"
    transform: Callable[[int, str, str], tuple[np.array]] | None = preprocess_subject
    target_transform: Callable[[any], np.array] | None = None
