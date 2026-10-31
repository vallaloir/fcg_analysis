import pandas as pd
from torch.utils.data import Dataset

from enums import Phase
from foster_config import (
    TEST_IDS,
    TRAIN_IDS,
    FOSTERCardiacConfig,
    FOSTERRespiratoryConfig,
)

# from sklearn.model_selection import train_test_split


class FOSTERDataset(Dataset):
    def __init__(
        self, config: FOSTERCardiacConfig | FOSTERRespiratoryConfig, phase: Phase
    ):
        # Code to generate the random test and train-validation splits
        # (no random seed, so exact same splits are probably not obtained again)
        # params = pd.read_excel(config.parameters_file)
        # TRAIN_IDS, TEST_IDS = train_test_split(
        #     params["#ID sub"].values, shuffle=True, test_size=1/8
        # )
        self.phase = phase
        self.ids = TEST_IDS if phase == Phase.Test else TRAIN_IDS
        self.len = len(self.ids)
        self.params_filename = config.parameters_file
        self.data_dir = config.data_dir
        self.labels = config.labels
        self.device = config.device
        self.transform = config.transform
        self.make_windows = config.make_windows
        self.target_transform = config.target_transform
        self.window_in_s = config.window_in_s
        self.s_freq = config.resampling_frequency
        self.task = config.task
        
    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        subject_id = self.ids[idx]
        if self.transform:
            preprocessed_data = self.transform(
                subject_id,
                self.params_filename,
                self.data_dir,
                self.s_freq,
                self.device,
                self.task,
            )
            if self.make_windows:
                self.make_windows(
                    preprocessed_data, int(self.window_in_s * self.s_freq), 0
                )

        label = None
        if self.target_transform:
            label = self.target_transform(self.labels[idx])
        return preprocessed_data, label
