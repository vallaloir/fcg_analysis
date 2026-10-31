import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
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
        self.stride = config.stride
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
                # If wanted with stride: int(self.stride * self.window_in_s * self.s_freq)
                windowed_data = self.make_windows(
                    preprocessed_data, int(self.window_in_s * self.s_freq), 0
                )

        label = None
        if self.target_transform:
            window_idxs, event_idxs_in_window = self.target_transform(
                subject_id,
                self.labels,
                self.task,
                preprocessed_data.shape[0],
                self.s_freq,
                self.window_in_s,
                self.stride,
            )
            subject_idxs = [
                np.array([idx] * len(label_type)) for label_type in window_idxs
            ]
            label = [*subject_idxs, *window_idxs, *event_idxs_in_window]
        return windowed_data, label

    def collate_fn(self, batch) -> tuple[torch.tensor, list[torch.tensor], list[int]]:
        """Pads the signals and labels as needed so that they can be put into
        a tensor but returns the original lengths to be able to build masks if
        needed. The signal is padded with NaNs and the labels with -1.

        PARAMS
        ------
        batch : list[tuple[tuple[np.array], tuple[list[np.array]]]]
            List with tuples of signals and labels

        RETURN
        ------
        Padded signals and their original lengths, as well as the padded labels
        as needed and the lengths for each of the types of labels
        """
        signals, labels = zip(*batch)

        signal_lengths = torch.tensor([len(s) for s in signals])
        label_lengths = torch.tensor([[len(l) for l in lab] for lab in labels])

        padded_signals = pad_sequence(
            [torch.tensor(s) for s in signals], batch_first=True, padding_value=np.nan
        )
        all_subjects_per_label_type = [[] for label_type in labels[0]]
        for subject_labels in labels:
            for i, labels_in_type in enumerate(subject_labels):
                all_subjects_per_label_type[i].append(torch.tensor(labels_in_type))
        padded_labels = [
            pad_sequence(label_type, batch_first=True, padding_value=-1)
            for label_type in all_subjects_per_label_type
        ]

        return (
            padded_signals,
            signal_lengths,
            padded_labels,
            label_lengths,
        )
