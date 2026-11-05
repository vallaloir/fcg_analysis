import numpy as np
import torch
from tensordict import TensorDict
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.enums import Phase
from src.foster_config import (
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
        self.fm_patch_size = config.fm_patch_size
        # TODO: we could have different parameters for the different overlaps/window sizes and just adjust the functions below depending on what we want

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
                windowed_data = self.make_windows(
                    preprocessed_data,
                    int(self.window_in_s * self.s_freq),
                    int(self.stride * self.window_in_s * self.s_freq),
                )

        targets = None
        if self.target_transform:
            targets = self.target_transform(
                subject_id,
                self.labels,
                self.task,
                preprocessed_data.shape[0],
                self.s_freq,
                self.window_in_s,
                self.stride,
                self.fm_patch_size,
            )
        return windowed_data, targets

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
        labels = [*labels]  # To allow assignment

        signal_lengths = torch.tensor([len(s) for s in signals])
        label_lengths = torch.tensor([len(label) for label in labels])

        padded_signals = pad_sequence(
            [torch.tensor(s) for s in signals], batch_first=True, padding_value=np.nan
        ).float()
        # pad_sequence does not work with TensorDicts, so do it manually
        max_n_windows = label_lengths.max()
        for i, n_windows in enumerate(label_lengths):
            labels[i] = torch.stack(
                (
                    *labels[i],
                    *[
                        TensorDict(
                            {
                                "labels": torch.empty(labels[0][0]["labels"].shape),
                                "targets": torch.empty(labels[0][0]["targets"].shape),
                            }
                        )
                        for _ in range(max_n_windows - n_windows)
                    ],
                )
            )
        padded_labels = torch.stack(labels)

        return (
            padded_signals,
            signal_lengths,
            padded_labels,
            label_lengths,
        )
