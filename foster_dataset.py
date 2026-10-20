import pandas as pd
from torch.utils.data import Dataset


class FOSTERDataset(Dataset):
    # TODO: add phase
    def __init__(
        self, parameters_file, data_dir, labels, transform=None, target_transform=None
    ):
        self.len = pd.read_excel(parameters_file).shape[0]
        self.params_filename = parameters_file
        self.data_dir = data_dir
        self.labels = labels
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        if self.transform:
            preprocessed_data = self.transform(
                idx + 1, self.params_filename, self.data_dir
            )
        if self.target_transform:
            label = self.target_transform(self.labels[idx])
        return preprocessed_data, label
