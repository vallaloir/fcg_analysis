"""Code adapted from https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/ptbxl_classification.ipynb.
It should be our starting code for zero-shot and maybe fine-tuning."""

import os
import random

import numpy as np
import torch
from momentfm import MOMENTPipeline
from momentfm.models.statistical_classifiers import fit_svm
from torch.utils.data import DataLoader
from tqdm import tqdm

from foster_config import (
    FOSTERCardiacConfig,
    FOSTERRespiratoryConfig,
    Task,
)
from foster_dataset import FOSTERDataset


def control_randomness(seed: int = 42):
    """Function to control randomness in the code."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model():
    """
    Loads the model.

    RETURN
    ------
    model : MOMENTPipeline
        Loaded model to do zero-shot classification
    """
    # Basic classification example
    # model = MOMENTPipeline.from_pretrained(
    #     "AutonLab/MOMENT-1-large",
    #     model_kwargs={"task_name": "classification", "n_channels": 1, "num_class": 2},
    # )
    # Example from PTB-XL pipeline # TODO: needs to be adjusted for our case
    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-large",
        model_kwargs={
            "task_name": "classification",
            "n_channels": 12,  # number of input channels
            "num_class": 5,
            "freeze_encoder": True,  # Freeze the patch embedding layer
            "freeze_embedder": True,  # Freeze the transformer encoder
            "freeze_head": False,  # The linear forecasting head must be trained
            ## NOTE: Disable gradient checkpointing to supress the warning when linear probing the model as MOMENT encoder is frozen
            "enable_gradient_checkpointing": False,
            # Choose how embedding is obtained from the model: One of ['mean', 'concat']
            # Multi-channel embeddings are obtained by either averaging or concatenating patch embeddings
            # along the channel dimension. 'concat' results in embeddings of size (n_channels * d_model),
            # while 'mean' results in embeddings of size (d_model)
            "reduction": "mean",
        },
    )
    model.init()
    return model


def get_dataset_loaders(task: Task) -> tuple[DataLoader, DataLoader]:
    """
    Defines the data loaders for training and testing.

    RETURN
    ------
    data_loader : DataLoader
        Data loader to load the training data
    test_loader : DataLoader
        Data loader to load the testing data
    """
    # TODO: we might want a specific validation set for LoRA, then we should adapt what the train_loader loads, otherwise we don't need it
    args = FOSTERCardiacConfig() if task == Task.Cardiac else FOSTERRespiratoryConfig()

    # Create dataloader for training and testing
    train_dataset = FOSTERDataset(args, phase="train")
    test_dataset = FOSTERDataset(args, phase="test")

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=5, shuffle=True, collate_fn=train_dataset.collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=5, shuffle=False, collate_fn=test_dataset.collate_fn
    )
    return train_loader, test_loader


def get_timeseries(dataloader: DataLoader, agg="mean"):
    """
    Example on how to get the data and labels and what each are as of now for cardiac task
    """
    with torch.no_grad():
        for (
            padded_signal,
            original_signal_lengths,
            padded_labels,
            original_label_lenghts,
        ) in tqdm(dataloader, total=len(dataloader)):
            # padded_signal = padded windowed and resampled data for the batch, remember: no stride is applied on it, only labels have stride
            n_labels_in_task = len(dataloader.dataset.task.value)
            # The following line leads to subject_idxs = [subject_idxs_s1, subject_idxs_s2]
            subject_idxs = [
                subject_idxs % dataloader.batch_size
                for subject_idxs in padded_labels[:n_labels_in_task]
            ]  # % batch_size needed because otherwise they would be the dataset index, not starting from 0
            # The following line leads to window_idxs = [window_idxs_s1, window_idxs_s2]
            window_idxs = padded_labels[n_labels_in_task : n_labels_in_task * 2]
            # The following line leads to event_idxs = [event_idxs_s1, event_idxs_s2], i.e. sample index within the window
            event_idxs = padded_labels[n_labels_in_task * 2 :]
            # If needed to put all in a flattened array, the final sample indices would be e.g. for S1:
            # flattened_s1 = np.sign(event_idxs_s1) * ((np.where(np.diff(subject_idxs_s1) != 0)[0] + 1)[subject_idxs_s1] + window_idxs_s1 * dataloader.dataset.window_in_s * dataloader.dataset.s_freq + event_idxs_s1)
            # flattened_s1 = flattened_s1[flattened_s1 >= 0] -> since the padded event_idxs are -1, they are easy to detect and remove
            # To get this flattened version from the model to be able to pass it to loss: torch.gather(model_output.flatten(), 0, flattened_s1). However, this does not consider tolerance.
            # Therefore, we may want to get output_idxs = torch.where(torch.isclose(model_output.flatten(), 1)) and then somehow search whether there is an index at +-25 ms (now =samples because 1000 Hz) for the event, e.g.:
            # ((flattened_s1 - 25 <= output_idxs) & (output_idxs <= flattened_s1 + 25)) but we also need to add any index that is not found in output_idxs but is in flattened_s1
            # so that we can have a complete comparison of found and not found events, then we can use any classification loss or score


def get_embeddings(model, device, reduction, dataloader: DataLoader):
    """
    labels: [num_samples]
    embeddings: [num_samples x d_model]
    """
    embeddings, labels = [], []
    model.to(device)
    model.eval()

    with torch.no_grad():
        for batch_x, batch_labels in tqdm(dataloader, total=len(dataloader)):
            # [batch_size x 12 x 512]
            batch_x = batch_x.to(device).float()
            # [batch_size x num_patches x d_model (=1024)]
            output = model(x_enc=batch_x, reduction=reduction)
            # mean over patches dimension, [batch_size x d_model]
            embedding = output.embeddings.mean(dim=1)
            embeddings.append(embedding.detach().cpu().numpy())
            labels.append(batch_labels)

    embeddings, labels = np.concatenate(embeddings), np.concatenate(labels)
    return embeddings, labels


def train_epoch(
    model, device, train_dataloader, criterion, optimizer, scheduler, reduction="mean"
):
    """
    Train only classification head
    """
    model.to(device)
    model.train()
    losses = []

    for batch_x, batch_labels in train_dataloader:
        optimizer.zero_grad()
        batch_x = batch_x.to(device).float()
        batch_labels = batch_labels.to(device)

        # note that since MOMENT encoder is based on T5, it might experiences numerical unstable issue with float16
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
            else torch.float32,
        ):
            output = model(x_enc=batch_x, reduction=reduction)
            loss = criterion(output.logits, batch_labels)
        loss.backward()

        optimizer.step()
        scheduler.step()
        losses.append(loss.item())

    avg_loss = np.mean(losses)
    return avg_loss


def evaluate_epoch(dataloader, model, criterion, device, reduction="mean"):
    model.eval()
    model.to(device)
    total_loss, total_correct = 0, 0

    with torch.no_grad():
        for batch_x, batch_labels in dataloader:
            batch_x = batch_x.to(device).float()
            batch_labels = batch_labels.to(device)

            output = model(x_enc=batch_x, reduction=reduction)
            loss = criterion(output.logits, batch_labels)
            total_loss += loss.item()
            total_correct += (output.logits.argmax(dim=1) == batch_labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = total_correct / len(dataloader.dataset)
    return avg_loss, accuracy


def main():
    model = load_model()
    control_randomness()
    train_loader, test_loader = get_dataset_loaders(Task.Cardiac)

    # Fit a SVM classifier on the averaged raw ECG signals
    train_embeddings, train_labels = get_timeseries(train_loader, agg="mean")
    clf = fit_svm(features=train_embeddings, y=train_labels)
    train_accuracy = clf.score(train_embeddings, train_labels)

    test_embeddings, test_labels = get_timeseries(test_loader)
    test_accuracy = clf.score(test_embeddings, test_labels)

    print("ACCURACY ON AVERAGED CHANNELS")
    print("-----------------------------")
    print(f"Train accuracy: {train_accuracy:.2f}")
    print(f"Test accuracy: {test_accuracy:.2f}")
    print()

    # set device to be 'cuda:0' or 'cuda' if you only have one GPU
    device = "cuda:0"
    reduction = "mean"
    train_embeddings, train_labels = get_embeddings(
        model, device, reduction, train_loader
    )
    clf = fit_svm(features=train_embeddings, y=train_labels)
    train_accuracy = clf.score(train_embeddings, train_labels)

    test_embeddings, test_labels = get_embeddings(model, device, reduction, test_loader)
    test_accuracy = clf.score(test_embeddings, test_labels)

    print("ACCURACY ON EMBEDDINGS")
    print("-----------------------------")
    print(f"Train accuracy: {train_accuracy:.2f}")
    print(f"Test accuracy: {test_accuracy:.2f}")
    print()

    # Train classification head only
    epoch = 5
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epoch * len(train_loader)
    )
    device = "cuda:3"

    # print("ACCURACY ON FINE-TUNING CLASSIFICATION HEAD")
    # print("-----------------------------")
    # for i in tqdm(range(epoch)):
    #     train_loss = train_epoch(
    #         model, device, train_loader, criterion, optimizer, scheduler
    #     )
    #     val_loss, val_accuracy = evaluate_epoch(val_loader, model, criterion, device)
    #     print(
    #         f"Epoch {i}, train loss: {train_loss}, val loss: {val_loss}, val accuracy: {val_accuracy}"
    #     )

    # test_loss, test_accuracy = evaluate_epoch(test_loader, model, criterion, device)
    # print(f"Test loss: {test_loss}, test accuracy: {test_accuracy}")


# For easier testing
if __name__ == "__main__":
    main()
