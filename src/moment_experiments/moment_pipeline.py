import os
import random
from datetime import datetime
from time import time
from typing import Literal

import numpy as np
import pandas as pd
from momentfm import MOMENTPipeline
from torch import backends, cuda, manual_seed, nn, no_grad, optim, save, utils
from torch.utils.data import DataLoader

from src.enums import Phase, Task
from src.foster_config import TRAIN_IDS, FOSTERCardiacConfig, FOSTERRespiratoryConfig
from src.foster_dataset import FOSTERDataset
from src.moment_experiments.detr_head import DETRHead, detr_loss
from src.moment_experiments.moment_backbone import MomentBackbone

HEAD_TYPE = Literal["detr", "dense"]


def control_randomness(seed: int = 42) -> None:
    """Function to control randomness in the code.

    PARAMS
    ------
    seed : int
        Seed to be set
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    manual_seed(seed)
    cuda.manual_seed(seed)
    backends.cudnn.deterministic = True
    backends.cudnn.benchmark = False


def load_model(
    head_type: HEAD_TYPE, device: Literal["cpu", "cuda"], upsample: bool
) -> DETRHead:
    """TODO"""
    moment = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-large",
        model_kwargs={"task_name": "embedding"},
    )
    moment.init()
    moment_dim = moment.config.d_model

    # Shared backbone for DETR
    backbone_detr = MomentBackbone(
        moment_model=moment,
        moment_dim=moment_dim,
        freeze_moment=True,
        upsample=upsample,
    )

    if head_type == "detr":
        model_detr = DETRHead(
            backbone=backbone_detr,
            hidden_dim=128,
        )

        model = model_detr.to(device)
    else:
        raise NotImplementedError("Dense head is not implemented yet")

    return model


def get_dataset_loaders(
    task: Task, fm_patch_size: int
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Defines the data loaders for training and testing.

    PARAMS
    ------
    task : Task
        For which task should the data loaders load the data,
        especially for labels
    fm_patch_size : int
        Number of ms in a patch in the foundation model

    RETURN
    ------
    data_loader : DataLoader
        Data loader to load the training data
    val_loader : DataLoader
        Data loader to load the validation data
    test_loader : DataLoader
        Data loader to load the testing data
    """
    args = (
        FOSTERCardiacConfig(fm_patch_size=fm_patch_size, window_in_s=10, overlap=0.1)
        if task == Task.Cardiac
        else FOSTERRespiratoryConfig(
            fm_patch_size=fm_patch_size, window_in_s=10, overlap=0.1
        )
    )

    # Create dataloader for training and testing
    train_dataset = FOSTERDataset(args, phase=Phase.Train)
    val_dataset = FOSTERDataset(args, phase=Phase.Validation)
    test_dataset = FOSTERDataset(args, phase=Phase.Test)

    train_loader = utils.data.DataLoader(
        train_dataset, batch_size=1, shuffle=True, collate_fn=train_dataset.collate_fn
    )
    val_loader = utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=True, collate_fn=val_dataset.collate_fn
    )
    test_loader = utils.data.DataLoader(
        test_dataset, batch_size=1, shuffle=False, collate_fn=test_dataset.collate_fn
    )
    return train_loader, val_loader, test_loader


def main():
    # Variables to be converted to arguments
    head_type: HEAD_TYPE = "detr"
    task: Task = Task.Cardiac
    upsample: bool = False

    control_randomness()

    device = "cuda" if cuda.is_available() else "cpu"
    model = load_model(head_type, device, upsample)
    loss_fn = (
        detr_loss
        if head_type == "detr"
        else NotImplementedError("Loss for dense model not implemented")
        # else lambda args: focal_loss(*args, alpha=[0.05, 0.475, 0.475], gamma=2.0)
    )

    # Initialise data loaders to be able to complete
    # the initialisation of the model before defining the optimiser
    train_loader, val_loader, test_loader = get_dataset_loaders(
        task,
        1 if upsample else model.backbone.moment.patch_len,
    )
    ## generate_no_event_window contains the logic to know how many
    ## potential events there can be in a window
    no_event_window_labels = train_loader.dataset.generate_no_event_window()["labels"]
    model.define_max_number_of_events_in_window(no_event_window_labels.shape[0])
    no_event_label = no_event_window_labels[0]

    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, threshold=0.001, min_lr=1e-6
    )

    models_dir = "src/moment_experiments/saved_models/"
    os.makedirs(models_dir, exist_ok=True)
    n_steps = 100
    train_losses = np.zeros((n_steps,))
    val_losses = np.zeros((n_steps,))
    best_val_loss = np.inf
    n_train_subjects = len(train_loader.dataset)
    n_val_subjects = len(val_loader.dataset)
    train_time_cost = np.zeros((n_steps, n_train_subjects))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for step in range(n_steps):
        epoch_start_time = time()
        other_train_losses = []
        other_val_losses = []
        # TRAINING
        model.train(True)
        train_loss = 0
        for x, x_lengths, targets, target_lengths, subject_ids in train_loader:
            x = x.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(x, subject_ids)
            loss = loss_fn(outputs, targets, no_event_label)
            n_events_in_subject = (targets["labels"] != no_event_label).sum().item()
            if head_type == "detr":
                other_train_losses.append(
                    (
                        loss["loss_class"].item() / n_events_in_subject,
                        loss["loss_time"].item() / n_events_in_subject,
                    )
                )
                train_time_cost[step, TRAIN_IDS.index(subject_ids[0])] = loss[
                    "used_time_cost"
                ]
                loss = loss["loss"]

            loss.backward()
            train_loss += loss.item() / n_events_in_subject

            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # print("Gradient norm:", grad.item())
            optimizer.step()

        train_losses[step] = train_loss / n_train_subjects

        # VALIDATION
        model.eval()
        val_loss = 0
        with no_grad():
            for x, x_lengths, targets, target_lengths, subject_ids in val_loader:
                x = x.to(device)
                targets = targets.to(device)
                outputs = model(x, subject_ids)
                loss = loss_fn(outputs, targets, no_event_label)
                n_events_in_subject = (targets["labels"] != no_event_label).sum().item()
                if head_type == "detr":
                    other_val_losses.append(
                        (
                            loss["loss_class"].item() / n_events_in_subject,
                            loss["loss_time"].item() / n_events_in_subject,
                        )
                    )
                    loss = loss["loss"]
                val_loss += loss.item() / n_events_in_subject
        val_losses[step] = val_loss / n_val_subjects
        scheduler.step(val_losses[step])

        with open(f"{models_dir}run_{timestamp}.log", "a") as f:
            other_train_losses_str = (
                f" (class: {sum(loss[0] for loss in other_train_losses) / n_val_subjects}, time: {sum(loss[1] / n_val_subjects for loss in other_train_losses)})"
                if head_type == "detr"
                else ""
            )
            other_val_losses_str = (
                f" (class: {sum(loss[0] for loss in other_val_losses) / n_val_subjects}, time: {sum(loss[1] / n_val_subjects for loss in other_val_losses)})"
                if head_type == "detr"
                else ""
            )
            print(
                f"LOSS train: {train_losses[step]}{other_train_losses_str} validation: {val_losses[step]}{other_val_losses_str} for epoch {step + 1}/{n_steps} in {time() - epoch_start_time} s with LR {optimizer.param_groups[0]['lr']}",
                file=f,
            )

        # Save best model
        if val_losses[step] < best_val_loss:
            best_val_loss = val_losses[step]
            model_path = f"{models_dir}model_{timestamp}_{step}.pt"
            save(
                {
                    "backbone": "moment",
                    "head": head_type,
                    "upsample": upsample,
                    "max_events_in_window": no_event_window_labels.shape[0],
                    "weights": model.state_dict(),
                },
                model_path,
            )

    pd.DataFrame({"train_loss": train_losses, "val_loss": val_losses}).to_csv(
        f"{models_dir}loss_detr_{timestamp}.csv", index=False
    )
    pd.DataFrame(train_time_cost, columns=TRAIN_IDS).to_csv(
        f"{models_dir}time_cost_train_{timestamp}.csv", index=False
    )


if __name__ == "__main__":
    main()
