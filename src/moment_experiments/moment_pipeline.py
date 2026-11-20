import os
import random
from typing import Literal

import numpy as np
from momentfm import MOMENTPipeline
from torch import backends, cuda, manual_seed, nn, optim, utils
from torch.utils.data import DataLoader

from src.enums import Task
from src.foster_config import FOSTERCardiacConfig, FOSTERRespiratoryConfig
from src.foster_dataset import FOSTERDataset
from src.moment_experiments.detr_head import DETRHead, detr_loss
from src.moment_experiments.moment_backbone import MomentBackbone

HEAD_TYPE = Literal["detr", "dense"]


def control_randomness(seed: int = 42) -> None:
    """Function to control randomness in the code.

    PARAMS
    ------
    seed : in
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
) -> tuple[DataLoader, DataLoader]:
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
    test_loader : DataLoader
        Data loader to load the testing data
    """
    # TODO: we might want a specific validation set for LoRA, then we should adapt what the train_loader loads, otherwise we don't need it
    args = (
        FOSTERCardiacConfig(fm_patch_size=fm_patch_size)
        if task == Task.Cardiac
        else FOSTERRespiratoryConfig(fm_patch_size=fm_patch_size)
    )

    # Create dataloader for training and testing
    train_dataset = FOSTERDataset(args, phase="train")
    test_dataset = FOSTERDataset(args, phase="test")

    train_loader = utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True, collate_fn=train_dataset.collate_fn
    )
    test_loader = utils.data.DataLoader(
        test_dataset, batch_size=2, shuffle=False, collate_fn=test_dataset.collate_fn
    )
    return train_loader, test_loader


def main():
    # Variables to be converted to arguments
    head_type: HEAD_TYPE = "detr"
    task: Task = Task.Cardiac
    upsample: bool = False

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
    train_loader, test_loader = get_dataset_loaders(
        task,
        1 if upsample else model.backbone.moment.patch_len,
    )
    ## generate_no_event_window contains the logic to know how many
    ## potential events there can be in a window
    no_event_window_labels = train_loader.dataset.generate_no_event_window()["labels"]
    model.define_max_number_of_events_in_window(no_event_window_labels.shape[0])

    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=1e-4,
    )

    for x, x_lengths, targets, target_lengths, subject_ids in train_loader:
        x = x.to(device)
        targets = targets.to(device)
        # TODO: needs to be completely tested but should work
        # print(
        #     targets.device,
        #     targets[0].device,
        #     targets[0][0].device,
        #     type(targets),
        #     type(targets[0]),
        #     type(targets[0][0]),
        # )

        outputs = model(x, subject_ids)
        print("got outputs")
        loss = loss_fn(outputs, targets, no_event_window_labels[0])
        print("got loss")
        if head_type == "detr":
            loss = loss["loss"]

        optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        print("completed step")


if __name__ == "__main__":
    main()
