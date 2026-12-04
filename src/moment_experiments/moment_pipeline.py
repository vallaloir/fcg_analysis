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
from src.evaluation_config import EvaluationConfig
from src.event_evaluation import evaluate_predictions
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
    head_type: HEAD_TYPE,
    device: Literal["cpu", "cuda"],
    upsample: bool,
    use_tpe: bool,
    hidden_dim: int,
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
        detr_dim=hidden_dim,
        freeze_moment=True,
        upsample=upsample,
    )

    if head_type == "detr":
        model_detr = DETRHead(
            backbone=backbone_detr,
            hidden_dim=hidden_dim,
            use_tpe=use_tpe,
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
    use_tpe: bool = False
    hidden_dim: int = 128

    control_randomness()

    device = "cuda" if cuda.is_available() else "cpu"
    model = load_model(head_type, device, upsample, use_tpe, hidden_dim)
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
    window_duration = val_loader.dataset.window_in_s
    overlap = val_loader.dataset.overlap
    ## generate_no_event_window contains the logic to know how many
    ## potential events there can be in a window
    no_event_window_labels = train_loader.dataset.generate_no_event_window()["labels"]
    n_patches_in_window = round(
        window_duration
        * train_loader.dataset.s_freq
        / train_loader.dataset.fm_patch_size
    )
    model.define_parameters_dependent_on_window_size(
        no_event_window_labels.shape[0], n_patches_in_window
    )
    no_event_label = no_event_window_labels[0].item()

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
    macro_f1_sums = np.zeros((n_steps,))
    best_f1_macro = 0
    n_train_subjects = len(train_loader.dataset)
    n_val_subjects = len(val_loader.dataset)
    train_time_cost = np.zeros((n_steps, n_train_subjects))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    s_freq = val_loader.dataset.s_freq
    DEFAULT_SUBJECT_LOSS = 5
    for step in range(n_steps):
        epoch_start_time = time()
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
                train_time_cost[step, TRAIN_IDS.index(subject_ids[0])] = loss[
                    "used_time_cost"
                ]
                loss = loss["loss"]

            loss.backward()
            # Add a default heavy subject loss if it could not be calculated
            train_loss += (
                loss.item() if ~np.isnan(loss.item()) else DEFAULT_SUBJECT_LOSS
            )

            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # print("Gradient norm:", grad.item())
            optimizer.step()

        train_losses[step] = train_loss / n_train_subjects

        # VALIDATION
        model.eval()
        all_pred_subjects = []
        all_pred_events = []
        all_pred_times = []
        all_target_subjects = []
        all_target_events = []
        all_target_times = []
        val_loss = 0
        with no_grad():
            for x, x_lengths, targets, target_lengths, subject_ids in val_loader:
                x = x.to(device)
                targets = targets.to(device)
                outputs = model(x, subject_ids)
                loss = loss_fn(outputs, targets, no_event_label)
                n_events_in_subject = (targets["labels"] != no_event_label).sum().item()
                if head_type == "detr":
                    loss = loss["loss"]
                val_loss += (
                    loss.item() if ~np.isnan(loss.item()) else DEFAULT_SUBJECT_LOSS
                )

                # Extract predictions and targets for evaluation
                first_second_per_window = (
                    np.arange(0, x.shape[1])[:, None]
                    * int((1 - overlap) * window_duration * s_freq)
                    / s_freq
                )
                subject_ids = np.array(subject_ids)
                logits, times = (
                    outputs["logits"].cpu().numpy(),
                    outputs["times"].cpu().numpy(),
                )

                all_events = logits.argmax(axis=-1)
                only_pred_events_mask = all_events != no_event_label
                pred_events = all_events[only_pred_events_mask].flatten()
                pred_times = (times * window_duration + first_second_per_window)[
                    only_pred_events_mask
                ].flatten()
                sort_preds_chronologically = np.argsort(pred_times)
                pred_times = pred_times[sort_preds_chronologically]
                pred_events = pred_events[sort_preds_chronologically]
                pred_subjects = np.broadcast_to(
                    subject_ids.reshape(-1, 1, 1), all_events.shape
                )[only_pred_events_mask].flatten()[sort_preds_chronologically]

                target_events = targets["labels"].cpu().numpy()
                only_target_events_mask = target_events != no_event_label
                target_events = target_events[only_target_events_mask].flatten()
                target_times = (
                    targets["times"].cpu().numpy() * window_duration
                    + first_second_per_window
                )[only_target_events_mask].flatten()
                sort_targets_chronologically = np.argsort(target_times)
                target_times = target_times[sort_targets_chronologically]
                target_events = target_events[sort_targets_chronologically]
                target_subjects = np.broadcast_to(
                    subject_ids.reshape(-1, 1, 1),
                    targets["labels"].shape,
                )[only_target_events_mask].flatten()[sort_targets_chronologically]

                # Save predictions and targets for evaluation
                all_pred_subjects.append(pred_subjects)
                all_pred_events.append(pred_events)
                all_pred_times.append(pred_times)
                all_target_subjects.append(target_subjects)
                all_target_events.append(target_events)
                all_target_times.append(target_times)
        val_losses[step] = val_loss / n_val_subjects

        with open(f"{models_dir}run_{timestamp}.log", "a") as f:
            print(
                f"LOSS train: {train_losses[step]} validation: {val_losses[step]} for epoch {step + 1}/{n_steps} in {time() - epoch_start_time} s with LR {optimizer.param_groups[0]['lr']}",
                file=f,
            )

        # EVALUATION
        predictions, targets = (
            pd.DataFrame(
                {
                    "participant_id": np.char.mod(
                        "sub%03d", np.concatenate(all_pred_subjects)
                    ),
                    "event": np.concatenate(all_pred_events),
                    "time_s": np.concatenate(all_pred_times),
                }
            ),
            pd.DataFrame(
                {
                    "participant_id": np.char.mod(
                        "sub%03d", np.concatenate(all_target_subjects)
                    ),
                    "event": np.concatenate(all_target_events),
                    "time_s": np.concatenate(all_target_times),
                }
            ),
        )
        task = val_loader.dataset.task
        event_names = np.array(task.value)
        predictions["event"] = event_names[predictions["event"]]
        targets["event"] = event_names[targets["event"]]

        # Evaluate the model
        config = EvaluationConfig(task, Phase.Validation)
        f1_macro_all_events = evaluate_predictions(predictions, targets, config)[
            "macro"
        ].f1.sum()
        macro_f1_sums[step] = f1_macro_all_events

        # Reduce learning rate if evaluation does not improve
        scheduler.step(f1_macro_all_events)

        # Save best model
        if f1_macro_all_events > best_f1_macro:
            best_f1_macro = f1_macro_all_events
            model_path = f"{models_dir}model_{timestamp}_{step}.pt"
            save(
                {
                    "backbone": "moment",
                    "head": head_type,
                    "upsample": upsample,
                    "max_events_in_window": no_event_window_labels.shape[0],
                    "n_patches_in_window": n_patches_in_window if model.use_tpe else 0,
                    "hidden_dim": hidden_dim,
                    "weights": model.state_dict(),
                },
                model_path,
            )

    pd.DataFrame(
        {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "macro_f1_sum": macro_f1_sums,
        }
    ).to_csv(f"{models_dir}loss_detr_{timestamp}.csv", index=False)
    pd.DataFrame(train_time_cost, columns=TRAIN_IDS).to_csv(
        f"{models_dir}time_cost_train_{timestamp}.csv", index=False
    )


if __name__ == "__main__":
    main()
