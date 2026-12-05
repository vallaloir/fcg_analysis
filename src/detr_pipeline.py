import os
import random
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import time
from typing import get_args

import numpy as np
import pandas as pd
from torch import (
    backends,
    cuda,
    empty,
    from_numpy,
    load,
    manual_seed,
    nn,
    no_grad,
    optim,
    save,
    tensor,
    utils,
)
from torch import device as Device
from torch.utils.data import DataLoader

from src.detr.backbone import MODEL_TYPE, Backbone
from src.detr.detr_head import DETRHead, detr_loss
from src.enums import Phase, Task
from src.evaluation_config import EvaluationConfig
from src.event_evaluation import evaluate_predictions
from src.foster_config import TRAIN_IDS, FOSTERCardiacConfig, FOSTERRespiratoryConfig
from src.foster_dataset import FOSTERDataset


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
    model_type: MODEL_TYPE,
    device: Device,
    upsample: bool,
    use_tpe: bool,
    hidden_dim: int,
    window_duration: float,
    overlap: float,
) -> DETRHead:
    """Initialises the model to be trained including the backbone and corresponding head.

    PARAMS
    ------
    model_type : MODEL_TYPE
        The name in small letters of the backbone model to be used
    device : torch.device
        In which device the model should be loaded
    upsample : bool
        Whether to upsample from patches to number of samples (for MOMENT)
    use_tpe : bool
        Whether to use Temporal Positional Encoding in the DETR head or not
    hidden_dim : int
        Number of dimensions the DETR head should receive per window element
        (patch or sample)
    window_duration : float
        Seconds in a window
    overlap : float
        Percentage of a window overlapping with next

    RETURN
    ------
    model : DETRHead
        Returns the selected backbone/embedding loader with the DETR head
    """
    backbone = None
    output_dim = 0
    if model_type == "moment":
        from momentfm import MOMENTPipeline

        backbone = MOMENTPipeline.from_pretrained(
            "AutonLab/MOMENT-1-large",
            model_kwargs={"task_name": "embedding"},
        )
        backbone.init()
        output_dim = backbone.config.d_model

    # Shared backbone for DETR
    backbone_detr = Backbone(
        model_name=model_type,
        backbone_model=backbone,
        output_dim=output_dim,
        detr_dim=hidden_dim,
        freeze=True,
        upsample=upsample,
        window_duration=window_duration,
        overlap=overlap,
    )

    model_detr = DETRHead(
        backbone=backbone_detr, hidden_dim=hidden_dim, use_tpe=use_tpe
    )
    model = model_detr.to(device)

    return model


def get_dataset_loaders(
    task: Task, fm_patch_size: int, window_duration: float, overlap: float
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
    window_duration : float
        Seconds in a window
    overlap : float
        Percentage of a window overlapping with next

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
        FOSTERCardiacConfig(
            fm_patch_size=fm_patch_size, window_in_s=window_duration, overlap=overlap
        )
        if task == Task.Cardiac
        else FOSTERRespiratoryConfig(
            fm_patch_size=fm_patch_size, window_in_s=window_duration, overlap=overlap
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


def _get_outputs_for_full_recording(
    params: dict, is_training: bool = False
) -> dict[str, tensor]:
    model = params["model"]
    device = params["device"]
    x = params["x"]
    targets = params["targets"]
    subject_ids = params["subject_ids"]
    n_event_types = params["n_event_types"]
    no_event_class_weight = params["no_event_class_weight"]
    time_weight = params["time_weight"]

    x = x.to(device)
    outputs = model(x, subject_ids)
    loss = detr_loss(
        outputs, targets, n_event_types - 1, no_event_class_weight, time_weight
    )
    if is_training:
        loss["loss"].backward()
    return outputs, loss


def _get_full_outputs_in_batches(
    params, is_training: bool = False
) -> dict[str, tensor]:
    model = params["model"]
    device = params["device"]
    x = params["x"]
    targets = params["targets"]
    subject_ids = params["subject_ids"]
    max_events_in_window = params["max_events_in_window"]
    n_event_types = params["n_event_types"]
    no_event_class_weight = params["no_event_class_weight"]
    time_weight = params["time_weight"]
    B, W, S = x.shape
    final_logits = empty(
        (B, W, max_events_in_window, n_event_types), dtype=float, device=device
    )
    final_times = empty((B, W, max_events_in_window), dtype=float, device=device)
    x = x.reshape(B * W, S)

    # This function is only called when there is only one subject and there
    # are still too many windows to be able to process the full recording.
    # Therefore, no considerations for the possibility that recording for one
    # subject ends and overlaps with beginning of next subject are implemented
    batch_size = 500
    if model.backbone.model_name == "soter":
        # Setup all the necessary files
        export = Path("src/soter/cardiac_embedding_index")
        cache = Path(".soter_cache/feature_cache/")
        # Ensure all the windows are sorted by start time
        # (and also by participant ID to avoid mistakes)
        windows = pd.read_csv(export / "windows.csv").sort_values(
            ["participant_id", "start_sample"]
        )
        # Load all SOTER embeddings for the subject at once and use it as x
        # since backbone is None intentionally
        subjects = [f"sub{subject:03}" for subject in subject_ids]
        subject_rows = windows.loc[np.isin(windows.participant_id, subjects)]
        windows = [[] for _ in subject_ids]
        for _, row in subject_rows.iterrows():
            windows[subjects.index(row.participant_id)].append(
                np.load(cache / row.embedding_file, allow_pickle=False).astype(
                    np.float32
                )
            )
        x = from_numpy(np.concatenate([windows]))
        B, W, P, D = x.shape
        x = x.reshape(B * W, P, D)

    # x should be in CPU when reaching this step
    window_loader = DataLoader(x, batch_size, shuffle=False, pin_memory=True)
    n_batches = len(window_loader)
    for batch_idx, x_batch in enumerate(window_loader):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, W)
        outputs = model(
            x_batch.unsqueeze(0).to(device), subject_ids, start_idx, end_idx
        )
        final_logits[0, start_idx:end_idx] = outputs["logits"]
        final_times[0, start_idx:end_idx] = outputs["times"]

        # Apply micro-batch loss to make it equivalent to full recording training
        # by scaling the loss according to the number of batches and
        # resetting gradients only after every batch
        loss = detr_loss(
            outputs,
            targets[:, start_idx:end_idx],
            n_event_types - 1,
            no_event_class_weight,
            time_weight,
        )
        for key in loss:
            loss[key] /= n_batches
        if is_training:
            loss["loss"].backward()

    # Full output and average subject losses
    return {"logits": final_logits, "times": final_times}, loss


def main(
    model_type: MODEL_TYPE,
    task: Task,
    upsample: bool,
    use_tpe: bool,
    hidden_dim: int,
    no_event_class_weight: float,
    time_weight: float,
    window_duration: float,
    overlap: float,
    seed: int,
) -> None:
    """Trains the selected model with the defined head for the specified task.

    PARAMS
    ------
    model_type : MODEL_TYPE
        The name in small letters of the backbone model to be used
    task : Task
        The task the model should be trained for
    upsample : bool
        Whether to upsample from patches to number of samples (for MOMENT)
    use_tpe : bool
        Whether to use Temporal Positional Encoding in the DETR head or not
    hidden_dim : int
        Number of dimensions the DETR head should receive per window element
        (patch or sample)
    window_duration : float
        Seconds in a window
    overlap : float
        Percentage of a window overlapping with next
    """
    control_randomness(seed)

    device = "cuda" if cuda.is_available() else "cpu"
    model = load_model(
        model_type,
        device,
        upsample,
        use_tpe,
        hidden_dim,
        window_duration,
        overlap,
    )
    # Hard-code some found limits to decide whether to run as such or load
    # batches of windows since otherwise does not fit in memory,
    # different computers may need different limits
    get_outputs = (
        _get_outputs_for_full_recording
        if model_type != "soter"
        and ((not upsample and hidden_dim < 500) or (upsample and hidden_dim < 200))
        else _get_full_outputs_in_batches
    )

    # Initialise data loaders to be able to complete
    # the initialisation of the model before defining the optimiser
    n_heads = 8  # Hard-coded default from DETR head
    train_loader, val_loader, test_loader = get_dataset_loaders(
        task,
        1
        if upsample or model.backbone.model_name == "soter"
        else (
            model.backbone.backbone_model.patch_len
            if model.backbone.backbone_model is not None
            else n_heads
        ),
        window_duration,
        overlap,
    )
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

    models_dir = f"saved_models/{model_type}/detr/"
    os.makedirs(models_dir, exist_ok=True)
    n_steps = 20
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
            targets = targets.to(device)

            # Reset the gradients for each batch
            optimizer.zero_grad()

            # Assumes no-event label is last label!
            outputs, loss = get_outputs(
                {
                    "model": model,
                    "device": device,
                    "x": x,
                    "targets": targets,
                    "subject_ids": subject_ids,
                    "max_events_in_window": no_event_window_labels.shape[0],
                    "n_event_types": no_event_label + 1,
                    "no_event_class_weight": no_event_class_weight,
                    "time_weight": time_weight,
                },
                is_training=True,
            )
            subject_loss = loss["loss"].detach().item()
            # Add a default heavy subject loss if it could not be calculated
            train_loss += (
                subject_loss if ~np.isnan(subject_loss) else DEFAULT_SUBJECT_LOSS
            )
            train_time_cost[step, TRAIN_IDS.index(subject_ids[0])] = loss[
                "used_time_cost"
            ]

            # Update the gradients only after the micro-batches or the full batch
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
                targets = targets.to(device)
                outputs, loss = get_outputs(
                    {
                        "model": model,
                        "device": device,
                        "x": x,
                        "targets": targets,
                        "subject_ids": subject_ids,
                        "max_events_in_window": no_event_window_labels.shape[0],
                        "n_event_types": no_event_label + 1,
                        "no_event_class_weight": no_event_class_weight,
                        "time_weight": time_weight,
                    }
                )
                subject_loss = loss["loss"].detach().item()
                val_loss += (
                    subject_loss if ~np.isnan(subject_loss) else DEFAULT_SUBJECT_LOSS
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
                    "backbone": model_type,
                    "head": "detr",
                    "task": task.name,
                    "upsample": upsample,
                    "max_events_in_window": no_event_window_labels.shape[0],
                    "n_patches_in_window": n_patches_in_window if model.use_tpe else 0,
                    "hidden_dim": hidden_dim,
                    "window_duration": window_duration,
                    "overlap": overlap,
                    "loss_weights": {  # Mostly just to store the trial info
                        "no_event_weight": no_event_class_weight,
                        "time_weight": time_weight,
                    },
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


def _restore_saved_model(
    model_type: MODEL_TYPE,
    model_version: str,
    phase: Phase,
    device: Device,
) -> tuple[DETRHead, DataLoader, dict]:
    models_dir = f"saved_models/{model_type}/detr/"
    saved_model_dict = load(
        f"{models_dir}model_{model_version}.pt", map_location=device
    )
    window_duration = saved_model_dict["window_duration"]
    overlap = saved_model_dict["overlap"]
    n_patches_in_window = saved_model_dict["n_patches_in_window"]
    model = load_model(
        model_type,
        device,
        saved_model_dict["upsample"],
        n_patches_in_window != 0,
        saved_model_dict["hidden_dim"],
        window_duration,
        overlap,
    )
    n_heads = 8  # Hard-coded default from DETR head
    patch_len = (
        1
        if saved_model_dict["upsample"] or model_type == "soter"
        else (
            model.backbone.backbone_model.patch_len
            if model.backbone.backbone_model is not None
            else n_heads
        )
    )
    train_loader, val_loader, test_loader = get_dataset_loaders(
        Task[saved_model_dict["task"]], patch_len, window_duration, overlap
    )
    match phase:
        case Phase.Train:
            loader = train_loader
        case Phase.Validation:
            loader = val_loader
        case Phase.Test:
            loader = test_loader
        case _:
            raise AttributeError(f"Impossible phase: {phase.name}")
    model.define_parameters_dependent_on_window_size(
        saved_model_dict["max_events_in_window"], n_patches_in_window
    )
    model.load_state_dict(saved_model_dict["weights"])
    model.eval()
    params = {
        "model": model,
        "device": device,
        "max_events_in_window": saved_model_dict["max_events_in_window"],
        "no_event_class_weight": saved_model_dict["loss_weights"]["no_event_weight"],
        "time_weight": saved_model_dict["loss_weights"]["time_weight"],
    }
    return model, loader, params


def _get_targets_and_predictions(
    model: Callable[[dict], tuple[dict[str, tensor], dict[str, tensor]]],
    loader: DataLoader,
    params: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    s_freq = loader.dataset.s_freq
    window_duration = loader.dataset.window_in_s
    overlap = loader.dataset.overlap
    no_event_label = loader.dataset.generate_no_event_window()["labels"][0].item()
    params["n_event_types"] = no_event_label + 1

    all_pred_subjects = []
    all_pred_events = []
    all_pred_times = []
    all_target_subjects = []
    all_target_events = []
    all_target_times = []
    with no_grad():
        for x, _, targets, _, subject_ids in loader:
            first_second_per_window = (
                np.arange(0, x.shape[1])[:, None]
                * int((1 - overlap) * window_duration * s_freq)
                / s_freq
            )
            params["x"] = x
            params["targets"] = targets
            params["subject_ids"] = subject_ids

            outputs, _ = model(params)
            subject_ids = np.array(subject_ids)
            logits, time = (
                outputs["logits"].cpu().numpy(),
                outputs["times"].cpu().numpy(),
            )

            all_events = logits.argmax(axis=-1)
            only_pred_events_mask = all_events != no_event_label
            pred_events = all_events[only_pred_events_mask].flatten()
            pred_times = (time * window_duration + first_second_per_window)[
                only_pred_events_mask
            ].flatten()
            sort_preds_chronologically = np.argsort(pred_times)
            pred_times = pred_times[sort_preds_chronologically]
            pred_events = pred_events[sort_preds_chronologically]
            pred_subjects = np.broadcast_to(
                subject_ids.reshape(-1, 1, 1), all_events.shape
            )[only_pred_events_mask].flatten()[sort_preds_chronologically]

            only_target_events_mask = targets["labels"] != no_event_label
            target_events = (
                targets["labels"][only_target_events_mask].cpu().numpy().flatten()
            )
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

            all_pred_subjects.append(pred_subjects)
            all_pred_events.append(pred_events)
            all_pred_times.append(pred_times)
            all_target_subjects.append(target_subjects)
            all_target_events.append(target_events)
            all_target_times.append(target_times)
    return pd.DataFrame(
        {
            "participant_id": np.char.mod("sub%03d", np.concatenate(all_pred_subjects)),
            "event": np.concatenate(all_pred_events),
            "time_s": np.concatenate(all_pred_times),
        }
    ), pd.DataFrame(
        {
            "participant_id": np.char.mod(
                "sub%03d", np.concatenate(all_target_subjects)
            ),
            "event": np.concatenate(all_target_events),
            "time_s": np.concatenate(all_target_times),
        }
    )


def evaluate(model_type: MODEL_TYPE, model_version: str, phase: Phase) -> None:
    """Evaluates the required model on the selected phase.

    PARAMS
    ......
    model_type : MODEL_TYPE
        The name in small letters of the backbone model to be used
    model_version : str
        The timestamp and step of the model to be evaluated as in the name
    phase : Phase
        The phase to be evaluated
    """
    device = "cuda" if cuda.is_available() else "cpu"
    model, loader, params = _restore_saved_model(
        model_type, model_version, phase, device
    )
    upsample = model.backbone.upsample
    hidden_dim = model.hidden_dim
    get_outputs = (
        _get_outputs_for_full_recording
        if model_type != "soter"
        and ((not upsample and hidden_dim < 500) or (upsample and hidden_dim < 200))
        else _get_full_outputs_in_batches
    )

    predictions, targets = _get_targets_and_predictions(get_outputs, loader, params)
    task = loader.dataset.task
    event_names = np.array(task.value)
    predictions["event"] = event_names[predictions["event"]]
    targets["event"] = event_names[targets["event"]]

    results_dir = Path(f"runs/detr/cardiac/{model_type}_detr/model_{model_version}/")
    os.makedirs(results_dir, exist_ok=True)
    if phase == Phase.Test:
        predictions.to_csv(Path(results_dir / "events.csv"), index=False)

    # Evaluate the model
    config = EvaluationConfig(task, phase, include_mae=True)
    results = evaluate_predictions(predictions, targets, config)
    for df_name in results:
        pd.DataFrame(results[df_name]).to_csv(
            results_dir / f"{df_name}_{phase.name.lower()}.csv", index=False
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-type", type=str, choices=get_args(MODEL_TYPE), default="moment"
    )
    parser.add_argument(
        "--task", type=str, choices=Task._member_names_, default="Cardiac"
    )
    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--use-tpe", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--no-event-weight", type=float, default=1.0)
    parser.add_argument("--time-weight", type=float, default=5.0)
    parser.add_argument("--window-duration", type=float, default=10.0)
    parser.add_argument("--overlap", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluate",
        type=str,
        choices=Phase._member_names_,
        help=f"The phase to evaluate, one of {Phase._member_names_}",
    )
    parser.add_argument(
        "--model", type=str, help="Timestamp and step of the model to evaluate"
    )

    args = parser.parse_args()

    choosing_evaluation = args.evaluate is not None or args.model is not None
    if choosing_evaluation and args.evaluate is not None and args.model is not None:
        print(f"Evaluating {args.model_type}...")
        evaluate(args.model_type, args.model, Phase[args.evaluate])
    elif choosing_evaluation:
        raise AttributeError(
            "Both evaluate and model should be defined to evaluate a model"
        )
    else:
        print(f"Training {args.model_type} with DETR...")
        main(
            args.model_type,
            Task[args.task],
            args.upsample,
            args.use_tpe,
            args.hidden_dim,
            args.no_event_weight,
            args.time_weight,
            args.window_duration,
            args.overlap,
            args.seed,
        )
