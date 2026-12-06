import os
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from torch import load

from src.detr.backbone import MODEL_TYPE
from src.detr_pipeline import evaluate
from src.enums import Phase


def generate_summary():
    HEAD_TYPE = "detr"
    model_types: list[Literal["baseline"] | MODEL_TYPE] = [
        "baseline",
        "moment",
        "soter",
        "none",
    ]
    evaluation_results = []
    runs_with_different_seed = {
        "20261204_054853_18": 1000,
        "20261204_065428_17": 487398,
        "20261204_151408_16": 1000,
        "20261204_162151_18": 487398,
        "20261205_201057_4": 1000,
        "20261205_202902_12": 487398,
    }
    run_also_test = [
        "20261204_151408_16",
        "20261204_162151_18",
        "20261205_201057_4",
        "20261205_202902_12",
    ]
    best_model_runs = {
        "moment": {"detr": "20261204_121825_19"},
        "soter": {"detr": "20261205_174033_18"},
        "none": {"detr": "20261205_092719_4"},
    }
    for head_type in ["cnn", "detr"]:
        for model_type in model_types:
            if model_type == "baseline":
                if head_type != "cnn":  # Just use the first head
                    continue
                pooled = pd.read_csv(
                    Path("results/springer_baseline/fcg_test/pooled.csv")
                )
                metric_and_event_cols = pooled.columns
                pooled["backbone"] = model_type
                pooled["head"] = "none"
                pooled["seed"] = -1  # Just to keep the column as int, no seed needed
                pooled["phase"] = "test"
                evaluation_results.append(pooled)
                continue

            results_dir = Path(f"saved_models/{model_type}/{HEAD_TYPE}")
            evaluation_dir = Path(f"runs/{head_type}/cardiac/{model_type}_{head_type}")
            if head_type == "detr":
                # Expects to have only the best model saved in the directory for each one
                for file in os.scandir(results_dir):
                    current_run = file.name.replace("model_", "").replace(".pt", "")
                    if (
                        not os.path.exists(evaluation_dir / f"model_{current_run}")
                        and head_type == "moment"
                    ):
                        evaluate(model_type, current_run, Phase.Validation)
                    if (
                        best_model_runs[model_type][HEAD_TYPE] == current_run
                        or current_run in run_also_test
                    ) and not os.path.exists(
                        evaluation_dir / f"model_{current_run}" / "pooled_test.csv"
                    ):
                        evaluate(model_type, current_run, Phase.Test)
            else:
                if model_type == "none":
                    continue
                for seed_dir in os.scandir(evaluation_dir):
                    if seed_dir.is_file() or seed_dir.name == "summary":
                        continue
                    results = pd.read_csv(
                        evaluation_dir
                        / seed_dir.name
                        / "test_evaluation"
                        / "pooled_metrics.csv"
                    )
                    results["backbone"] = model_type
                    results["head"] = head_type
                    results["phase"] = "test"
                    results["task"] = "cardiac"
                    results["seed"] = int(seed_dir.name.replace("seed_", ""))
                    evaluation_results.append(results)
                continue
            for model_dir in os.scandir(evaluation_dir):
                model_dict = load(
                    results_dir / f"{model_dir.name}.pt", map_location="cpu", mmap=True
                )
                model_params = {}
                for key in model_dict:
                    if key == "weights":
                        continue
                    if key == "loss_weights":
                        for inner_key in model_dict["loss_weights"]:
                            model_params[inner_key] = model_dict["loss_weights"][
                                inner_key
                            ]
                        continue
                    model_params[key] = model_dict[key]
                current_run = model_dir.name.replace("model_", "")
                if model_type == "moment":
                    pooled = pd.read_csv(
                        evaluation_dir / model_dir.name / "pooled_validation.csv"
                    )
                    metric_and_event_cols = pooled.columns
                    pooled["run"] = current_run
                    pooled["seed"] = runs_with_different_seed.get(current_run, 42)
                    pooled["phase"] = "validation"
                    for key, value in model_params.items():
                        pooled[key] = value
                    evaluation_results.append(pooled)
                if (
                    best_model_runs[model_type][HEAD_TYPE] == current_run
                    or current_run in run_also_test
                ):
                    pooled = pd.read_csv(
                        evaluation_dir / model_dir.name / "pooled_test.csv"
                    )
                    metric_and_event_cols = pooled.columns
                    pooled["run"] = current_run
                    pooled["seed"] = runs_with_different_seed.get(current_run, 42)
                    pooled["phase"] = "test"
                    for key, value in model_params.items():
                        pooled[key] = value
                    evaluation_results.append(pooled)
    params = list(model_params.keys())
    # Prevent them from appearing twice
    params.remove("backbone")
    params.remove("head")
    pd.concat(evaluation_results)[
        ["backbone", "head", "run", "seed", "phase"]
        + metric_and_event_cols.tolist()
        + params
    ].to_csv(Path("runs/pooled_results_per_run.csv"), index=False)


# Plot best runs
def plot_best_runs(output_dir: Path) -> None:
    metrics = ["precision", "recall", "f1", "mae_ms"]
    data = pd.read_csv(Path("runs/pooled_results_per_run.csv"))
    best_models = data[data.phase == "test"]
    best_models["Backbone + head"] = best_models.backbone.str.upper().str.cat(
        best_models["head"].str.upper(), " + "
    )
    best_models = best_models[["Backbone + head", "event"] + metrics].melt(
        id_vars=["Backbone + head", "event"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    g = sns.catplot(
        data=best_models,
        kind="point",
        x="event",
        y="value",
        hue="Backbone + head",
        col="metric",
        col_wrap=4,
        errorbar=("pi", 100),
        dodge=0.3,
        linestyle="none",
        capsize=0.1,
        sharey=False,
    )
    g.figure.suptitle(
        "Metric Comparison for Best FCG Models", fontsize=14, fontweight="bold"
    )
    metrics_proper_names = ["Precision", "Recall", "F1", "MAE"]
    for i, ax in enumerate(g.axes.flat):
        ax.set_title(metrics_proper_names[i])
        ax.set_ylabel(metrics_proper_names[i])
        ax.set_xlabel(None)
        if i < 3:
            ax.set_ylim(0, 1)
        else:
            ax.set_ylabel("ms")
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_for_best_models.png")


def plot_moment_detr_comparisons(output_dir: Path) -> None:
    metrics = ["precision", "recall", "f1", "mae_ms"]
    metrics_proper_names = ["Precision", "Recall", "F1", "MAE"]
    data = pd.read_csv(Path("runs/pooled_results_per_run.csv"))
    data = data.loc[
        (data.backbone == "moment")
        & (data["head"] == "detr")
        & (data.phase == "validation")
    ]
    data["event_time"] = (
        data.event.str.cat(data.time_weight.astype(int).astype(str), " (") + ")"
    )
    data["upsample_tpe"] = np.select(
        [
            (data.n_patches_in_window != 0) & (data.upsample),
            (data.n_patches_in_window != 0) & ~data.upsample,
            (data.n_patches_in_window == 0) & ~data.upsample,
        ],
        ["TPE + upsampled", "TPE", "No TPE"],
    )
    no_event_weight_comparison = data[
        (data.seed == 42)
        & (data.time_weight >= 10)
        & (data.hidden_dim == 384)
        & (data.n_patches_in_window == 0)  # Without TPE
    ][["no_event_weight", "event_time"] + metrics].melt(
        id_vars=["no_event_weight", "event_time"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    g = sns.catplot(
        data=no_event_weight_comparison,
        kind="point",
        x="no_event_weight",
        y="value",
        hue="event_time",
        col="metric",
        col_wrap=4,
        errorbar=("pi", 100),
        dodge=0.3,
        linestyle="none",
        capsize=0.1,
        sharey=False,
    )
    g.figure.suptitle("No-event Weight Comparison (Temporal Weight)")
    for i, ax in enumerate(g.axes.flat):
        # ax.set_title(f"{metrics_proper_names[i]} (temporal weight = 10)")
        ax.set_title(metrics_proper_names[i])
        ax.set_ylabel(metrics_proper_names[i])
        ax.set_xlabel("No-Event Weight")
        if i < 3:
            ax.set_ylim(0, 1)
        else:
            ax.set_ylabel("ms")
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_for_no_event.png")

    time_weight_comparison = data[
        (data.seed == 42)
        & (data.no_event_weight == 1)
        & (data.n_patches_in_window == 0)  # Without TPE
    ][["time_weight", "event"] + metrics].melt(
        id_vars=["time_weight", "event"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    g = sns.catplot(
        data=time_weight_comparison,
        kind="point",
        x="time_weight",
        y="value",
        hue="event",
        col="metric",
        col_wrap=4,
        errorbar=("pi", 100),
        dodge=0.3,
        linestyle="none",
        capsize=0.1,
        sharey=False,
    )
    g.figure.suptitle("Temporal Weight Comparison (No-Event Weight = 1)")
    for i, ax in enumerate(g.axes.flat):
        ax.set_title(metrics_proper_names[i])
        ax.set_ylabel(metrics_proper_names[i])
        ax.set_xlabel("No-Event Weight")
        if i < 3:
            ax.set_ylim(0, 1)
        else:
            ax.set_ylabel("ms")
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_for_temporal_weight.png")

    hidden_dimensions_comparison = data[
        (data.seed == 42)
        & (data.no_event_weight == 0.1)
        & (data.time_weight == 15)
        & (data.n_patches_in_window == 0)
    ][["hidden_dim", "event"] + metrics].melt(
        id_vars=["hidden_dim", "event"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    g = sns.catplot(
        data=hidden_dimensions_comparison,
        kind="point",
        x="hidden_dim",
        y="value",
        hue="event",
        col="metric",
        col_wrap=4,
        errorbar=("pi", 100),
        dodge=0.3,
        linestyle="none",
        capsize=0.1,
        sharey=False,
    )
    g.figure.suptitle("Hidden Dimensions Comparison")
    for i, ax in enumerate(g.axes.flat):
        ax.set_title(metrics_proper_names[i])
        ax.set_ylabel(metrics_proper_names[i])
        ax.set_xlabel("# Hidden Dimensions")
        if i < 3:
            ax.set_ylim(0, 1)
        else:
            ax.set_ylabel("ms")
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_for_hidden_dim.png")

    tpe_comparison = data[
        (data.seed == 42)
        & (data.no_event_weight == 0.1)
        & (data.time_weight == 15)
        & (data.hidden_dim == 384)
    ][["upsample_tpe", "event"] + metrics].melt(
        id_vars=["upsample_tpe", "event"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    g = sns.catplot(
        data=tpe_comparison,
        kind="point",
        x="upsample_tpe",
        y="value",
        hue="event",
        col="metric",
        col_wrap=4,
        errorbar=("pi", 100),
        dodge=0.3,
        linestyle="none",
        capsize=0.1,
        sharey=False,
    )
    g.figure.suptitle("Upsampling and TPE Comparison")
    for i, ax in enumerate(g.axes.flat):
        ax.set_title(metrics_proper_names[i])
        ax.set_ylabel(metrics_proper_names[i])
        ax.set_xlabel(None)
        if i < 3:
            ax.set_ylim(0, 1)
        else:
            ax.set_ylabel("ms")
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_for_upsample_tpe.png")


if __name__ == "__main__":
    # generate_summary()  # Can only be run with the trained models in saved_models
    output_dir = Path("results/model_comparison")
    os.makedirs(output_dir, exist_ok=True)
    plot_best_runs(output_dir)
    plot_moment_detr_comparisons(output_dir)
