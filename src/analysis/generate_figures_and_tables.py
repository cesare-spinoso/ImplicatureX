import os
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from src import REPO_PATH
from src.utils.helpers import read_dataset_csv

# Submission-time folder names -> camera-ready dataset names (same mapping as
# generate_diff_runs.py). The directory walker below accepts either naming
# convention, so this works against both results/submission and
# results/regenerated.
DATASET_NAME_MAP = {
    "og": "implicatureX",
    "in_fact": "implicatureBot",
    "strengthening_cancellations": "implicaturePlus",
    "swapped_cancellations": "implicatureApprox",
    "only_implicature": "implicatureX_prior",
}

DATASET_TYPES = [
    "Scalar Imp.",
    "Discourse Imp.",
    "Synthetic Conv. Imp.",
    "Naturally-Occurring Conv. Imp.",
]

# Item-id prefix -> dataset-type bucket
GROUPING = {
    "some_all": "Scalar Imp.",
    "wsj": "Discourse Imp.",
    "george_and_mamidi": "Synthetic Conv. Imp.",
    "ict": "Synthetic Conv. Imp.",
    "indirect_question": "Synthetic Conv. Imp.",
    "jhu": "Synthetic Conv. Imp.",
    "swb": "Naturally-Occurring Conv. Imp.",
}

# 28 models used in the paper (matches paper_repo/bash_scripts model lists)
MODELS = {
    "google/gemma-3-4b-it": {"scale": 4, "family": "Gemma 3", "order": 4},
    "google/gemma-3-12b-it": {"scale": 12, "family": "Gemma 3", "order": 12},
    "google/gemma-3-27b-it": {"scale": 27, "family": "Gemma 3", "order": 27},
    # Llama 3 sorts by release version (3.1, 3.2, 3.3) then scale within a version,
    # not by scale alone, to match the submission tables' row order.
    "meta-llama/Llama-3.1-8B-Instruct": {"scale": 8, "family": "Llama 3", "order": 1},
    "meta-llama/Llama-3.1-70B-Instruct": {"scale": 70, "family": "Llama 3", "order": 2},
    "meta-llama/Llama-3.2-3B-Instruct": {"scale": 3, "family": "Llama 3", "order": 3},
    "meta-llama/Llama-3.3-70B-Instruct": {"scale": 70, "family": "Llama 3", "order": 4},
    "Qwen/Qwen2.5-3B-Instruct": {"scale": 3, "family": "Qwen 2.5", "order": 3},
    "Qwen/Qwen2.5-7B-Instruct": {"scale": 7, "family": "Qwen 2.5", "order": 7},
    "Qwen/Qwen2.5-14B-Instruct": {"scale": 14, "family": "Qwen 2.5", "order": 14},
    "Qwen/Qwen2.5-32B-Instruct": {"scale": 32, "family": "Qwen 2.5", "order": 32},
    "Qwen/Qwen2.5-72B-Instruct": {"scale": 72, "family": "Qwen 2.5", "order": 72},
    "Qwen/Qwen3-0.6B": {"scale": 0.6, "family": "Qwen 3", "order": 0.6},
    "Qwen/Qwen3-1.7B": {"scale": 1.7, "family": "Qwen 3", "order": 1.7},
    "Qwen/Qwen3-4B": {"scale": 4, "family": "Qwen 3", "order": 4},
    "Qwen/Qwen3-8B": {"scale": 8, "family": "Qwen 3", "order": 8},
    "Qwen/Qwen3-14B": {"scale": 14, "family": "Qwen 3", "order": 14},
    "Qwen/Qwen3-32B": {"scale": 32, "family": "Qwen 3", "order": 32},
    "Qwen/Qwen3-0.6B-thinking": {"scale": 0.6, "family": "Qwen 3 Thinking", "order": 0.6},
    "Qwen/Qwen3-1.7B-thinking": {"scale": 1.7, "family": "Qwen 3 Thinking", "order": 1.7},
    "Qwen/Qwen3-4B-thinking": {"scale": 4, "family": "Qwen 3 Thinking", "order": 4},
    "Qwen/Qwen3-8B-thinking": {"scale": 8, "family": "Qwen 3 Thinking", "order": 8},
    "Qwen/Qwen3-14B-thinking": {"scale": 14, "family": "Qwen 3 Thinking", "order": 14},
    "Qwen/Qwen3-32B-thinking": {"scale": 32, "family": "Qwen 3 Thinking", "order": 32},
    "gpt-5.2-2025-12-11": {"scale": 5.2, "family": "GPT", "order": 5.2},
    "gpt-5.2-2025-12-11-thinking": {"scale": 5.2, "family": "GPT Thinking", "order": 5.2},
    "gpt-5.4-2026-03-05": {"scale": 5.4, "family": "GPT", "order": 5.4},
    "gpt-5.4-2026-03-05-thinking": {"scale": 5.4, "family": "GPT Thinking", "order": 5.4},
}

MODELS_NAMES = {
    "google/gemma-3-4b-it": "Gemma 3 (4B)",
    "google/gemma-3-12b-it": "Gemma 3 (12B)",
    "google/gemma-3-27b-it": "Gemma 3 (27B)",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama 3.1 (8B)",
    "meta-llama/Llama-3.1-70B-Instruct": "Llama 3.1 (70B)",
    "meta-llama/Llama-3.2-3B-Instruct": "Llama 3.2 (3B)",
    "meta-llama/Llama-3.3-70B-Instruct": "Llama 3.3 (70B)",
    "Qwen/Qwen2.5-3B-Instruct": "Qwen 2.5 (3B)",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen 2.5 (7B)",
    "Qwen/Qwen2.5-14B-Instruct": "Qwen 2.5 (14B)",
    "Qwen/Qwen2.5-32B-Instruct": "Qwen 2.5 (32B)",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen 2.5 (72B)",
    "Qwen/Qwen3-0.6B": "Qwen 3 (0.6B)",
    "Qwen/Qwen3-1.7B": "Qwen 3 (1.7B)",
    "Qwen/Qwen3-4B": "Qwen 3 (4B)",
    "Qwen/Qwen3-8B": "Qwen 3 (8B)",
    "Qwen/Qwen3-14B": "Qwen 3 (14B)",
    "Qwen/Qwen3-32B": "Qwen 3 (32B)",
    "Qwen/Qwen3-0.6B-thinking": "Qwen 3 (0.6B)",
    "Qwen/Qwen3-1.7B-thinking": "Qwen 3 (1.7B)",
    "Qwen/Qwen3-4B-thinking": "Qwen 3 (4B)",
    "Qwen/Qwen3-8B-thinking": "Qwen 3 (8B)",
    "Qwen/Qwen3-14B-thinking": "Qwen 3 (14B)",
    "Qwen/Qwen3-32B-thinking": "Qwen 3 (32B)",
    "gpt-5.2-2025-12-11": "GPT 5.2",
    "gpt-5.2-2025-12-11-thinking": "GPT 5.2",
    "gpt-5.4-2026-03-05": "GPT 5.4",
    "gpt-5.4-2026-03-05-thinking": "GPT 5.4",
}

# 7 models highlighted in the main-paper bar plots
MAIN_MODELS = {
    "google/gemma-3-27b-it": {"name": "Gemma 3 27B", "color": "#1f77b4"},
    "meta-llama/Llama-3.3-70B-Instruct": {"name": "Llama 3.3 70B", "color": "#ff7f0e"},
    "Qwen/Qwen2.5-72B-Instruct": {"name": "QWen 2.5 72B", "color": "#17becf"},
    "Qwen/Qwen3-32B": {"name": "QWen 3 32B", "color": "#2ca02c"},
    "Qwen/Qwen3-32B-thinking": {"name": "QWen 3 32B Thinking", "color": "#1b5e20"},
    "gpt-5.4-2026-03-05": {"name": "GPT 5.4", "color": "#d62728"},
    "gpt-5.4-2026-03-05-thinking": {"name": "GPT 5.4 Thinking", "color": "#8c1515"},
}


def item_to_dataset_type(item: str) -> str:
    for key, value in GROUPING.items():
        if item.startswith(key):
            return value
    raise ValueError(f"Item {item} does not match any dataset type in GROUPING.")


# ---------------------------------------------------------------------------
# Metric functions (renamed to match camera-ready terminology: implicature
# recognition accuracy, cancellation recognition accuracy, belief update
# accuracy). The original helpers.py also had a "cancellation_accuracy"
# metric (P(m|c,u,u') < thresh) and an "impli_cancel_accuracy" metric, but
# neither is used by any of the target figures/tables, so they're dropped
# here rather than carried along under a name that collides with what
# "cancellation recognition accuracy" actually means in the paper.
# ---------------------------------------------------------------------------


def compute_implicature_recognition_accuracy(
    df: pd.DataFrame, col: str = "P(m|c,u)", thresh: float = 0.5
) -> float:
    return float((df[col] > thresh).mean())


def compute_cancellation_recognition_accuracy(
    df: pd.DataFrame,
    col_gt: str = "P(m|c,u)",
    col_lt: str = "P(m|c,u,u')",
) -> float:
    return float((df[col_gt] > df[col_lt]).mean())


def compute_belief_update_accuracy(
    df: pd.DataFrame,
    col_gt: str = "P(m|c,u)",
    col_lt: str = "P(m|c,u,u')",
    thresh: float = 0.5,
) -> float:
    return float(((df[col_gt] > thresh) & (df[col_lt] < df[col_gt])).mean())


def compute_neutral_accuracy(
    df: pd.DataFrame,
    col_initial: str = "P(m|c,u)",
    col_followup: str = "P(m|c,u,u')",
    thresh: float = 0.5,
) -> float:
    return float(
        (
            (df[col_initial] >= thresh) & (df[col_followup] >= thresh)
            | (df[col_initial] <= thresh) & (df[col_followup] <= thresh)
        ).mean()
    )


def compute_strengthening_accuracy(
    df: pd.DataFrame,
    col_initial: str = "P(m|c,u)",
    col_followup: str = "P(m|c,u,u')",
) -> float:
    return float((df[col_followup] > df[col_initial]).mean())


# ---------------------------------------------------------------------------
# Human data
# ---------------------------------------------------------------------------


def get_processed_human_data(human_data_path: str) -> pd.DataFrame:
    # Already-cleaned crowdsourcing data: attention-check filtering has been
    # applied upstream (no attentionPassed/isAttentionCheck columns here), and
    # item_id/contains_cancellation are given directly rather than needing to
    # be parsed out of a combined identifier.
    df = read_dataset_csv(human_data_path)
    df = df.rename(columns={"item_id": "item"})
    # Z-score by worker id
    df["likelihood_zscored_by_workerid"] = 0.0
    for workerid in df["workerid"].unique():
        raw_likelihoods = df[df["workerid"] == workerid]["likelihood"]
        zscored = (raw_likelihoods - raw_likelihoods.mean()) / raw_likelihoods.std()
        df.loc[df["workerid"] == workerid, "likelihood_zscored_by_workerid"] = zscored
    df["dataset_type"] = df["item"].apply(item_to_dataset_type)
    return df


def compute_human_metric(
    df: pd.DataFrame,
    metric: str,
    likelihood_col: str = "likelihood_zscored_by_workerid",
    thresh: float = 0.0,
) -> float:
    if metric == "implicature_recognition_accuracy":
        df = df[~df["contains_cancellation"]]
        avg_likelihood_by_id = df.groupby("item")[likelihood_col].mean().reset_index()
        return float((avg_likelihood_by_id[likelihood_col] > thresh).mean())
    avg_likelihood_by_no_cancel_id = (
        df[~df["contains_cancellation"]].groupby("item")[likelihood_col].mean().reset_index()
    )
    avg_likelihood_by_w_cancel_id = (
        df[df["contains_cancellation"]].groupby("item")[likelihood_col].mean().reset_index()
    )
    merged = avg_likelihood_by_no_cancel_id.merge(
        avg_likelihood_by_w_cancel_id, on="item", suffixes=("_no_cancel", "_w_cancel")
    )
    no_cancel = merged[f"{likelihood_col}_no_cancel"]
    w_cancel = merged[f"{likelihood_col}_w_cancel"]
    if metric == "cancellation_recognition_accuracy":
        return float((no_cancel > w_cancel).mean())
    elif metric == "belief_update_accuracy":
        return float(((no_cancel > thresh) & (w_cancel < no_cancel)).mean())
    else:
        raise ValueError(f"Unsupported metric: {metric}")


# ---------------------------------------------------------------------------
# LLM results loading (same directory-walking convention as generate_diff_runs.py)
# ---------------------------------------------------------------------------


def load_results(results_dir: str) -> pd.DataFrame:
    rows = []
    for dataset_name_raw in os.listdir(results_dir):
        dataset_dir = Path(results_dir) / dataset_name_raw
        if not dataset_dir.is_dir():
            continue
        cancellation_type = DATASET_NAME_MAP.get(dataset_name_raw, dataset_name_raw)
        for run_name in os.listdir(dataset_dir):
            run_dir = dataset_dir / run_name
            if not run_dir.is_dir():
                continue
            csv_path = run_dir / "interpretation_probs.csv"
            config_path = run_dir / "config.yaml"
            if not csv_path.exists() or not config_path.exists():
                continue
            with open(config_path) as f:
                config = yaml.safe_load(f)
            df = pd.read_csv(csv_path)
            # Some submission-time results used P(m|c,u) and P(m|c,u,u') columns even for the prior
            if cancellation_type == "implicatureX_prior" and "P(m)" not in df.columns:
                assert "P(m|c,u)" in df.columns and "P(m|c,u,u')" in df.columns
                df = df.rename(columns={"P(m|c,u)": "P(m)"}).drop(columns=["P(m|c,u,u')"])
            df["llm"] = config["prob_llm"] + ("-thinking" if config["use_thinking"] else "")
            df["dataset_type"] = df["id"].apply(item_to_dataset_type)
            df["cancellation_type"] = cancellation_type
            rows.append(df)
    results = pd.concat(rows, ignore_index=True)
    results = results.drop_duplicates(subset=["id", "llm", "dataset_type", "cancellation_type"])
    return results


def compute_llm_metrics(results: pd.DataFrame) -> pd.DataFrame:
    llm_metrics = []
    for llm, cancellation_type in results[["llm", "cancellation_type"]].drop_duplicates().values:
        subset = results[(results["llm"] == llm) & (results["cancellation_type"] == cancellation_type)]
        for ds_type in DATASET_TYPES:
            filtered = subset[subset["dataset_type"] == ds_type]
            if len(filtered) == 0:
                continue
            filtered = filtered.copy()
            # The prior condition (implicatureX_prior) only records a single P(m)
            # column (no with/without-cancellation distinction); alias it onto
            # both columns so the same metric functions can be reused as-is.
            if cancellation_type == "implicatureX_prior":
                filtered["P(m|c,u)"] = filtered["P(m)"]
                filtered["P(m|c,u,u')"] = filtered["P(m)"]
            llm_metrics.append(
                {
                    "llm": llm,
                    "cancellation_type": cancellation_type,
                    "dataset_type": ds_type,
                    "implicature_recognition_accuracy": compute_implicature_recognition_accuracy(filtered),
                    "cancellation_recognition_accuracy": compute_cancellation_recognition_accuracy(filtered),
                    "belief_update_accuracy": compute_belief_update_accuracy(filtered),
                    "neutral_accuracy": compute_neutral_accuracy(filtered),
                    "strengthening_accuracy": compute_strengthening_accuracy(filtered),
                }
            )
    return pd.DataFrame(llm_metrics)


def compute_human_metrics(human_data: pd.DataFrame) -> pd.DataFrame:
    human_metrics = []
    for ds_type in DATASET_TYPES:
        subset = human_data[human_data["dataset_type"] == ds_type]
        human_metrics.append(
            {
                "dataset_type": ds_type,
                "implicature_recognition_accuracy": compute_human_metric(
                    subset, metric="implicature_recognition_accuracy"
                ),
                "cancellation_recognition_accuracy": compute_human_metric(
                    subset, metric="cancellation_recognition_accuracy"
                ),
                "belief_update_accuracy": compute_human_metric(subset, metric="belief_update_accuracy"),
            }
        )
    return pd.DataFrame(human_metrics)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_human_ratings_zscored_avg(human_data: pd.DataFrame, output_path: Path) -> None:
    color_wo_cancellation = "#8E44AD"
    color_w_cancellation = "#F39C12"

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6, 3.5))
    plt.rcParams["font.size"] = 11

    col = "likelihood_zscored_by_workerid"
    scores_wo_cancellation = (
        human_data[~human_data["contains_cancellation"]].groupby("item")[col].mean()
    )
    scores_w_cancellation = (
        human_data[human_data["contains_cancellation"]].groupby("item")[col].mean()
    )

    z_bins = np.linspace(-2, 2, 25)
    ax.hist(
        scores_wo_cancellation,
        bins=z_bins,
        alpha=0.8,
        label="Items w/o Cancellation",
        color=color_wo_cancellation,
        edgecolor="black",
        linewidth=1,
    )
    ax.hist(
        scores_w_cancellation,
        bins=z_bins,
        alpha=0.8,
        label="Items w/ Cancellation",
        color=color_w_cancellation,
        edgecolor="black",
        linewidth=1,
    )
    ax.set_xlabel("Z-Scored Likelihood Rating", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.legend(fontsize=11, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bar_human_ratings_disag(human_data: pd.DataFrame, output_path: Path) -> None:
    # Same per-item-averaged z-scores as plot_human_ratings_zscored_avg, but
    # split into a 2x2 grid (one panel per dataset type) instead of one
    # combined panel across all dataset types.
    color_wo_cancellation = "#8E44AD"
    color_w_cancellation = "#F39C12"

    plot_location = {
        "Scalar Imp.": (0, 0),
        "Discourse Imp.": (1, 0),
        "Synthetic Conv. Imp.": (0, 1),
        "Naturally-Occurring Conv. Imp.": (1, 1),
    }

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(2 * 6, 2 * 3.5))
    plt.rcParams["font.size"] = 11

    col = "likelihood_zscored_by_workerid"
    for dataset_type in DATASET_TYPES:
        i_row, i_col = plot_location[dataset_type]
        subset_wo_cancellation = (
            human_data[~human_data["contains_cancellation"] & (human_data["dataset_type"] == dataset_type)]
            .groupby("item")[col]
            .mean()
            .dropna()
        )
        subset_w_cancellation = (
            human_data[human_data["contains_cancellation"] & (human_data["dataset_type"] == dataset_type)]
            .groupby("item")[col]
            .mean()
            .dropna()
        )
        z_bins = np.linspace(-2, 2, 25)
        ax[i_row, i_col].hist(
            subset_wo_cancellation,
            bins=z_bins,
            alpha=0.8,
            label="Items w/o Cancellation",
            color=color_wo_cancellation,
            edgecolor="black",
            linewidth=1,
        )
        ax[i_row, i_col].hist(
            subset_w_cancellation,
            bins=z_bins,
            alpha=0.8,
            label="Items w/ Cancellation",
            color=color_w_cancellation,
            edgecolor="black",
            linewidth=1,
        )
        ax[i_row, i_col].set_title(dataset_type, fontsize=14)
        if i_col == 0:
            ax[i_row, i_col].set_ylabel("Count", fontsize=12)
        if i_row == 1:
            ax[i_row, i_col].set_xlabel("Z-Scored Likelihood Rating", fontsize=12)
        ax[i_row, i_col].axvline(x=0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    handles = [
        Rectangle((0, 0), 1, 1, fc=color_wo_cancellation, ec="black", linewidth=1),
        Rectangle((0, 0), 1, 1, fc=color_w_cancellation, ec="black", linewidth=1),
    ]
    labels = ["Items w/o Cancellation", "Items w/ Cancellation"]
    fig.legend(handles, labels, bbox_to_anchor=(0.5, -0.05), loc="lower center", ncol=2, fontsize=12)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_prior_vs_original_implicature_acc(
    llm_metrics: pd.DataFrame, human_metrics: pd.DataFrame, output_path: Path
) -> None:
    # Filter llm_metrics for implicatureX (og) and implicatureX_prior
    og_metrics = llm_metrics[llm_metrics["cancellation_type"] == "implicatureX"]
    prior_metrics = llm_metrics[llm_metrics["cancellation_type"] == "implicatureX_prior"]

    accuracies_data = []
    for ds_type in DATASET_TYPES:
        for llm in MAIN_MODELS.keys():
            og_row = og_metrics[(og_metrics["llm"] == llm) & (og_metrics["dataset_type"] == ds_type)]
            prior_row = prior_metrics[
                (prior_metrics["llm"] == llm) & (prior_metrics["dataset_type"] == ds_type)
            ]
            assert len(og_row) == 1 and len(prior_row) == 1
            accuracies_data.append(
                {
                    "dataset_type": ds_type,
                    "llm": llm,
                    "og": og_row["implicature_recognition_accuracy"].values[0],
                    "prior": prior_row["implicature_recognition_accuracy"].values[0],
                }
            )
    accuracies_df = pd.DataFrame(accuracies_data)

    human_accuracy_by_ds = {}
    for ds_type in DATASET_TYPES:
        human_row = human_metrics[human_metrics["dataset_type"] == ds_type]
        assert len(human_row) == 1
        human_accuracy_by_ds[ds_type] = human_row["implicature_recognition_accuracy"].values[0]

    fig, axs = plt.subplots(nrows=1, ncols=len(DATASET_TYPES), figsize=(4 * len(DATASET_TYPES), 4))

    width = 0.15
    spacing = 0.05

    for ax_idx, (ax, ds_type) in enumerate(zip(axs, DATASET_TYPES)):
        ds_subset = accuracies_df[accuracies_df["dataset_type"] == ds_type]
        positions = np.linspace(0, len(MAIN_MODELS) * (2 * width + spacing), len(MAIN_MODELS))

        for i, model in enumerate(MAIN_MODELS.keys()):
            pos = positions[i]
            color = MAIN_MODELS[model]["color"]
            model_data = ds_subset[ds_subset["llm"] == model].iloc[0]

            # Prior on left (with hatch)
            ax.bar(
                pos - width / 2,
                model_data["prior"],
                width=width,
                color=color,
                edgecolor="black",
                linewidth=1,
                alpha=0.8,
                hatch="//",
            )
            # Original on right (solid)
            ax.bar(
                pos + width / 2,
                model_data["og"],
                width=width,
                color=color,
                edgecolor="black",
                linewidth=1,
                alpha=0.8,
            )

        human_acc = human_accuracy_by_ds[ds_type]
        ax.axhline(y=human_acc, color="black", linestyle="--", linewidth=2, label="Human")

        ax.set_title(ds_type, fontsize=18)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([])

        if ax_idx == 0:
            ax.set_ylabel("Implicature Recognition\nAccuracy", fontsize=16)

    handles = [
        Rectangle((0, 0), 1, 1, fc=MAIN_MODELS[model]["color"], ec="black", linewidth=1)
        for model in MAIN_MODELS
    ]
    handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2))
    labels = [MAIN_MODELS[model]["name"] for model in MAIN_MODELS] + ["Human"]

    leg1 = fig.legend(
        handles,
        labels,
        loc="lower center",
        fontsize=16,
        ncols=4,
        bbox_to_anchor=(0.42, -0.18),
        frameon=True,
        fancybox=False,
        shadow=False,
    )
    fig.add_artist(leg1)

    prior_original_handles = [
        Patch(facecolor="gray", edgecolor="black", hatch="//", label="Prior"),
        Patch(facecolor="gray", edgecolor="black", label="Original"),
    ]
    fig.legend(
        handles=prior_original_handles,
        loc="lower left",
        fontsize=16,
        ncols=2,
        bbox_to_anchor=(0.78, -0.14),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cancellation_rec_acc(
    llm_metrics: pd.DataFrame, human_metrics: pd.DataFrame, output_path: Path
) -> None:
    filtered_metrics = llm_metrics[llm_metrics["cancellation_type"] == "implicatureX"]

    accuracies_by_ds = {ds_type: [] for ds_type in DATASET_TYPES}
    for ds_type in DATASET_TYPES:
        ds_subset = filtered_metrics[filtered_metrics["dataset_type"] == ds_type]
        for llm in MAIN_MODELS.keys():
            accuracies_by_ds[ds_type].append(
                ds_subset[ds_subset["llm"] == llm]["cancellation_recognition_accuracy"].values[0]
            )

    human_accuracy_by_ds = {}
    for ds_type in DATASET_TYPES:
        human_row = human_metrics[human_metrics["dataset_type"] == ds_type]
        human_accuracy_by_ds[ds_type] = human_row["cancellation_recognition_accuracy"].values[0]

    n_cols = len(DATASET_TYPES)
    fig, axs = plt.subplots(nrows=1, ncols=n_cols, figsize=(4 * n_cols, 4))
    width = 0.3
    spacing = 0.05

    for ax_idx, (ax, ds_type) in enumerate(zip(axs, DATASET_TYPES)):
        positions = np.linspace(0, len(MAIN_MODELS) * (width + spacing), len(MAIN_MODELS))
        colors = [MAIN_MODELS[model]["color"] for model in MAIN_MODELS]
        ax.bar(
            positions,
            accuracies_by_ds[ds_type],
            color=colors,
            width=width,
            edgecolor="black",
            linewidth=1,
            alpha=0.8,
        )
        human_acc_for_ds = human_accuracy_by_ds[ds_type]
        ax.axhline(y=human_acc_for_ds, color="black", linestyle="--", linewidth=2, label="Human")
        ax.set_title(ds_type, fontsize=18)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([])
        if ax_idx == 0:
            ax.set_ylabel("Cancellation Recognition\nAccuracy", fontsize=16)

    handles = [
        Rectangle((0, 0), 1, 1, fc=MAIN_MODELS[model]["color"], ec="black", linewidth=1)
        for model in MAIN_MODELS
    ]
    handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2))
    labels = [MAIN_MODELS[model]["name"] for model in MAIN_MODELS] + ["Human"]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        fontsize=16,
        ncols=4,
        bbox_to_anchor=(0.52, -0.18),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_belief_update_accuracy(
    llm_metrics: pd.DataFrame, human_metrics: pd.DataFrame, output_path: Path
) -> None:
    filtered_metrics = llm_metrics[llm_metrics["cancellation_type"] == "implicatureX"]

    accuracies_by_ds = {ds_type: [] for ds_type in DATASET_TYPES}
    for ds_type in DATASET_TYPES:
        ds_subset = filtered_metrics[filtered_metrics["dataset_type"] == ds_type]
        for llm in MAIN_MODELS.keys():
            accuracies_by_ds[ds_type].append(
                ds_subset[ds_subset["llm"] == llm]["belief_update_accuracy"].values[0]
            )

    human_accuracy_by_ds = {}
    for ds_type in DATASET_TYPES:
        human_row = human_metrics[human_metrics["dataset_type"] == ds_type]
        human_accuracy_by_ds[ds_type] = human_row["belief_update_accuracy"].values[0]

    n_cols = len(DATASET_TYPES)
    fig, axs = plt.subplots(nrows=1, ncols=n_cols, figsize=(4 * n_cols, 4))
    width = 0.3
    spacing = 0.05

    for ax_idx, (ax, ds_type) in enumerate(zip(axs, DATASET_TYPES)):
        positions = np.linspace(0, len(MAIN_MODELS) * (width + spacing), len(MAIN_MODELS))
        colors = [MAIN_MODELS[model]["color"] for model in MAIN_MODELS]
        ax.bar(
            positions,
            accuracies_by_ds[ds_type],
            color=colors,
            width=width,
            edgecolor="black",
            linewidth=1,
            alpha=0.8,
        )
        human_acc_for_ds = human_accuracy_by_ds[ds_type]
        ax.axhline(y=human_acc_for_ds, color="black", linestyle="--", linewidth=2, label="Human")
        ax.set_title(ds_type, fontsize=18)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([])
        if ax_idx == 0:
            ax.set_ylabel("Belief Update Accuracy", fontsize=16)

    handles = [
        Rectangle((0, 0), 1, 1, fc=MAIN_MODELS[model]["color"], ec="black", linewidth=1)
        for model in MAIN_MODELS
    ]
    handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2))
    labels = [MAIN_MODELS[model]["name"] for model in MAIN_MODELS] + ["Human"]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        fontsize=16,
        ncols=4,
        bbox_to_anchor=(0.52, -0.18),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_direction_and_bounds_naturally_occurring(
    llm_metrics: pd.DataFrame,
    human_metrics: pd.DataFrame,
    direction_output_path: Path,
    bounds_output_path: Path,
) -> None:
    ds_type_filter = "Naturally-Occurring Conv. Imp."

    # =========================
    # DATA COLLECTION - Direction Update
    # =========================
    bar_data_direction = {"cancel": [], "neutral": [], "strengthen": []}

    for llm in MAIN_MODELS.keys():
        cancel_subset = llm_metrics[
            (llm_metrics["llm"] == llm)
            & (llm_metrics["cancellation_type"] == "implicatureX")
            & (llm_metrics["dataset_type"] == ds_type_filter)
        ]
        bar_data_direction["cancel"].append(
            cancel_subset["cancellation_recognition_accuracy"].values[0]
        )

        neutral_subset = llm_metrics[
            (llm_metrics["llm"] == llm)
            & (llm_metrics["cancellation_type"] == "implicatureApprox")
            & (llm_metrics["dataset_type"] == ds_type_filter)
        ]
        bar_data_direction["neutral"].append(neutral_subset["neutral_accuracy"].values[0])

        strengthen_subset = llm_metrics[
            (llm_metrics["llm"] == llm)
            & (llm_metrics["cancellation_type"] == "implicaturePlus")
            & (llm_metrics["dataset_type"] == ds_type_filter)
        ]
        bar_data_direction["strengthen"].append(
            strengthen_subset["strengthening_accuracy"].values[0]
        )

    # =========================
    # DATA COLLECTION - Upper Bounds
    # =========================
    og_accuracies = []
    in_fact_accuracies = []

    for llm in MAIN_MODELS.keys():
        og_row = llm_metrics[
            (llm_metrics["llm"] == llm)
            & (llm_metrics["cancellation_type"] == "implicatureX")
            & (llm_metrics["dataset_type"] == ds_type_filter)
        ]
        og_accuracies.append(og_row["cancellation_recognition_accuracy"].values[0])

        in_fact_row = llm_metrics[
            (llm_metrics["llm"] == llm)
            & (llm_metrics["cancellation_type"] == "implicatureBot")
            & (llm_metrics["dataset_type"] == ds_type_filter)
        ]
        in_fact_accuracies.append(in_fact_row["cancellation_recognition_accuracy"].values[0])

    human_row = human_metrics[human_metrics["dataset_type"] == ds_type_filter]
    human_accuracy = human_row["cancellation_recognition_accuracy"].values[0]

    # =========================
    # FIGURE 1: DIRECTION UPDATE PLOT
    # =========================
    fig_direction = plt.figure(figsize=(8, 5))
    ax_direction = fig_direction.add_subplot(111)

    width = 0.12
    spacing = 0.05
    positions = np.linspace(0, len(MAIN_MODELS) * (3 * width + spacing), len(MAIN_MODELS))

    for model_idx, (llm, model_info) in enumerate(MAIN_MODELS.items()):
        pos = positions[model_idx]
        color = model_info["color"]

        offsets = [-width, 0, width]
        hatches = [None, "o", "+"]
        condition_order = ["cancel", "neutral", "strengthen"]

        for offset, hatch, cond in zip(offsets, hatches, condition_order):
            val = bar_data_direction[cond][model_idx]
            ax_direction.bar(
                pos + offset,
                val,
                width=width,
                color=color,
                edgecolor="black",
                linewidth=1,
                alpha=0.8,
                hatch=hatch,
            )

    ax_direction.set_ylabel("Belief Update Accuracy", fontsize=16)
    ax_direction.set_ylim(0, 1.05)
    ax_direction.set_xticks([])

    model_handles = [
        Patch(facecolor=MAIN_MODELS[model]["color"], edgecolor="black", linewidth=1)
        for model in MAIN_MODELS
    ]
    model_legend = fig_direction.legend(
        model_handles,
        [MAIN_MODELS[model]["name"] for model in MAIN_MODELS],
        loc="lower center",
        fontsize=16,
        ncols=3,
        bbox_to_anchor=(0.5, 0.1),
        frameon=True,
        fancybox=False,
        shadow=False,
    )
    fig_direction.add_artist(model_legend)

    condition_handles = [
        Patch(facecolor="gray", edgecolor="black", label="Cancelling $u^\\times$"),
        Patch(facecolor="gray", edgecolor="black", hatch="o", label="Unchanging $u^\\approx$"),
        Patch(facecolor="gray", edgecolor="black", hatch="+", label="Strengthening $u^+$"),
    ]
    fig_direction.legend(
        handles=condition_handles,
        loc="lower left",
        fontsize=16,
        ncols=3,
        bbox_to_anchor=(-0.01, 0.0),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35)
    fig_direction.savefig(direction_output_path, bbox_inches="tight", dpi=300)
    plt.close(fig_direction)

    # =========================
    # FIGURE 2: UPPER BOUNDS PLOT
    # =========================
    fig_bounds = plt.figure(figsize=(8, 5))
    ax_bounds = fig_bounds.add_subplot(111)

    positions_bounds = np.linspace(0, len(MAIN_MODELS) * (2 * width + spacing), len(MAIN_MODELS))

    for i, (llm, model_info) in enumerate(MAIN_MODELS.items()):
        pos = positions_bounds[i]
        color = model_info["color"]

        ax_bounds.bar(
            pos - width / 2,
            og_accuracies[i],
            width=width,
            color=color,
            edgecolor="black",
            linewidth=1,
            alpha=0.8,
        )
        ax_bounds.bar(
            pos + width / 2,
            in_fact_accuracies[i],
            width=width,
            color=color,
            edgecolor="black",
            linewidth=1,
            alpha=0.8,
            hatch="x",
        )

    ax_bounds.axhline(y=human_accuracy, color="black", linestyle="--", linewidth=2, label="Human")

    ax_bounds.set_ylabel("Cancellation Recognition\nAccuracy", fontsize=16)
    ax_bounds.set_ylim(0, 1.05)
    ax_bounds.set_xticks([])

    model_handles_bounds = [
        Patch(facecolor=MAIN_MODELS[model]["color"], edgecolor="black", linewidth=1)
        for model in MAIN_MODELS
    ]
    model_handles_bounds.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2))
    model_labels_bounds = [MAIN_MODELS[model]["name"] for model in MAIN_MODELS] + ["Human"]

    model_legend_bounds = fig_bounds.legend(
        model_handles_bounds,
        model_labels_bounds,
        loc="lower center",
        fontsize=16,
        ncols=3,
        bbox_to_anchor=(0.5, 0.10),
        frameon=True,
        fancybox=False,
        shadow=False,
    )
    fig_bounds.add_artist(model_legend_bounds)

    og_infact_handles = [
        Patch(facecolor="gray", edgecolor="black", label="Original"),
        Patch(facecolor="gray", edgecolor="black", hatch="x", label="Negation $u^\\bot$"),
    ]
    fig_bounds.legend(
        handles=og_infact_handles,
        loc="lower left",
        fontsize=16,
        ncols=3,
        bbox_to_anchor=(0.25, 0.0),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35)
    fig_bounds.savefig(bounds_output_path, bbox_inches="tight", dpi=300)
    plt.close(fig_bounds)


def plot_scatter_human_ratings_disag(human_data: pd.DataFrame, output_path: Path) -> None:
    col = "mean_likelihood_zscored_by_workerid"
    plot_location = {
        "Scalar Imp.": (0, 0),
        "Discourse Imp.": (1, 0),
        "Synthetic Conv. Imp.": (0, 1),
        "Naturally-Occurring Conv. Imp.": (1, 1),
    }

    grouped_by_item = (
        human_data.groupby(["item", "contains_cancellation"])["likelihood_zscored_by_workerid"]
        .mean()
        .reset_index(name=col)
    )
    grouped_by_item["dataset_type"] = grouped_by_item["item"].apply(item_to_dataset_type)

    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(2 * 6, 2 * 3.5))
    for dataset_type in DATASET_TYPES:
        i_row, i_col = plot_location[dataset_type]
        ax = axs[i_row, i_col]
        subset = grouped_by_item[grouped_by_item["dataset_type"] == dataset_type]
        wo = subset[~subset["contains_cancellation"]][["item", col]].rename(columns={col: "wo"})
        w = subset[subset["contains_cancellation"]][["item", col]].rename(columns={col: "w"})
        paired = wo.merge(w, on="item")

        ax.scatter(paired["wo"], paired["w"], alpha=0.6)
        if i_row == 1:
            ax.set_xlabel("Z-Scores of Items w/o Cancellation")
        if i_col == 0:
            ax.set_ylabel("Z-Scores of Items w/ Cancellation")
        ax.set_title(dataset_type)

        pearson, p_value = stats.pearsonr(paired["wo"], paired["w"])
        ax.text(
            0.1,
            0.9,
            transform=ax.transAxes,
            fontsize=12,
            s=f"$r$={pearson:.2f}, $p$={p_value:.3f}",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_update_rec_acc_by_direction(llm_metrics: pd.DataFrame, output_path: Path) -> None:
    # All-4-dataset-types version of the direction plot (not filtered to just
    # Naturally-Occurring Conv. Imp. like plot_direction_and_bounds_naturally_occurring).
    bar_data = {
        "cancel": {ds_type: [] for ds_type in DATASET_TYPES},
        "neutral": {ds_type: [] for ds_type in DATASET_TYPES},
        "strengthen": {ds_type: [] for ds_type in DATASET_TYPES},
    }

    for ds_type in DATASET_TYPES:
        for llm in MAIN_MODELS.keys():
            cancel_subset = llm_metrics[
                (llm_metrics["llm"] == llm)
                & (llm_metrics["cancellation_type"] == "implicatureX")
                & (llm_metrics["dataset_type"] == ds_type)
            ]
            assert len(cancel_subset) == 1
            bar_data["cancel"][ds_type].append(
                cancel_subset["cancellation_recognition_accuracy"].values[0]
            )

            neutral_subset = llm_metrics[
                (llm_metrics["llm"] == llm)
                & (llm_metrics["cancellation_type"] == "implicatureApprox")
                & (llm_metrics["dataset_type"] == ds_type)
            ]
            assert len(neutral_subset) == 1
            bar_data["neutral"][ds_type].append(neutral_subset["neutral_accuracy"].values[0])

            strengthen_subset = llm_metrics[
                (llm_metrics["llm"] == llm)
                & (llm_metrics["cancellation_type"] == "implicaturePlus")
                & (llm_metrics["dataset_type"] == ds_type)
            ]
            assert len(strengthen_subset) == 1
            bar_data["strengthen"][ds_type].append(
                strengthen_subset["strengthening_accuracy"].values[0]
            )

    n_cols = len(DATASET_TYPES)
    fig, axs = plt.subplots(nrows=1, ncols=n_cols, figsize=(4 * n_cols, 4))
    fig.subplots_adjust(bottom=0.12)

    width = 0.12
    spacing = 0.05

    for ax_idx, (ax, ds_type) in enumerate(zip(axs, DATASET_TYPES)):
        positions = np.linspace(0, len(MAIN_MODELS) * (3 * width + spacing), len(MAIN_MODELS))

        for model_idx, (llm, model_info) in enumerate(MAIN_MODELS.items()):
            pos = positions[model_idx]
            color = model_info["color"]

            offsets = [-width, 0, width]
            hatches = [None, "o", "+"]
            condition_order = ["cancel", "neutral", "strengthen"]

            for offset, hatch, cond in zip(offsets, hatches, condition_order):
                val = bar_data[cond][ds_type][model_idx]
                ax.bar(
                    pos + offset,
                    val,
                    width=width,
                    color=color,
                    edgecolor="black",
                    linewidth=1,
                    alpha=0.8,
                    hatch=hatch,
                )

        ax.set_title(ds_type, fontsize=18)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([])
        if ax_idx == 0:
            ax.set_ylabel("Update Recognition\nAccuracy", fontsize=16)

    model_legend_elements = [
        Patch(facecolor=model_info["color"], edgecolor="black", linewidth=1, label=model_info["name"])
        for model_info in MAIN_MODELS.values()
    ]
    model_legend = fig.legend(
        handles=model_legend_elements,
        loc="lower center",
        fontsize=16,
        ncols=4,
        bbox_to_anchor=(0.42, -0.07),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    condition_legend_elements = [
        Patch(facecolor="gray", edgecolor="black", label="Cancelling $u^\\times$"),
        Patch(facecolor="gray", edgecolor="black", hatch="o", label="Unchanging $u^\\approx$"),
        Patch(facecolor="gray", edgecolor="black", hatch="+", label="Strengthening $u^+$"),
    ]
    condition_legend = fig.legend(
        handles=condition_legend_elements,
        loc="lower left",
        fontsize=16,
        ncols=1,
        bbox_to_anchor=(0.78, -0.14),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    fig.add_artist(model_legend)
    fig.add_artist(condition_legend)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_cancellation_rec_acc_w_negation(
    llm_metrics: pd.DataFrame, human_metrics: pd.DataFrame, output_path: Path
) -> None:
    # All-4-dataset-types version of the bounds plot (not filtered to just
    # Naturally-Occurring Conv. Imp. like plot_direction_and_bounds_naturally_occurring).
    og_accuracies_by_ds = {ds_type: [] for ds_type in DATASET_TYPES}
    in_fact_accuracies_by_ds = {ds_type: [] for ds_type in DATASET_TYPES}

    for ds_type in DATASET_TYPES:
        for llm in MAIN_MODELS.keys():
            og_row = llm_metrics[
                (llm_metrics["llm"] == llm)
                & (llm_metrics["cancellation_type"] == "implicatureX")
                & (llm_metrics["dataset_type"] == ds_type)
            ]
            assert len(og_row) == 1
            og_accuracies_by_ds[ds_type].append(og_row["cancellation_recognition_accuracy"].values[0])

            in_fact_row = llm_metrics[
                (llm_metrics["llm"] == llm)
                & (llm_metrics["cancellation_type"] == "implicatureBot")
                & (llm_metrics["dataset_type"] == ds_type)
            ]
            assert len(in_fact_row) == 1
            in_fact_accuracies_by_ds[ds_type].append(
                in_fact_row["cancellation_recognition_accuracy"].values[0]
            )

    human_accuracy_by_ds = {}
    for ds_type in DATASET_TYPES:
        human_row = human_metrics[human_metrics["dataset_type"] == ds_type]
        assert len(human_row) == 1
        human_accuracy_by_ds[ds_type] = human_row["cancellation_recognition_accuracy"].values[0]

    n_cols = len(DATASET_TYPES)
    fig, axs = plt.subplots(nrows=1, ncols=n_cols, figsize=(4 * n_cols, 4))
    fig.subplots_adjust(bottom=0.12)

    width = 0.12
    spacing = 0.05

    for ax_idx, (ax, ds_type) in enumerate(zip(axs, DATASET_TYPES)):
        positions = np.linspace(0, len(MAIN_MODELS) * (2 * width + spacing), len(MAIN_MODELS))

        for i, (llm, model_info) in enumerate(MAIN_MODELS.items()):
            pos = positions[i]
            color = model_info["color"]

            ax.bar(
                pos - width / 2,
                og_accuracies_by_ds[ds_type][i],
                width=width,
                color=color,
                edgecolor="black",
                linewidth=1,
                alpha=0.8,
            )
            ax.bar(
                pos + width / 2,
                in_fact_accuracies_by_ds[ds_type][i],
                width=width,
                color=color,
                edgecolor="black",
                linewidth=1,
                alpha=0.8,
                hatch="x",
            )

        human_acc_for_ds = human_accuracy_by_ds[ds_type]
        ax.axhline(y=human_acc_for_ds, color="black", linestyle="--", linewidth=2, label="Human")

        ax.set_title(ds_type, fontsize=18)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([])
        if ax_idx == 0:
            ax.set_ylabel("Cancellation Recognition\nAccuracy", fontsize=16)

    model_handles = [
        Patch(facecolor=MAIN_MODELS[model]["color"], edgecolor="black", linewidth=1)
        for model in MAIN_MODELS
    ]
    model_handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2))
    model_labels = [MAIN_MODELS[model]["name"] for model in MAIN_MODELS] + ["Human"]

    leg1 = fig.legend(
        model_handles,
        model_labels,
        loc="lower center",
        fontsize=16,
        ncols=4,
        bbox_to_anchor=(0.42, 0.01),
        frameon=True,
        fancybox=False,
        shadow=False,
    )
    fig.add_artist(leg1)

    og_infact_handles = [
        Patch(facecolor="gray", edgecolor="black", label="Original $u^\\times$"),
        Patch(facecolor="gray", edgecolor="black", hatch="x", label="Negation $u^\\bot$"),
    ]
    fig.legend(
        handles=og_infact_handles,
        loc="lower left",
        fontsize=16,
        ncols=1,
        bbox_to_anchor=(0.78, 0.01),
        frameon=True,
        fancybox=False,
        shadow=False,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

PREFERRED_FAMILY_ORDER = [
    "Gemma 3",
    "Llama 3",
    "Qwen 2.5",
    "Qwen 3",
    "Qwen 3 Thinking",
    "GPT",
    "GPT Thinking",
]


def generate_table(
    llm_metrics: pd.DataFrame,
    human_metrics: pd.DataFrame,
    cancellation_type: str,
    metric: str,
    caption: str,
    label: str,
    output_path: Path,
) -> None:
    # NOTE: the original cell-14 version of this table did not filter by
    # cancellation_type at all, relying on whichever row happened to be first
    # for a given (llm, dataset_type) - fragile, since llm_metrics has one row
    # per (llm, cancellation_type, dataset_type). Filtering explicitly here.
    filtered = llm_metrics[llm_metrics["cancellation_type"] == cancellation_type]
    # Not every model present in the data is part of the paper's 28-config
    # model list (e.g. mistralai/Mistral-Small-24B-Instruct-2501 was excluded
    # - see dataset_name_mapping memory note); only include recognized ones.
    all_models = sorted(m for m in filtered["llm"].unique() if m in MODELS)
    model_to_family = {model: info["family"] for model, info in MODELS.items()}

    family_groups: dict[str, list[str]] = {}
    for model in all_models:
        family_groups.setdefault(model_to_family[model], []).append(model)
    for family_key in family_groups:
        family_groups[family_key].sort(key=lambda m: MODELS[m]["order"])

    ordered_families = [f for f in PREFERRED_FAMILY_ORDER if f in family_groups]

    table_rows = []
    for family_key in ordered_families:
        table_rows.append({"model": f"\\textbf{{{family_key}}}", "values": [""] * len(DATASET_TYPES)})
        for model in family_groups[family_key]:
            model_display = MODELS_NAMES.get(model, model)
            row_data = []
            for ds_type in DATASET_TYPES:
                subset = filtered[(filtered["llm"] == model) & (filtered["dataset_type"] == ds_type)]
                if not subset.empty:
                    row_data.append(f"{subset[metric].values[0]:.3f}")
                else:
                    row_data.append("---")
            table_rows.append({"model": model_display, "values": row_data})

    # Human comparison row: only added if this metric was actually computed
    # for humans (implicature/cancellation/belief_update_accuracy). No human
    # equivalent exists for neutral_accuracy/strengthening_accuracy (used by
    # the approx/plus tables) since the crowdsourcing study doesn't have that
    # concept.
    if metric in human_metrics.columns:
        human_row_vals = []
        for ds_type in DATASET_TYPES:
            subset = human_metrics[human_metrics["dataset_type"] == ds_type]
            if not subset.empty:
                human_row_vals.append(f"{subset[metric].values[0]:.3f}")
            else:
                human_row_vals.append("---")
        table_rows.append({"model": "\\textbf{Human (avg.)}", "values": human_row_vals})

    latex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        " Model & \\makecell{Scalar\\\\Implicature} & \\makecell{Discourse\\\\Implicature}"
        " & \\makecell{Synthetic\\\\Conversational Implicature}"
        " & \\makecell{Naturally-Occurring\\\\Conversational Implicature} \\\\",
        "\\midrule",
    ]
    for i, row in enumerate(table_rows):
        latex_lines.append(f" {row['model']:<35} & {' & '.join(row['values'])} \\\\")
        if i < len(table_rows) - 1 and table_rows[i + 1]["model"].startswith("\\textbf{"):
            latex_lines.append("\\midrule")
    latex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\end{table}",
        ]
    )

    with open(output_path, "w") as f:
        f.write("\n".join(latex_lines))


def generate_agreement_tables(
    expert_data: pd.DataFrame,
    agreement_output_path: Path,
    plausibility_confusion_output_path: Path,
    cancellation_confusion_output_path: Path,
) -> None:
    # Ported from src/expert_annotation/agreement.ipynb (cell 0). Cancellation
    # agreement is only computed on items where both annotators agreed the
    # implicature is plausible in the first place (Cancellation - A{1,2} is a
    # placeholder value otherwise). No distractor/attention-check filtering -
    # the target table's counts (43/4/4/3) match the full 54-row data as-is.
    plaus_a1 = expert_data["Plausibility - A1"]
    plaus_a2 = expert_data["Plausibility - A2"]
    plaus_agreement = (plaus_a1 == plaus_a2).mean()
    plaus_kappa = cohen_kappa_score(plaus_a1, plaus_a2)
    plaus_pabak = 2 * plaus_agreement - 1

    filtered = expert_data[(plaus_a1 == "Plausible Implicature") & (plaus_a2 == "Plausible Implicature")]
    cancel_a1 = filtered["Cancellation - A1"]
    cancel_a2 = filtered["Cancellation - A2"]
    cancel_agreement = (cancel_a1 == cancel_a2).mean()
    cancel_kappa = cohen_kappa_score(cancel_a1, cancel_a2)
    cancel_pabak = 2 * cancel_agreement - 1

    agreement_lines = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\resizebox{\\columnwidth}{!}{%",
        "    \\begin{tabular}{lccc}",
        "        \\toprule",
        "        & \\makecell{Raw\\\\Agreement} & Cohen's $\\kappa$ & PABAK \\\\",
        "        \\midrule",
        f"        \\makecell[l]{{Implicature\\\\Plausibility}}  & {plaus_agreement:.2f}"
        f" & {plaus_kappa:.2f} & {plaus_pabak:.2f} \\\\",
        f"        \\makecell[l]{{Cancellation\\\\Correctness}}  & {cancel_agreement:.2f}"
        f" & {cancel_kappa:.2f} & {cancel_pabak:.2f} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}}",
        "    \\caption{Inter-annotator agreement scores per annotation task.}",
        "    \\label{tab:agreement}",
        "\\end{table}",
    ]
    with open(agreement_output_path, "w") as f:
        f.write("\n".join(agreement_lines))

    pp = ((plaus_a1 == "Plausible Implicature") & (plaus_a2 == "Plausible Implicature")).sum()
    pi = ((plaus_a1 == "Plausible Implicature") & (plaus_a2 == "Implausible Implicature")).sum()
    ip = ((plaus_a1 == "Implausible Implicature") & (plaus_a2 == "Plausible Implicature")).sum()
    ii = ((plaus_a1 == "Implausible Implicature") & (plaus_a2 == "Implausible Implicature")).sum()
    plausibility_confusion_lines = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\resizebox{0.75\\columnwidth}{!}{%",
        "    \\begin{tabular}{lcc}",
        "        \\toprule",
        "        \\diagbox{$A_1$}{$A_2$}& Plausible & Implausible \\\\",
        "        \\midrule",
        f"        Plausible       & {pp} & {pi} \\\\",
        f"        Implausible     & {ip}  & {ii} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}}",
        "    \\caption{Confusion matrix of annotators $A_1$ and $A_2$ on the implicature plausibility"
        " annotation task.}",
        "    \\label{tab:confusion-plausibility}",
        "\\end{table}",
    ]
    with open(plausibility_confusion_output_path, "w") as f:
        f.write("\n".join(plausibility_confusion_lines))

    cc = ((cancel_a1 == "Yes") & (cancel_a2 == "Yes")).sum()
    ci = ((cancel_a1 == "Yes") & (cancel_a2 == "No")).sum()
    ic = ((cancel_a1 == "No") & (cancel_a2 == "Yes")).sum()
    ii2 = ((cancel_a1 == "No") & (cancel_a2 == "No")).sum()
    cancellation_confusion_lines = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\resizebox{0.75\\columnwidth}{!}{%",
        "    \\begin{tabular}{lcc}",
        "        \\toprule",
        "        \\diagbox{$A_1$}{$A_2$} & Correct & Incorrect \\\\",
        "        \\midrule",
        f"        Correct         & {cc} & {ci} \\\\",
        f"        Incorrect       & {ic}  & {ii2} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}}",
        "    \\caption{Confusion matrix of annotators $A_1$ and $A_2$ on the implicature cancellation"
        " correctness annotation task.}",
        "    \\label{tab:confusion-cancellation}",
        "\\end{table}",
    ]
    with open(cancellation_confusion_output_path, "w") as f:
        f.write("\n".join(cancellation_confusion_lines))


# Ported from src/analysis/cancellation_factor_analysis.ipynb. Row labels use
# the paper's LaTeX macros for context/belief(implicature)/trigger(utterance)/
# cancellation length variables.
KENDALL_ROW_LABELS = {
    "context_length": "$|\\context|$",
    "implicature_length": "$|\\belief|$",
    "utterance_length": "$|\\trig|$",
    "cancellation_length": "$|\\cancel|$",
}


def generate_length_probability_kendall_tables(
    results: pd.DataFrame,
    impli_output_path: Path,
    cancel_output_path: Path,
    llm: str = "meta-llama/Llama-3.3-70B-Instruct",
) -> None:
    df = results[(results["llm"] == llm) & (results["cancellation_type"] == "implicatureX")].copy()
    for col in ["context", "utterance", "implicature", "cancellation"]:
        df[col] = df[col].apply(lambda x: x if isinstance(x, str) else "")
    df["context_length"] = df["context"].apply(lambda x: len(x.split()))
    df["utterance_length"] = df["utterance"].apply(lambda x: len(x.split()))
    df["implicature_length"] = df["implicature"].apply(lambda x: len(x.split()))
    df["cancellation_length"] = df["cancellation"].apply(lambda x: len(x.split()))

    def format_tau(colx: str, coly: str, sub: pd.DataFrame) -> str:
        tau, p_value = stats.kendalltau(sub[colx], sub[coly])
        if pd.isna(tau):
            return "---"
        return f"${tau:.2f}^*$" if p_value < 0.05 else f"${tau:.2f}$"

    def build_table(
        coly: str, colx_order: list[str], col_spec: str, caption: str, label: str, output_path: Path
    ) -> None:
        lines = [
            "\\begin{table}[p]",
            "\\centering",
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            " & " + " & ".join(DATASET_TYPES) + " \\\\",
            "\\midrule",
        ]
        for colx in colx_order:
            values = [format_tau(colx, coly, df[df["dataset_type"] == ds]) for ds in DATASET_TYPES]
            lines.append(f"{KENDALL_ROW_LABELS[colx]}   & " + " & ".join(values) + " \\\\")
        lines.extend(
            [
                "\\bottomrule",
                "\\end{tabular}",
                f"\\caption{{{caption}}}",
                f"\\label{{{label}}}",
                "\\end{table}",
            ]
        )
        with open(output_path, "w") as f:
            f.write("\n".join(lines))

    build_table(
        coly="P(m|c,u)",
        colx_order=["context_length", "implicature_length", "utterance_length"],
        col_spec="lcccc",
        caption="Kendall's tau $\\tau$ between $\\probimp$ and length variables for the dataset splits."
        " Values with $^*$ indicate statistical significance ($p < 0.05$).",
        label="tab:kendall_impli",
        output_path=impli_output_path,
    )
    build_table(
        coly="P(m|c,u,u')",
        colx_order=["context_length", "implicature_length", "utterance_length", "cancellation_length"],
        col_spec="lccccc",
        caption="Kendall's tau $\\tau$ between $\\probcancel$ and length variables for the different"
        " dataset splits. Values with $^*$ indicate statistical significance ($p < 0.05$).",
        label="tab:kendall_cancel",
        output_path=cancel_output_path,
    )


@click.command()
@click.option("--results_dir", required=True)
@click.option("--human_data_path", required=True)
@click.option("--expert_annotation_path", required=True)
def main(results_dir: str, human_data_path: str, expert_annotation_path: str):
    figs_dir = REPO_PATH / "results" / "figs_tables" / "figs"
    tables_dir = REPO_PATH / "results" / "figs_tables" / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(results_dir)
    llm_metrics = compute_llm_metrics(results)
    human_data = get_processed_human_data(human_data_path)
    human_metrics = compute_human_metrics(human_data)

    plot_human_ratings_zscored_avg(human_data, figs_dir / "human_ratings_zscored_avg.pdf")
    plot_bar_human_ratings_disag(human_data, figs_dir / "bar_plot_human_ratings_disag.pdf")
    plot_prior_vs_original_implicature_acc(
        llm_metrics, human_metrics, figs_dir / "prior_vs_original_implicature_acc.pdf"
    )
    plot_cancellation_rec_acc(llm_metrics, human_metrics, figs_dir / "cancellation_rec_acc.pdf")
    plot_belief_update_accuracy(llm_metrics, human_metrics, figs_dir / "belief_update_accuracy.pdf")
    plot_direction_and_bounds_naturally_occurring(
        llm_metrics,
        human_metrics,
        figs_dir / "naturally_occurring_direction.pdf",
        figs_dir / "naturally_occurring_bounds.pdf",
    )
    plot_scatter_human_ratings_disag(human_data, figs_dir / "scatter_plot_human_ratings_disag.pdf")
    plot_update_rec_acc_by_direction(llm_metrics, figs_dir / "update_rec_acc_by_direction.pdf")
    plot_cancellation_rec_acc_w_negation(
        llm_metrics, human_metrics, figs_dir / "cancellation_rec_acc_w_negation.pdf"
    )

    # Captions/labels below for tab:implicature_acc, tab:decrease_acc, and
    # tab:impli_decrease_acc are copied verbatim from
    # Implicature-Cancellation-Overleaf/post_arr_16_03_draft.tex. The four
    # additional per-condition tables (prior/bot/plus/approx) have no existing
    # counterpart in the paper draft; their captions/labels were written by
    # cesare and use the \negdataset/\strengthdataset/\neutraldataset macros
    # defined in that same file.
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicatureX",
        metric="implicature_recognition_accuracy",
        caption="Full implicature recognition accuracy results.",
        label="tab:implicature_acc",
        output_path=tables_dir / "implicature_acc.tex",
    )
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicatureX",
        metric="cancellation_recognition_accuracy",
        caption="Full cancellation recognition accuracy results.",
        label="tab:decrease_acc",
        output_path=tables_dir / "decrease_acc.tex",
    )
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicatureX",
        metric="belief_update_accuracy",
        caption="Full belief update accuracy results. Recall that this is the proportion of "
        "items for which models perform both implicature and cancellation recognition.",
        label="tab:impli_decrease_acc",
        output_path=tables_dir / "impli_decrease_acc.tex",
    )
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicatureX_prior",
        metric="implicature_recognition_accuracy",
        caption="Full implicature recognition accuracy results for prior common ground control experiment.",
        label="tab:implicature_acc_on_prior",
        output_path=tables_dir / "implicature_acc_prior.tex",
    )
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicatureBot",
        metric="cancellation_recognition_accuracy",
        caption="Full cancellation recognition accuracy results on the \\negdataset items.",
        label="tab:cancellation_acc_on_bot",
        output_path=tables_dir / "decrease_acc_bot.tex",
    )
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicaturePlus",
        metric="strengthening_accuracy",
        caption="Full belief strengthening accuracy results on the \\strengthdataset items.",
        label="tab:strengthening_acc",
        output_path=tables_dir / "strengthening_acc_plus.tex",
    )
    generate_table(
        llm_metrics,
        human_metrics,
        cancellation_type="implicatureApprox",
        metric="neutral_accuracy",
        caption="Full belief unchanging accuracy results on the \\neutraldataset items.",
        label="tab:neutral_acc_approx",
        output_path=tables_dir / "neutral_acc_approx.tex",
    )

    expert_data = read_dataset_csv(expert_annotation_path)
    generate_agreement_tables(
        expert_data,
        agreement_output_path=tables_dir / "agreement.tex",
        plausibility_confusion_output_path=tables_dir / "confusion_plausibility.tex",
        cancellation_confusion_output_path=tables_dir / "confusion_cancellation.tex",
    )

    generate_length_probability_kendall_tables(
        results,
        impli_output_path=tables_dir / "kendall_impli.tex",
        cancel_output_path=tables_dir / "kendall_cancel.tex",
    )


if __name__ == "__main__":
    main()
