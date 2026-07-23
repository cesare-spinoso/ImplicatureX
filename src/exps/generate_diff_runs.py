import os
from pathlib import Path

import click
import pandas as pd
import yaml

from src import REPO_PATH

# Submission-time folder names  -> Camera-ready folder names (correspond to dataset names in the paper)
DATASET_NAME_MAP = {
    "og": "implicatureX",
    "in_fact": "implicatureBot",
    "strengthening_cancellations": "implicaturePlus",
    "swapped_cancellations": "implicatureApprox",
    "only_implicature": "implicatureX_prior",
}


def load_directory_runs(directory: str) -> dict[tuple[str, str, bool], pd.DataFrame]:
    ## Go through each directory, assume that it is organized by dataset name and then run name
    runs = {}
    for dataset_name_raw in os.listdir(directory):
        dataset_dir = Path(directory) / dataset_name_raw
        if not dataset_dir.is_dir():
            continue
        # Apply the dataset renaming using a constant dict above
        dataset_name = DATASET_NAME_MAP.get(dataset_name_raw, dataset_name_raw)
        for run_name in os.listdir(dataset_dir):
            run_dir = dataset_dir / run_name
            if not run_dir.is_dir():
                continue
            csv_path = run_dir / "interpretation_probs.csv"
            config_path = run_dir / "config.yaml"
            if not csv_path.exists() or not config_path.exists():
                continue
            # Load the csv and the config
            df = pd.read_csv(csv_path)
            with open(config_path) as f:
                config = yaml.safe_load(f)
            # Save the dataset, LLM, thinking using tuple keys
            key = (dataset_name, config["prob_llm"], config["use_thinking"])
            runs[key] = df
    return runs


@click.command()
@click.option(
    "--directory1",
    default=str(REPO_PATH / "results" / "submission"),
)
@click.option("--directory2", required=True)
@click.option(
    "--output_dir",
    default=str(REPO_PATH / "results"),
)
def main(directory1: str, directory2: str, output_dir: str):
    ## Create two dicts for each directory
    runs1 = load_directory_runs(directory1)
    runs2 = load_directory_runs(directory2)

    ## Generate the diff
    keys1 = set(runs1.keys())
    keys2 = set(runs2.keys())
    # Get any missing keys and record those
    missing_from_2 = keys1 - keys2
    missing_from_1 = keys2 - keys1
    common_keys = keys1 & keys2

    # For all the other common keys, compute average absolute diff between corresponding float fields
    per_key_diffs = {}
    for key in common_keys:
        dataset_name, _, _ = key
        df1 = runs1[key]
        df2 = runs2[key]
        # Original and camera-ready submission differ on this item - see README for additional details
        df1 = df1[df1["id"] != "some_all_8"]
        df2 = df2[df2["id"] != "some_all_8"]
        # Legacy format: some submission-time closed-source prior runs predate the
        # single P(m) column and instead duplicate the same value into P(m|c,u) and
        # P(m|c,u,u'). Alias P(m|c,u) to P(m) so the comparison below still works.
        if "prior" in dataset_name and "P(m)" not in df1.columns and "P(m|c,u)" in df1.columns:
            df1 = df1.rename(columns={"P(m|c,u)": "P(m)"})
        merged = df1.merge(df2, on="id", suffixes=("_1", "_2"))
        float_cols = ["P(m)"] if "prior" in dataset_name else ["P(m|c,u)", "P(m|c,u,u')"]
        per_key_diffs[key] = {
            col: float((merged[f"{col}_1"] - merged[f"{col}_2"]).abs().mean())
            for col in float_cols
        }

    # Write a text summary with any missing records, the total average per datasets and the per dataset/LLM/thinking average diffs
    lines = []
    lines.append(f"=== Missing from {directory2} ===")
    for key in sorted(missing_from_2):
        lines.append(str(key))
    lines.append("")
    lines.append(f"=== Missing from {directory1} ===")
    for key in sorted(missing_from_1):
        lines.append(str(key))
    lines.append("")

    dataset_diffs = {}
    for key, col_diffs in per_key_diffs.items():
        dataset_name = key[0]
        dataset_diffs.setdefault(dataset_name, []).append(
            sum(col_diffs.values()) / len(col_diffs)
        )
    lines.append("=== Average diff per dataset ===")
    for dataset_name in sorted(dataset_diffs):
        avg = sum(dataset_diffs[dataset_name]) / len(dataset_diffs[dataset_name])
        lines.append(f"{dataset_name}: {avg:.3e}")
    lines.append("")

    lines.append("=== Average diff per dataset/LLM/thinking ===")
    for key in sorted(per_key_diffs):
        dataset_name, model, thinking = key
        lines.append(f"{dataset_name} | {model} | thinking={thinking} : {per_key_diffs[key]}")

    output_name = f"diff_{Path(directory1).name}_{Path(directory2).name}.txt"
    output_path = Path(output_dir) / output_name
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote diff summary to {output_path}")

if __name__ == "__main__":
    main()
