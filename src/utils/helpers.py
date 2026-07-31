import os

import jsonlines
import pandas as pd
import yaml

# JSONLINES


def read_jsonlines(file_path) -> list[dict]:
    file_dir = os.path.dirname(file_path)
    if not os.path.exists(file_dir):
        os.makedirs(file_dir, exist_ok=True)
    if not os.path.exists(file_path):
        return []
    with jsonlines.open(file_path, "r") as reader:
        return [elt for elt in reader]


def write_jsonlines(dicts_to_write: list[dict], output_directory, file_name: str) -> None:
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    if not file_name.endswith(".jsonl"):
        file_name += ".jsonl"
    with jsonlines.open(os.path.join(output_directory, file_name), "w") as writer:
        writer.write_all(dicts_to_write)


def append_jsonlines(dict_to_write: list[dict], output_directory, file_name: str) -> None:
    if not os.path.exists(output_directory):
        os.makedirs(output_directory, exist_ok=True)
    if not file_name.endswith(".jsonl"):
        file_name += ".jsonl"
    with jsonlines.open(os.path.join(output_directory, file_name), "a") as writer:
        writer.write_all(dict_to_write)


# YAML


def read_yaml(yaml_file_path: str) -> dict:
    with open(yaml_file_path, "r") as f:
        yaml_contents = yaml.safe_load(f)
    if yaml_contents is None:
        return {}
    return yaml_contents


def write_yaml(yaml_contents: dict, yaml_file_path: str) -> None:
    with open(yaml_file_path, "w") as f:
        yaml.dump(yaml_contents, f)


# CSV


def read_dataset_csv(csv_path, **kwargs) -> pd.DataFrame:
    # Some CSVs have a leading `#`-prefixed comment line before the real
    # header; it must be skipped otherwise it doesn't load correctly.
    with open(csv_path) as f:
        first_line = f.readline()
    skiprows = 1 if first_line.startswith("#") else 0
    return pd.read_csv(csv_path, skiprows=skiprows, **kwargs)