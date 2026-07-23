import os
from datetime import datetime

from omegaconf import DictConfig, OmegaConf

from src import REPO_PATH
from src.utils.helpers import write_yaml


def log_run(func):
    def wrapper(config: dict | DictConfig):
        # Extract the config
        if isinstance(config, DictConfig):
            config = OmegaConf.to_container(config, resolve=True)
        # Get the start time
        start_time = datetime.now().strftime("%Y-%m-%d-%H:%M:%S.%f")
        config["run_name"] = start_time
        config["start_time"] = start_time
        # Create dedicated output directory
        config["original_output_dir"] = config["output_dir"]
        if "output_dir" in config:
            new_output_dir = os.path.join(config["output_dir"], start_time)
            config["output_dir"] = new_output_dir
            if not os.path.exists(os.path.join(REPO_PATH, new_output_dir)):
                os.makedirs(os.path.join(REPO_PATH, new_output_dir))
        # Run the damn thing!
        func(config)
        # Log the end time
        end_time = datetime.now().strftime("%Y-%m-%d-%H:%M:%S.%f")
        config["end_time"] = end_time
        # Log the config to the dedicated directory
        if "output_dir" in config:
            write_yaml(
                yaml_contents=config,
                yaml_file_path=os.path.join(
                    REPO_PATH, config["output_dir"], "config.yaml"
                ),
            )

    return wrapper
