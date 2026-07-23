from pathlib import Path

REPO_PATH = Path(__file__).resolve().parent.parent

REPO_LOG_FILE = REPO_PATH / "logs" / "main.log"

REPO_EXP_YAML = REPO_PATH / "logs" / "experiments.yaml"