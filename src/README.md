# Source

- `exps/`: Experiment-related scripts entry points (`run.py` for LLM probabilities, `generate_prompts.py`, `generate_thinking_steps.py`) along with their hydra configs (`exps/configs/`). `closed_source_helpers.py` also contains helper functions for the closed source model experiments (to enable mirroring the logic of the open source models). `generate_diff_runs.py` creates a `diff` between the regenerated results and the submission-time results.
- `llms/`: Base LLM class for open-source models.
- `analysis/`: `generate_figures_and_tables.py` reproduces all paper figures/tables from `results/`.
- `utils/`: Helper functions (JSON, YAML) and experiment logging wrapper.