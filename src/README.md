# Source

- `exps/`: experiment entry points (`run.py` for interpretation probabilities, `generate_prompts.py`, `generate_thinking_steps.py`) and their hydra configs (`exps/configs/`).
- `llms/`: model wrapper(s) used to query open- and closed-source LLMs.
- `analysis/`: `generate_figures_and_tables.py` reproduces all paper figures/tables from `results/`.
- `utils/`: shared helpers (I/O, logging decorator).

<!-- TODO: point to bash_scripts/ for the actual commands used to run each experiment -->
