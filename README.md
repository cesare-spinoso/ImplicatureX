# Evaluating Communicative Belief Updates in Large Language Models via Implicature Recognition and Cancellation

<!-- TODO: one-paragraph abstract/summary + links to paper (arXiv) -->

# Datasets

The stimuli and human annotations used in this work are also hosted on HuggingFace: <!-- TODO: link -->.

- `data/datasets/`: the 5 stimulus sets (`implicatureX`, `implicatureX_prior`, `implicatureBot`, `implicaturePlus`, `implicatureApprox`) <!-- TODO: one-line description of each condition -->
- `data/crowdsourcing_annotation/`: human (Prolific) responses
- `data/expert_annotation/`: expert annotations used for dataset validation

# Code

**File structure:**

```
data/       stimuli, prompts, human/expert annotations, cached LLM outputs
results/    submission-time and regenerated model results, figures, tables
src/        experiment + analysis code
bash_scripts/  entry points for running experiments
```
<!-- TODO: expand if needed -->

**Installation:**

```
make setup
```
Installs the core dependencies (analysis/plotting). Add `experiments` extra (`uv pip install -e ".[experiments]"`) if you also want to regenerate LLM outputs from scratch.

**Replicating our results:**

<!-- TODO: point to bash_scripts/ + src/analysis/generate_figures_and_tables.py, describe the submission vs. regenerated result sets -->

# Citation

<!-- TODO: bibtex -->