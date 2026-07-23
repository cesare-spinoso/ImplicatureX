# Data

- `datasets/`: the 5 stimulus sets used in the experiments. <!-- TODO: describe each condition -->
- `prompts/`: rendered prompts per dataset/condition, as fed to the LLMs.
- `crowdsourcing_annotation/`: Prolific human study data (raw + filtered responses). Note: some stimuli contained typos (orthographic errors, spacing, verb tense) not caught during expert annotation; these were fixed for the LLM experiments but not significant enough to warrant re-running the human study.
- `expert_annotation/`: expert annotations used for dataset validation.
- `cache/`, `closed_source_models/`: cached raw LLM responses (open- and closed-source models respectively), keyed by model.
- `thinking_steps/`, `regenerated_thinking_steps/`: extracted reasoning traces for thinking models.
