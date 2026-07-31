# Evaluating Communicative Belief Updates in Large Language Models via Implicature Recognition and Cancellation

Welcome to this repository! You will find all the code, data and results relevant to [our paper](https://arxiv.org/abs/2607.25094).

# Datasets

The stimuli and human/expert annotations used in this work are also hosted on HuggingFace: [McGill-NLP/ImplicatureX](https://huggingface.co/datasets/McGill-NLP/ImplicatureX).

- `data/datasets/`: This is where you will find the 5 datasets we use in our work:
    1. `implicatureX`: The main implicature cancellation dataset we use.
    2. `implicatureX_prior`: The dataset we use to run our prior belief experiment.
    3. `implicatureBot`: The dataset we use to test the effect of explicitly negating the implicature.
    4. `implicaturePlus`: The dataset we use to test the effect of strengthening the implicature.
    5. `implicatureApprox`: The dataset we use to test keeping one's belief unchanged.
- `data/crowdsourcing_annotation/`: This is where you will find the human responses from our Prolific crowdsourcing experiment.
- `data/expert_annotation/`: This is where you will find the expert annotations on a subset of our data.

# Code

**File structure:**

```
data/       stimuli, prompts, human/expert annotations, cached LLM outputs
results/    submission-time and regenerated model results, figures, tables
src/        experiment + analysis code
    analysis/       source code to generate the figures and tables in the paper
    exps/           source code for generating the thinking steps, the prompts, and the LLM beleif probabilities
    llms            source code the base LLM class (contains methods for extracting and renormalizing logits from the model)
    utils/          source code for helper function and a experiment logging decorator
bash_scripts/   bash scripts for running all the experiments, this is the entry point to understanding the flow of our experimental pipeline, bash scripts use SLURM syntax and request 2 A100Ls
```

**Installation:**

If you want to run the code in this repo start by setting it up with:

```
make setup
```

This will allow you to run the figures and tables generation script with:

```
python src/analysis/generate_figures_and_tables.py --results_dir=<Directory containing the per-run results to read, e.g. results/regenerated> --human_data_path=<Path to the crowdsourcing CSV file> --expert_annotation_path=<Path to the expert annotation CSV file>
```

Figures and tables are always written to `results/figs_tables/figs` and `results/figs_tables/tables`. For example:

```
python src/analysis/generate_figures_and_tables.py --results_dir=results/regenerated --human_data_path=data/crowdsourcing_annotation/prolific_responses.csv --expert_annotation_path=data/expert_annotation/expert_responses.csv
```

If, in addition, you want to regenerate the LLM outputs from scratch, add the additional packages related to the experiments using: 

```uv pip install -e ".[experiments]"```


**Replicating our results:**

1. Run the `generate_thinking.sh` script to generate the thinking steps for the Qwen 3 models.
2. Run the closed source model script `closed_source.sh`.
3. Run the open source model scripts `implicature{Approx,Bot,Plus,X_prior,X}.sh`. **NOTE:** The open source model scripts should be run sequentially, otherwise race conditions will occur on the cache files.
4. Generate the tables and figures with `generate_figures_and_tables.py`

# Citation

If you use our code or data, please cite us!

```
@misc{piano2026evaluatingcommunicativebeliefupdates,
      title={Evaluating Communicative Belief Updates in Large Language Models via Implicature Recognition and Cancellation}, 
      author={Cesare {Spinoso-Di Piano} and Verna Dankers and Marius Mosbach and Jackie Chi Kit Cheung},
      year={2026},
      eprint={2607.25094},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.25094}, 
}
```