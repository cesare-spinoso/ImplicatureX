#!/bin/bash
#SBATCH --open-mode=truncate                            # Should erase contents of previous run
#SBATCH --gres=gpu:a100l:2
#SBATCH --mem=30G
#SBATCH --time=48:00:00

module load anaconda/3

conda activate impli_cancel

source ./helpers.sh

cd /home/mila/c/cesare.spinoso/Implicature-Cancellation/paper_repo/src/exps

# NOTE: If a run is missing it's prob because running_models.txt was not emptied

config_name="compute_interpretation_probs"
dataset_path="data/prompts/prompts_implicatureX_prior.csv"
output_dir="results/regenerated/implicatureX_prior"
running_file="/home/mila/c/cesare.spinoso/Implicature-Cancellation/paper_repo/bash_scripts/interpretation_probs/running_models.txt"

run_models "$config_name" "$dataset_path" "$output_dir" "$running_file"
