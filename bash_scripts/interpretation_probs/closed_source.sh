#!/bin/bash
#SBATCH --open-mode=truncate                            # Should erase contents of previous run
#SBATCH --mem=30G
#SBATCH --time=48:00:00

module load anaconda/3

conda activate impli_cancel

source ./helpers.sh

cd /home/mila/c/cesare.spinoso/Implicature-Cancellation/paper_repo/src/exps

config_name="compute_interpretation_probs_closed_source"
models=(
    "gpt-5.2-2025-12-11"
    "gpt-5.4-2026-03-05"
)

# NOTE: the original script paired these with a second, separately-commented
# "output_dirs" array and indexed both by position (`output_dirs[$i]`) - since only
# one dataset_path was left uncommented while all 5 output_dirs stayed uncommented,
# that indexing broke (the one active dataset_path got silently paired with
# output_dirs[0], i.e. the wrong output folder). Using an associative array instead
# so a dataset_path and its output_dir can never drift apart when toggling lines.
declare -A dataset_to_output=(
    ["data/prompts/prompts_implicatureX.csv"]="results/regenerated/implicatureX"
    ["data/prompts/prompts_implicatureX_prior.csv"]="results/regenerated/implicatureX_prior"
    ["data/prompts/prompts_implicatureApprox.csv"]="results/regenerated/implicatureApprox"
    ["data/prompts/prompts_implicatureBot.csv"]="results/regenerated/implicatureBot"
    ["data/prompts/prompts_implicaturePlus.csv"]="results/regenerated/implicaturePlus"
)

for model in "${models[@]}"; do
    for dataset_path in "${!dataset_to_output[@]}"; do
        output_dir="${dataset_to_output[$dataset_path]}"

        # Due to a duplication error, the prior prompts implicitly used n = 10
        # rather than n = 5, that's why the parameter needs to be changed to
        # match submission-time results.
        extra_args=""
        if [[ "$dataset_path" == *"implicatureX_prior"* ]]; then
            extra_args="n_requests_per_prompt=10"
        fi

        echo "=== No thinking | $dataset_path -> $output_dir ==="
        python run.py --config-name="$config_name" \
            prob_llm="$model" \
            dataset_path="$dataset_path" \
            output_dir="$output_dir" \
            use_thinking=false \
            $extra_args

        echo "=== Thinking | $dataset_path -> $output_dir ==="
        python run.py --config-name="$config_name" \
            prob_llm="$model" \
            dataset_path="$dataset_path" \
            output_dir="$output_dir" \
            use_thinking=true \
            $extra_args
    done
done
