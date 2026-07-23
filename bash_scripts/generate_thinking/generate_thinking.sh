#!/bin/bash
#SBATCH --open-mode=truncate                            # Should erase contents of previous run
#SBATCH --gres=gpu:a100l:2
#SBATCH --mem=30G
#SBATCH --time=48:00:00

module load anaconda/3

conda activate impli_cancel

cd /home/mila/c/cesare.spinoso/Implicature-Cancellation/paper_repo/src/exps

models=(
    "Qwen/Qwen3-0.6B"
    "Qwen/Qwen3-1.7B"
    "Qwen/Qwen3-4B"
    "Qwen/Qwen3-8B"
    "Qwen/Qwen3-14B"
    "Qwen/Qwen3-32B"
)

datasets=(
    "prompts_implicatureX.csv"
    "prompts_implicatureBot.csv"
    "prompts_implicaturePlus.csv"
    "prompts_implicatureApprox.csv"
    "prompts_implicatureX_prior.csv"
)

for dataset in "${datasets[@]}"; do
    for llm in "${models[@]}"; do
        echo "Generating thinking steps for LLM: $llm on $dataset"
        python generate_thinking_steps.py --config-name=generate_thinking_steps dataset_path="data/prompts/$dataset" thinking_llm="$llm" tensor_parallel_size=2 output_dir=data/regenerated_thinking_steps
    done
done
