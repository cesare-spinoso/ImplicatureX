#!/usr/bin/env bash

# ---- GLOBAL MODEL LIST ----
MODELS_LEFT=(
    "google/gemma-3-4b-it"
    "google/gemma-3-12b-it"
    "google/gemma-3-27b-it"
    "meta-llama/Llama-3.1-8B-Instruct"
    "meta-llama/Llama-3.1-70B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "meta-llama/Llama-3.3-70B-Instruct"
    "Qwen/Qwen2.5-3B-Instruct"
    "Qwen/Qwen2.5-7B-Instruct"
    "Qwen/Qwen2.5-14B-Instruct"
    "Qwen/Qwen2.5-32B-Instruct"
    "Qwen/Qwen2.5-72B-Instruct"
    # With thinking off
    "Qwen/Qwen3-0.6B"
    "Qwen/Qwen3-1.7B"
    "Qwen/Qwen3-4B"
    "Qwen/Qwen3-8B"
    "Qwen/Qwen3-14B"
    "Qwen/Qwen3-32B"
    # With thinking on
    "Qwen/Qwen3-0.6B-thinking"
    "Qwen/Qwen3-1.7B-thinking"
    "Qwen/Qwen3-4B-thinking"
    "Qwen/Qwen3-8B-thinking"
    "Qwen/Qwen3-14B-thinking"
    "Qwen/Qwen3-32B-thinking"
)

run_models() {
    local config_name="$1"
    local dataset_path="$2"
    local output_dir="$3"
    local running_file="$4"
    local lock_file="${running_file}.lock"

    # Copy global into local working array
    local models_left=("${MODELS_LEFT[@]}")
    touch "$running_file"

    while [ ${#models_left[@]} -gt 0 ]; do
        selected_llm=""

        # Atomically claim one model from the shared running file.
        exec 200>"$lock_file"
        flock -x 200
        models_in_progress="$(cat "$running_file" 2>/dev/null)"
        for candidate in "${models_left[@]}"; do
            if [[ ! " $models_in_progress " =~ " $candidate " ]]; then
                selected_llm="$candidate"
                models_in_progress+="$selected_llm "
                echo "$models_in_progress" > "$running_file"
                break
            fi
        done
        flock -u 200
        exec 200>&-

        if [[ -z "$selected_llm" ]]; then
            sleep 60
            continue
        fi

        llm="$selected_llm"
        echo "Starting run for LLM: $llm"

        if [[ "$llm" == *"-thinking" ]]; then
            base_llm="${llm%-thinking}"
            python run.py \
                --config-name="$config_name" \
                prob_llm="$base_llm" \
                dataset_path="$dataset_path" \
                output_dir="$output_dir" \
                use_thinking=true
        else
            python run.py \
                --config-name="$config_name" \
                prob_llm="$llm" \
                dataset_path="$dataset_path" \
                output_dir="$output_dir" \
                use_thinking=false
        fi

        # Remove model from this job's local remaining list.
        new_left=()
        for x in "${models_left[@]}"; do
            [[ "$x" == "$llm" ]] || new_left+=("$x")
        done
        models_left=("${new_left[@]}")

        # Atomically release the claimed model from shared state.
        exec 200>"$lock_file"
        flock -x 200
        models_in_progress="$(cat "$running_file" 2>/dev/null)"
        updated_in_progress=""
        for in_progress_model in $models_in_progress; do
            if [[ "$in_progress_model" != "$llm" ]]; then
                updated_in_progress+="$in_progress_model "
            fi
        done
        echo "$updated_in_progress" > "$running_file"
        flock -u 200
        exec 200>&-
    done
}
