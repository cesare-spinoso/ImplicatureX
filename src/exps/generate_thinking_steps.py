import os

import hydra
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from src import REPO_PATH
from src.llms.base_llm import BaseLLM
from src.utils.decorators import log_run


def generate_thinking_steps(config: dict) -> None:
    # This is only supported for QWen3
    # If you use different models then need to check whether they use different thinking tokens
    assert "qwen3" in config["thinking_llm"].lower(), (
        "Only QWen3 is supported. A different thinking model might use different token ids for thinking."
    )
    assert "prompt" in config["dataset_path"], "You should use the prompt version of the dataset (prompts_{dataset}.csv) for generating thinking steps."
    # Load the dataset
    dataset = pd.read_csv(REPO_PATH / config["dataset_path"])
    # Load the thinking model's tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["thinking_llm"])
    # Filter already generated thinking steps
    output_path = os.path.join(
        REPO_PATH,
        config["thinking_steps_path"],
        BaseLLM.get_thinking_steps_filename(config["thinking_llm"]),
    )
    existing_thinking_steps = None
    if os.path.exists(output_path):
        # Expect {"prompt": [...], "thinking_steps": [...]}
        existing_thinking_steps = pd.read_csv(output_path).to_dict(orient="list")
    thinking_steps = {
        "prompt": [],
        "model_input": [],
        "thinking_steps": [],
    }
    for _, row in dataset.iterrows():
        if (
            existing_thinking_steps is not None
            and row["prompt"] in existing_thinking_steps["prompt"]
        ):
            # Means there's already the thinking steps for this prompt
            continue
        assert config["answer_string"] in row["prompt"], (
            f"Did not find {config['answer_string']} in {row['prompt']}"
        )
        prompt_wo_answer_str = row["prompt"].replace(config["answer_string"], "")
        conversation = [
            {"role": "system", "content": row["system_prompt"]},
            {"role": "user", "content": prompt_wo_answer_str},
        ]
        input_text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,  # Switches between thinking and non-thinking modes. Default is True.
        )
        thinking_steps["prompt"].append(row["prompt"])
        thinking_steps["model_input"].append(input_text)
    # Batched call
    if len(thinking_steps["model_input"]) == 0:
        print("Nothing to run")
        return
    print(f"Running on {len(thinking_steps['model_input'])} prompts")
    model = LLM(
        model=config["thinking_llm"],
        tensor_parallel_size=config.get("tensor_parallel_size", 1),
    )
    sampling_params = SamplingParams(max_tokens=config["max_new_tokens"])
    output = model.generate(thinking_steps["model_input"], sampling_params)
    # Get text output
    output = [o.outputs[0].text for o in output]
    assert (
        len(output)
        == len(thinking_steps["prompt"])
        == len(thinking_steps["model_input"])
    )
    for output_text in output:
        # parsing thinking content (see the qwen3 notebook)
        if "</think>" in output_text:
            thinking_content = output_text.split("</think>")[0] + "\n</think>"
        else:
            # rindex finding 151668 (</think>)
            thinking_content = output_text + "\n</think>"
        thinking_steps["thinking_steps"].append(thinking_content)
    assert (
        len(output)
        == len(thinking_steps["prompt"])
        == len(thinking_steps["model_input"])
        == len(thinking_steps["thinking_steps"])
    )
    # Append and immediately write
    if existing_thinking_steps is not None:
        thinking_steps["prompt"] = (
            existing_thinking_steps["prompt"] + thinking_steps["prompt"]
        )
        thinking_steps["thinking_steps"] = (
            existing_thinking_steps["thinking_steps"] + thinking_steps["thinking_steps"]
        )
    thinking_steps = {k: thinking_steps[k] for k in ["prompt", "thinking_steps"]}
    pd.DataFrame(thinking_steps).to_csv(output_path, index=False)


def run_config(config: dict) -> None:
    generate_thinking_steps(config=config)


@hydra.main(
    version_base=None,
    config_path="configs",
)
def main(config: dict) -> None:
    run_config(config=config)


if __name__ == "__main__":
    main()
