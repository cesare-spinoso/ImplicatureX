import os
from ast import literal_eval

import hydra
import pandas as pd
from tqdm import tqdm

from src import REPO_PATH
from src.exps.closed_source_helpers import (
    batch_requests,
    create_prompt_requests,
    is_closed_source,
    make_requests,
    process_results,
)
from src.llms.base_llm import BaseLLM
from src.utils.decorators import log_run
from src.utils.helpers import append_jsonlines


def compute_llm_next_token_prob(
    prompt: str,
    system_prompt: str,
    option_encoding: dict[str, str],
    llm: BaseLLM,
    use_thinking: bool,
    answer_string: str | None = None,
    thinking_chain: str | None = None,
) -> dict[str, dict[str, float]]:
    # NOTE: This was changed to just return a dict (rather than list of dicts)
    # Also, in a previous version, a caching decorator was slapped onto here
    # This has been removed and is instead done in the compute_interpreration_probs function
    if use_thinking:
        assert answer_string is not None and thinking_chain is not None, (
            "answer_string and thinking_chain are required when use_thinking is True."
        )
    next_token_probs = llm.get_next_token_probs(
        prompt=prompt,
        system_prompt=system_prompt,
        thinking_chain=thinking_chain,
        next_tokens=list(option_encoding.values()),
        use_thinking=use_thinking,
        answer_string=answer_string,
    )
    inverse_encoding = {v: k for k, v in option_encoding.items()}
    option_probs = {
        inverse_encoding[token]: prob for token, prob in next_token_probs.items()
    }
    return {"next_token_probs": next_token_probs, "option_probs": option_probs}


def compute_interpretation_probs(config: dict) -> None:
    # Load the dataset
    dataset = pd.read_csv(REPO_PATH / config["dataset_path"])
    # The dataset should be the *prompting* dataset i.e. the one with the prompt and option_encoding column
    required_cols = [
        "id",
        "context",
        "utterance",
        "implicature",
        "cancellation",
        "contains_cancellation",
        "prompt",
        "option_encoding",
    ]
    assert all(col in dataset.columns for col in required_cols), (
        f"Missing columns in dataset: {dataset.columns} - Make sure you are using the prompts_<dataset>.csv and not the original <dataset>.csv"
    )
    # option_encoding is stored as the string repr of a dict in the csv
    dataset["option_encoding"] = dataset["option_encoding"].apply(literal_eval)
    # TODO: (For me) Check the logic of the closed source
    ## Compute probabilities for closed source models ###
    if is_closed_source(config["prob_llm"]):
        # Create the request files
        requests = create_prompt_requests(
            prompt_data=dataset,
            prompt_columns=["prompt"],
            config=config,
        )
        # Batch the requests
        request_files = batch_requests(requests=requests, config=config)
        # NOTE: This is a line that's been added post-submission
        assert len(request_files) == 0, (
            "Request files should be empty since all corresponding responses have been cached."
        )
        # Make the requests, generating output files
        make_requests(
            request_files=request_files,
            config=config,
        )
        # Process the responses and save them in the same format as the open source models
        process_results(
            prompt_data=dataset,
            prompt_columns=["prompt"],
            config=config,
        )
        return
    ### Compute probabilities for open source models ###
    # Load cached probabilities if they exist
    cache_path = BaseLLM.get_cache_path(
        model_id=config["prob_llm"],
        is_thinking_on=config.get("use_thinking", False),
        cache_dir=config["cache_dir"],
    )
    cached_probs = {}
    if os.path.exists(cache_path):
        cached_df = pd.read_json(cache_path, lines=True)
        cached_probs = {
            (row["system_prompt"], row["prompt"]): {
                "next_token_probs": row["next_token_probs"],
                "option_probs": row["option_probs"],
            }
            for _, row in cached_df.iterrows()
        }
    # Load the thinking chain for reasoning models
    thinking_steps = {}
    if config.get("use_thinking", False):
        thinking_steps_df = pd.read_csv(
            REPO_PATH
            / config["thinking_steps_path"]
            / BaseLLM.get_thinking_steps_filename(config["prob_llm"])
        )
        # Check that all thinking steps are present
        assert set(dataset["prompt"].tolist()) <= set(
            thinking_steps_df["prompt"].tolist()
        ), (
            "Not all prompts have thinking steps. Please run generate_thinking_steps.py first."
            + f"The exact command is likely `python generate_thinking_steps.py --config-name=generate_thinking_steps thinking_llm={config['prob_llm']} dataset_path={config['dataset_path']}`"
        )
        thinking_steps = dict(
            zip(thinking_steps_df["prompt"], thinking_steps_df["thinking_steps"])
        )
    # Compute the probabilities for each prompt in the dataset
    # NOTE: the LLM is loaded lazily in case all of the prompts are already cached
    llm = None
    probs = []
    new_cache_entries = []
    for _, row in tqdm(dataset.iterrows()):
        key = (row["system_prompt"], row["prompt"])
        if key in cached_probs:
            probs.append(cached_probs[key])
            continue
        if llm is None:
            llm = BaseLLM(
                config["prob_llm"], is_thinking_on=config.get("use_thinking", False)
            )
        thinking_chain = (
            thinking_steps[
                row["prompt"]
            ]  # The assert above ensures all thinking steps exist
            if config.get("use_thinking", False)
            else None
        )
        result = compute_llm_next_token_prob(
            prompt=row["prompt"],
            system_prompt=row["system_prompt"],
            option_encoding=row["option_encoding"],
            llm=llm,
            use_thinking=config.get("use_thinking", False),
            answer_string=config.get("answer_string"),
            thinking_chain=thinking_chain,
        )
        probs.append(result)
        new_cache_entries.append(
            {
                "system_prompt": row["system_prompt"],
                "prompt": row["prompt"],
                "thinking_chain": thinking_chain if thinking_chain is not None else "",
                "next_token_probs": result["next_token_probs"],
                "option_probs": result["option_probs"],
            }
        )
    ## Cache the new probs ##
    if new_cache_entries:
        append_jsonlines(
            new_cache_entries,
            output_directory=cache_path.parent,
            file_name=cache_path.name,
        )
    ## Create results dataset ##
    dataset_info = dataset[
        [
            "id",
            "context",
            "utterance",
            "implicature",
            "cancellation",
            "contains_cancellation",
        ]
    ]
    # Add the probabilities to the dataset
    assert len(probs) == len(dataset_info), f"{len(probs)=}, {len(dataset_info)=}"
    raw_results = pd.concat(
        [dataset_info.reset_index(drop=True), pd.DataFrame(probs)], axis=1
    )
    ## Group columns and average probabilities over the option orders
    grouping_cols = ["id", "contains_cancellation"]
    # Group and average the option probabilities
    averaged_probs = raw_results.groupby(by=grouping_cols)["option_probs"].apply(
        # Not doing .to_dict() because pandas converts this to columns automatically
        lambda x: [
            item for item in pd.DataFrame(x.values.tolist()).mean(axis=0).items()
        ]
    )
    averaged_probs = averaged_probs.reset_index()
    averaged_probs["option_probs"] = averaged_probs["option_probs"].apply(
        lambda tuples: {k: v for k, v in tuples}
    )
    # Convert the option probabilities to PLLM(implicature|<contains_cancellation>))
    averaged_probs["P(m)"] = averaged_probs.apply(
        lambda row: row["option_probs"][
            "True"
        ],  # Get the probability assigned by the LLM to the implicature
        axis=1,
    )
    averaged_probs = averaged_probs[grouping_cols + ["P(m)"]]
    # Merge with common dataset information
    dataset_info = pd.merge(
        dataset_info, averaged_probs, on=grouping_cols
    ).drop_duplicates()
    dataset_info = dataset_info.pivot(
        index=["id", "utterance", "context", "implicature", "cancellation"],
        columns="contains_cancellation",
        values="P(m)",
    ).reset_index()
    if "prior" in config["dataset_path"]:
        # Single prob column renamed to P(m)
        dataset_info = dataset_info.rename(columns={False: "P(m)"})
    else:
        # Column with and without cancellation renamed to P(m|c,u,u') and P(m|c,u)
        dataset_info = dataset_info.rename(
            columns={False: "P(m|c,u)", True: "P(m|c,u,u')"}
        )
    # Save the results
    dataset_info.to_csv(
        REPO_PATH / config["output_dir"] / config["output_file"],
        index=False,
    )


@log_run
def run_config(config: dict):
    compute_interpretation_probs(config=config)


@hydra.main(
    version_base=None,
    config_path="configs",
)
def main(config: dict) -> None:
    run_config(config=config)


if __name__ == "__main__":
    main()
