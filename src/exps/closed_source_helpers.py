import json
import os
import time

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from src import REPO_PATH
from src.utils.helpers import read_jsonlines, write_jsonlines

# OpenAI API helpers


def is_closed_source(llm: str) -> bool:
    lowered = llm.lower()
    return ("gpt" in lowered) or ("gemini" in lowered)


def _build_closed_source_client(config: dict) -> OpenAI:
    return OpenAI()


def create_jsonl_elt_for_batching(
    identifier: str,
    prompt: str,
    role_instructions: str = "You are an expert in pragmatic inference and in identifying the intended meaning of utterances.",
    url: str = "/v1/chat/completions",
    model: str = "gpt-5.2-2025-12-11",
    reasoning: bool = False,
    # use_logits: bool = False, - Don't use logits for closed source since it would be a different way of evaluating them than with reasoning
) -> dict:
    if not reasoning:
        body = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": role_instructions,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "max_completion_tokens": 16,
            "temperature": 1.0,
        }
        return {
            "custom_id": f"{identifier}",
            "method": "POST",
            "url": url,
            "body": body,
        }
    elif reasoning:
        body = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": role_instructions,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "max_completion_tokens": 4000,
        }
        body["reasoning_effort"] = "medium"

        return {
            "custom_id": f"{identifier}",
            "method": "POST",
            "url": url,
            "body": body,
        }
    else:
        raise NotImplementedError("Oh, no.")


def schedule_openai_batch(
    client: OpenAI,
    batch_file_path: str,
    description: str,
    endpoint: str = "/v1/chat/completions",
) -> object:
    batch_input_file = client.files.create(
        file=open(batch_file_path, "rb"), purpose="batch"
    )
    print(batch_input_file)
    batch_input_file_id = batch_input_file.id
    batch_info = client.batches.create(
        input_file_id=batch_input_file_id,
        endpoint=endpoint,
        completion_window="24h",
        metadata={
            "description": description,
        },
    )
    print(batch_info)
    return batch_info


def check_batch_status(
    client: OpenAI,
    batch_id: str,
) -> bool:
    # create temporary class
    class BatchInfo:
        def __init__(self, id: str):
            self.id = id

    batch_info = BatchInfo(batch_id)
    batch = client.batches.retrieve(batch_info.id)
    print(batch)
    return batch


def get_batch_results(
    client: OpenAI,
    output_file_id: str,
) -> object:
    # create temporary class
    class BatchInfo:
        def __init__(self, output_file_id: str):
            self.output_file_id = output_file_id

    batch_info = BatchInfo(output_file_id)
    file_response = client.files.content(batch_info.output_file_id)
    print(file_response.text)
    return [json.loads(elt) for elt in file_response.iter_lines()]


def _extract_output_token_from_cached_response(response: dict) -> str:
    content = response["response"]["body"]["choices"][0]["message"].get("content", "")
    if isinstance(content, str):
        return content.strip()[:1]
    if isinstance(content, list):
        for chunk in content:
            if isinstance(chunk, dict) and "text" in chunk and chunk["text"]:
                return str(chunk["text"]).strip()[:1]
            if isinstance(chunk, str) and chunk:
                return chunk.strip()[:1]
    return ""


# Caching helpers


def get_closed_source_cache(config: dict) -> pd.DataFrame:
    # Using a single cache file
    cache = pd.DataFrame([])
    if "cache_file" in config and os.path.exists(REPO_PATH / config["cache_file"]):
        cache = pd.read_json(REPO_PATH / config["cache_file"], lines=True)
    return cache


def dicts_are_equal(first: dict, second: dict) -> bool:
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# Prompt helpers


def create_prompt_requests(
    prompt_data: pd.DataFrame,
    prompt_columns: list[str],
    config: dict,
) -> pd.DataFrame:
    # Create multiple requests per prompt
    n_requests = config.get("n_requests_per_prompt", 1)
    reasoning = config.get("use_thinking", False)
    llm = config["prob_llm"]
    # Duplicate the data based on n_requests
    closed_model_prompt_requests = []
    for _, row in prompt_data.iterrows():
        for column in prompt_columns:
            # Create multiple same prompt requests
            closed_model_prompt_requests += [
                [row["id"] + f"_{column}_{i}", row[column]] for i in range(n_requests)
            ]
    closed_model_prompt_requests = pd.DataFrame(
        closed_model_prompt_requests, columns=["id", "prompt"]
    )
    closed_model_prompt_requests["id"] = (
        closed_model_prompt_requests["id"]
        + "_index="
        + closed_model_prompt_requests.index.astype(str)
    )
    # Prepare the prompts using the format
    closed_model_prompt_requests["json_elt"] = closed_model_prompt_requests.apply(
        lambda row: create_jsonl_elt_for_batching(
            identifier=row["id"],
            prompt=row["prompt"],
            role_instructions=config["system_prompt"],
            url=config["url"],
            model=llm,
            reasoning=reasoning,
        ),
        axis=1,
    )
    return closed_model_prompt_requests


def get_file_name(batch_number: int) -> str:
    return f"elicitation_prompts_batch={batch_number}.jsonl"


def _jsonify_col_with_cumcount(df: pd.DataFrame, col: str) -> pd.DataFrame:
    keyed = df.copy(deep=True)
    keyed[col] = keyed[col].apply(
        lambda x: json.dumps(
            {k: v for k, v in x.items() if k != "custom_id"}, sort_keys=True
        )
    )
    keyed["occurrence_idx"] = keyed.groupby(col).cumcount()
    return keyed


def filter_requests_in_cache(
    closed_model_prompt_requests: pd.DataFrame, cache: pd.DataFrame
):
    if len(cache) == 0:
        return closed_model_prompt_requests
    requests = _jsonify_col_with_cumcount(closed_model_prompt_requests, col="json_elt")
    cache_keyed = _jsonify_col_with_cumcount(cache, col="request")
    cache_pairs = set(zip(cache_keyed["request"], cache_keyed["occurrence_idx"]))
    keep_mask = ~requests.apply(
        lambda row: (row["json_elt"], row["occurrence_idx"]) in cache_pairs,
        axis=1,
    )
    return closed_model_prompt_requests.loc[keep_mask].copy()


def get_responses_from_cache(
    closed_model_prompt_requests: pd.DataFrame, cache: pd.DataFrame
):
    requests = _jsonify_col_with_cumcount(closed_model_prompt_requests, col="json_elt")
    cache_keyed = _jsonify_col_with_cumcount(cache, col="request")
    request_pairs = set(zip(requests["json_elt"], requests["occurrence_idx"]))
    cache_hits = cache_keyed.apply(
        lambda row: (row["request"], row["occurrence_idx"]) in request_pairs,
        axis=1,
    )
    assert cache_hits.sum() >= len(closed_model_prompt_requests), (
        "Not all requests were found in the cache."
    )
    responses = cache_keyed.loc[cache_hits].copy()
    responses["request"] = responses["request"].apply(json.loads)
    responses = responses.drop(columns=["occurrence_idx"])
    return responses


def batch_requests(requests: pd.DataFrame, config: dict) -> list[str]:
    # Ignore the responses which have been cached
    cache = get_closed_source_cache(config=config)
    if len(cache) > 0:
        requests = filter_requests_in_cache(
            closed_model_prompt_requests=requests, cache=cache
        )
    if len(requests) == 0:
        print("All requests were found in the cache. No API calls needed.")
        return []
    batches = config.get("n_batches", 1)
    # Batch the data since OpenAI may say you have too many requests at once
    split = np.array_split(requests.index.values, indices_or_sections=batches)
    request_files = []
    for batch_num in range(batches):
        filtered = requests[requests.index.isin(split[batch_num])]
        if len(filtered) == 0:
            continue
        file_name = get_file_name(
            batch_number=batch_num,
        )
        write_jsonlines(
            dicts_to_write=filtered["json_elt"].tolist(),
            output_directory=REPO_PATH / config["output_dir"],
            file_name=file_name,
        )
        request_files.append(file_name)
    return request_files


def write_to_cache(requests: list[dict], responses: list[dict], config: dict) -> None:
    cache_file_path = REPO_PATH / config["cache_file"]
    cache = get_closed_source_cache(config=config)
    new_cache_entries = []
    for request, response in zip(requests, responses):
        new_cache_entries.append(
            {
                "request": {k: v for k, v in request.items() if k != "custom_id"},
                "response": response,
            }
        )
    new_cache_entries = pd.DataFrame(new_cache_entries)
    updated_cache = pd.concat([cache, new_cache_entries], axis=0)
    updated_cache.to_json(cache_file_path, orient="records", lines=True)


def make_requests(request_files: list[str], config: dict) -> None:
    if len(request_files) == 0:
        print("All requests were found in the cache. No API calls needed.")
        return
    # Given a list of request files, make the request and then return the output files
    client = _build_closed_source_client(config)
    for file_name in tqdm(request_files, desc="Making API calls for each file."):
        requests = read_jsonlines(
            os.path.join(REPO_PATH, config["output_dir"], file_name)
        )
        batch_info = schedule_openai_batch(
            client=client,
            batch_file_path=os.path.join(REPO_PATH, config["output_dir"], file_name),
            description=file_name,
        )
        is_completed = False
        max_retries = 4320  # 4320 * 10 seconds = 12 hours max timeout
        retry_count = 0
        while not is_completed and retry_count < max_retries:
            batch_status = check_batch_status(client=client, batch_id=batch_info.id)
            status = batch_status.status
            if status == "completed":
                is_completed = True
            elif status in ["failed", "expired", "cancelled", "cancelling"]:
                raise RuntimeError(
                    f"Batch {batch_info.id} failed with status: {status}"
                )
            else:
                # Status is "validating", "in_progress", or "finalizing" - continue waiting
                retry_count += 1
                time.sleep(10)

        if not is_completed:
            raise TimeoutError(
                f"Batch {batch_info.id} did not complete within {max_retries * 10 / 3600:.1f} hours"
            )

        response = get_batch_results(
            client=client, output_file_id=batch_status.output_file_id
        )
        write_to_cache(requests=requests, responses=response, config=config)


def process_results(
    prompt_data: pd.DataFrame,
    prompt_columns: list[str],
    config: dict,
) -> None:
    # Load the requests made
    requests = create_prompt_requests(
        prompt_data=prompt_data, prompt_columns=prompt_columns, config=config
    )
    # Get the cache file
    cache = get_closed_source_cache(config=config)
    # Get the responses from the cache
    responses = get_responses_from_cache(
        closed_model_prompt_requests=requests, cache=cache
    )
    merged = pd.DataFrame(
        data={
            "prompt": responses["request"].apply(
                lambda x: x["body"]["messages"][1]["content"]
            ),
            "output_token": responses["response"].apply(
                lambda x: _extract_output_token_from_cached_response(x)
            ),
        }
    )
    # We will average the probabilities of the two order responses since this is what
    # we do with the open source models
    prompt_probabilities = (
        merged.groupby(by="prompt")["output_token"]
        .apply(
            lambda grouped_df: [
                {
                    "P(1|Prompt)": float((grouped_df == "1").sum() / len(grouped_df)),
                    "P(2|Prompt)": float((grouped_df == "2").sum() / len(grouped_df)),
                }
            ]
        )
        .reset_index(name="prompt_probabilities")
    )
    prompt_probabilities = dict(
        zip(
            prompt_probabilities["prompt"],
            prompt_probabilities["prompt_probabilities"],
        )
    )
    # NOTE: Now prompt_data now has a single "prompt" column plus a row-level
    # "contains_cancellation" flag (see generate_prompts.py / src/exps/run.py),
    # so there's one P(m) per row instead of two per id.
    prompt_data["P(m)"] = prompt_data.apply(
        lambda row: prompt_probabilities[row["prompt"]][0][
            f"P({row['option_encoding']['True']}|Prompt)"
        ],
        axis=1,
    )
    common_cols = [
        "id",
        "context",
        "utterance",
        "implicature",
        "cancellation",
        "contains_cancellation",
    ]
    prompt_data = (
        prompt_data.groupby(by=common_cols, dropna=False)[["P(m)"]].mean().reset_index()
    )
    # Pivot contains_cancellation back into the two named columns the rest of the
    # codebase expects, same as in compute_interpretation_probs.
    prompt_data = prompt_data.pivot(
        index=["id", "utterance", "context", "implicature", "cancellation"],
        columns="contains_cancellation",
        values="P(m)",
    ).reset_index()
    if "prior" in config["dataset_path"]:
        # Single prob column renamed to P(m)
        prompt_data = prompt_data.rename(columns={False: "P(m)"})
    else:
        # Column with and without cancellation renamed to P(m|c,u,u') and P(m|c,u)
        prompt_data = prompt_data.rename(
            columns={False: "P(m|c,u)", True: "P(m|c,u,u')"}
        )
    prompt_data.to_csv(
        REPO_PATH / config["output_dir"] / config["output_file"], index=False
    )
