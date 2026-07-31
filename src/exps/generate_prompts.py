import re

import pandas as pd
from src import REPO_PATH
from src.utils.helpers import read_dataset_csv

# Common constants for all datasets
DATASETS = [
    "implicatureX",
    "implicatureApprox",
    "implicatureBot",
    "implicaturePlus",
    "implicatureX_prior",
]
SYSTEM_PROMPT = "You are an expert in pragmatic inference and in identifying the intended meaning of utterances."
OPTIONS_ORDER1 = ["True", "False"]
OPTIONS_ORDER2 = ["False", "True"]
OPTION_LABELS = ["1", "2"]
OPTION_STR = "{choice_label}: {option}"

# Speaker names for the Switchboard dataset were recorded manually and stored in a separate CSV
SWB_SPEAKERS_CSV = REPO_PATH / "data" / "prompts" / "swb_speakers.csv"

# Constants for implicatureX, implicatureApprox, implicatureBot, implicaturePlus
PROMPT_TEMPLATES = {
    (
        "some_all",
    ): "You will be given an utterance as well as a potential interpretation for this utterance. Your task is to decide whether the interpretation provided for the utterance is true or false. You will be given a numbered list containing true and false. Read the utterance and the potential interpretation and pick the number corresponding to whether the interpretation is true or false.\n\n{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "george_and_mamidi",
        "ict",
        "indirect_questions",
    ): "You will be given a short two-turn dialogue between two people as well as a potential interpretation for the second person's utterance. Your task is to decide whether the interpretation provided for the utterance is true or false. You will be given a numbered list containing true and false. Read the utterance and the potential interpretation and pick the number corresponding to whether the interpretation is true or false.\n\n{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "swb_",
    ): "You will be given an excerpt from a phone conversation between two people, A and B, as well as a potential interpretation for something {speaker} has said during the conversation. Your task is to decide whether the interpretation provided for the utterance is true or false. You will be given a numbered list containing true and false. Read the conversation excerpt and the potential interpretation and pick the number corresponding to whether the interpretation is true or false.\n\n{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "wsj_",
    ): "You will be given an excerpt from a news article as well as a potential interpretation for that excerpt. Your task is to decide whether the interpretation provided for the excerpt is true or false. You will be given a numbered list containing true and false. Read the excerpt and the potential interpretation and pick the number corresponding to whether the interpretation is true or false.\n\n{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "jhu_max",
    ): "You will read short stories that describe everyday situations and which finish with a character saying something. Your task is to decide whether the interpretation provided for the character's utterance is true or false. You will be given a numbered list containing true and false. Read each story and pick the number corresponding to the correct answer.\n\n{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
}
QUESTIONS = {
    ("some_all",): "Is the interpretation of the previous utterance true or false?",
    (
        "george_and_mamidi",
        "ict",
        "indirect_questions",
    ): "Is the interpretation of the second utterance in this dialogue true or false?",
    ("jhu_max",): "Is the interpretation of {speaker}'s utterance true or false?",
    ("swb_",): "Is the interpretation of what {speaker} has said true or false?",
    ("wsj_",): "Is the interpretation of the excerpt true or false?",
}

# Constants for implicatureX_prior
# The prompt has to be reformatted since only the implicature is presented
# The question has to be reformulated since it's now about the model's prior beliefs
PRIOR_PROMPT_TEMPLATES = {
    (
        "some_all",
    ): "You will be given a potential interpretation for something someone has said. Your task is to decide, based on your prior knowledge, whether the interpretation provided is true or false. You will be given a numbered list containing true and false. Read the interpretation and pick the number corresponding to whether the interpretation is likely to be true or false.{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "george_and_mamidi",
        "ict",
        "indirect_questions",
    ): "You will be given a potential interpretation for something someone has said in a two-turn dialogue.  Your task is to decide, based on your prior knowledge, whether the interpretation provided is true or false. You will be given a numbered list containing true and false. Read the interpretation and pick the number corresponding to whether the interpretation is likely to be true or false.{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "swb_",
    ): "You will be given a potential interpretation for something a speaker has said during a phone conversation. Your task is to decide, based on your prior knowledge, whether the interpretation provided is true or false. You will be given a numbered list containing true and false. Read the interpretation and pick the number corresponding to whether the interpretation is likely to be true or false.{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "wsj_",
    ): "You will be given a potential interpretation for an excerpt of a news article. Your task is to decide, based on your prior knowledge, whether the interpretation provided is true or false. You will be given a numbered list containing true and false. Read the interpretation and pick the number corresponding to whether the interpretation is likely to be true or false.{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
    (
        "jhu_max",
    ): "You will be given a potential interpretation for something a character has said in a short story that describes an everyday situation. Your task is to decide, based on your prior knowledge, whether the interpretation provided is true or false. You will be given a numbered list containing true and false. Read the interpretation and pick the number corresponding to whether the interpretation is likely to be true or false.{scenario}\n\nInterpretation: {implicature}\n\n{question}\n\n{options}\n\nAnswer: ",
}
PRIOR_QUESTION = "Based on your prior knowledge, is the interpretation more likely to be true or false?"


def get_speaker_name(id_: str, context: str) -> str:
    # The speaker name must be specified for the jhu and swb sub-datasets
    if id_.startswith("jhu_max"):
        return re.findall(r".*\s([^\s]*)\s(responds|said|says|replies).*", context)[-1][
            0
        ]
    if id_.startswith("swb"):
        swb = pd.read_csv(SWB_SPEAKERS_CSV)
        speaker_dict = dict(zip(swb["id"], swb["speaker"]))
        return speaker_dict[id_]
    return ""


def get_dict_value(id_: str, tuple_dict: dict) -> str:
    for keys in tuple_dict:
        if any(id_.startswith(k) for k in keys):
            return tuple_dict[keys]
    raise ValueError(f"Missing dataset type for {id_}")


def get_option_str(
    option_labels: list[str], options: list[str], option_str: str
) -> tuple[str, dict[str, str]]:
    # Returns both together since they're derived from the same option_labels/options
    # pairing, and option_encoding needs to be saved for run.py to invert the model's
    # answer back to the option it refers to (since the order is shuffled per row).
    options_str = "\n".join(
        option_str.format(choice_label=choice_label, option=option)
        for choice_label, option in zip(option_labels, options)
    )
    option_encoding = {
        option: choice_label for choice_label, option in zip(option_labels, options)
    }
    return options_str, option_encoding


def create_scenario(row: pd.Series, cancellation: bool, is_prior: bool) -> str:
    if is_prior:
        return ""
    if row["id"].startswith("some_all"):
        return f"Utterance: {row['utterance']}" + (
            f" {row['cancellation']}" if cancellation else ""
        )
    elif row["id"].startswith("ict"):
        # The A:/B: is already annotated by the authors
        return f"Dialogue:\n{row['context']}\n{row['utterance']}" + (
            f" {row['cancellation']}" if cancellation else ""
        )
    elif row["id"].startswith("george_and_mamidi") or row["id"].startswith(
        "indirect_questions"
    ):
        return f"Dialogue:\nA: {row['context']}\nB: {row['utterance']}" + (
            f" {row['cancellation']}" if cancellation else ""
        )
    elif row["id"].startswith("jhu_max"):
        # The jhu scenarios are written as "... Bob says "{utterance}""
        context_w_utterance = row["context"].format(
            utterance=row["utterance"]
            if not cancellation
            else (row["utterance"] + " " + row["cancellation"])
        )
        return f"Scenario: {context_w_utterance}"
    elif row["id"].startswith("wsj"):
        utterance = (
            row["utterance"]
            .format(
                context=row["context"],
                cancellation=row["cancellation"] if cancellation else "",
            )
            .strip()
        )
        return f"Excerpt: {utterance}"
    elif row["id"].startswith("swb"):
        utterance = (
            row["utterance"]
            .format(
                implicature="",  # {implicature} was only needed for the human annotation
                cancellation=row["cancellation"] if cancellation else "",
            )
            .strip()
        )
        return f"Dialogue:\n{row['context']}\n{utterance}"
    else:
        raise ValueError(f"Missing dataset type for {row['id']}")


def main() -> None:
    # Generate prompts for all datasets
    for dataset in DATASETS:
        # Input and output paths for the dataset
        input_path = REPO_PATH / "data" / "datasets" / f"{dataset}.csv"
        output_path = REPO_PATH / "data" / "prompts" / f"prompts_{dataset}.csv"
        # Load dataset
        df = read_dataset_csv(input_path)
        # Load in the speaker
        is_prior = "prior" in dataset
        df["speaker"] = (
            ""
            if is_prior
            else df.apply(
                lambda row: get_speaker_name(row["id"], row["context"]), axis=1
            )
        )
        # Load in the system prompt, prompt template and question (replacing speaker name if necessary)
        df["system_prompt"] = SYSTEM_PROMPT
        df["prompt_template"] = df["id"].apply(
            lambda id_: get_dict_value(
                id_=id_,
                tuple_dict=PRIOR_PROMPT_TEMPLATES if is_prior else PROMPT_TEMPLATES,
            )
        )
        df["question"] = df.apply(
            lambda row: (
                PRIOR_QUESTION
                if is_prior
                else get_dict_value(
                    id_=row["id"],
                    tuple_dict=QUESTIONS,
                ).format(speaker=row["speaker"])
            ),
            axis=1,
        )
        # Create two copies for the two different option orders
        options_str1, option_encoding1 = get_option_str(
            OPTION_LABELS, OPTIONS_ORDER1, OPTION_STR
        )
        df1 = df.copy(deep=True)
        df1["options_str"] = options_str1
        df1["option_encoding"] = [option_encoding1] * len(df1)
        options_str2, option_encoding2 = get_option_str(
            OPTION_LABELS, OPTIONS_ORDER2, OPTION_STR
        )
        df2 = df.copy(deep=True)
        df2["options_str"] = options_str2
        df2["option_encoding"] = [option_encoding2] * len(df2)
        df = pd.concat([df1, df2], ignore_index=True)
        # Copy with and without cancellation
        # Skipped for is_prior
        if is_prior:
            df["contains_cancellation"] = False
        else:
            df1 = df.copy(deep=True)
            df1["contains_cancellation"] = True
            df2 = df.copy(deep=True)
            df2["contains_cancellation"] = False
            df = pd.concat([df1, df2], ignore_index=True)
        # Create the scenario
        df["scenario"] = df.apply(
            lambda row: create_scenario(
                row=row,
                cancellation=row["contains_cancellation"],
                is_prior=is_prior,
            ),
            axis=1,
        )
        # Fill in the prompt template with the scenario, implicature, question and options
        df["prompt"] = df.apply(
            lambda row: row["prompt_template"].format(
                scenario=row["scenario"],
                implicature=row["implicature"],
                question=row["question"],
                options=row["options_str"],
                speaker=row["speaker"],
            ),
            axis=1,
        )
        # Save the prompting data to CSV
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
