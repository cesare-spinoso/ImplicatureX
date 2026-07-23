from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

import warnings

from src import REPO_PATH


class BaseLLM:
    @staticmethod
    def get_thinking_steps_filename(model_id: str) -> str:
        return model_id.replace("/", "-") + "thinking_steps.csv"

    @staticmethod
    def get_no_slash_name(model_id: str, is_thinking_on: bool) -> str:
        return model_id.replace("/", "_") + ("_thinking" if is_thinking_on else "")

    @staticmethod
    def get_cache_path(
        model_id: str, is_thinking_on: bool, cache_dir: Path | str
    ) -> Path:
        model_name = BaseLLM.get_no_slash_name(
            model_id=model_id, is_thinking_on=is_thinking_on
        )
        cache_path = REPO_PATH / cache_dir / f"{model_name}.jsonl"
        return cache_path

    def __init__(self, model_id: str, is_thinking_on: bool = False):
        # Set variables
        self.model_id = model_id
        self.is_thinking_on = is_thinking_on

        # Instantiate model and tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        # Convert to left padding if necessary
        if self.tokenizer.padding_side != "left":
            self.tokenizer.padding_side = "left"
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def convert_to_tok_ids(
        self,
        tokens: list[str],
    ) -> list[int]:
        # Fallback mode: convert raw option strings without context.
        tok_ids = []
        for tok in tokens:
            tok_as_ids = self.tokenizer(
                tok,
                add_special_tokens=False,
            )["input_ids"]
            assert len(tok_as_ids) == 1, (
                "Each answer option must map to exactly one token for next-token probability estimation. "
                + f"option={tok!r}, tokenized_ids={tok_as_ids}"
            )
            tok_ids.append(int(tok_as_ids[0]))
        return tok_ids

    def is_thinking(self) -> bool:
        # The only currently supported thinking model is QWen3
        if "qwen3" in self.model_id.lower():
            return True
        else:
            return False

    def warn_if_answer_tokens_not_top_candidates(
        self,
        prompt: str,
        next_tokens: list[str],
        final_layer_probs: torch.Tensor,
        target_tok_ids: torch.Tensor,
    ) -> None:
        top5_tok_ids = final_layer_probs.sort(descending=True).indices[:5]
        target_tok_id_set = set(target_tok_ids.tolist())
        if any(int(tok_id) in target_tok_id_set for tok_id in top5_tok_ids):
            return
        top5_toks = [
            self.tokenizer.convert_ids_to_tokens(int(tok_id)) for tok_id in top5_tok_ids
        ]
        top5_probs = final_layer_probs[top5_tok_ids].tolist()
        warnings.warn(
            "None of the answer tokens are in the top 5 next-token candidates. "
            + f"{prompt=} {next_tokens=} {top5_toks=} {top5_probs=}"
        )

    def get_next_token_probs(
        self,
        prompt: str,
        system_prompt: str,
        next_tokens: list[str],
        use_thinking: bool,
        answer_string: str | None = None,
        thinking_chain: str | None = None,
    ) -> dict[str, float]:
        # Backward compatible with prompt as str
        assert isinstance(prompt, str)
        assert system_prompt is not None, "You must provide a system prompt."
        assert use_thinking == self.is_thinking_on
        assert self.tokenizer.padding_side == "left", (
            "This function assumes left padding so it can use -1 to get the next token probability."
        )
        if use_thinking:
            assert answer_string is not None and thinking_chain is not None, (
                "answer_string and thinking_chain are required when use_thinking is True."
            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if not use_thinking or not self.is_thinking():
            conversation = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            tokenized_prompt = self.tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                return_dict=True,
                enable_thinking=False,  # Setting to True causes the reasoning model to want to generate the <think> token (when reasoning is off)
                return_tensors="pt",
            )
        else:
            # First remove the answer_string
            # e.g. "\n\nAnswer:" is removed
            assert answer_string in prompt, (
                f"Prompt does not contain {answer_string}. Prompt:\n{prompt}"
            )
            conversation = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": prompt.replace(answer_string, ""),
                },
            ]
            tokenized_prompt = self.tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
                return_tensors="pt",
            )
            # Add thinking step and add back answer token
            # Check out the qwen3 notebook in scratch_pad for the sanity check
            tokenized_prompt += (
                thinking_chain + answer_string
            )  # The space mattered a lot here
            tokenized_prompt = self.tokenizer([tokenized_prompt], return_tensors="pt")
        tokenized_prompt = tokenized_prompt.to(self.model.device)
        with torch.no_grad():
            model_output = self.model(**tokenized_prompt, output_hidden_states=True)
        target_tok_ids = torch.tensor(self.convert_to_tok_ids(next_tokens))
        # Compute normalized probabilities for the last layer
        final_layer_logits = model_output.logits
        final_layer_logits = final_layer_logits[:, -1, :]
        final_layer_probs = (
            torch.nn.functional.softmax(final_layer_logits, dim=-1)
            .reshape(-1)
            .detach()
            .cpu()
        )
        self.warn_if_answer_tokens_not_top_candidates(
            prompt=prompt,
            next_tokens=next_tokens,
            final_layer_probs=final_layer_probs,
            target_tok_ids=target_tok_ids,
        )
        final_layer_next_token_probs = final_layer_probs[target_tok_ids]
        next_token_probs_normalized = (
            final_layer_next_token_probs
            / final_layer_next_token_probs.sum(dim=-1).reshape(-1)
        ).tolist()
        next_token_probs_normalized = dict(
            zip(next_tokens, next_token_probs_normalized)
        )
        return next_token_probs_normalized
