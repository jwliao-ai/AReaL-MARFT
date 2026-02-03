import os

from datasets import load_dataset


def _load_gsm8k_dataset(path: str, split: str):
    """Helper to load GSM8K from either local path or Hugging Face.

    Parameters
    ----------
    path : str
        Dataset path. Can be either:
        - Hugging Face dataset ID (e.g., "openai/gsm8k")
        - Local directory path containing the dataset files
    split : str
        Dataset split ("train" or "test").

    Returns
    -------
    Dataset
        Loaded dataset.
    """
    if os.path.isdir(path):
        # Load from local directory
        main_dir = os.path.join(path, "main")
        if os.path.isdir(main_dir):
            return load_dataset("parquet", data_dir=main_dir, split=split)
        else:
            return load_dataset("parquet", data_dir=path, split=split)
    else:
        # Load from Hugging Face hub
        return load_dataset(path=path, name="main", split=split)


def get_gsm8k_sft_dataset(
    path: str,
    split: str,
    tokenizer,
    max_length: int | None = None,
):
    dataset = _load_gsm8k_dataset(path, split)

    def process(sample):
        seq_token = tokenizer.encode(
            sample["question"] + sample["answer"] + tokenizer.eos_token
        )
        prompt_token = tokenizer.encode(sample["question"])
        loss_mask = [0] * len(prompt_token) + [1] * (len(seq_token) - len(prompt_token))
        return {"input_ids": seq_token, "loss_mask": loss_mask}

    dataset = dataset.map(process).remove_columns(["question", "answer"])

    if max_length is not None:
        # Filter out sequences longer than max_length
        dataset = dataset.filter(lambda x: len(x["input_ids"]) <= max_length)

    return dataset


def get_gsm8k_rl_dataset(
    path: str,
    split: str,
    tokenizer,
    max_length: int | None = None,
):
    dataset = _load_gsm8k_dataset(path, split)

    def process(sample):
        messages = [
            {
                "role": "user",
                "content": sample["question"]
                + "\nPlease put your final answer within \\boxed{}.",
            }
        ]
        return {"messages": messages}

    dataset = dataset.map(process).remove_columns(["question"])

    # Filter out sequences longer than max_length if tokenizer and max_length are provided
    if max_length is not None:

        def filter_length(sample):
            # Tokenize the user content to check length
            content = sample["messages"][0]["content"]
            tokens = tokenizer.encode(content)
            return len(tokens) <= max_length

        dataset = dataset.filter(filter_length)

    return dataset
