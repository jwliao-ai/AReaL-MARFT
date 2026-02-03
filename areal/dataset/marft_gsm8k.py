"""GSM8K dataset adapter for multi-agent training."""

import os

from datasets import load_dataset


def get_marft_gsm8k_dataset(
    path: str,
    split: str,
    tokenizer=None,
    agent_names: list[str] | None = None,
    max_length: int | None = None,
):
    """Load GSM8K dataset formatted for multi-agent workflows.

    Parameters
    ----------
    path : str
        Dataset path. Can be either:
        - Hugging Face dataset ID (e.g., "openai/gsm8k")
        - Local directory path containing the dataset files
    split : str
        Dataset split ("train" or "test").
    tokenizer : PreTrainedTokenizerFast | None
        Tokenizer for length filtering (optional).
    agent_names : list[str] | None
        List of agent names. Defaults to ["proposer", "verifier"].
    max_length : int | None
        Maximum prompt length for filtering.

    Returns
    -------
    Dataset
        Processed dataset with multi-agent metadata.
    """
    if agent_names is None:
        agent_names = ["proposer", "verifier"]

    # Check if path is a local directory
    if os.path.isdir(path):
        # Load from local directory
        main_dir = os.path.join(path, "main")
        if os.path.isdir(main_dir):
            # Load from main subdirectory
            dataset = load_dataset("parquet", data_dir=main_dir, split=split)
        else:
            # Try loading directly from path
            dataset = load_dataset("parquet", data_dir=path, split=split)
    else:
        # Load from Hugging Face hub
        dataset = load_dataset(path=path, name="main", split=split)

    def process(sample):
        question = sample["question"]

        # Proposer prompt with instruction
        proposer_prompt = (
            f"{question}\n\n"
            "Solve this problem step by step, showing your work. "
            "Put your final numerical answer in \\boxed{{}}."
        )

        messages = [{"role": "user", "content": proposer_prompt}]

        return {
            "messages": messages,
            "question": question,
            "answer": sample["answer"],
            "num_agents": len(agent_names),
            "agent_names": agent_names,
        }

    dataset = dataset.map(process)

    # Filter by length if tokenizer provided
    if max_length is not None and tokenizer is not None:

        def filter_length(sample):
            content = sample["messages"][0]["content"]
            tokens = tokenizer.encode(content)
            return len(tokens) <= max_length

        dataset = dataset.filter(filter_length)

    return dataset
