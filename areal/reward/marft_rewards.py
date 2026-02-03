"""Reward functions for multi-agent trajectories."""

from areal.reward.gsm8k import gsm8k_reward_fn
from areal.utils import logging

logger = logging.getLogger("MARFTRewards")


def gsm8k_proposer_verifier_reward(
    prompt, completions, prompt_ids, completion_ids, answer, **kwargs
) -> float:
    """Team reward for GSM8K proposer-verifier workflow.

    Both agents receive the same reward based on whether the proposer's
    answer is correct. This is a cooperative setting.

    The workflow implementation (GSM8KProposerVerifierWorkflow) is responsible
    for extracting the proposer's answer and returning per-agent rewards.
    This function just checks if the proposer's answer matches ground truth.

    Parameters
    ----------
    prompt : str
        The question prompt.
    completions : str
        The proposer's completion (answer).
    prompt_ids : list[int]
        Prompt token IDs.
    completion_ids : list[int]
        Completion token IDs.
    answer : str
        Ground truth answer.
    **kwargs
        Additional task data.

    Returns
    -------
    float
        1.0 if correct, 0.0 if incorrect.
    """
    # Use existing GSM8K reward function
    return gsm8k_reward_fn(
        prompt=prompt,
        completions=completions,
        prompt_ids=prompt_ids,
        completion_ids=completion_ids,
        answer=answer,
        **kwargs,
    )
