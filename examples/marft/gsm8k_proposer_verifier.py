"""Training script for GSM8K proposer-verifier multi-agent RL."""

import sys

from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.dataset import get_custom_dataset
from areal.experimental.trainer import PPOTrainer
from areal.utils.hf_utils import load_hf_tokenizer


def main(args):
    """Train proposer-verifier multi-agent system on GSM8K.

    This script demonstrates MARFT (Multi-Agent RL Fine-Tuning) with:
    - Proposer: Solves math problems step-by-step
    - Verifier: Reviews and validates the solution

    Both agents receive team reward based on proposer answer correctness.

    Usage:
        python examples/marft/gsm8k_proposer_verifier.py \\
            --config examples/marft/configs/gsm8k_proposer_verifier.yaml
    """
    config, _ = load_expr_config(args, GRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    # Load datasets
    train_dataset = get_custom_dataset(
        split="train",
        dataset_config=config.train_dataset,
        tokenizer=tokenizer,
    )
    valid_dataset = get_custom_dataset(
        split="test",
        dataset_config=config.valid_dataset,
        tokenizer=tokenizer,
    )

    # Agent configurations
    agent_configs = {
        "proposer": {
            "gconfig_overrides": {
                "max_new_tokens": 512,
                "temperature": 0.7,
            }
        },
        "verifier": {
            "gconfig_overrides": {
                "max_new_tokens": 256,
                "temperature": 0.6,
            }
        },
    }

    # Workflow kwargs
    workflow_kwargs = dict(
        agent_configs=agent_configs,
        reward_fn="areal.reward.marft_rewards.gsm8k_proposer_verifier_reward",
        tokenizer=config.tokenizer_path,
        gconfig=config.gconfig,
    )

    eval_workflow_kwargs = workflow_kwargs.copy()

    # Train
    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow="areal.workflow.marft.GSM8KProposerVerifierWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow="areal.workflow.marft.GSM8KProposerVerifierWorkflow",
            eval_workflow_kwargs=eval_workflow_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
