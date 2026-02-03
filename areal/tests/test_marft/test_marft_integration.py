"""Integration tests for MARFT workflows and training."""

import pytest
import torch
from transformers import AutoTokenizer

from areal.api.cli_args import GenerationHyperparameters, MARFTConfig
from areal.reward.marft_rewards import gsm8k_proposer_verifier_reward
from areal.workflow.marft import GSM8KProposerVerifierWorkflow


class MockInferenceEngine:
    """Mock inference engine for testing workflows."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    async def agenerate(self, req):
        """Generate mock responses."""

        # Mock response based on request
        class MockResponse:
            def __init__(self, req, tokenizer):
                # Generate mock output (simple repetition for testing)
                self.input_tokens = req.input_ids
                self.input_len = len(req.input_ids)

                # Mock output: "Answer: 4"
                output_text = (
                    "Let me solve this step by step. The answer is \\boxed{4}."
                )
                self.output_tokens = tokenizer.encode(
                    output_text, add_special_tokens=False
                )
                self.output_len = len(self.output_tokens)
                self.output_logprobs = [0.0] * self.output_len
                self.output_versions = [1] * self.output_len

        return MockResponse(req, self.tokenizer)


@pytest.mark.asyncio
async def test_gsm8k_proposer_verifier_workflow():
    """Test GSM8K proposer-verifier workflow end-to-end."""
    # Load tokenizer from local path
    model_path = "/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/models/Qwen2.5-0.5B-Instruct"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        pytest.skip(f"Tokenizer not available at {model_path}: {e}")

    # Create workflow
    agent_configs = {
        "proposer": {"gconfig_overrides": {"max_new_tokens": 256}},
        "verifier": {"gconfig_overrides": {"max_new_tokens": 128}},
    }

    gconfig = GenerationHyperparameters(
        temperature=0.7,
        max_new_tokens=512,
        n_samples=1,
    )

    workflow = GSM8KProposerVerifierWorkflow(
        agent_configs=agent_configs,
        reward_fn=gsm8k_proposer_verifier_reward,
        tokenizer=tokenizer,
        gconfig=gconfig,
    )

    # Test data
    data = {
        "question": "What is 2 + 2?",
        "answer": "4",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    }

    # Mock engine
    engine = MockInferenceEngine(tokenizer)

    # Run episode
    trajectory = await workflow.arun_episode(engine, data)

    # Verify trajectory structure
    assert trajectory is not None
    assert "input_ids" in trajectory
    assert "agent_ids" in trajectory
    assert "num_agents" in trajectory
    assert "agent_names" in trajectory
    assert "turn_boundaries" in trajectory
    assert "rewards" in trajectory

    # Check agent metadata
    assert trajectory["num_agents"] == 2
    assert trajectory["agent_names"] == ["proposer", "verifier"]

    # Check turn boundaries
    assert len(trajectory["turn_boundaries"]) == 2
    assert trajectory["turn_boundaries"][0][0] == "proposer"
    assert trajectory["turn_boundaries"][1][0] == "verifier"

    # Check agent IDs
    agent_ids = trajectory["agent_ids"]
    assert (agent_ids == 0).sum() > 0  # Has prompt tokens
    assert (agent_ids == 1).sum() > 0  # Has proposer tokens
    assert (agent_ids == 2).sum() > 0  # Has verifier tokens

    # Check rewards (dict format)
    assert isinstance(trajectory["rewards"], dict)
    assert "proposer" in trajectory["rewards"]
    assert "verifier" in trajectory["rewards"]


@pytest.mark.asyncio
async def test_workflow_reward_computation():
    """Test reward computation in workflow."""
    model_path = "/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/models/Qwen2.5-0.5B-Instruct"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        pytest.skip(f"Tokenizer not available at {model_path}: {e}")

    # Create simple workflow
    agent_configs = {
        "proposer": {},
        "verifier": {},
    }

    gconfig = GenerationHyperparameters(temperature=0.7, max_new_tokens=256)

    workflow = GSM8KProposerVerifierWorkflow(
        agent_configs=agent_configs,
        reward_fn=gsm8k_proposer_verifier_reward,
        tokenizer=tokenizer,
        gconfig=gconfig,
    )

    # Test data with correct answer
    data_correct = {
        "question": "What is 2 + 2?",
        "answer": "4",
    }

    # Mock trajectory
    trajectory = {
        "input_ids": [1, 2, 3, 4, 5, 6, 7],
        "turn_boundaries": [
            ("proposer", 3, 5),  # Proposer output
            ("verifier", 5, 7),  # Verifier output
        ],
    }

    # Compute rewards
    rewards = await workflow._compute_rewards(trajectory, data_correct)

    # Check reward structure
    assert isinstance(rewards, dict)
    assert "proposer" in rewards
    assert "verifier" in rewards

    # Both agents should get team reward
    # (actual value depends on reward function implementation)
    assert isinstance(rewards["proposer"], (float, int, torch.Tensor))
    assert isinstance(rewards["verifier"], (float, int, torch.Tensor))


def test_marft_config_validation():
    """Test MARFT configuration validation."""
    # Valid joint mode
    config_joint = MARFTConfig(
        training_mode="joint",
        agent_names=["proposer", "verifier"],
    )
    assert config_joint.training_mode == "joint"

    # Valid sequential mode
    config_seq = MARFTConfig(
        training_mode="sequential",
        active_agent="proposer",
        agent_names=["proposer", "verifier"],
    )
    assert config_seq.training_mode == "sequential"
    assert config_seq.active_agent == "proposer"


def test_trajectory_building():
    """Test trajectory building from multi-agent workflow."""
    from areal.workflow.marft.base import MultiAgentRolloutWorkflowBase

    class TestWorkflow(MultiAgentRolloutWorkflowBase):
        def get_agent_names(self):
            return ["agent1", "agent2"]

        async def _run_agent_interaction(self, engine, data, trajectory):
            # Mock interaction
            trajectory["input_ids"] = [1, 2, 3, 4, 5]
            trajectory["logprobs"] = [0.0, 0.0, -1.0, -1.0, -0.5]
            trajectory["loss_mask"] = [0, 0, 1, 1, 1]
            trajectory["versions"] = [-1, -1, 1, 1, 1]
            trajectory["agent_ids"] = [0, 0, 1, 1, 2]
            trajectory["turn_boundaries"] = [("agent1", 2, 4), ("agent2", 4, 5)]

        async def _compute_rewards(self, trajectory, data):
            return {"agent1": 1.0, "agent2": 0.5}

    # Test building trajectory dict
    workflow = TestWorkflow(
        agent_configs={"agent1": {}, "agent2": {}},
        reward_fn=lambda: 0.0,
        tokenizer=None,  # Not used in this test
        gconfig=GenerationHyperparameters(),
    )

    trajectory_state = {
        "input_ids": [1, 2, 3, 4, 5],
        "logprobs": [0.0, 0.0, -1.0, -1.0, -0.5],
        "loss_mask": [0, 0, 1, 1, 1],
        "versions": [-1, -1, 1, 1, 1],
        "agent_ids": [0, 0, 1, 1, 2],
        "turn_boundaries": [("agent1", 2, 4), ("agent2", 4, 5)],
    }

    rewards = {"agent1": 1.0, "agent2": 0.5}

    result = workflow._build_trajectory_dict(trajectory_state, rewards)

    # Check result structure
    assert "input_ids" in result
    assert "agent_ids" in result
    assert "num_agents" in result
    assert "agent_names" in result
    assert "rewards" in result

    # Check tensor shapes
    assert result["input_ids"].shape == (1, 5)  # Batch dim added
    assert result["agent_ids"].shape == (1, 5)

    # Check metadata
    assert result["num_agents"] == 2
    assert result["agent_names"] == ["agent1", "agent2"]

    # Check rewards
    assert isinstance(result["rewards"], dict)
    assert result["rewards"]["agent1"] == torch.tensor(1.0)
    assert result["rewards"]["agent2"] == torch.tensor(0.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
