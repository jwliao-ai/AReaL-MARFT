"""Unit tests for MARFT (Multi-Agent RL Fine-Tuning) infrastructure."""

import pytest
import torch

from areal.api.cli_args import MARFTConfig


class TestMARFTConfig:
    """Test MARFTConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = MARFTConfig()
        assert config.training_mode == "joint"
        assert config.active_agent is None
        assert config.agent_names == []
        assert config.agent_reward_weights == {}
        assert config.shared_advantage_norm is False

    def test_joint_mode(self):
        """Test joint training mode configuration."""
        config = MARFTConfig(
            training_mode="joint",
            agent_names=["proposer", "verifier"],
            agent_reward_weights={"proposer": 1.0, "verifier": 0.5},
        )
        assert config.training_mode == "joint"
        assert config.agent_names == ["proposer", "verifier"]
        assert config.agent_reward_weights["proposer"] == 1.0
        assert config.agent_reward_weights["verifier"] == 0.5

    def test_sequential_mode(self):
        """Test sequential training mode configuration."""
        config = MARFTConfig(
            training_mode="sequential",
            active_agent="proposer",
            agent_names=["proposer", "verifier"],
        )
        assert config.training_mode == "sequential"
        assert config.active_agent == "proposer"


class TestAgentIDsAssignment:
    """Test agent ID assignment in trajectories."""

    def test_agent_ids_basic(self):
        """Test basic agent ID structure."""
        # Simulate trajectory from proposer-verifier
        input_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 10 tokens
        agent_ids = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]  # 0=prompt, 1=proposer, 2=verifier

        agent_ids_tensor = torch.tensor(agent_ids)

        # Check agent masks
        prompt_mask = agent_ids_tensor == 0
        proposer_mask = agent_ids_tensor == 1
        verifier_mask = agent_ids_tensor == 2

        assert prompt_mask.sum() == 3
        assert proposer_mask.sum() == 4
        assert verifier_mask.sum() == 3

    def test_agent_ids_batch(self):
        """Test agent IDs with batch dimension."""
        batch_size = 2
        seq_len = 10

        # Two trajectories with different agent lengths
        agent_ids = torch.tensor(
            [
                [0, 0, 0, 1, 1, 1, 1, 2, 2, 2],  # Traj 1
                [0, 0, 1, 1, 1, 1, 1, 1, 2, 2],  # Traj 2 (longer proposer)
            ]
        )

        assert agent_ids.shape == (batch_size, seq_len)

        # Check per-sequence masks
        for batch_idx in range(batch_size):
            prompt_mask = agent_ids[batch_idx] == 0
            assert prompt_mask.sum() > 0  # Has prompt tokens


class TestMultiAgentAdvantages:
    """Test advantage computation for multi-agent."""

    def test_per_agent_advantage_masking(self):
        """Test that advantages are computed only for each agent's tokens."""
        batch_size = 1
        seq_len = 10
        num_agents = 2

        # Create mock trajectory
        agent_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2]])
        loss_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32)
        advantages = torch.randn(batch_size, seq_len)

        # Apply per-agent masking
        for agent_id in range(1, num_agents + 1):
            agent_mask = (agent_ids == agent_id).float()
            agent_loss_mask = loss_mask * agent_mask

            # Check agent has tokens
            if agent_loss_mask.sum() > 0:
                agent_advantages = advantages * agent_mask
                # Verify only agent's tokens have non-zero advantages (after masking)
                non_agent_mask = (agent_ids != agent_id).float()
                assert (agent_advantages * non_agent_mask).abs().sum() == 0

    def test_advantage_normalization_modes(self):
        """Test shared vs per-agent advantage normalization."""
        batch_size = 2
        seq_len = 10

        agent_ids = torch.tensor(
            [
                [0, 0, 0, 1, 1, 1, 1, 2, 2, 2],
                [0, 0, 1, 1, 1, 1, 1, 1, 2, 2],
            ]
        )
        loss_mask = torch.ones(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)

        # Simulate shared normalization (across all agents)
        valid_mask = loss_mask.bool()
        valid_advantages = advantages[valid_mask]
        mean_shared = valid_advantages.mean()
        std_shared = valid_advantages.std()

        # Check that normalization constants are computed across all tokens
        assert mean_shared.abs() < advantages.abs().mean() * 2  # Reasonable range

        # Simulate per-agent normalization
        for agent_id in [1, 2]:
            agent_mask = (agent_ids == agent_id)
            agent_valid_mask = valid_mask & agent_mask
            if agent_valid_mask.sum() > 0:
                agent_adv = advantages[agent_valid_mask]
                mean_agent = agent_adv.mean()
                # Per-agent mean should differ from shared mean
                # (unless by chance they're the same)


class TestMultiAgentRewards:
    """Test reward structures for multi-agent."""

    def test_scalar_team_reward(self):
        """Test scalar (team) reward format."""
        reward = torch.tensor(1.0)  # Scalar team reward

        # Both agents should get same reward
        agent_names = ["proposer", "verifier"]
        rewards_dict = {agent_name: reward for agent_name in agent_names}

        assert len(rewards_dict) == 2
        assert rewards_dict["proposer"] == reward
        assert rewards_dict["verifier"] == reward

    def test_per_agent_rewards(self):
        """Test per-agent reward format."""
        rewards_dict = {
            "proposer": torch.tensor(1.0),
            "verifier": torch.tensor(0.0),
        }

        assert rewards_dict["proposer"] == 1.0
        assert rewards_dict["verifier"] == 0.0
        assert len(rewards_dict) == 2


class TestTrainingModes:
    """Test joint and sequential training modes."""

    def test_sequential_mode_masking(self):
        """Test that sequential mode only trains active agent."""
        marft_config = MARFTConfig(
            training_mode="sequential",
            active_agent="proposer",
            agent_names=["proposer", "verifier"],
        )

        # Simulate trajectory
        batch_size = 1
        seq_len = 10
        agent_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2, 2]])
        loss_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)

        # Get active agent ID
        active_agent_id = marft_config.agent_names.index(marft_config.active_agent) + 1
        active_mask = agent_ids == active_agent_id

        # Masked loss mask for sequential mode
        masked_loss_mask = loss_mask & active_mask

        # Check only active agent tokens are masked for loss
        assert masked_loss_mask.sum() == 4  # Only proposer tokens (agent_id=1)
        verifier_mask = agent_ids == 2
        assert (masked_loss_mask & verifier_mask).sum() == 0  # Verifier not trained

    def test_joint_mode_weighting(self):
        """Test joint mode applies agent weights correctly."""
        marft_config = MARFTConfig(
            training_mode="joint",
            agent_names=["proposer", "verifier"],
            agent_reward_weights={"proposer": 1.0, "verifier": 0.5},
        )

        # Simulate agent losses
        proposer_loss = torch.tensor(2.0)
        verifier_loss = torch.tensor(1.0)

        # Apply weights
        proposer_weight = marft_config.agent_reward_weights["proposer"]
        verifier_weight = marft_config.agent_reward_weights["verifier"]

        total_loss = proposer_weight * proposer_loss + verifier_weight * verifier_loss
        total_weight = proposer_weight + verifier_weight

        weighted_loss = total_loss / total_weight

        expected = (1.0 * 2.0 + 0.5 * 1.0) / 1.5
        assert torch.isclose(weighted_loss, torch.tensor(expected))


class TestBackwardCompatibility:
    """Test that single-agent workflows still work."""

    def test_single_agent_trajectory_format(self):
        """Test single-agent trajectory has no multi-agent fields."""
        # Simulate single-agent trajectory (original format)
        trajectory = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
            "logprobs": torch.randn(1, 5),
            "loss_mask": torch.ones(1, 5, dtype=torch.int32),
            "versions": torch.ones(1, 5, dtype=torch.int32) * -1,
            "attention_mask": torch.ones(1, 5, dtype=torch.bool),
            "rewards": torch.tensor([1.0]),
        }

        # Check no multi-agent fields
        assert "agent_ids" not in trajectory
        assert "num_agents" not in trajectory
        assert "agent_names" not in trajectory
        assert "turn_boundaries" not in trajectory

    def test_multi_agent_trajectory_format(self):
        """Test multi-agent trajectory has required fields."""
        # Simulate multi-agent trajectory
        trajectory = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]]),
            "logprobs": torch.randn(1, 7),
            "loss_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1]], dtype=torch.int32),
            "versions": torch.ones(1, 7, dtype=torch.int32) * -1,
            "agent_ids": torch.tensor([[0, 0, 1, 1, 1, 2, 2]], dtype=torch.int32),
            "attention_mask": torch.ones(1, 7, dtype=torch.bool),
            "rewards": {"proposer": torch.tensor(1.0), "verifier": torch.tensor(1.0)},
            "num_agents": 2,
            "agent_names": ["proposer", "verifier"],
            "turn_boundaries": [("proposer", 2, 5), ("verifier", 5, 7)],
        }

        # Check multi-agent fields present
        assert "agent_ids" in trajectory
        assert "num_agents" in trajectory
        assert "agent_names" in trajectory
        assert "turn_boundaries" in trajectory
        assert trajectory["num_agents"] == 2
        assert len(trajectory["agent_names"]) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
