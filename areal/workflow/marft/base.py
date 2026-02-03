"""Base class for multi-agent rollout workflows."""

from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import torch
from transformers import PreTrainedTokenizerFast

from areal.api.cli_args import GenerationHyperparameters
from areal.api.engine_api import InferenceEngine
from areal.api.reward_api import AsyncRewardWrapper
from areal.api.workflow_api import MultiAgentRolloutWorkflow
from areal.utils import logging

logger = logging.getLogger("MultiAgentWorkflowBase")


class MultiAgentRolloutWorkflowBase(MultiAgentRolloutWorkflow):
    """Base implementation for multi-agent rollout workflows.

    Provides common infrastructure for multi-agent trajectories including:
    - Agent identification via agent_ids tensor
    - Per-agent or team reward computation
    - Turn boundary tracking for analysis
    - Trajectory building utilities

    Subclasses implement _run_agent_interaction() to define the specific
    multi-agent interaction pattern (sequential, concurrent, etc.).
    """

    def __init__(
        self,
        agent_configs: dict[str, dict],
        reward_fn: Callable | str,
        tokenizer: PreTrainedTokenizerFast,
        gconfig: GenerationHyperparameters,
    ):
        """Initialize multi-agent workflow.

        Parameters
        ----------
        agent_configs : dict[str, dict]
            Configuration per agent. Keys are agent names, values are dicts
            with agent-specific settings (e.g., generation config overrides).
        reward_fn : Callable | str
            Reward function or import path. Can return scalar (team reward)
            or dict[str, float] (per-agent rewards).
        tokenizer : PreTrainedTokenizerFast
            Tokenizer for encoding/decoding.
        gconfig : GenerationHyperparameters
            Default generation config (can be overridden per agent).
        """
        self.agent_configs = agent_configs
        self.reward_fn = reward_fn
        if not isinstance(reward_fn, str):
            self.async_reward_fn = AsyncRewardWrapper(reward_fn)
        else:
            self.async_reward_fn = None
        self.tokenizer = tokenizer
        self.gconfig = gconfig

        # Validate agent_configs match agent_names
        expected_agents = set(self.get_agent_names())
        if set(agent_configs.keys()) != expected_agents:
            logger.warning(
                f"agent_configs keys {set(agent_configs.keys())} "
                f"don't match agent_names {expected_agents}. Using agent_names."
            )

    def _get_agent_gconfig(self, agent_name: str) -> GenerationHyperparameters:
        """Get generation config for a specific agent.

        Parameters
        ----------
        agent_name : str
            Agent name.

        Returns
        -------
        GenerationHyperparameters
            Generation config with agent-specific overrides applied.
        """
        agent_config = self.agent_configs.get(agent_name, {})
        gconfig_overrides = agent_config.get("gconfig_overrides", {})
        return self.gconfig.new(**gconfig_overrides)

    def _append_to_trajectory(
        self,
        trajectory: dict[str, list],
        tokens: list[int],
        agent_id: int,
        logprobs: list[float] | None = None,
        versions: list[int] | None = None,
        loss_mask: list[int] | None = None,
    ):
        """Append tokens to trajectory with agent identification.

        Parameters
        ----------
        trajectory : dict[str, list]
            Trajectory state (modified in-place).
        tokens : list[int]
            Token IDs to append.
        agent_id : int
            Agent ID (0=prompt, 1+=agent index+1).
        logprobs : list[float] | None
            Log probabilities (default: zeros).
        versions : list[int] | None
            Model versions (default: -1 for prompt, from engine for agent).
        loss_mask : list[int] | None
            Loss mask (default: 0 for prompt, 1 for agent).
        """
        n_tokens = len(tokens)
        trajectory["input_ids"].extend(tokens)
        trajectory["agent_ids"].extend([agent_id] * n_tokens)

        if logprobs is None:
            logprobs = [0.0] * n_tokens
        trajectory["logprobs"].extend(logprobs)

        if versions is None:
            versions = [-1] * n_tokens
        trajectory["versions"].extend(versions)

        if loss_mask is None:
            # Default: prompt tokens (agent_id=0) have mask=0, agent tokens have mask=1
            loss_mask = [0 if agent_id == 0 else 1] * n_tokens
        trajectory["loss_mask"].extend(loss_mask)

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Run multi-agent episode.

        Parameters
        ----------
        engine : InferenceEngine
            Inference engine for generation.
        data : dict[str, Any]
            Task data (prompt, ground truth, etc.).

        Returns
        -------
        dict[str, Any] | None
            Trajectory dict with multi-agent fields, or None if rejected.
        """
        # Lazy load reward function if string
        if isinstance(self.reward_fn, str):
            from areal.utils.dynamic_import import import_from_string

            self.reward_fn = import_from_string(self.reward_fn)
            self.async_reward_fn = AsyncRewardWrapper(self.reward_fn)

        # Initialize trajectory state
        trajectory = {
            "input_ids": [],
            "logprobs": [],
            "loss_mask": [],
            "versions": [],
            "agent_ids": [],
            "turn_boundaries": [],
        }

        # Run agent interaction (subclass-specific)
        try:
            await self._run_agent_interaction(engine, data, trajectory)
        except Exception as e:
            logger.error(f"Agent interaction failed: {e}")
            return None

        # Compute rewards
        rewards = await self._compute_rewards(trajectory, data)

        # Build final trajectory dict
        return self._build_trajectory_dict(trajectory, rewards)

    @abstractmethod
    async def _run_agent_interaction(
        self,
        engine: InferenceEngine,
        data: dict[str, Any],
        trajectory: dict[str, list],
    ):
        """Run agent interaction and populate trajectory.

        Subclasses implement this to define interaction patterns:
        - Sequential: agents take turns building on previous outputs
        - Concurrent: agents generate independently from shared prompt
        - Tree: agents explore multiple paths

        Parameters
        ----------
        engine : InferenceEngine
            Inference engine for generation.
        data : dict[str, Any]
            Task data.
        trajectory : dict[str, list]
            Trajectory state (modified in-place). Should populate:
            - input_ids, logprobs, loss_mask, versions, agent_ids
            - turn_boundaries: list of (agent_name, start_idx, end_idx)
        """
        raise NotImplementedError()

    @abstractmethod
    async def _compute_rewards(
        self, trajectory: dict[str, list], data: dict[str, Any]
    ) -> float | dict[str, float]:
        """Compute reward(s) for the trajectory.

        Parameters
        ----------
        trajectory : dict[str, list]
            Complete trajectory with all agent outputs.
        data : dict[str, Any]
            Task data (may include ground truth).

        Returns
        -------
        float | dict[str, float]
            Scalar team reward or dict of per-agent rewards.
        """
        raise NotImplementedError()

    def _build_trajectory_dict(
        self,
        trajectory: dict[str, list],
        rewards: float | dict[str, float],
    ) -> dict[str, Any]:
        """Build final trajectory dict with tensors.

        Parameters
        ----------
        trajectory : dict[str, list]
            Trajectory state with lists.
        rewards : float | dict[str, float]
            Reward value(s).

        Returns
        -------
        dict[str, Any]
            Trajectory dict with torch.Tensor values and multi-agent metadata.
        """
        # Convert lists to tensors (batch dim = 1)
        result = {
            "input_ids": torch.tensor(
                trajectory["input_ids"], dtype=torch.int32
            ).unsqueeze(0),
            "logprobs": torch.tensor(
                trajectory["logprobs"], dtype=torch.float32
            ).unsqueeze(0),
            "loss_mask": torch.tensor(
                trajectory["loss_mask"], dtype=torch.int32
            ).unsqueeze(0),
            "versions": torch.tensor(
                trajectory["versions"], dtype=torch.int32
            ).unsqueeze(0),
            "agent_ids": torch.tensor(
                trajectory["agent_ids"], dtype=torch.int32
            ).unsqueeze(0),
            "attention_mask": torch.ones(
                len(trajectory["input_ids"]), dtype=torch.bool
            ).unsqueeze(0),
        }

        # Add multi-agent metadata
        result["num_agents"] = len(self.get_agent_names())
        result["agent_names"] = self.get_agent_names()
        result["turn_boundaries"] = trajectory["turn_boundaries"]

        # Handle rewards (scalar or dict)
        if isinstance(rewards, dict):
            # Per-agent rewards: store as dict
            result["rewards"] = {
                agent_name: torch.tensor(reward, dtype=torch.float32)
                for agent_name, reward in rewards.items()
            }
        else:
            # Team reward: store as scalar
            result["rewards"] = torch.tensor(rewards, dtype=torch.float32)

        return result
