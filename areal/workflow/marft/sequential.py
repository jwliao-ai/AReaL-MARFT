"""Sequential turn-based multi-agent workflow."""

import uuid
from typing import Any

from areal.api.engine_api import InferenceEngine
from areal.api.io_struct import ModelRequest
from areal.utils import logging
from areal.workflow.marft.base import MultiAgentRolloutWorkflowBase

logger = logging.getLogger("SequentialTurnBased")


class SequentialTurnBasedWorkflow(MultiAgentRolloutWorkflowBase):
    """Sequential turn-based multi-agent workflow.

    Agents take turns generating outputs, with each agent building on
    the combined context of all previous agents' outputs. This creates
    a sequential conversation or reasoning chain.

    Example with proposerâverifier:
    1. Prompt: "Solve: 2+2=?"
    2. Proposer generates: "2+2=4"
    3. Verifier generates (with full context): "Correct! The answer is 4."

    The final trajectory contains:
    - All tokens from prompt and both agents
    - agent_ids marking which agent produced each token
    - turn_boundaries for extracting individual agent outputs
    """

    async def _run_agent_interaction(
        self,
        engine: InferenceEngine,
        data: dict[str, Any],
        trajectory: dict[str, list],
    ):
        """Run sequential turn-based interaction.

        Each agent generates given full context including previous agents' outputs.
        """
        # Prepare initial prompt
        input_ids = self._prepare_initial_prompt(data)
        self._append_to_trajectory(
            trajectory,
            tokens=input_ids,
            agent_id=0,  # 0 = prompt
            logprobs=[0.0] * len(input_ids),
            versions=[-1] * len(input_ids),
            loss_mask=[0] * len(input_ids),
        )

        # Sequential agent turns
        for agent_idx, agent_name in enumerate(self.get_agent_names()):
            agent_id = agent_idx + 1  # Agent IDs start at 1
            agent_gconfig = self._get_agent_gconfig(agent_name)

            # Generate with cumulative context
            req = ModelRequest(
                rid=uuid.uuid4().hex,
                input_ids=trajectory["input_ids"],  # Cumulative context
                gconfig=agent_gconfig,
                tokenizer=self.tokenizer,
            )
            resp = await engine.agenerate(req)

            # Record turn boundary
            start_idx = len(trajectory["input_ids"])
            end_idx = start_idx + resp.output_len
            trajectory["turn_boundaries"].append((agent_name, start_idx, end_idx))

            # Append agent output to trajectory
            self._append_to_trajectory(
                trajectory,
                tokens=resp.output_tokens,
                agent_id=agent_id,
                logprobs=resp.output_logprobs,
                versions=resp.output_versions,
                loss_mask=[1] * resp.output_len,  # Train on agent outputs
            )

            logger.debug(
                f"Agent {agent_name} (id={agent_id}) generated {resp.output_len} tokens"
            )

    def _prepare_initial_prompt(self, data: dict[str, Any]) -> list[int]:
        """Prepare initial prompt for the first agent.

        Default implementation applies chat template to data["messages"].
        Subclasses can override for custom prompt formatting.

        Parameters
        ----------
        data : dict[str, Any]
            Task data, expected to have "messages" key.

        Returns
        -------
        list[int]
            Token IDs for the initial prompt.
        """
        messages = data.get("messages")
        if messages is None:
            raise ValueError(
                "data must contain 'messages' key for default prompt preparation"
            )

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        return list(input_ids)
