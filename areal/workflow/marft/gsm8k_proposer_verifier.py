"""GSM8K proposer-verifier workflow for testing MARFT infrastructure."""

from typing import Any

from areal.workflow.marft.sequential import SequentialTurnBasedWorkflow


class GSM8KProposerVerifierWorkflow(SequentialTurnBasedWorkflow):
    """GSM8K with proposer+verifier agents for multi-agent RL.

    This workflow demonstrates MARFT infrastructure using GSM8K math problems:
    1. Proposer solves the problem step-by-step
    2. Verifier reviews the solution

    Both agents receive team reward based on correctness of proposer's answer.
    This tests multi-agent trajectory building before moving to true
    collaborative/competitive scenarios.

    Example:
    --------
    Prompt: "Janet's ducks lay 16 eggs per day..."
    Proposer: "Let's solve step by step: ... Answer: 18"
    Verifier: "Checking: 16 - 3 - 4 = 9. 9 + 4 + 3 = 16. Wait, that's 16, not 18. INCORRECT"
    Reward: proposer=0.0, verifier=0.0 (team failure)
    """

    def get_agent_names(self) -> list[str]:
        """Return agent names for proposer-verifier setup."""
        return ["proposer", "verifier"]

    def _prepare_initial_prompt(self, data: dict[str, Any]) -> list[int]:
        """Prepare proposer prompt with instruction to solve step-by-step."""
        # Use the standard GSM8K question format
        question = data.get("question") or data["messages"][0]["content"]

        # Proposer instruction
        proposer_prompt = (
            f"{question}\n\n"
            "Solve this problem step by step, showing your work. "
            "Put your final numerical answer in \\boxed{{}}."
        )

        messages = [{"role": "user", "content": proposer_prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        return list(input_ids)

    async def _compute_rewards(
        self, trajectory: dict[str, list], data: dict[str, Any]
    ) -> dict[str, float]:
        """Compute team reward based on proposer's answer correctness.

        Both agents get the same reward (cooperative setting). The reward
        is 1.0 if proposer's answer is correct, 0.0 otherwise.

        Parameters
        ----------
        trajectory : dict[str, list]
            Complete trajectory with proposer and verifier outputs.
        data : dict[str, Any]
            Task data with ground truth answer.

        Returns
        -------
        dict[str, float]
            Per-agent rewards (both get same team reward).
        """
        # Extract proposer's answer
        proposer_boundary = trajectory["turn_boundaries"][0]
        proposer_start, proposer_end = proposer_boundary[1], proposer_boundary[2]
        proposer_tokens = trajectory["input_ids"][proposer_start:proposer_end]
        proposer_answer_str = self.tokenizer.decode(proposer_tokens)

        # Check correctness using async reward function
        # The reward function should handle answer extraction and comparison
        is_correct = await self.async_reward_fn(
            prompt=data.get("question", ""),
            completions=proposer_answer_str,
            prompt_ids=[],
            completion_ids=proposer_tokens,
            answer=data.get("answer", ""),
        )

        # Team reward: both agents get same reward
        reward_value = float(is_correct)
        return {
            "proposer": reward_value,
            "verifier": reward_value,
        }
