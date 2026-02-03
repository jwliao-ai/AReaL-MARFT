"""Multi-Agent Reinforcement Fine-Tuning (MARFT) workflows.

This package provides infrastructure for training multiple specialized agents
that collaborate on tasks through different interaction patterns.
"""

from areal.workflow.marft.base import MultiAgentRolloutWorkflowBase
from areal.workflow.marft.gsm8k_proposer_verifier import GSM8KProposerVerifierWorkflow
from areal.workflow.marft.sequential import SequentialTurnBasedWorkflow

__all__ = [
    "MultiAgentRolloutWorkflowBase",
    "SequentialTurnBasedWorkflow",
    "GSM8KProposerVerifierWorkflow",
]
