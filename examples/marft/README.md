# MARFT Examples

Multi-Agent Reinforcement Fine-Tuning (MARFT) examples for training multiple specialized
agents that collaborate on tasks.

## Overview

This directory contains examples of training multi-agent systems using MARFT:

- **GSM8K Proposer-Verifier**: Cooperative agents solving math problems
  - Proposer: Solves step-by-step
  - Verifier: Reviews and validates
  - Both receive team reward based on correctness

## Quick Start

### 1. Smoke Test (Fastest)

Quick verification that MARFT infrastructure works:

```bash
# Run 1 training step with tiny model
python -m areal.launcher.local examples/marft/gsm8k_proposer_verifier.py \
  --config examples/marft/configs/smoke_test.yaml
```

Expected: Should complete in ~2-5 minutes without errors.

### 2. Full Training (Small Model)

Train on full GSM8K with Qwen2.5-1.5B:

```bash
python -m areal.launcher.local examples/marft/gsm8k_proposer_verifier.py \
  --config examples/marft/configs/gsm8k_proposer_verifier.yaml
```

### 3. Production Training (Larger Model)

For better performance, use 7B model:

```bash
python -m areal.launcher.local examples/marft/gsm8k_proposer_verifier.py \
  --config examples/marft/configs/gsm8k_proposer_verifier.yaml \
  actor.path=/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/models/Qwen2.5-7B-Instruct \
  allocation_mode=sglang:d2p1t1+d2p1t1
```

## Configuration Guide

### Training Modes

**Joint Mode** (default): All agents update together

```yaml
marft:
  training_mode: joint
  agent_reward_weights:
    proposer: 1.0
    verifier: 0.5  # Optional weighting
```

**Sequential Mode**: Agents alternate training

```yaml
marft:
  training_mode: sequential
  active_agent: proposer  # Which agent to train
```

### Advantage Normalization

**Per-Agent** (default): Normalize each agent separately

```yaml
marft:
  shared_advantage_norm: false
```

**Shared**: Normalize across all agents

```yaml
marft:
  shared_advantage_norm: true
```

### Resource Allocation

Adjust based on model size and available GPUs:

```yaml
# Small models (0.5B-1.5B): 2 rollout + 2 training GPUs
allocation_mode: sglang:d2p1t1+d2p1t1

# Medium models (3B-7B): 2 rollout + 2 training GPUs with FSDP
allocation_mode: sglang:d2p1t1+d2p1t1

# Large models (7B+): More GPUs or reduce batch size
allocation_mode: sglang:d3p1t1+d3p1t1
```

## Customization

### Adding New Agents

1. **Create workflow** in `areal/workflow/marft/`:

   ```python
   class MyWorkflow(SequentialTurnBasedWorkflow):
       def get_agent_names(self) -> list[str]:
           return ["agent1", "agent2", "agent3"]
   ```

1. **Define agent configs** in training script:

   ```python
   agent_configs = {
       "agent1": {"gconfig_overrides": {"max_new_tokens": 512}},
       "agent2": {"gconfig_overrides": {"temperature": 0.8}},
   }
   ```

1. **Set reward function**:

   ```python
   async def _compute_rewards(self, trajectory, data):
       # Return dict[str, float] for per-agent rewards
       return {"agent1": 1.0, "agent2": 0.5}
   ```

### Adding New Datasets

See `areal/dataset/marft_gsm8k.py` for template.

### Using Local Datasets

For offline environments or to avoid downloading from Hugging Face:

1. **Download dataset** to local directory with the expected structure:

   ```
   /path/to/gsm8k/
   ├── main/
   │   ├── train.parquet
   │   └── test.parquet
   ```

1. **Update config** to use local path:

   ```yaml
   train_dataset:
     path: areal.dataset.marft_gsm8k.get_marft_gsm8k_dataset
     type: rl
     dataset_path: /path/to/gsm8k  # Local directory path
   ```

The dataset loader automatically detects local directories and loads from parquet files
instead of downloading from Hugging Face.

## Troubleshooting

**Issue**: OOM during training

- Reduce `train_dataset.batch_size`
- Reduce `actor.mb_spec.max_tokens_per_mb`
- Enable `actor.gradient_checkpointing: true`
- Use smaller model or fewer GPUs for rollout

**Issue**: Training very slow

- Increase `train_dataset.batch_size`
- Use more GPUs for rollout
- Disable rollout tracing: `rollout.enable_rollout_tracing: false`

**Issue**: Rewards always 0

- Check reward function is working: add logging
- Verify agent output format matches reward extraction logic

**Issue**: Multi-agent trajectories malformed

- Check `agent_ids` field exists in trajectory
- Verify `turn_boundaries` are correct
- Enable `rollout.dump_to_file: true` to inspect trajectories

## Next Steps

After verifying proposer-verifier works:

1. **Add competitive scenarios**: Debate, negotiation
1. **True multi-agent datasets**: Agent interaction data
1. **Concurrent generation**: Agents generate in parallel
1. **Advanced training**: Self-play, curriculum learning

See the plan document for detailed roadmap.
