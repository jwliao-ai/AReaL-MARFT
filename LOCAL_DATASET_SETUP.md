# Local Dataset Setup for Offline Training

This guide explains how to use locally downloaded datasets for MARFT training on
machines without internet access.

## Changes Made

To support offline training, the following modifications were made to AReaL:

### 1. Dataset Loaders Updated

**Files Modified:**

- `areal/dataset/marft_gsm8k.py`
- `areal/dataset/gsm8k.py`

**Changes:**

- Added automatic detection of local dataset directories
- Support for loading from parquet files in local directories
- Falls back to Hugging Face download if path is not a local directory

**Usage:**

```python
# Old behavior (downloads from HF):
dataset = get_marft_gsm8k_dataset(path="openai/gsm8k", split="train")

# New behavior (loads from local):
dataset = get_marft_gsm8k_dataset(path="/path/to/local/gsm8k", split="train")
```

### 2. Dataset Configuration Updated

**Files Modified:**

- `areal/api/cli_args.py` - Added `dataset_path` field to `_DatasetConfig`
- `areal/dataset/__init__.py` - Added MARFT dataset routing and `dataset_path` support

**New Config Field:**

```yaml
train_dataset:
  path: areal.dataset.marft_gsm8k.get_marft_gsm8k_dataset  # Function path
  type: rl
  dataset_path: /path/to/local/gsm8k  # Actual dataset path
```

**Purpose:**

- `path`: Identifies which dataset loader function to use
- `dataset_path`: Specifies where the dataset files are located (local or HF)

### 3. Example Configs Updated

**Files Modified:**

- `examples/marft/configs/smoke_test.yaml`
- `examples/marft/configs/gsm8k_proposer_verifier.yaml`
- `examples/marft/README.md`

**Changes:**

- Added `dataset_path` field pointing to local dataset directory
- Added documentation section on using local datasets

## Setup Instructions

### 1. Verify Dataset Structure

Your local dataset should have this structure:

```
/path/to/gsm8k/
├── main/
│   ├── train.parquet
│   └── test.parquet
```

Check your dataset:

```bash
ls -la /inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/data/gsm8k/main/
```

Expected output:

```
train.parquet
test.parquet
```

### 2. Update Training Config

In your config file (e.g., `smoke_test.yaml`):

```yaml
train_dataset:
  batch_size: 2
  shuffle: true
  pin_memory: false
  num_workers: 0
  path: areal.dataset.marft_gsm8k.get_marft_gsm8k_dataset
  type: rl
  max_length: 256
  dataset_path: /inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/data/gsm8k  # LOCAL PATH

valid_dataset:
  batch_size: 2
  pin_memory: true
  num_workers: 0
  path: areal.dataset.marft_gsm8k.get_marft_gsm8k_dataset
  type: rl
  max_length: 256
  dataset_path: /inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/data/gsm8k  # LOCAL PATH
```

### 3. Run Training

```bash
python -m areal.launcher.local examples/marft/gsm8k_proposer_verifier.py \
  --config examples/marft/configs/smoke_test.yaml
```

The training script will:

1. Detect that `dataset_path` points to a local directory
1. Load parquet files from `dataset_path/main/` directory
1. Skip Hugging Face download entirely

## Backward Compatibility

These changes are fully backward compatible:

**Without internet (local dataset):**

```yaml
train_dataset:
  path: areal.dataset.marft_gsm8k.get_marft_gsm8k_dataset
  dataset_path: /local/path/gsm8k  # Uses local files
```

**With internet (HF download):**

```yaml
train_dataset:
  path: areal.dataset.marft_gsm8k.get_marft_gsm8k_dataset
  dataset_path: openai/gsm8k  # Downloads from HF
```

**Legacy behavior (still works):**

```yaml
train_dataset:
  path: openai/gsm8k  # Old style, downloads from HF
  type: rl
```

## Troubleshooting

### Issue: "Connection failed" or "Failed to connect to huggingface.co"

**Solution:** Make sure `dataset_path` points to your local directory:

```yaml
dataset_path: /inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/data/gsm8k
```

### Issue: "No parquet files found"

**Cause:** Local directory structure is incorrect.

**Solution:** Check that parquet files exist:

```bash
find /path/to/gsm8k -name "*.parquet"
```

Expected:

```
/path/to/gsm8k/main/train.parquet
/path/to/gsm8k/main/test.parquet
```

### Issue: "Dataset is empty" or "0 samples loaded"

**Cause:** Wrong split name or missing files.

**Solution:** Verify split name matches file name:

- `split="train"` → loads `train.parquet` or `train-00000-of-00001.parquet`
- `split="test"` → loads `test.parquet` or `test-00000-of-00001.parquet`

## Summary

✅ **Changes Made:**

- Added local directory detection to dataset loaders
- Added `dataset_path` config field for MARFT datasets
- Updated example configs to use local dataset path
- Documented usage in README

✅ **Backward Compatible:**

- Old configs still work
- Automatic fallback to HF download if path is not local

✅ **Ready for Offline Training:**

- No internet required
- All datasets loaded from local parquet files
