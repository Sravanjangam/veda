# VEDA Training on Kaggle

## Setup
1. Go to https://www.kaggle.com/datasets/sravan830/veda-mixture
2. Click "New Notebook" (top right)
3. Enable GPU: Settings → Accelerator → GPU T4 x2

## Run Training
In the notebook cell, paste:

```python
!pip install -q transformers datasets accelerate safetensors peft
!git clone --depth 1 https://github.com/Sravanjangam/veda.git
!python veda/veda/train_kaggle.py --data /kaggle/input/veda-mixture --out /kaggle/working/veda-out --epochs 4 --lora-rank 8
```

## Options
- `--epochs 4`: Number of training epochs
- `--lr 2e-5`: Learning rate
- `--bs 16`: Batch size
- `--grad-accum 2`: Gradient accumulation steps
- `--lora-rank 8`: LoRA rank (0=full train, 8/16/32=LoRA)
- `--backbone answerdotai/ModernBERT-base`: Encoder model

## Output
Checkpoints saved to `/kaggle/working/veda-out/`

## Architecture
- ModernBERT-base (149M params)
- Flash Attention 2 for 10-20% speedup
- Padding-free training
- LoRA for parameter-efficient fine-tuning
- Learned calibration (temperature + abstain heads)
- Shared state encoding (O(S+slots) vs O(Q×S))
