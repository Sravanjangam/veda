#!/usr/bin/env python
"""Create and run VEDA training on Kaggle."""
import json
import subprocess
import tempfile
from pathlib import Path


def create_kaggle_notebook():
    """Create a Kaggle notebook kernel for VEDA training."""
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# VEDA Training - Parallel System-One Decision Model\n",
                           "ModernBERT-base + parallel head + LoRA + Flash Attention 2"]
            },
            {
                "cell_type": "code",
                "metadata": {"accelerator": "GPU"},
                "source": ["!pip install -q transformers datasets accelerate safetensors peft\n",
                           "!git clone --depth 1 https://github.com/Sravanjangam/veda.git\n",
                           "print('Setup complete')"],
                "outputs": [],
                "execution_count": None
            },
            {
                "cell_type": "code",
                "metadata": {"accelerator": "GPU"},
                "source": ["import sys\n",
                           "sys.path.insert(0, 'veda')\n",
                           "\n",
                           "from veda.train_kaggle import main\n",
                           "main()"],
                "outputs": [],
                "execution_count": None
            }
        ],
        "metadata": {
            "kaggle": {
                "accelerator": "GPU",
                "dataSources": [{"sourceId": "sravan830/veda-mixture", "sourceType": "dataset"}],
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    return notebook


if __name__ == "__main__":
    notebook = create_kaggle_notebook()
    output = Path("/Users/user/veda/kaggle/veda-training.ipynb")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"Created notebook: {output}")
    print(f"Upload to Kaggle: https://www.kaggle.com/code/create-new")
