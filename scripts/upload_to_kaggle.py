#!/usr/bin/env python
"""Upload VEDA mixture to Kaggle as a dataset."""
import json
import os
import subprocess
import tempfile
from pathlib import Path


def create_kaggle_dataset(mixture_dir: Path, dataset_name: str = "veda-mixture"):
    """Create a Kaggle dataset from the mixture directory."""
    # Create a temporary directory with the dataset
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Copy mixture files
        import shutil
        shutil.copy(mixture_dir / "train.jsonl", tmpdir / "train.jsonl")
        shutil.copy(mixture_dir / "cal.jsonl", tmpdir / "cal.jsonl")
        
        # Create dataset-metadata.json
        meta = {
            "title": "VEDA Mixture",
            "id": f"sravan001/{dataset_name}",
            "licenses": [{"name": "MIT"}]
        }
        (tmpdir / "dataset-metadata.json").write_text(json.dumps(meta))
        
        # Create dataset
        result = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(tmpdir)],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return result.returncode == 0


if __name__ == "__main__":
    mixture_dir = Path("/Users/user/datasets-for-veda/mixture")
    success = create_kaggle_dataset(mixture_dir)
    print(f"Upload {'succeeded' if success else 'failed'}")
