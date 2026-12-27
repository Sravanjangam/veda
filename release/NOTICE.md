# VEDA checkpoint attribution

The VEDA checkpoints include a fine-tuned [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) encoder by Answer.AI and LightOn. The base model is distributed under the [Apache License, Version 2.0](Apache-2.0.txt). The VEDA training process updated the encoder and added decision, temperature and abstention heads. The original VEDA implementation is distributed under the [MIT License](../LICENSE).

The [checkpoint example](../examples/predict.py) downloads the upstream configuration and tokenizer at revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`. It reads the encoder and decision weights from the selected checkpoint.
