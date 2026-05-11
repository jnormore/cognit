"""Training utilities for cognit.

- ``Trainer``: standard pretraining loop (full-parameter LM training).
- ``OnlineFineTuner`` + ``LoRAAdapter``: online learning via low-rank
  adapters layered on top of a pretrained Cognit. Used for across-session
  adaptation (the third timescale of cognit's learning hierarchy).
"""
from cognit.training.lora import LoRAAdapter, LoRAConfig, LoRALinear
from cognit.training.online import FineTuneConfig, OnlineFineTuner
from cognit.training.trainer import TrainConfig, Trainer

__all__ = [
    "FineTuneConfig",
    "LoRAAdapter",
    "LoRAConfig",
    "LoRALinear",
    "OnlineFineTuner",
    "TrainConfig",
    "Trainer",
]
