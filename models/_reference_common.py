"""Recurrent baselines with configurable embedding and gate initialization."""

import math
from dataclasses import dataclass

from torch import nn

from core.config import ModelConfig


@dataclass
class RecurrentReferenceConfig(ModelConfig):
    tie_weights: bool = True
    emb_std: float = 0.02
    gate_bias: float = 1.0

    def __post_init__(self):
        if not isinstance(self.tie_weights, bool):
            raise ValueError("model.tie_weights must be a boolean")
        if not math.isfinite(self.emb_std) or self.emb_std < 0:
            raise ValueError("model.emb_std must be finite and nonnegative")
        if not math.isfinite(self.gate_bias):
            raise ValueError("model.gate_bias must be finite")


class ReferenceInitialization:
    """Use the reference weights and full-logit forward for either recurrent cell."""

    supports_loss_only = False

    def _init_weights(self):
        config = self.config
        nn.init.normal_(self.embedding.weight, mean=0.0, std=config.emb_std)
        if config.tie_weights:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        self._init_recurrent_weights(
            gate_bias=config.gate_bias if config.bias else None
        )
