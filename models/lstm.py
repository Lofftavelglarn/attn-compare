"""Stacked causal LSTM and GRU language models."""

import torch
import torch.nn as nn
from torch.nn import functional as F

from core.config import ModelConfig
from optimizers import get_optimizer


class RecurrentModel(nn.Module):
    """Token embedding -> stacked recurrent layers -> vocabulary logits."""

    supports_loss_only = True

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.vocab_size is None:
            raise ValueError("vocab_size must be filled from the task")
        if config.n_layer < 1 or config.n_embd < 1:
            raise ValueError("n_layer and n_embd must be positive")

        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        recurrent = self.recurrent_type(
            input_size=config.n_embd,
            hidden_size=config.n_embd,
            num_layers=config.n_layer,
            batch_first=True,
            dropout=config.dropout if config.n_layer > 1 else 0.0,
            bias=config.bias,
        )
        self.add_module(self.recurrent_name, recurrent)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self._init_weights()

    @property
    def recurrent(self):
        return getattr(self, self.recurrent_name)

    def _init_weights(self):
        self.lm_head.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self._init_recurrent_weights(
            gate_bias=1.0 if self.recurrent_name == "lstm" else None
        )

    def _init_recurrent_weights(self, gate_bias):
        for name, parameter in self.recurrent.named_parameters():
            if "weight_ih" in name:
                for gate in parameter.chunk(self.n_gates, dim=0):
                    nn.init.xavier_uniform_(gate)
            elif "weight_hh" in name:
                for gate in parameter.chunk(self.n_gates, dim=0):
                    nn.init.orthogonal_(gate)
            else:
                nn.init.zeros_(parameter)
                if gate_bias is not None and "bias_ih" in name:
                    hidden = self.config.n_embd
                    with torch.no_grad():
                        parameter[hidden : 2 * hidden].fill_(gate_bias)

    def forward(self, idx, targets=None, return_logits=True):
        _, length = idx.shape
        if length > self.config.block_size:
            raise ValueError(
                f"Cannot forward sequence of length {length}, block size is only "
                f"{self.config.block_size}"
            )
        x = self.dropout(self.embedding(idx))
        x, _ = self.recurrent(x)
        x = self.dropout(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None
        if self.supports_loss_only and not return_logits:
            mask = targets != -1
            return None, F.cross_entropy(self.lm_head(x[mask]), targets[mask])
        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
        )
        return logits, loss

    def param_report(self):
        return {
            "positional_encoding": "recurrent",
            "positional_parameters": {"trainable": 0, "frozen": 0, "total": 0},
        }

    def get_num_params(self, non_embedding=True):
        return sum(parameter.numel() for parameter in self.parameters())

    def crop_block_size(self, block_size):
        if block_size > self.config.block_size:
            raise ValueError("crop_block_size cannot increase block_size")
        self.config.block_size = block_size

    def configure_optimizers(self, optimizer, device_type):
        params = [
            parameter for parameter in self.parameters() if parameter.requires_grad
        ]
        if optimizer.decay == "all":
            groups = [{"params": params, "weight_decay": optimizer.weight_decay}]
        elif optimizer.decay == "matrices":
            groups = [
                {
                    "params": [
                        parameter for parameter in params if parameter.dim() >= 2
                    ],
                    "weight_decay": optimizer.weight_decay,
                },
                {
                    "params": [
                        parameter for parameter in params if parameter.dim() < 2
                    ],
                    "weight_decay": 0.0,
                },
            ]
        else:
            raise ValueError(
                f"optimizer.decay must be 'matrices' or 'all', got {optimizer.decay!r}"
            )
        return get_optimizer(optimizer.name)(groups, optimizer, device_type)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


class LSTMModel(RecurrentModel):
    recurrent_type = nn.LSTM
    recurrent_name = "lstm"
    n_gates = 4


def build_model(config: ModelConfig):
    return LSTMModel(config)
