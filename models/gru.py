"""Stacked causal GRU with the original gru.* checkpoint keys."""

from torch import nn

from models.lstm import RecurrentModel


class GRUModel(RecurrentModel):
    recurrent_type = nn.GRU
    recurrent_name = "gru"
    n_gates = 3
