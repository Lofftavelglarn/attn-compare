"""Diagnostic cache path. Generate slstm_carry using scripts/prepare_deps.py."""

import torch
from slstm_carry import forward_sequence
from types import MethodType


def cached(self, gates, state=None):
    assert not self.training
    b, t, w = gates.shape
    h = self.config.num_heads
    d = self.head_dim
    assert w == 4 * h * d
    initial = gates.new_zeros(4, b, h, d) if state is None else state.view(4, b, h, d)
    r = self._recurrent_kernel.reshape(h, 4, d, d).transpose(0, 1).bfloat16()
    bias = self._bias.reshape(4, h, d).float()
    all_states, last = forward_sequence(
        initial, gates.reshape(b, t, 4, h, d).bfloat16(), r, bias
    )
    assert last.dtype == torch.float32
    return all_states[:, 0].permute(1, 2, 0, 3).bfloat16(), last.flatten(2)


def install(model):
    for block in model.transformer.h:
        cell = block.xlstm.slstm_cell.cell
        cell.forward = MethodType(cached, cell)
