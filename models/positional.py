"""Rotary position control used for KV128."""

from dataclasses import dataclass

import torch

from core.config import ModelConfig
from core.model import CausalAttention, Transformer


@dataclass
class Config(ModelConfig):
    name: str = "positional"
    pos_encoding: str = "rope"
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.pos_encoding != "rope" or self.n_embd % (2 * self.n_head):
            raise ValueError("RoPE requires an even head dimension")


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_cache(seq_len, head_dim, theta, device, dtype):
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class RotaryAttention(CausalAttention):
    def __init__(self, config, layer_idx=0):
        super().__init__(config, layer_idx)
        self.rope_theta = config.rope_theta

    def transform_qk(self, q, k):
        cos, sin = rope_cache(
            q.size(-2), self.head_dim, self.rope_theta, q.device, q.dtype
        )
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def build_model(config):
    return Transformer(
        config,
        attention=RotaryAttention,
        use_pos_embedding=False,
        positional_encoding="rope",
        positional_markers=(),
    )
