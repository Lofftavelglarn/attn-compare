"""Adapter for the NVlabs GDN-2 mixer in the recurrent baseline grid."""

from dataclasses import dataclass

from torch import nn

from core.config import ModelConfig
from core.model import Transformer, make_norm


@dataclass
class Config(ModelConfig):
    name: str = "gdn2_official"
    norm: str = "rms"
    n_head: int = 2
    head_dim: int = 128
    expand_v: float = 1.0
    d_conv: int = 4

    def __post_init__(self):
        if self.n_head <= 0 or self.head_dim <= 0 or self.d_conv <= 0:
            raise ValueError(
                "GDN2 head dimensions and convolution width must be positive"
            )
        if self.expand_v <= 0 or not float(self.head_dim * self.expand_v).is_integer():
            raise ValueError("GDN2 value dimension must be a positive integer")


class _LayerCache(list):
    """State protocol expected by the pinned upstream layer."""

    def update(self, *, layer_idx, recurrent_state, conv_state, offset):
        state = {"recurrent_state": recurrent_state, "conv_state": conv_state}
        if layer_idx == len(self):
            self.append(state)
        else:
            self[layer_idx] = state
        return state


class GDN2Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        try:
            from gdn2_upstream.gdn2 import GatedDeltaNet2
        except ImportError as error:
            raise ImportError(
                "gdn2_official requires the pinned NVlabs mixer and its FLA dependencies"
            ) from error
        self.norm = make_norm(config)
        self.mixer = GatedDeltaNet2(
            hidden_size=config.n_embd,
            head_dim=config.head_dim,
            num_heads=config.n_head,
            expand_v=config.expand_v,
            conv_size=config.d_conv,
            layer_idx=layer_idx,
        )

    def forward(self, x, cache=None):
        mixed, _, _ = self.mixer(
            self.norm(x), past_key_values=cache, use_cache=cache is not None
        )
        return x + mixed


class Model(Transformer):
    def __init__(self, config):
        super().__init__(
            config,
            use_pos_embedding=False,
            positional_encoding="nope",
            positional_markers=(),
            residual_init_scaling=False,
            block_builder=GDN2Block,
        )

    def _init_weights(self, module):
        # The official mixer has already applied its Xavier initialization.
        if not getattr(module, "_is_hf_initialized", False):
            super()._init_weights(module)

    def decode_with_cache(self, tokens, cache):
        x = self.transformer.drop(self.transformer.wte(tokens))
        for block in self.transformer.h:
            x = block(x, cache)
        return self.lm_head(self.transformer.ln_f(x[:, -1:, :]))

    def prefill_with_cache(self, tokens):
        cache = _LayerCache()
        return self.decode_with_cache(tokens, cache), cache
