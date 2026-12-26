"""Shared block and cache handling for the FLA delta mixers."""

from dataclasses import dataclass

from torch import nn

from core.config import ModelConfig
from core.model import Transformer, make_norm


@dataclass
class DeltaConfig(ModelConfig):
    norm: str = "rms"
    n_head: int = 2
    head_dim: int = 128
    d_conv: int = 4

    def __post_init__(self):
        if min(self.n_head, self.head_dim, self.d_conv) <= 0:
            raise ValueError(
                "Delta attention head counts, dimensions and convolution width must be positive"
            )

    def mixer_options(self, layer_idx):
        return dict(
            hidden_size=self.n_embd,
            head_dim=self.head_dim,
            num_heads=self.n_head,
            expand_v=1.0,
            conv_size=self.d_conv,
            layer_idx=layer_idx,
            mode="chunk",
            allow_neg_eigval=False,
            use_short_conv=True,
            conv_bias=False,
        )


class DeltaAttentionBlock(nn.Module):
    def __init__(self, config, layer_idx, build_mixer):
        super().__init__()
        self.norm = make_norm(config)
        self.mixer = build_mixer(config, layer_idx)

    def forward(self, x, cache=None):
        mixed, _, _ = self.mixer(
            self.norm(x), past_key_values=cache, use_cache=cache is not None
        )
        return x + mixed


class DeltaModel(Transformer):
    def __init__(self, config, build_mixer):
        super().__init__(
            config,
            use_pos_embedding=False,
            positional_encoding="nope",
            positional_markers=(),
            residual_init_scaling=False,
            block_builder=lambda cfg, i: DeltaAttentionBlock(cfg, i, build_mixer),
        )

    def decode_with_cache(self, tokens, cache):
        x = self.transformer.drop(self.transformer.wte(tokens))
        for block in self.transformer.h:
            x = block(x, cache)
        return self.lm_head(self.transformer.ln_f(x[:, -1:, :]))

    def prefill_with_cache(self, tokens):
        from fla.models.utils import Cache

        cache = Cache()
        return self.decode_with_cache(tokens, cache), cache
