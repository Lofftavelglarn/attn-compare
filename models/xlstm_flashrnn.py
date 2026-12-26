"""Use the published xLSTM sLSTM block with FlashRNN for its recurrence."""

from dataclasses import dataclass

import torch
from torch import nn

from core.config import ModelConfig
from core.model import Transformer


@dataclass
class Config(ModelConfig):
    name: str = "xlstm_slstm"
    n_head: int = 4
    d_conv: int = 4

    def __post_init__(self):
        if self.n_head < 1 or self.n_embd % self.n_head:
            raise ValueError("sLSTM head count must be positive and divide n_embd")
        head_dim = self.n_embd // self.n_head
        if head_dim < 2 or head_dim & (head_dim - 1):
            raise ValueError(
                "FlashRNN head dimension must be a power of two greater than one"
            )
        if self.d_conv < 1:
            raise ValueError("sLSTM convolution width must be positive")


class FlashRNNCell(nn.Module):
    def __init__(self, cell, flashrnn):
        super().__init__()
        self.cell = cell
        self.flashrnn = flashrnn
        self.n_head = cell.config.num_heads
        self.head_dim = cell.head_dim

    def reset_parameters(self):
        self.cell.reset_parameters()

    def forward(self, gates, state=None):
        if not gates.is_cuda:
            raise RuntimeError("xlstm_slstm uses the CUDA FlashRNN Triton kernel")
        batch, length, _ = gates.shape
        gates = gates.reshape(batch, length, 4, self.n_head, self.head_dim)
        # xLSTM stores R as [head, gate * out, in] and flattens [gate, head, dim] bias.
        recurrent = self.cell._recurrent_kernel.reshape(
            self.n_head, 4, self.head_dim, self.head_dim
        ).transpose(0, 1)
        bias = self.cell._bias.reshape(4, self.n_head, self.head_dim)
        if state is not None:
            state = state.reshape(4, batch, 1, self.n_head, self.head_dim).to(
                gates.dtype
            )
        # Keep the recurrent bias in FP32, as in the author's mixed-precision sLSTM.
        with torch.autocast("cuda", enabled=False):
            states, last = self.flashrnn(
                gates,
                recurrent.to(gates.dtype),
                bias,
                states=state,
                function="slstm",
                backend="triton_fused",
                dtype=str(gates.dtype).removeprefix("torch."),
            )
        return states[0].transpose(1, 2), last[:, :, 0].flatten(2)


class Model(Transformer):
    def __init__(self, config):
        try:
            from flashrnn import flashrnn
            from xlstm import sLSTMBlock, sLSTMBlockConfig, sLSTMLayerConfig
        except ModuleNotFoundError as exc:
            raise ImportError(
                "Install requirements-xlstm.txt to use xlstm_slstm"
            ) from exc

        def make_block(config, layer_idx):
            # Use the upstream block and its initialization, replacing only the recurrent scan.
            block = sLSTMBlock(
                sLSTMBlockConfig(
                    slstm=sLSTMLayerConfig(
                        embedding_dim=config.n_embd,
                        num_heads=config.n_head,
                        conv1d_kernel_size=config.d_conv,
                        dropout=config.dropout,
                        backend="vanilla",
                    ),
                    _num_blocks=config.n_layer,
                    _block_idx=layer_idx,
                )
            )
            block.xlstm.slstm_cell = FlashRNNCell(block.xlstm.slstm_cell, flashrnn)
            return block

        super().__init__(
            config,
            use_pos_embedding=False,
            positional_encoding="nope",
            positional_markers=(),
            residual_init_scaling=False,
            block_builder=make_block,
        )
        # The shared scaffold initializes all Linear weights. Restore the authors' block init.
        for block in self.transformer.h:
            block.reset_parameters()

    @torch.no_grad()
    def prefill_with_cache(self, tokens):
        """Start a new sequence with an FP32 vanilla sLSTM state per layer."""
        cache = [None] * len(self.transformer.h)
        return self.decode_with_cache(tokens, cache), cache

    @torch.no_grad()
    def decode_with_cache(self, tokens, cache):
        """Consume one or more tokens, updating the inference cache in place.

        FlashRNN rounds its returned state to the activation dtype. Use the
        original cell from the same block for both prefill and continuation.
        """
        if self.training:
            raise RuntimeError("Cached sLSTM inference requires eval()")
        tr = self.transformer
        if len(cache) != len(tr.h) or tokens.ndim != 2 or not tokens.size(1):
            raise ValueError(
                "Expected a non-empty sequence and one cache entry per layer"
            )
        x = tr.drop(tr.wte(tokens))
        for index, block in enumerate(tr.h):
            layer = block.xlstm
            z = block.xlstm_norm(x)
            history, state = cache[index] if cache[index] is not None else (None, None)
            # Match the upstream full convolution, including autocast rounding.
            source = z if history is None else torch.cat((history, z), dim=1)
            pad = layer.conv1d.pad
            conv = layer.conv1d.conv(source.transpose(1, 2))
            conv = conv[:, :, source.size(1) - z.size(1) : source.size(1)]
            conv = layer.conv_act_fn(conv.transpose(1, 2))
            # The upstream layer feeds fgate into slot 0 and igate into slot 1.
            gates = torch.cat(
                (layer.fgate(conv), layer.igate(conv), layer.zgate(z), layer.ogate(z)),
                dim=-1,
            )
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                y, state = layer.slstm_cell.cell(gates.float(), state=state)
            # A slice of a long prompt must not retain its entire backing storage.
            cache[index] = (source[:, -pad:].clone() if pad else None, state.clone())
            y = layer.group_norm(layer.dropout(y.to(gates.dtype)))
            x = x + y.transpose(1, 2).reshape_as(x)
            if block.ffn is not None:
                x = x + block.ffn(block.ffn_norm(x))
        return self.lm_head(tr.ln_f(x[:, -1:]))
