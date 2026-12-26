"""Full SDPA and compiled FlexAttention controls for prefill and cached decode."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from core.model import Transformer
from models.attention_design import Config, DesignedAttention

ATT = ("flash", "fullflex", "window", "sparse")
torch._dynamo.config.recompile_limit = 64
flex = torch.compile(flex_attention, dynamic=True, fullgraph=True)


def visible(mode, i, j):
    local = i - j < 256
    if mode == "sparse":
        local = local | (j % 2048 < 128)
    return (i >= j) & (local if mode in ("window", "sparse") else True)


@lru_cache(maxsize=1)
def mask(mode, t):
    if t % 128:
        raise ValueError("Flex prefill length must be a multiple of 128")
    blocks = torch.arange(t // 128, device="cuda")
    d = blocks[:, None] - blocks[None, :]
    complete = d > 0 if mode == "fullflex" else d == 1
    if mode == "sparse":
        complete |= (d > 0) & (blocks[None, :] % 16 == 0)
    partial = (d == 0) | ((d == 2) & ~complete)

    def encode(m):
        return (
            m.sum(-1, dtype=torch.int32)[None, None].contiguous(),
            m.int().argsort(-1, descending=True).int()[None, None].contiguous(),
        )

    def predicate(b, h, i, j):
        return visible(mode, i, j)

    return BlockMask.from_kv_blocks(
        *encode(partial),
        *encode(complete),
        BLOCK_SIZE=128,
        mask_mod=predicate,
        seq_lengths=(t, t),
    )


def mix(mode, q, k, v):
    if mode == "flash":
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return flex(q, k, v, block_mask=mask(mode, q.size(2)))


class Layer(DesignedAttention):
    def _mix_values(self, q, k, v, t, device):
        return mix(self.mode, q, k, v)


def build(mode, w, h, layers, capacity, vocab=8192):
    cfg = Config(
        name="attention_design",
        n_embd=w,
        n_head=w // h,
        n_layer=layers,
        vocab_size=vocab,
        block_size=capacity,
        dropout=0.0,
    )
    model = Transformer(cfg, attention=Layer)
    for block in model.transformer.h:
        block.attn.mode = mode
    return model.cuda()


def landmarks(n):
    return n // 2048 * 128 + min(n % 2048, 128)


def cached(model, ids, cache=None, pos=0, extra=128):
    tr = model.transformer
    b, t = ids.shape
    x = tr.wte(ids) + tr.wpe.weight[pos : pos + t]
    first = cache is None
    if first:
        cache = []
    else:
        assert t == 1
    for i, block in enumerate(tr.h):
        a = block.attn
        compact = a.mode in ("window", "sparse")
        sparse = a.mode == "sparse"
        q, k, v = [
            u.view(b, t, a.n_head, a.head_dim).transpose(1, 2)
            for u in a.c_attn(block.ln_1(x)).chunk(3, -1)
        ]
        if first:
            y = mix(a.mode, q, k, v)
            cap = t + extra
            if compact:
                cap = 256 + (landmarks(max(0, cap - 256)) if sparse else 0)
            pair = tuple(u.new_empty((b, a.n_head, cap, a.head_dim)) for u in (k, v))
            for buf, u in zip(pair, (k, v)):
                if compact:
                    start = max(0, t - 256)
                    buf[:, :, : min(t, 256)] = u[:, :, start:].roll(start % 256, 2)
                    if sparse:
                        idx = torch.arange(start, device=x.device)
                        buf[:, :, 256 : 256 + landmarks(start)] = u.index_select(
                            2, idx[idx % 2048 < 128]
                        )
                else:
                    buf[:, :, :t] = u
            cache.append(pair)
        else:
            slot = pos % 256 if compact else pos
            old = pos - 256
            for buf, u in zip(cache[i], (k, v)):
                if sparse and old >= 0 and old % 2048 < 128:
                    buf[:, :, 256 + landmarks(old)] = buf[:, :, slot]
                buf[:, :, slot] = u[:, :, 0]
            count = min(256, pos + 1) if compact else pos + 1
            if sparse:
                count += landmarks(max(0, old + 1))
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                y = F.scaled_dot_product_attention(
                    q, *(u[:, :, :count] for u in cache[i])
                )
        x = x + a.c_proj(y.transpose(1, 2).reshape(b, t, -1))
        x = x + block.mlp(block.ln_2(x))
    return model.lm_head(tr.ln_f(x[:, -1:])), cache
