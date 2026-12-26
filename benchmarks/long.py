import random

import numpy as np
import torch
from .attention import ATT, cached, landmarks
from .bench import construct, queue, timer
from .grid import consume, size

from models.mamba2 import mamba_chunk_scan_combined


def mamba_prefill(m, ids):
    tr = m.transformer
    z = tr.wte(ids)
    cache = []
    for block in tr.h:
        a = block.mixer
        z0, x0, gate, raw, dt = a._split_projection(a.in_proj(block.norm(z)))
        conv = raw[:, -a.d_conv :].transpose(1, 2).float().contiguous()
        x, b, c = a._causal_conv(raw).split(
            (a.d_ssm, a.ngroups * a.d_state, a.ngroups * a.d_state), -1
        )
        y, state = mamba_chunk_scan_combined(
            x.reshape(*ids.shape, a.nheads, a.headdim),
            dt,
            -a.A_log.float().exp(),
            b.reshape(*ids.shape, a.ngroups, a.d_state),
            c.reshape(*ids.shape, a.ngroups, a.d_state),
            chunk_size=a.chunk_size,
            dt_bias=a.dt_bias,
            dt_softplus=True,
            dt_limit=a.dt_limit,
            initial_states=a._initial_state(len(ids), x.dtype, x.device),
            return_final_states=True,
        )
        cache.append((conv, state.float().clone()))
        z = z + a._finish(z0, x0, gate, x.reshape_as(y), y)
    return m.lm_head(tr.ln_f(z[:, -1:])), cache


@torch.inference_mode()
def trial(r):
    name, b, t = r["model"], r["batch"], r["length"]
    m = construct(
        name, 128, 64 if name != "gdn_official" else 128, 2, t + 128, 8192
    ).eval()
    ids = torch.randint(
        8192, (b, t + 128), generator=torch.Generator().manual_seed(721)
    ).cuda()
    x = ids[:, :t].contiguous()

    def prepare():
        if name == "mamba2":
            z, c = mamba_prefill(m, x)
        elif name in ATT:
            z, c = cached(m, x)
        else:
            z, c = m.prefill_with_cache(x)
        return z.argmax(-1), c

    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        tok, c = prepare()
        for i in range(128):
            z, c = consume(m, name, ids[:, t + i : t + i + 1], c, t + i)
        ref = m(ids)[0].float()
        r["cache_l2"] = float((ref - z.float()).norm() / ref.norm())
        r["diagnostic"] = not r["cache_l2"] < 0.05
        assert torch.isfinite(z).all()
        del c, z, ref
        prepare()
        times = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            ms, (tok, c) = timer(prepare)
            times.append(ms)
            del c
        r.update(
            ttft_ms=float(np.median(times)),
            ttft_samples=times,
            prefill_peak=torch.cuda.max_memory_allocated() / 2**20,
        )
        tok, c = prepare()
        r["reserved_bytes"] = size(c) // b
        r["state_bytes"] = (
            size(c) // b
            if name not in ATT
            else 1024
            * (
                t
                if name == "flash"
                else 256 + (landmarks(t - 256) if name == "sparse" else 0)
            )
        )
        times = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(128):

            def step():
                z, new = consume(m, name, tok, c, t + i)
                return z.argmax(-1), new

            ms, (tok, c) = timer(step)
            times.append(ms)
        r.update(
            decode_ms=float(np.median(times)),
            decode_p95=float(np.percentile(times, 95)),
            decode_samples=times,
            tokens_s=1000 * b / np.mean(times),
            decode_peak=torch.cuda.max_memory_allocated() / 2**20,
        )


def jobs():
    for rep in range(3):
        for t in (512, 8192, 32768, 65536):
            for b in (1, 8):
                order = ["flash", "window", "sparse", "mamba2", "gdn_official"]
                random.Random(72 + rep + b + t).shuffle(order)
                for name in order:
                    yield dict(model=name, batch=b, length=t, rep=rep)


if __name__ == "__main__":
    queue("long", jobs(), trial)
