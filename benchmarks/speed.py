from .design import out, jobs

from . import bench as v
import torch, numpy as np
from .grid import matmuls
from .attention import ATT, mask, mix


def run(r):
    name, w, h, b, t = [r[k] for k in ("model", "width", "head", "batch", "length")]
    m = v.construct(name, w, h, 2, t, 8192).eval()
    x = torch.randint(8192, (b, t), generator=torch.Generator().manual_seed(721)).cuda()
    y = torch.full_like(x, -1)
    y[:, ::8] = x[:, 1::8]
    r.update(params=sum(p.numel() for p in m.parameters()), mac=matmuls(m), layers=2)
    if name in ATT[1:]:
        r["mask_ms"], _ = v.timer(lambda: mask(name, t))
    with (
        torch.inference_mode(),
        torch.autocast("cuda", torch.bfloat16, cache_enabled=False),
    ):
        v.measure(r, "forward", lambda: m(x)[0])
        if name in ("lstm", "gru"):
            z = m.embedding(x)
            v.measure(r, "stack", lambda: m.recurrent(z)[0])
        else:
            z = m.transformer.wte(x)
            block = m.transformer.h[0]
            if name in ATT:
                q, k, a = [
                    u.view(b, t, w // h, h).transpose(1, 2)
                    for u in block.attn.c_attn(z).chunk(3, -1)
                ]
                v.measure(r, "kernel", lambda: mix(name, q, k, a))
                del q, k, a
                fn = lambda: block.attn(z)
            elif name.startswith("mamba"):
                fn = lambda: block.mixer(z)
            else:
                fn = lambda: block.mixer(z)[0]
            v.measure(r, "mixer", fn)
            v.measure(r, "block", lambda: block(z))
            del fn
        z = None
    v.train(r, m, x, y, 30)
    r["train_p95"] = float(np.percentile(r["train_samples"], 95))
    r["tokens_s"] = 1000 * b * t / np.mean(r["train_samples"])
    pairs = (
        (t + 1) / 2
        if name == "flash"
        else sum(
            min(i, 256)
            + (
                0
                if name == "window"
                else 128 * (max(0, i - 256) // 2048) + min(128, max(0, i - 256) % 2048)
            )
            for i in range(1, t + 1)
        )
        / t
        if name in ATT
        else 0
    )
    state = 2 * 4 * w * pairs + 2 * (2 * w) * (
        128 if name.startswith("mamba") else h
    ) * dict(mamba2=5, mamba3=9, gdn_official=7, gdn2_official=7, kda_official=7).get(
        name, 0
    )
    r["estimated_mfu_pct"] = (
        100 * r["tokens_s"] * 3 * (2 * (r["mac"] + 8192 * w / 8) + state) / 312e12
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run one of three independent groups on the visible GPU"
    )
    parser.add_argument("group", type=int, choices=range(3))
    group = parser.parse_args().group
    v.ROOT = out
    v.queue(f"speed{group}", jobs(group), run)
