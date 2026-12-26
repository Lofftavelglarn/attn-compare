import gc
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from .attention import ATT, build, mask, mix, torch

from models import get_model

ROOT = Path("results/speed")
from .device import require_device

DEVICE = require_device()
ALL = [
    "lstm",
    "gru",
    "lstm_reference",
    "gru_reference",
    "mamba2",
    "mamba3",
    "gdn_official",
    "gdn2_official",
    "kda_official",
    "xlstm_slstm",
]
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
torch.set_num_threads(2)


def guard():
    if Path("results/STOP").exists():
        raise SystemExit(75)

    def smi(fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                DEVICE,
                "--query-" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()

    if any(v != str(os.getpid()) for v in smi("compute-apps=pid").splitlines()):
        raise SystemExit("GPU shared")
    return smi(
        "gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used"
    )


def construct(name, w, h, d, t, v):
    torch.manual_seed(42)
    if name in ATT:
        return build(name, w, h, d, t, v)
    C, make = get_model(name)
    opts = dict(name=name, n_embd=w, n_layer=d, vocab_size=v, block_size=t, dropout=0.0)
    if name.startswith("mamba"):
        opts.update(ssm_kernel="fused", headdim=h)
    if name.endswith("official"):
        opts.update(head_dim=h, n_head=2 * w // h)
    if name.endswith("reference"):
        opts.update(tie_weights=False, bias=True, emb_std=1.0, gate_bias=1.0)
    return make(C(**opts)).cuda()


def timer(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    y = fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6, y


def measure(row, key, fn, n=10):
    for _ in range(5):
        v = fn()
    assert v.isfinite().all(), key
    del v
    row[key + "_base"] = torch.cuda.memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(n):
        ms, v = timer(fn)
        samples.append(ms)
        if not v.isfinite().all():
            raise ValueError(key)
        del v
    row[key + "_peak"] = torch.cuda.max_memory_allocated() / 2**20
    row[key + "_ms"] = float(np.median(samples))
    row[key + "_samples"] = samples


def train(row, m, x, y, n):
    m.train()
    params = list(m.parameters())
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in params if p.ndim >= 2], weight_decay=0.1),
            dict(params=[p for p in params if p.ndim < 2], weight_decay=0.0),
        ],
        lr=5e-4,
        betas=(0.9, 0.95),
        fused=True,
    )

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = m(x, y, return_logits=False)[1]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        return loss.detach() + norm

    measure(row, "train", step, n)
    assert torch.stack([p.isfinite().all() for p in params]).all()
    opt.zero_grad(set_to_none=True)


def pilot(row):
    name, w, h, b, t = (
        row["model"],
        row["width"],
        row["head"],
        row["batch"],
        row["length"],
    )
    m = construct(name, w, h, 2, row.get("capacity", t), 8192).eval()
    x = torch.randint(8192, (b, t), generator=torch.Generator().manual_seed(721)).cuda()
    y = torch.full_like(x, -1)
    y[:, ::8] = x[:, 1::8]
    row["params"] = sum(p.numel() for p in m.parameters())
    if name in ATT[1:]:
        row["mask_ms"], _ = timer(lambda: mask(name, t))
    with (
        torch.inference_mode(),
        torch.autocast("cuda", torch.bfloat16, cache_enabled=False),
    ):
        measure(row, "forward", lambda: m(x)[0])
        z = m.transformer.wte(x)
        block = m.transformer.h[0]
        if name in ATT:
            q, k, v = [
                u.view(b, t, w // h, h).transpose(1, 2)
                for u in block.attn.c_attn(z).chunk(3, -1)
            ]
            measure(row, "kernel", lambda: mix(name, q, k, v))
            del q, k, v
            fn = lambda: block.attn(z)
        elif name.startswith("mamba"):
            fn = lambda: block.mixer(z)
        else:
            fn = lambda: block.mixer(z)[0]
        measure(row, "mixer", fn)
        measure(row, "block", lambda: block(z))
        z = fn = None
    train(row, m, x, y, 10)


def queue(tag, jobs, fn):
    ROOT.mkdir(parents=True, exist_ok=True)
    dst = ROOT / (tag + ".jsonl")
    done = (
        {v["key"] for v in map(json.loads, dst.open()) if not v.get("error")}
        if dst.exists()
        else set()
    )
    for spec in jobs:
        key = json.dumps(spec, sort_keys=True)
        if key in done:
            continue
        mask.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        row = dict(spec, key=key, device=DEVICE, start=time.time(), before=guard())
        try:
            fn(row)
            row["after"] = guard()
        except Exception as e:
            traceback.print_exc()
            row["error"] = repr(e)[:800]
        with dst.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(spec, row.get("error", row.get("train_ms")), flush=True)
        if row.get("error") and "out of memory" not in row["error"].lower():
            raise SystemExit(1)


def jobs(b):
    for r in range(3):
        lengths = [512, 4096, 8192, 12288, 16384, 32768]
        random.Random(42 + r).shuffle(lengths)
        for t in lengths:
            order = list(ATT) + ["gdn_official", "mamba2"]
            random.Random(721 + r + t).shuffle(order)
            for name in order:
                yield dict(model=name, width=512, head=64, batch=b, length=t, rep=r)
        for t in (512, 8192):
            yield dict(
                model="flash",
                width=512,
                head=64,
                batch=b,
                length=t,
                rep=r,
                capacity=131201,
            )


if __name__ == "__main__":
    b = int(sys.argv[1])
    if b not in (1, 4):
        raise SystemExit("Batch must be 1 or 4")
    queue("pilot" + str(b), jobs(b), pilot)
