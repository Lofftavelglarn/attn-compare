import csv
import json
from pathlib import Path

import numpy as np
import torch
from .attention import ATT, cached
from .bench import ALL, construct, measure, queue, timer, train

from evaluate import load_model
from tasks import get_task


def size(cache):
    if torch.is_tensor(cache):
        return cache.numel() * cache.element_size()
    if isinstance(cache, dict):
        cache = cache.values()
    if cache is None or isinstance(cache, (int, float, str)):
        return 0
    return sum(map(size, cache))


def consume(m, name, x, c=None, pos=0):
    if name in ATT:
        return cached(m, x, c, pos, extra=384)
    if hasattr(m, "recurrent"):
        z, c = m.recurrent(m.embedding(x), c)
        return m.lm_head(z[:, -1:]), c
    if hasattr(m, "prefill_with_cache"):
        if c is None:
            return m.prefill_with_cache(x)
        return m.decode_with_cache(x, c), c
    if c is None:
        c = [a.mixer.allocate_inference_cache(len(x)) for a in m.transformer.h]
    for token in x.split(1, 1):
        z = m._step_token(token, c)
    return z, c


def matmuls(m):
    # Number of weighted MACs per token outside embedding lookup and vocabulary projection.
    total = 0
    for module in m.modules():
        if module is m.lm_head:
            continue
        if (
            isinstance(module, (torch.nn.Linear, torch.nn.Conv1d))
            or type(module).__name__ == "LinearHeadwiseExpand"
        ):
            total += module.weight.numel()
        if isinstance(module, (torch.nn.LSTM, torch.nn.GRU)):
            total += sum(p.numel() for p in module.parameters() if p.ndim == 2)
    return total + sum(
        p.numel() for k, p in m.named_parameters() if "_recurrent_kernel_" in k
    )


@torch.inference_mode()
def decode(r, m, x, y):
    name = r["model"]
    m.eval()
    b = x.shape[0]
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        ref = m(x, y)[0]
        ref_mask = y != -1
        r["full_labeled"] = int(ref_mask.sum())
        r["full_correct"] = int(((ref.argmax(-1) == y) & ref_mask).sum())

        def pre():
            z, c = consume(m, name, x[:, :128])
            return z.argmax(-1), c

        tok, c = pre()
        pred = []
        horizon = 512 if r["task"] == "kv_retrieval" else 160
        for pos in range(128, horizon):
            z, c = consume(m, name, x[:, pos : pos + 1], c, pos)
            pred.append(z)
        z = torch.cat(pred, 1)
        ref = ref[:, 128:horizon]
        ok = y[:, 128:horizon] != -1
        r["cache_l2"] = float(
            (z.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)
        )
        r["cache_flips"] = int((z[ok].argmax(-1) != ref[ok].argmax(-1)).sum())
        r["cache_correct"] = int((z[ok].argmax(-1) == y[:, 128:horizon][ok]).sum())
        r["diagnostic"] = bool(r["cache_l2"] > 0.05 or r["cache_flips"] > 0)
        assert torch.isfinite(z).all()
        del pred, z, c, ref
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            ms, (tok, c) = timer(pre)
            times.append(ms)
            del c
        r["ttft_ms"] = float(np.median(times))
        r["ttft_samples"] = times
        r["prefill_peak"] = torch.cuda.max_memory_allocated() / 2**20
        tok, c = pre()
        r["reserved_bytes"] = size(c) // b
        r["state_bytes"] = (
            r["reserved_bytes"] if name not in ATT else 2 * 128 * 128 * 3 * 2
        )
        torch.cuda.reset_peak_memory_stats()
        r["decode_base"] = torch.cuda.memory_allocated() / 2**20
        samples = []
        for pos in range(128, 256):

            def step():
                z, new = consume(m, name, tok, c, pos)
                return z.argmax(-1), new

            ms, (tok, c) = timer(step)
            samples.append(ms)
        r["decode_peak"] = torch.cuda.max_memory_allocated() / 2**20
        r["decode_samples"] = samples
        r["decode_ms"] = float(np.median(samples))
        r["decode_p95"] = float(np.percentile(samples, 95))
        r["decode_tps"] = 1000 * b / np.mean(samples)
        r["end_bytes"] = size(c) // b if name not in ATT else 2 * 256 * 128 * 3 * 2
        measure(r, "forward", lambda: m(x)[0], 30)


def task_trial(r):
    name, task = r["model"], r["task"]
    row = grid.get((name, task))
    meta = row or grid["gru", task]
    ds = get_task(task, dict(json.loads(meta["params"]), seed=42))
    b = r["batch"]
    x, y = [torch.from_numpy(a).cuda() for a in ds.collate(ds.generate_val(b), 512)]
    path = Path(meta["run_dir"])
    r["weights"] = bool(row and (path / "last.pt").is_file())
    if r["weights"]:
        m, s = load_model(path, "last.pt", "cpu")
        assert s["iter_num"] == 50000
        del s
        m.cuda()
    else:
        m = construct(
            name, 128, 128 if name.endswith("official") else 64, 3, 512, ds.vocab_size
        )
    r["params"] = sum(p.numel() for p in m.parameters())
    if row:
        assert r["params"] == int(row["number_of_parameters"]), (
            r["params"],
            row["number_of_parameters"],
        )
    r["vocab"] = ds.vocab_size
    r["mac"] = matmuls(m)
    r["labels"] = int((y != -1).sum())
    if b == 256:
        train(r, m, x, y, 30)
    else:
        decode(r, m, x, y)


def load_grid(source="collect"):
    with open(f"results/main/{source}.csv") as f:
        return {
            (r["model"], r["task"]): r
            for r in csv.DictReader(f)
            if r["seed"] == r["data_seed"] == "42" and r["n_layer"] == "3"
        }


if __name__ == "__main__":
    grid = load_grid()
    jobs = [
        dict(model=name, task=task, batch=b)
        for task in ("kv_retrieval", "selective_count")
        for name in ALL + list(ATT)
        for b in (1, 8, 256)
    ]
    queue("grid", jobs, task_trial)
