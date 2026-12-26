import sys
from pathlib import Path
from .design import out, kv_rows


import torch, numpy as np
from .extended import parallel
from .long import mamba_prefill
from . import bench
from .bench import timer
from .grid import size, consume, matmuls
from .attention import mix, landmarks, F, sdpa_kernel, SDPBackend
from models.positional import rope_cache, rotate_half
from .fixed_eval import dataset
from evaluate import load_model

bench.ROOT = out


def cached(model, ids, cache=None, pos=0, extra=128):
    tr = model.transformer
    b, t = ids.shape
    x = tr.wte(ids)
    rope = "wpe" not in tr
    if not rope:
        x = x + tr.wpe.weight[pos : pos + t]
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
        if rope:
            cos, sin = rope_cache(pos + t, a.head_dim, a.rope_theta, x.device, q.dtype)
            cos, sin = cos[pos:], sin[pos:]
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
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


@torch.inference_mode()
def measure(r, m, x, y):
    b = len(x)
    name = r["model"]
    att = name in ("attention_design", "positional")
    if att:
        for block in m.transformer.h:
            block.attn.mode = {
                "kv24_window_128": "window",
                "kv24_sparse_128": "sparse",
            }.get(r["series"], "flash")

    def pre():
        u = x[:, :256].contiguous()
        if att:
            return cached(m, u, extra=768)
        if name == "mamba2":
            return mamba_prefill(m, u)
        if name == "mamba3":
            return parallel(m, u)
        return consume(m, name, u)

    def step(i, c):
        inp = x[:, i : i + 1]
        z, c = cached(m, inp, c, i) if att else consume(m, name, inp, c, i)
        return z, z.argmax(-1), c

    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        target = y[:, 256:]
        mask = target != -1
        ref = m(x, y)[0][:, 256:][mask].float().cpu()
        assert ref.isfinite().all() and int(mask.sum()) == 128 * b
        _, c = pre()
        for i in range(256, 280):
            step(i, c)
        del c

        def first():
            logits, cache = pre()
            return logits.argmax(-1), cache

        times = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(7):
            ms, tmp = timer(first)
            times.append(ms)
            del tmp
        r.update(
            ttft_ms=float(np.median(times)),
            prefill_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        )
        _, c = pre()
        r["initial_state_bytes"] = 256 * 1536 if att else size(c) // b
        r["initial_reserved_bytes"] = size(c) // b
        times = []
        # Retain only labeled predictions in a compact buffer outside the timer.
        labeled = torch.empty_like(ref, dtype=torch.bfloat16, device=x.device)
        positions = torch.nonzero(mask, as_tuple=False).cpu().tolist()
        targets = [[] for _ in range(768)]
        for j, (idx, col) in enumerate(positions):
            targets[col].append((idx, j))
        check_bytes = labeled.numel() * labeled.element_size()
        torch.cuda.reset_peak_memory_stats()
        for i in range(256, 1024):
            ms, (z, tok, c) = timer(lambda: step(i, c))
            times.append(ms)
            for idx, j in targets[i - 256]:
                labeled[j].copy_(z[idx, 0])
        r["final_state_bytes"] = size(c) // b
        r["decode_peak_MiB"] = (torch.cuda.max_memory_allocated() - check_bytes) / 2**20
        labeled = labeled.cpu()
        r["decode_samples"] = times
        r.update(
            decode_ms=float(np.median(times)),
            decode_p95=float(np.percentile(times, 95)),
            tokens_s=1000 * b / np.mean(times),
        )
        assert labeled.isfinite().all()
        r["rel_l2"] = float((labeled.float() - ref).norm() / ref.norm().clamp_min(1e-8))
        r["flips"] = int((ref.argmax(1) != labeled.argmax(1)).sum())
        r["changed_correctness"] = int(
            (
                (ref.argmax(1) == target[mask].cpu())
                != (labeled.argmax(1) == target[mask].cpu())
            ).sum()
        )
        r["diagnostic"] = bool(r["rel_l2"] > 0.05 or r["flips"])
        r["labels"] = len(ref)


def test(r):
    row = lookup[r["series"]]
    ds, batches, digest, _ = dataset(
        row["task"], row["params"], int(row["data_seed"]), 1024
    )
    assert digest == row["eval_pool_sha256"]
    m, s = load_model(Path(row["run_dir"]), "last.pt", "cpu")
    assert s["iter_num"] == 50000
    del s
    m.cuda().eval()
    x, y = [torch.from_numpy(a[: r["batch"]]).cuda() for a in batches[0][:2]]
    r.update(
        token_acc=float(row["fixed_token_acc"]),
        exact=float(row["fixed_exact_match"]),
        pool=digest,
    )
    if r["batch"] == 256:
        bench.train(r, m, x, y, 30)
        r.update(
            train_p95=float(np.percentile(r["train_samples"], 95)),
            tokens_s=1000 * 256 * 1024 / np.mean(r["train_samples"]),
        )
    else:
        measure(r, m, x, y)
    train = r["batch"] == 256
    name = r["model"]
    if name in ("positional", "attention_design"):
        keys = range(1, 1025) if train else range(257, 1025)
        window = r["series"] == "kv24_window_128"
        sparse = r["series"] == "kv24_sparse_128"
        cap = 256 if window else 384 if sparse else 1024
        state = 4 * 128 * 3 * np.mean([min(cap, k) for k in keys])
    else:
        state = (
            3
            * 32768
            * dict(mamba2=5, mamba3=9, gdn_official=7, gdn2_official=7, kda_official=7)[
                name
            ]
        )
    r["estimated_mfu_pct"] = (
        100
        * r["tokens_s"]
        * (3 if train else 1)
        * (state + 2 * (matmuls(m) + 128 * 8192 / (8 if train else 1)))
        / 312e12
    )


if __name__ == "__main__":
    shard = int(sys.argv[1])
    lookup = {r["series"]: r for r in kv_rows() if r["shard"] == shard}
    if not lookup:
        raise SystemExit("Run fixed evaluation for the KV128 series first")
    errors = []
    for tag, row in lookup.items():
        for b in (1, 8, 256):
            spec = dict(
                series=tag,
                seed=row["seed"],
                data_seed=row["data_seed"],
                batch=b,
                model=row["model"],
            )
            try:
                bench.queue("cost" + str(shard), [spec], test)
            except SystemExit as exc:
                if exc.code != 1:
                    raise
                errors.append(spec)
    if errors:
        raise SystemExit(str(errors))
