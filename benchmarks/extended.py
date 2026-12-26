import sys, random


import numpy as np
import torch
from . import bench
from .attention import ATT, cached
from .grid import consume, size, matmuls
from .bench import timer, construct


def parallel(m, ids):
    tr = m.transformer
    x = tr.wte(ids)
    cache = []
    for block in tr.h:
        a = block.mixer
        z, c, b, v, adt, dt, trap, angles = a._project(block.norm(x))
        assert a._use_fused(v) and not a.is_mimo
        y, ang, ssm, k, last_v = a._fused_scan(
            Q=c.squeeze(2),
            K=b.squeeze(2),
            V=v,
            ADT=adt.transpose(1, 2),
            DT=dt.transpose(1, 2),
            Trap=trap.transpose(1, 2),
            Angles=angles,
            D=a.D,
            Z=None,
            chunk_size=a.chunk_size,
            Q_bias=a.C_bias.squeeze(1),
            K_bias=a.B_bias.squeeze(1),
            return_final_states=True,
        )
        cache.append(
            tuple(u.float().clone() for u in (ang, ssm, k.unsqueeze(1), last_v))
        )
        x = x + a._finish(y.unsqueeze(2), z)
    return m.lm_head(tr.ln_f(x[:, -1:])), cache


def chunks(m, name, x, length):
    c = None
    for part in x.split(length, 1):
        z, c = consume(m, name, part.contiguous(), c)
    return z, c


def rel(z, ref):
    return float((z.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8))


@torch.inference_mode()
def trial(r):
    name, b, t = r["model"], r["batch"], r["length"]
    m = construct(
        name, 128, 128 if name.endswith("official") else 64, 2, t + 128, 8192
    ).eval()
    if name == "xlstm_slstm":
        from .xc import install

        install(m)
        r["cache_mode"] = "flashrnn_fp32_carry"
    r["mac"] = matmuls(m)
    ids = torch.randint(
        8192, (b, t + 128), generator=torch.Generator().manual_seed(721)
    ).cuda()
    x = ids[:, :t].contiguous()
    fast = name == "mamba3"

    def prepare():
        if name in ATT:
            z, c = cached(m, x)
        elif fast:
            z, c = parallel(m, x)
        elif hasattr(m, "recurrent"):
            z, c = chunks(m, name, x, 8192)
        elif name.endswith("official"):
            z, c = chunks(m, name, x, 262144 // b)
        else:
            z, c = consume(m, name, x)
        return z.argmax(-1), c

    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        if fast:
            try:
                z, c = parallel(m, x[:, :128].contiguous())
                a, d = consume(m, name, x[:, :128])
                r["prefill_rel"] = rel(z, a)
                for i in range(128, 136):
                    z, c = consume(m, name, x[:, i : i + 1], c)
                    a, d = consume(m, name, x[:, i : i + 1], d)
                r["step_rel"] = rel(z, a)
                assert max(r["prefill_rel"], r["step_rel"]) < 0.05
                del a, d, z, c
            except Exception as exc:
                r["fallback"] = repr(exc)
                fast = False
        if hasattr(m, "recurrent") and t >= 32768:
            ref = chunks(m, name, ids, 16384)[0]
            r["reference"] = "chunked_16384"
        elif name.endswith("official") and b * (t + 128) > 262144:
            ref = chunks(m, name, ids, 16384)[0]
            r["reference"] = "chunked_16384"
        else:
            ref = m(ids)[0]

        def validate(ref):
            tok, c = prepare()
            for i in range(128):
                z, c = consume(m, name, ids[:, t + i : t + i + 1], c, t + i)
            return rel(z, ref)

        r["cache_l2"] = validate(ref)
        if fast and r["cache_l2"] > 0.05:
            fast = False
            r["parallel_rel"] = r["cache_l2"]
            r["cache_l2"] = validate(ref)
        if name == "mamba3":
            r["cache_mode"] = "parallel" if fast else "sequential"
        r["diagnostic"] = not r["cache_l2"] < 0.05
        assert np.isfinite(r["cache_l2"])
        del ref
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
        r["state_bytes"] = 1024 * t if name == "fullflex" else size(c) // b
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


def jobs(shard):
    groups = [
        ["mamba3", "lstm", "gru"],
        ["fullflex", "gru_reference", "gdn2_official"],
        ["xlstm_slstm", "lstm_reference", "kda_official"],
    ]
    for rep in range(3):
        for t in (512, 8192, 32768, 65536):
            for b in (1, 8):
                names = groups[shard][:]
                random.Random(72 + rep + b + t).shuffle(names)
                for name in names:
                    yield dict(model=name, batch=b, length=t, rep=rep)


if __name__ == "__main__":
    tag = "extended" + sys.argv[1]
    failures = []
    for job in jobs(int(sys.argv[1])):
        try:
            bench.queue(tag, [job], trial)
        except SystemExit as exc:
            if exc.code != 1:
                raise
            failures.append(job)
    if failures:
        raise SystemExit(str(failures))
