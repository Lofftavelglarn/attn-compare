from .xc import install
import csv
import json
from pathlib import Path

import torch

from evaluate import load_model
from tasks import get_task


@torch.inference_mode()
def test(r):
    m, s = load_model(Path(r["run_dir"]), "last.pt", "cpu")
    m.eval().cuda()
    install(m)
    ds = get_task(r["task"], dict(json.loads(r["params"]), seed=int(r["seed"])))
    batch = ds.generate_val(32)
    x, y = [torch.from_numpy(a).cuda() for a in ds.collate(batch, int(r["block_size"]))]
    start = torch.tensor([len(a.prompt) for a in batch], device="cuda")
    finish = torch.tensor([len(a.answer) for a in batch], device="cuda")
    seq = torch.arange(x.size(1), device="cuda")
    cutoff = getattr(ds, "EOS_ID", getattr(ds, "PATH_END_ID", -1))
    idx = torch.arange(len(batch), device="cuda")
    inp = x.masked_fill(seq >= start[:, None], 0)
    cap = int(finish.max())
    gold = y[idx[:, None], start[:, None] - 1 + seq[:cap]]

    def greedy(cache):
        buf = inp.clone()
        live = torch.ones(len(batch), device="cuda", dtype=torch.bool)
        out = torch.zeros_like(gold)
        if cache:
            n = int(start.min())
            z, c = m.prefill_with_cache(buf[:, :n])
            for t in range(n, int(start.max()) + cap):
                if t > n:
                    z = m.decode_with_cache(buf[:, t - 1 : t], c)
                take = (t >= start) & live & (t < start + cap)
                tok = z[:, 0].argmax(-1)
                out[idx[take], t - start[take]] = tok[take]
                buf[:, t] = torch.where(take, tok, buf[:, t])
                live &= ~(take & (tok == cutoff))
        else:
            for i in range(cap):
                tok = m(buf, y)[0][idx, start - 1 + i].argmax(-1)
                tok = tok.masked_fill(~live, 0)
                out[:, i] = tok
                buf[idx, start + i] = tok
                live &= tok != cutoff
        return out

    with torch.autocast("cuda", torch.bfloat16):
        a, b = greedy(False), greedy(True)
    ok = lambda z: ((z == gold) | (gold == -1)).all(1)
    return dict(
        task=r["task"],
        seed=r["seed"],
        batch=len(batch),
        full=int(ok(a).sum()),
        cached=int(ok(b).sum()),
        changed=int((ok(a) != ok(b)).sum()),
        changed_sequence=int(((a != b) & (gold != -1)).any(1).sum()),
    )


torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
records = []
for r in csv.DictReader(open("results/main/collect.csv")):
    if (
        r["model"] == "xlstm_slstm"
        and r["task"] in ("sorting", "ruler", "maze")
        and r["n_layer"] == "4"
    ):
        records.append(test(r))
        print(records[-1])
assert len(records) == 9
Path("results/main/free.json").write_text(json.dumps(records, indent=2))
