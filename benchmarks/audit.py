from .xc import install
import csv
import json
from pathlib import Path

import torch

from evaluate import load_model
from tasks import get_task

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
rows = [
    r
    for r in csv.DictReader(open("results/main/collect.csv"))
    if r["model"] == "xlstm_slstm"
]


@torch.inference_mode()
def run(r):
    model, s = load_model(Path(r["run_dir"]), "last.pt", "cpu")
    assert s["iter_num"] == 50000
    model.cuda().eval()
    install(model)
    task = get_task(r["task"], dict(json.loads(r["params"]), seed=int(r["data_seed"])))
    x, y = [
        torch.from_numpy(a).cuda()
        for a in task.collate(task.generate_val(32), int(r["block_size"]))
    ]
    ids = y != -1
    n = int(torch.where(ids)[1].max()) + 1
    out = dict(
        task=r["task"], depth=r["n_layer"], seed=r["seed"], labels=int(ids.sum())
    )
    with torch.autocast("cuda", torch.bfloat16):
        ref = model(x, y)[0]
        a = ref[ids].float()

        def score(k, b):
            assert b.isfinite().all()
            ok = ((b.argmax(-1) == y[:, :n]) | ~ids[:, :n]).all(-1)
            b = b[ids[:, :n]].float()
            out[k + "_rel"] = float((a - b).norm() / a.norm())
            out[k + "_flips"] = int((a.argmax(-1) != b.argmax(-1)).sum())
            out[k + "_exact"] = int(ok.sum())
            out[k + "_changed_answers"] = int(
                (ok != ((ref.argmax(-1) == y) | ~ids).all(-1)).sum()
            )

        score("full", ref[:, :n])
        del_logits = []
        cache = [None] * len(model.transformer.h)
        for t in range(n):
            del_logits.append(model.decode_with_cache(x[:, t : t + 1], cache))
        score("step", torch.cat(del_logits, 1))
        assert all(state.dtype == torch.float32 for _, state in cache)
        t = n // 2
        _, c = model.prefill_with_cache(x[:, :t])
        z = model.decode_with_cache(x[:, t:n], c)
        out["chunk_rel"] = float(
            (z.float() - del_logits[-1].float()).norm() / z.float().norm()
        )
    return out


path = Path("results/main/xlstm.jsonl")
done = (
    {(r["task"], r["depth"], r["seed"]) for r in map(json.loads, path.open())}
    if path.exists()
    else set()
)
for r in rows:
    if (r["task"], r["n_layer"], r["seed"]) in done:
        continue
    o = run(r)
    with path.open("a") as f:
        print(json.dumps(o), file=f)
    print(o)
