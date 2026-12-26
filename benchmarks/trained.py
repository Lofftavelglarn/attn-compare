"""Re-benchmark KV64 with the new 42/42 weights, once controls finish."""

import csv
import json
from pathlib import Path

import torch
from .attention import ATT
from .bench import construct, queue, train
from .grid import decode, load_grid, matmuls

grid = load_grid("evaluate")

from evaluate import load_model
from tasks import get_task


def trained(r):
    name = r["model"]
    tag = "full" if name in ("flash", "fullflex") else name
    with open("results/v2_" + tag + "/evaluate.csv") as f:
        row = next(v for v in csv.DictReader(f) if v["seed"] == v["data_seed"] == "42")
    base = grid["gru", "kv_retrieval"]
    assert json.loads(row["params"]) == json.loads(base["params"])
    assert row["eval_pool_sha256"] == base["eval_pool_sha256"]
    old, state = load_model(Path(row["run_dir"]), "last.pt", "cpu")
    assert state["iter_num"] == 50000 and old.config.n_head == 2
    assert old.config.pattern == ("full" if tag == "full" else "local")
    assert old.config.n_global_tokens == (128 if tag == "sparse" else 0)
    m = construct(name, 128, 64, 3, 512, 8192)
    m.load_state_dict(old.state_dict(), strict=True)
    del old, state
    task = get_task("kv_retrieval", dict(json.loads(row["params"]), seed=42))
    x, y = [
        torch.from_numpy(a).cuda()
        for a in task.collate(task.generate_val(r["batch"]), 512)
    ]
    r.update(
        weights=True,
        params=sum(p.numel() for p in m.parameters()),
        mac=matmuls(m),
        vocab=8192,
        labels=int((y != -1).sum()),
        run_dir=row["run_dir"],
    )
    if r["batch"] == 256:
        train(r, m, x, y, 30)
    else:
        decode(r, m, x, y)


queue(
    "trained",
    [dict(model=m, task="kv_retrieval", batch=b) for m in ATT for b in (1, 8, 256)],
    trained,
)
