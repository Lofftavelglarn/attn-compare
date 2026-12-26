"""Held-out transfer probes for one trained AMP-BF16 model."""

import argparse, itertools
from pathlib import Path
import torch
from evaluate import load_model
from core.checkpoint import config_sections
from tasks import get_task
from reproduce import write_csv
from .fixed_eval import greedy

N = 1024
import numpy as np, hashlib
from tasks.sorting import StringSortingTask
from tasks.base import DatasetItem


def pool(n, length, p, N=256):
    task = StringSortingTask()
    rng = np.random.default_rng([22122026, n, length])
    alphabet = np.array(list(task.char_to_id))
    dataset = []
    for _ in range(N):
        first = sorted(rng.choice(alphabet, n, replace=False))
        items = [a + "".join(rng.choice(alphabet, length - 1)) for a in first]
        rank = int(rng.integers(n - 1))
        lo, hi = sorted(rng.choice(alphabet, 2, replace=False))
        if p:
            lead = items[rank][:p]
            for i, ch in enumerate([lo, hi]):
                items[rank + i] = lead + ch + items[rank + i][p + 1 :]
        u, v = items[rank : rank + 2]
        assert sorted(items) == items and u[:p] == v[:p] and u[p] != v[p]
        gold = np.append(task._encode_items(items), task.EOS_ID)
        order = rng.permutation(n).tolist()
        i, j = order.index(rank), order.index(rank + 1)
        for flip in range(2):
            if flip:
                order[i], order[j] = order[j], order[i]
            prompt = np.append(
                task._encode_items([items[z] for z in order]), task.SORT_ID
            )
            dataset.append(DatasetItem(prompt, gold))
    x, y = task.collate(dataset, 256)
    assert np.array_equal(y[::2], y[1::2])
    return x, y, len(gold), hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()


def cases():
    return sorted(
        set(itertools.product([4, 6, 8, 10, 12], [7], range(7)))
        | set(itertools.product([6], [6, 8, 10, 12], [0, 4]))
        | {(8, 12, 6), (10, 10, 6), (12, 8, 6)}
    )


def kv_data():
    rng = np.random.default_rng(20261222)
    keys = np.array([rng.choice(4095, 64, replace=False) + 1 for _ in range(N)])
    vals = np.array([rng.choice(4096, 64, replace=False) + 4096 for _ in range(N)])
    perm = np.array([rng.permutation(32) + 32 for _ in range(N)])
    pairs = np.stack([keys, vals], axis=-1).reshape(N, 128)
    query = np.take_along_axis(keys, perm, 1)
    labels = np.take_along_axis(vals, perm, 1)
    # Draw once per group. No unintended active key in the filler.
    noise = rng.integers(0, 8192, (N, 512))
    for k, row in zip(keys, noise):
        while (mask := np.isin(row, k)).any():
            row[mask] = rng.integers(0, 8192, mask.sum())
    q = noise[:, 320:384].copy()
    q[:, ::2] = query
    for extra in [0, 32]:
        data = pairs.copy()
        if not extra:
            data[:, :64] = noise[:, 384:448]
        pause = noise[:, :256]
        for mode, parts, start in [
            ("near", [data, q, pause], 128),
            ("gap", [data, pause, q], 384),
            ("shift", [pause, data, q], 384),
        ]:
            x = np.concatenate(parts + [noise[:, 448:]], axis=1)
            y = np.full_like(x, -1)
            y[:, start : start + 64 : 2] = labels
            assert x.shape == (N, 512) and np.array_equal(
                x[:, start : start + 64 : 2], query
            )
            yield f"{mode}_{extra}", x, y


def sort_data():
    from tasks import get_task
    from tasks.base import DatasetItem

    task = get_task(
        "sorting",
        dict(
            alphabet="0123456789abcdefghijklmnopqrstuvwxyz",
            n_items=6,
            item_len=6,
            seed=20261223,
        ),
    )
    rng = np.random.default_rng(20261223)
    abc = np.array(list(task.char_to_id))
    groups = {p: [] for p in (0, 2, 4)}
    for _ in range(N):
        # The distinguished strings occupy adjacent first-letter ranks.
        first = sorted(rng.choice(abc, 6, replace=False))
        rank = int(rng.integers(5))
        base = [str(ch) + "".join(rng.choice(abc, 5)) for ch in first]
        order = rng.permutation(6).tolist()
        u, v = sorted((order.index(rank), order.index(rank + 1)))
        order[u], order[v] = rank, rank + 1
        for p in groups:
            words = base.copy()
            if p:
                lo, hi = sorted(rng.choice(abc, 2, replace=False))
                pre = base[rank][:p]
                for r, ch in [(rank, lo), (rank + 1, hi)]:
                    words[r] = pre + ch + base[r][p + 1 :]
            assert (
                sorted(words) == words
                and words[rank][:p] == words[rank + 1][:p]
                and words[rank][p] != words[rank + 1][p]
            )
            answer = np.append(task._encode_items(words), task.EOS_ID)
            strings = [words[r] for r in order]
            for rev in [False, True]:
                if rev:
                    strings[u], strings[v] = strings[v], strings[u]
                assert sorted(strings) == words
                assert (sorted(strings, key=lambda a: a[:2]) == words) == (
                    not rev or p < 2
                )
                groups[p].append(
                    DatasetItem(
                        np.append(task._encode_items(strings), task.SORT_ID), answer
                    )
                )
    for p, pool in groups.items():
        x, y = task.collate(pool, 256)
        assert np.array_equal(y[::2], y[1::2])
        yield str(p), x, y


def prefix(model):
    for n, l, p in cases():
        x, y, k, h = pool(n, l, p)
        match = []
        for a, b in zip(torch.from_numpy(x).split(128), torch.from_numpy(y).split(128)):
            b = b.cuda()
            z, loss = model(a.cuda(), b)
            assert torch.isfinite(loss)
            match.append(((z.argmax(-1) == b) | (b == -1)).all(1).cpu().numpy())
        hit = np.concatenate(match)
        # Same 64 paired prompts in both arms. Strip the gold suffix before generation.
        lens = torch.full((128,), k, device="cuda", dtype=torch.long)
        got = greedy(model, torch.from_numpy(x[:128]).cuda(), lens, 3, k)
        exact = (got == y[:128, k - 1 : 2 * k - 1]).all(1)
        yield dict(
            items=n,
            length=l,
            prefix=p,
            pool=h,
            paired_pct=100 * hit.reshape(-1, 2).all(1).mean(),
            greedy_pct=100 * exact.reshape(-1, 2).all(1).mean(),
            single_pct=100 * hit.mean(),
            teacher_subset_pct=100 * hit[:128].reshape(-1, 2).all(1).mean(),
            paired_bits=np.packbits(hit.reshape(-1, 2).all(1)).tobytes().hex(),
            greedy_bits=np.packbits(exact.reshape(-1, 2).all(1)).tobytes().hex(),
        )


def loads():
    for k in (8, 16, 32, 64, 128):
        task = get_task(
            "kv_retrieval",
            dict(seed=20261221, input_seq_len=512, num_kv_pairs=k, vocab_size=8192),
        )
        yield k, *task.collate(task.generate_val(N), 512)


def teacher(model, inputs):
    for condition, x, y in inputs:
        hits = []
        for a, b in zip(torch.from_numpy(x).split(32), torch.from_numpy(y).split(32)):
            b = b.cuda()
            logits, loss = model(a.cuda(), b)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            hits.append(
                (logits.argmax(-1) == b)[b != -1].reshape(len(b), -1).cpu().numpy()
            )
            del logits
        mat = np.concatenate(hits)
        exact = mat.all(1)
        yield dict(
            condition=condition,
            token_pct=100 * mat.mean(),
            exact_pct=100 * exact.mean(),
            paired_pct=100 * exact.reshape(-1, 2).all(1).mean()
            if len(mat) == 2 * N
            else None,
            pool=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "probe", choices=["kv_load", "kv_gap", "sort_order", "sort_prefix"]
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, saved = load_model(args.run, "last.pt", "cpu")
    cfg = config_sections(saved)
    task = "sorting" if args.probe.startswith("sort") else "kv_retrieval"
    if (
        saved["iter_num"] != 50000
        or cfg["hardware"]["dtype"] != "bfloat16"
        or cfg["task"]["name"] != task
    ):
        parser.error("Expected a matching completed BF16 checkpoint")
    del saved
    model.cuda().eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pools = {"kv_load": loads, "kv_gap": kv_data, "sort_order": sort_data}
        rows = (
            prefix(model)
            if args.probe == "sort_prefix"
            else teacher(model, pools[args.probe]())
        )
        write_csv(
            args.output,
            [dict(r, run_dir=str(args.run), probe=args.probe) for r in rows],
        )


if __name__ == "__main__":
    main()
