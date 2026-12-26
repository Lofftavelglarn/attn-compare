from pathlib import Path

out = Path("results/paired")
names = [
    "flash",
    "mamba3",
    "gdn2_official",
    "kda_official",
    "gdn_official",
    "mamba2",
    "lstm",
    "gru",
    "window",
    "sparse",
]


def jobs(g):
    import random

    for rep in range(3):
        for h, b in {
            0: [(64, 1), (64, 4)],
            1: [(128, 1), (128, 4)],
            2: [(64, 16), (128, 16)],
        }[g]:
            lengths = [512, 4096, 8192, 12288, 16384, 20480, 24576, 32768, 49152, 65536]
            if rep:
                random.Random(rep * 100 + b + h).shuffle(lengths)
            for t in lengths:
                if b * t > 262144:
                    continue
                order = names[:]
                if t >= 65536:
                    order = [m for m in order if m not in ("lstm", "gru")]
                random.Random(721 + rep * 137 + b + h + t).shuffle(order)
                for m in order:
                    yield dict(model=m, width=512, head=h, batch=b, length=t, rep=rep)


def kv_rows():
    import csv

    root = Path("results")
    for tag in [
        "kv24_full_128",
        "kv24_sparse_128",
        "kv24_window_128",
        "kv24_gdn_128",
        "p7_gdn2",
        "p7_kda",
        "p7_mamba2",
        "p7_mamba3",
        "p7_rope",
        "d26_mamba3",
        "d26_mamba2",
    ]:
        f = root / tag / "evaluate.csv"
        if not f.exists():
            continue
        for i, r in enumerate(
            sorted(csv.DictReader(f.open()), key=lambda r: int(r["seed"]))
        ):
            assert (
                r["iter"] == "50000"
                and r["exit_code"] == "0"
                and r["block_size"] == "1024"
            )
            yield dict(r, series=tag, shard=i)
