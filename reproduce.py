"""Portable experiment catalogue. Listing is the default. One process per training run."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs"
BASE = CONFIG / "architecture_comparison"


def read(path):
    return yaml.safe_load(path.read_text())


def recipes(series):
    models = read(CONFIG / "models.yaml")
    tasks = dict(
        enumerate(read(BASE / "experiments_recurrent_full.yaml")["experiments"], 1)
    )
    tasks.update(read(CONFIG / "additional_tasks.yaml"))
    if series == "main":
        for variant, model in models.items():
            if model["name"] == variant:
                for i in range(1, 33):
                    for seed in (0, 42, 1337):
                        yield (
                            variant,
                            model,
                            tasks[i],
                            seed,
                            seed,
                            "bfloat16",
                            5e-4,
                            True,
                        )
    elif series == "controls":
        with (CONFIG / "controls.csv").open() as f:
            for r in csv.DictReader(f):
                for i in r["task_ids"].split():
                    yield (
                        r["series"],
                        models[r["model"]],
                        tasks[int(i)],
                        int(r["seed"]),
                        int(r["data_seed"]),
                        r["dtype"],
                        float(r["lr"]),
                        r["tf32"] == "on",
                    )
    else:
        for name, spec in read(CONFIG / "attention_and_kv.yaml").items():
            if series in ("extensions", name):
                for seed, data_seed in spec["pairs"]:
                    yield (
                        name,
                        spec["model"],
                        spec["experiment"],
                        seed,
                        data_seed,
                        "bfloat16",
                        5e-4,
                        True,
                    )


def plan(series):
    counts = {}
    base = read(BASE / "recurrent.yaml")
    for tag, model, e, seed, ds, dtype, lr, tf32 in recipes(series):
        cfg = {
            "hardware": dict(base["hardware"], dtype=dtype),
            "model": {
                **base["model"],
                **model,
                "n_layer": e["n_layer"],
                "block_size": e["block_size"],
            },
            "task": dict(base["task"], name=e["task"], params=e["params"]),
            "train": dict(
                base["train"],
                init="auto",
                seed=seed,
                data_seed=ds,
                fail_on_nonfinite_eval=True,
            ),
            "optimizer": dict(base["optimizer"], learning_rate=lr),
        }
        digest = hashlib.sha256(
            json.dumps([cfg, tf32], sort_keys=True).encode()
        ).hexdigest()[:12]
        key = f"{model['name']}/{e['task']}-L{e['n_layer']}/s{seed}-d{ds}-{digest}"
        key = ("main" if series == "main" else tag) + "/" + key
        counts[key] = counts.get(key, 0) + 1
        if counts[key] > 1:
            key += f"-repeat{counts[key]}"
        cfg["paths"] = {"run_dir": "runs/" + key}
        yield tag, cfg, tf32


def write_csv(path, rows):
    if not rows:
        raise ValueError("No matching completed jobs")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def execute(tag, cfg, tf32):
    from scripts.run_architecture_experiments import writer_lock

    folder = Path(cfg["paths"]["run_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    with writer_lock(folder / "run.lock"):
        if (folder / ".complete").exists():
            return
        path = folder / "recipe.yaml"
        if path.exists() and read(path) != cfg:
            raise ValueError(f"Different configuration in {folder}")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        env = os.environ.copy()
        if not tf32:
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        elif env.get("NVIDIA_TF32_OVERRIDE") == "0":
            raise ValueError("Unset NVIDIA_TF32_OVERRIDE for the standard protocol")
        cmd = [sys.executable, "-u", "main.py", "--config", str(path), "--rerun"]
        if tag == "study22_sort":
            cmd.append("--mixed-sort")
        with (folder / "process.log").open("a") as log:
            subprocess.run(
                cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env
            )
        if (
            int(summary(cfg)["iter"]) != cfg["train"]["max_iters"]
            or not (folder / "last.pt").is_file()
        ):
            raise ValueError(f"Incomplete run {folder}")
        (folder / ".complete").touch()


def summary(cfg):
    folder = Path(cfg["paths"]["run_dir"])
    with (folder / "summary.csv").open() as f:
        r = next(csv.DictReader(f))
    return dict(
        r,
        run_dir=str(folder),
        seed=cfg["train"]["seed"],
        data_seed=cfg["train"]["data_seed"],
        n_layer=cfg["model"]["n_layer"],
        block_size=cfg["model"]["block_size"],
        dtype=cfg["hardware"]["dtype"],
        params=json.dumps(cfg["task"]["params"], sort_keys=True),
        task=cfg["task"]["name"],
        model=cfg["model"]["name"],
    )


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", help="main, controls, extensions or a named extension")
    p.add_argument(
        "--action", choices=["list", "train", "collect", "evaluate"], default="list"
    )
    p.add_argument("--model")
    p.add_argument("--tag")
    p.add_argument("--task")
    p.add_argument("--depth", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--data-seed", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    rows = []
    count = 0
    for tag, cfg, tf32 in plan(args.series):
        if any(
            a is not None and a != v
            for a, v in [
                (args.model, cfg["model"]["name"]),
                (args.tag, tag),
                (args.task, cfg["task"]["name"]),
                (args.depth, cfg["model"]["n_layer"]),
                (args.seed, cfg["train"]["seed"]),
                (args.data_seed, cfg["train"]["data_seed"]),
            ]
        ):
            continue
        count += 1
        folder = Path(cfg["paths"]["run_dir"])
        if args.action == "list":
            print(folder, cfg["hardware"]["dtype"], cfg["optimizer"]["learning_rate"])
        elif args.action == "train":
            print(folder, flush=True)
            execute(tag, cfg, tf32)
        else:
            if not (folder / ".complete").exists():
                continue
            row = dict(
                summary(cfg),
                series=tag,
                status="complete",
                exit_code="0",
                eval_grid=args.series,
            )
            if args.action == "evaluate":
                from benchmarks.fixed_eval import score
                import torch

                torch.backends.cuda.matmul.allow_tf32 = (
                    torch.backends.cudnn.allow_tf32
                ) = tf32
                result = score(row, cfg["train"]["max_iters"])
                row.update(result, run_dir=str(folder), eval_tf32_allowed=tf32)
            rows.append(row)
    if not count:
        p.error("No matching experiments")
    if args.action in ("collect", "evaluate"):
        print(f"{len(rows)}/{count} completed")
        write_csv(
            args.output or Path("results") / args.series / (args.action + ".csv"), rows
        )
    else:
        print(f"{count} selected")


if __name__ == "__main__":
    main()
