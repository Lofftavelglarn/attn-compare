from .design import out, jobs
import json, csv, statistics as st
from collections import defaultdict


def write(file, rows):
    if not rows:
        return
    tmp = out / (file + ".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out / (file + ".csv"))


def summary():
    out.mkdir(exist_ok=True, parents=True)
    valid = {}
    planned = {}
    fail = {}
    for g in range(3):
        for spec in jobs(g):
            planned[json.dumps(spec, sort_keys=True)] = spec
        file = out / f"speed{g}.jsonl"
        if file.exists():
            for r in map(json.loads, file.open()):
                (fail if "error" in r else valid)[r["key"]] = r
    write(
        "speed_runs",
        [
            {k: v for k, v in r.items() if not isinstance(v, list)}
            for r in valid.values()
        ],
    )
    missing = [
        dict(**v, error=fail.get(k, {}).get("error", "missing"))
        for k, v in planned.items()
        if k not in valid
    ]
    (out / "missing.json").write_text(json.dumps(missing, indent=2))
    paired = []
    for spec in planned.values():
        if spec["rep"] != 0 or spec["model"] == "flash":
            continue
        for mode in ["train", "forward", "block", "mixer", "kernel"]:
            pairs = []
            for rep in range(3):
                x, y = [
                    valid.get(json.dumps(dict(spec, rep=rep, model=m), sort_keys=True))
                    for m in ["flash", spec["model"]]
                ]
                key = mode + "_ms"
                if x and y and x["device"] == y["device"] and key in x and key in y:
                    pairs.append(x[key] / y[key])
            if not pairs:
                continue
            med = st.median(pairs)
            winner = "uncertain"
            if len(pairs) == 3:
                if min(pairs) > 1.05:
                    winner = "candidate"
                elif max(pairs) < 1 / 1.05:
                    winner = "flash"
            paired.append(
                dict(
                    model=spec["model"],
                    mode=mode,
                    batch=spec["batch"],
                    head=spec["head"],
                    length=spec["length"],
                    n=len(pairs),
                    speedup=med,
                    low=min(pairs),
                    high=max(pairs),
                    winner=winner,
                )
            )
    write("paired", paired)
    groups = defaultdict(dict)
    for r in paired:
        groups[r["model"], r["mode"], r["batch"], r["head"]][r["length"]] = r
    result = []
    for (m, mode, b, h), d in groups.items():
        lens = sorted(
            {
                r["length"]
                for r in planned.values()
                if (r["model"], r["batch"], r["head"]) == (m, b, h)
            }
        )
        threshold = None
        for t in reversed(lens):
            if d.get(t, {}).get("winner") != "candidate":
                break
            threshold = t
        result.append(
            dict(
                model=m,
                mode=mode,
                batch=b,
                head=h,
                last_flash=max(
                    (t for t in d if d[t]["winner"] == "flash"), default=None
                ),
                first_sustained=threshold,
                max_test_length=lens[-1],
                complete=all(d.get(t, {}).get("n") == 3 for t in lens),
            )
        )
    write("crossings", result)
    print(
        "measurements", len(valid), "planned", len(planned), "uncovered", len(missing)
    )
    return not missing


if __name__ == "__main__":
    raise SystemExit(0 if summary() else 1)
