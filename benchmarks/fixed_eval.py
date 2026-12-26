"""Reevaluate last.pt on the full training-time held-out pool of each data seed."""

import hashlib
import json
import math
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
REPO = WORK.parent

from core import checkpoint
from evaluate import evaluation_plan, load_model
from tasks import get_task

BATCH_SIZE = 256
N = 1000
DEVICE = "cuda:0"


def constants_for_count(task, targets):
    # The query is the last symbol, so its count is one plus a binomial.
    n = task.seq_len - 1
    p = 1 / task.n_symbols
    probs = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
    mode = next(
        k + 1 for k, v in enumerate(probs) if math.isclose(v, max(probs), rel_tol=1e-12)
    )
    median = next(k + 1 for k in range(n + 1) if sum(probs[: k + 1]) >= 0.5)
    standard = task.seq_len / task.n_symbols + 1
    result = {"count_nmae_denominator": standard, "count_seq_len": task.seq_len}
    for name, value in [("mode", mode), ("median", median)]:
        result.update(
            {
                f"count_baseline_{name}": value,
                f"count_baseline_{name}_exact": float((targets == value).mean()),
                f"count_baseline_{name}_nmae": float(
                    np.abs(targets - value).mean() / standard
                ),
            }
        )
    return result


@lru_cache(maxsize=24)
def dataset(name, canonical_params, data_seed, block):
    task = get_task(name, {**json.loads(canonical_params), "seed": data_seed})
    items = task.generate_val(N)
    digest = hashlib.sha256()
    digest.update(b"<i8 row-major x followed by y per batch, batch_size=256\n")
    batches = []
    for start in range(0, N, BATCH_SIZE):
        chunk = items[start : start + BATCH_SIZE]
        x, y = task.collate(chunk, block)
        digest.update(x.astype("<i8", copy=False).tobytes())
        digest.update(y.astype("<i8", copy=False).tobytes())
        if name == "sorting":
            prompts = np.asarray([len(i.prompt) for i in chunk])
            answers = np.asarray([len(i.answer) for i in chunk])
            collision = np.asarray(
                [
                    len({item[0] for item in i.metadata["items"]})
                    < len(i.metadata["items"])
                    for i in chunk
                ]
            )
        else:
            prompts = answers = collision = None
        batches.append((x, y, prompts, answers, collision))
    constants = (
        constants_for_count(task, np.array([i.metadata["final_count"] for i in items]))
        if name == "selective_count"
        else {}
    )
    return task, batches, digest.hexdigest(), constants


def greedy(model, x, prompt_lengths, eos, max_answer):
    """The same right-padded greedy algorithm as the prior Sorting evaluation."""
    rows = torch.arange(x.shape[0], device=DEVICE)
    columns = torch.arange(x.shape[1], device=DEVICE)[None, :]
    x = x.masked_fill(columns >= prompt_lengths[:, None], 0)
    dummy = torch.zeros_like(x)
    alive = torch.ones(len(x), dtype=torch.bool, device=DEVICE)
    words = []
    for offset in range(max_answer):
        cursor = prompt_lengths + offset
        logits, _ = model(x, dummy)
        nxt = logits[rows, cursor - 1].argmax(dim=-1).masked_fill(~alive, 0)
        del logits
        words.append(nxt)
        x[rows, cursor] = nxt
        alive &= nxt != eos
    return torch.stack(words, dim=1).cpu().numpy()


def count_sorting(y, pred, generated, prompts, lengths, collision, eos, aggregate):
    offsets = np.arange(generated.shape[1])[None, :]
    gold = y[np.arange(len(y))[:, None], prompts[:, None] - 1 + offsets]
    mask = offsets < lengths[:, None]
    right = generated == gold
    teacher = pred == y
    labels = y != -1
    eos_on_time = generated[np.arange(len(y)), lengths - 1] == eos
    first_agrees = generated[:, 0] == pred[np.arange(len(y)), prompts - 1]
    for name, subset in [
        ("all", np.ones(len(y), dtype=bool)),
        ("first_symbol_collision", collision),
        ("first_symbols_distinct", ~collision),
    ]:
        aggregate[name] += np.array(
            [
                subset.sum(),
                labels[subset].sum(),
                (teacher[subset] | ~labels[subset]).all(axis=1).sum(),
                (teacher[subset] & labels[subset]).sum(),
                (right[subset] | ~mask[subset]).all(axis=1).sum(),
                (right[subset] & mask[subset]).sum(),
                eos_on_time[subset].sum(),
                first_agrees[subset].sum(),
            ],
            dtype=np.int64,
        )


@torch.inference_mode()
def score(row, budget):
    directory = Path(row["run_dir"]).resolve()
    assert (
        directory.is_relative_to(REPO / "runs") and (directory / ".complete").is_file()
    ), directory
    assert (row["status"], row["iter"], row["exit_code"]) == (
        "complete",
        str(budget),
        "0",
    ), directory
    model, saved = load_model(directory, "last.pt", "cpu")
    sections = checkpoint.config_sections(saved)
    evaluation_plan(
        sections, row["task"], json.loads(row["params"]), int(row["data_seed"]), N
    )
    assert saved["iter_num"] == budget, directory
    assert sections["train"]["seed"] == int(row["seed"]) and sections["train"][
        "data_seed"
    ] == int(row["data_seed"]), directory
    assert (
        sections["task"]["name"] == row["task"]
        and sections["hardware"]["dtype"] == row["dtype"]
    ), directory
    assert model.config.block_size == int(row["block_size"]), directory
    assert json.dumps(sections["task"]["params"], sort_keys=True) == json.dumps(
        json.loads(row["params"]), sort_keys=True
    ), directory
    assert sections["model"]["name"] == row["model"], directory
    del saved
    model.to(DEVICE)
    parameters = sum(param.numel() for param in model.parameters())
    assert parameters == int(row["number_of_parameters"]), directory
    embedding_and_head = sum(
        {
            id(param): param.numel()
            for module in model.modules()
            if isinstance(module, torch.nn.Embedding) or module is model.lm_head
            for param in module.parameters()
        }.values()
    )

    ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if row["dtype"] == "bfloat16"
        else nullcontext()
    )
    task, batches, digest, constants = dataset(
        row["task"],
        json.dumps(json.loads(row["params"]), sort_keys=True),
        int(row["data_seed"]),
        int(row["block_size"]),
    )
    n = answer_tokens = exact = correct = 0
    loss_sum = nmae_sum = 0.0
    is_sorting = row["task"] == "sorting"
    slicing = {
        k: np.zeros(8, dtype=np.int64)
        for k in ("all", "first_symbol_collision", "first_symbols_distinct")
    }
    for x_np, y_np, prompts, answer_lengths, collision in batches:
        x = torch.from_numpy(x_np).to(DEVICE)
        y = torch.from_numpy(y_np).to(DEVICE)
        with ctx:
            logits, loss = model(x, y)
        pred = logits.argmax(dim=-1).cpu().numpy()
        del logits
        mask = y_np != -1
        rights = pred == y_np
        tokens = int(mask.sum())
        assert tokens > 0 and math.isfinite(loss.item()), directory
        n += len(y)
        answer_tokens += tokens
        exact += int((rights | ~mask).all(axis=1).sum())
        correct += int((rights & mask).sum())
        loss_sum += loss.item() * tokens
        if row["task"] == "selective_count":
            nmae_sum += task.metrics(pred, y_np)["nmae"] * tokens
        if is_sorting:
            # At most 7 strings of 7 characters, 6 separators and EOS with this task's half-open ranges.
            assert (
                prompts.max() + 55 < model.config.block_size
                and answer_lengths.max() <= 56
            )
            with ctx:
                generated = greedy(
                    model, x, torch.from_numpy(prompts).to(DEVICE), task.EOS_ID, 56
                )
            count_sorting(
                y_np,
                pred,
                generated,
                prompts,
                answer_lengths,
                collision,
                task.EOS_ID,
                slicing,
            )
    assert (
        n == N
        and answer_tokens >= n
        and 0 <= exact <= n
        and 0 <= correct <= answer_tokens
    )
    result = {
        "run_dir": str(directory),
        "eval_grid": row["eval_grid"],
        "eval_checkpoint": "last.pt",
        "eval_dtype": row["dtype"],
        "eval_tf32_allowed": True,
        "eval_data_seed": int(row["data_seed"]),
        "eval_batch_size": BATCH_SIZE,
        "eval_n": n,
        "eval_answer_tokens": answer_tokens,
        "eval_pool_sha256": digest,
        "parameters_without_embedding_and_head": parameters - embedding_and_head,
        "fixed_exact_match": exact / n,
        "fixed_token_acc": correct / answer_tokens,
        "fixed_loss": loss_sum / answer_tokens,
    }
    if row["task"] == "selective_count":
        result.update(fixed_nmae=nmae_sum / answer_tokens, **constants)
    if is_sorting:
        assert np.array_equal(
            slicing["all"],
            slicing["first_symbol_collision"] + slicing["first_symbols_distinct"],
        )
        assert slicing["all"][:4].tolist() == [n, answer_tokens, exact, correct]
        result["sorting_slices"] = {
            name: score.tolist() for name, score in slicing.items()
        }
    return result
