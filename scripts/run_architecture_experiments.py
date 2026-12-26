#!/usr/bin/env python3
"""Run a manifest of independent architecture experiments."""

import argparse
import csv
import errno
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs/architecture_comparison"
DEFAULT_MANIFEST = CONFIG_DIR / "experiments_recurrent_full.yaml"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs/architecture-comparison"
DEFAULT_OUTPUT = DEFAULT_RUN_ROOT / "results_all.csv"
COMPLETION_MARKER = ".complete"

RECURRENT_CONFIG = CONFIG_DIR / "recurrent.yaml"
RECURRENT_MANIFESTS = (
    CONFIG_DIR / "experiments_recurrent.yaml",
    CONFIG_DIR / "experiments_recurrent_full.yaml",
)
RECURRENT_MODELS = ("lstm", "gru", "lstm_reference", "gru_reference")
XLSTM_MODEL = "xlstm_slstm"
MAMBA_MODELS = ("mamba2", "mamba3")
DELTA_MODELS = ("gdn_official", "gdn2_official", "kda_official")
MODEL_CONFIGS = dict.fromkeys(("lstm", "gru", *MAMBA_MODELS), RECURRENT_CONFIG)
MODEL_CONFIGS.update(dict.fromkeys(DELTA_MODELS, RECURRENT_CONFIG))
MODEL_CONFIGS[XLSTM_MODEL] = RECURRENT_CONFIG
MODEL_CONFIGS.update(
    dict.fromkeys(
        ("lstm_reference", "gru_reference"), CONFIG_DIR / "recurrent_reference.yaml"
    )
)

RESULT_FIELDS = (
    "model",
    "task",
    "n_layer",
    "params",
    "block_size",
    "seed",
    "data_seed",
    "dtype",
    "ssm_kernel",
    "number_of_parameters",
    "status",
    "gpu",
    "wall_seconds",
    "exit_code",
    "iter",
    "val_acc",
    "val_token_acc",
    "val_nmae",
    "val_loss",
    "best_val_loss",
    "train_acc",
    "train_token_acc",
    "train_nmae",
    "train_loss",
    "run_dir",
)
LEGACY_RESULT_FIELDS = (
    "model",
    "task",
    "n_layer",
    "params",
    "block_size",
    "iter",
    "val_acc",
    "val_token_acc",
    "val_loss",
    "best_val_loss",
    "train_acc",
    "train_token_acc",
    "train_loss",
    "run_dir",
)
TERMINAL_STATUSES = {"complete", "early_stopped", "eval_only", "legacy_complete"}


@dataclass(frozen=True)
class Experiment:
    task: str
    n_layer: int
    params: dict
    block_size: int


@dataclass(frozen=True)
class Job:
    model: str
    index: int
    total: int
    run_dir: Path
    command: tuple[str, ...]
    experiment: Experiment
    seed: int
    data_seed: int
    dtype: str
    ssm_kernel: str
    max_iters: int = field(default=80000, kw_only=True)

    @property
    def label(self):
        return f"{self.model}:{self.index:02d}:seed={self.seed}"


class ActiveProcesses:
    """Thread-safe registry used to stop child processes after Ctrl-C."""

    def __init__(self):
        self._lock = threading.Lock()
        self._processes = set()
        self._stopping = False

    def add(self, process):
        with self._lock:
            self._processes.add(process)
            stopping = self._stopping
        if stopping:
            process.terminate()

    def discard(self, process):
        with self._lock:
            self._processes.discard(process)

    def terminate_all(self, timeout=5):
        with self._lock:
            self._stopping = True
            processes = list(self._processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + timeout
        for process in processes:
            if process.poll() is not None:
                continue
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


OUTPUT_LOCK = threading.Lock()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--csv-format",
        choices=("legacy", "full"),
        help="CSV schema (default: full for recurrent models, legacy otherwise)",
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=tuple(MODEL_CONFIGS),
        dest="models",
        help="architecture to run; repeat to select several (default: models for the manifest)",
    )
    parser.add_argument("--device", choices=("gpu", "mps", "cpu"))
    gpu_options = parser.add_mutually_exclusive_group()
    gpu_options.add_argument(
        "--gpu", type=int, help="one CUDA device (default: config value)"
    )
    gpu_options.add_argument(
        "--gpus", type=int, nargs="+", help="CUDA devices for a shared queue"
    )
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument(
        "--seed",
        type=int,
        help="one training seed, keeping the legacy layout for upstream models",
    )
    seed_options.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="training seeds with separate run directories",
    )
    parser.add_argument(
        "--data-seed",
        type=int,
        help="task seed (default: config value or training seed)",
    )
    parser.add_argument(
        "--mamba-kernel",
        choices=("fused", "torch", "auto"),
        help="override the Mamba3 or recurrent-manifest Mamba2 scan backend",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run two training steps in a separate run tree",
    )
    parser.add_argument(
        "--batch-size", type=int, help="override the configured microbatch size"
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="maximum concurrent experiments per device (default: 1)",
    )
    parser.add_argument("--limit", type=int, help="run only the first N source rows")
    execution_mode = parser.add_mutually_exclusive_group()
    execution_mode.add_argument(
        "--dry-run", action="store_true", help="print commands only"
    )
    execution_mode.add_argument(
        "--collect-only", action="store_true", help="only rebuild the output CSV"
    )
    parser.add_argument(
        "--keep-going", action="store_true", help="continue after a failed child run"
    )
    return parser.parse_args()


def load_experiments(manifest):
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    default_block_size = int(raw.get("default_block_size", 128))
    experiments = []
    for index, row in enumerate(raw.get("experiments", ()), start=1):
        missing = {"task", "n_layer", "params"} - set(row)
        if missing:
            raise ValueError(f"manifest experiment {index} lacks: {sorted(missing)}")
        experiments.append(
            Experiment(
                task=row["task"],
                n_layer=int(row["n_layer"]),
                params=dict(row["params"]),
                block_size=int(row.get("block_size", default_block_size)),
            )
        )
    if not experiments:
        raise ValueError("experiment manifest is empty")
    keys = [
        (e.task, e.n_layer, e.block_size, json.dumps(e.params, sort_keys=True))
        for e in experiments
    ]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{manifest} contains duplicate experiment points")
    return experiments


def uses_recurrent_protocol(args, model):
    return model in MODEL_CONFIGS


def model_config_path(args, model):
    return MODEL_CONFIGS[model]


def mamba_kernel_override(args, model):
    return (args.mamba_kernel or "fused") if model in MAMBA_MODELS else None


def uses_hashed_run_dirs(args, model):
    return (
        uses_recurrent_protocol(args, model)
        or bool(args.seeds)
        or args.batch_size is not None
        or mamba_kernel_override(args, model) is not None
    )


def run_dir_for(args, model, index, experiment, seed, data_seed, dtype, config):
    run_root = args.run_root
    if args.smoke:
        run_root = run_root / "smoke"
    label = f"{index:02d}-{experiment.task}-layers-{experiment.n_layer}"
    if uses_hashed_run_dirs(args, model):
        run_root = run_root / f"seed-{seed}" / dtype
        identity = {
            "config": config,
            "params": experiment.params,
            "block_size": experiment.block_size,
            "data_seed": data_seed,
            "device": args.device,
            "batch_size": args.batch_size,
            "mamba_kernel": mamba_kernel_override(args, model),
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()[:12]
        label = f"{label}-{digest}"
    return run_root / model / label


def _value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"))
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def command_for(args, model, experiment, run_dir, seed, data_seed):
    overrides = {
        "model.n_layer": experiment.n_layer,
        "model.block_size": experiment.block_size,
        "task.name": experiment.task,
        "task.params": experiment.params,
        "paths.run_dir": str(run_dir),
        "train.init": "auto",
    }
    hashed = uses_hashed_run_dirs(args, model)
    if hashed or getattr(args, "seed", None) is not None:
        overrides["train.seed"] = seed
    if hashed or args.data_seed is not None:
        overrides["train.data_seed"] = data_seed
    if uses_recurrent_protocol(args, model):
        overrides["model.name"] = model
    if uses_recurrent_protocol(args, model):
        overrides["train.fail_on_nonfinite_eval"] = True
    kernel = mamba_kernel_override(args, model)
    if kernel is not None:
        overrides["model.ssm_kernel"] = kernel
    if args.smoke:
        overrides.update(
            {
                "train.max_iters": 2,
                "train.eval_interval": 2,
                "train.eval_iters": 1,
                "train.log_interval": 1,
            }
        )
    if args.batch_size is not None:
        overrides["train.batch_size"] = args.batch_size
    if args.device:
        overrides["hardware.device"] = args.device
    if args.gpu is not None:
        overrides["hardware.gpu"] = args.gpu
    if args.dtype:
        overrides["hardware.dtype"] = args.dtype
    command = [
        sys.executable,
        str(PROJECT_ROOT / "main.py"),
        "--config",
        str(model_config_path(args, model)),
    ]
    for key, value in overrides.items():
        command += ["--set", f"{key}={_value(value)}"]
    # Incomplete runs already have a summary from their latest evaluation. This
    # flag lets main.py enter the run, while train.init=auto resumes its checkpoint.
    command.append("--rerun")
    return command


def read_summary(run_dir):
    path = run_dir / "summary.csv"
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle), None)


def read_status(run_dir):
    path = run_dir / "run_status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def result_status(run_dir, max_iters, summary, execution):
    status = execution.get("status")
    if status in {"running", "failed", "interrupted", "early_stopped", "eval_only"}:
        return status
    if summary and int(summary["iter"]) >= max_iters:
        return "complete"
    if (run_dir / COMPLETION_MARKER).is_file():
        return "legacy_complete"
    return "partial" if summary else "pending"


def completed(run_dir, max_iters):
    return (
        result_status(run_dir, max_iters, read_summary(run_dir), read_status(run_dir))
        in TERMINAL_STATUSES
    )


def successful_exit_status(run_dir, max_iters):
    summary = read_summary(run_dir)
    if summary is None:
        return "failed"
    iteration = int(summary["iter"])
    metrics = run_dir / "metrics.jsonl"
    if metrics.is_file():
        with metrics.open("rb") as handle:
            handle.seek(max(0, metrics.stat().st_size - 4096))
            lines = handle.read().splitlines()
        if lines:
            try:
                last = json.loads(lines[-1])
            except json.JSONDecodeError:
                last = {}
            if (
                last.get("event") == "run_end"
                and last.get("iter") == iteration
                and last.get("reason") in {"early_stopped", "eval_only"}
            ):
                return last["reason"]
    return "complete" if iteration >= max_iters else "failed"


def collect(args, jobs, max_iters=None):
    rows = []
    complete = 0
    legacy = getattr(args, "csv_format", "full") == "legacy"
    for job in jobs:
        summary = read_summary(job.run_dir) or {}
        execution = read_status(job.run_dir)
        budget = job.max_iters if max_iters is None else max_iters
        status = result_status(job.run_dir, budget, summary, execution)
        complete += int(status == "complete")
        if legacy and not summary:
            continue
        experiment = job.experiment
        rows.append(
            {
                "model": job.model,
                "task": experiment.task,
                "n_layer": experiment.n_layer,
                "params": json.dumps(experiment.params, sort_keys=True),
                "block_size": experiment.block_size,
                "seed": job.seed,
                "data_seed": job.data_seed,
                "dtype": job.dtype,
                "ssm_kernel": job.ssm_kernel,
                "status": status,
                **{
                    key: execution.get(key, "")
                    for key in ("gpu", "wall_seconds", "exit_code")
                },
                **{
                    key: summary.get(key, "")
                    for key in (
                        "number_of_parameters",
                        "iter",
                        "val_acc",
                        "val_token_acc",
                        "val_loss",
                        "val_nmae",
                        "best_val_loss",
                        "train_acc",
                        "train_token_acc",
                        "train_nmae",
                        "train_loss",
                    )
                },
                "run_dir": str(
                    job.run_dir.relative_to(PROJECT_ROOT)
                    if legacy and job.run_dir.is_relative_to(PROJECT_ROOT)
                    else job.run_dir
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=LEGACY_RESULT_FIELDS if legacy else RESULT_FIELDS,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"{complete}/{len(jobs)} reached the iteration budget; results in {args.output}",
        flush=True,
    )


def archived_configs(run_root, model_configs):
    """Find equivalent older YAML snapshots used to hash an existing run root."""
    path = run_root / "run_info.json"
    if not path.is_file():
        return {}
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    snapshot = info.get("config") if isinstance(info, dict) else None
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("task", {}), dict):
        return {}

    def effective_base(config):
        # Every command replaces the task name and parameters from the manifest.
        task = {
            key: value
            for key, value in config.get("task", {}).items()
            if key not in ("name", "params")
        }
        return {**config, "task": task}

    return {
        model: snapshot
        for model, config in model_configs.items()
        if config != snapshot and effective_base(config) == effective_base(snapshot)
    }


def check_legacy_identity(run_dir, config, experiment, seed, data_seed, dtype):
    """Keep old paths while detecting overrides that would reuse another run."""
    resolved = run_dir / "config.resolved.yaml"
    if not resolved.is_file():
        return
    stored = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    train = config.get("train", {})
    expected = {
        "model": {
            **config.get("model", {}),
            "n_layer": experiment.n_layer,
            "block_size": experiment.block_size,
        },
        "task": {
            **config.get("task", {}),
            "name": experiment.task,
            "params": experiment.params,
        },
        "train": {
            "seed": seed,
            "data_seed": data_seed,
            "batch_size": train.get("batch_size", 256),
            "max_iters": train.get("max_iters", 80000),
            "gradient_accumulation_steps": train.get("gradient_accumulation_steps", 1),
        },
        "optimizer": config.get("optimizer", {}),
        "hardware": {"dtype": dtype},
    }
    for section, fields in expected.items():
        saved = stored.get(section, {})
        for key, value in fields.items():
            if key in saved and saved[key] != value:
                raise ValueError(
                    f"{run_dir} has {section}.{key}={saved[key]!r}, requested {value!r}. "
                    "Use a fresh --run-root or --seeds for a different configuration."
                )


def build_jobs(args, experiments, model_configs):
    jobs = []
    older_configs = archived_configs(args.run_root, model_configs)
    for model, config in model_configs.items():
        train = config.get("train", {})
        dtype = args.dtype or config.get("hardware", {}).get("dtype", "bfloat16")
        seed_override = getattr(args, "seed", None)
        seeds = args.seeds or [
            train.get("seed", 1337) if seed_override is None else seed_override
        ]
        max_iters = 2 if args.smoke else train.get("max_iters", 80000)
        ssm_kernel = (
            mamba_kernel_override(args, model)
            or config.get("model", {}).get("ssm_kernel", "auto")
            if model in MAMBA_MODELS
            else ""
        )
        if model == XLSTM_MODEL:
            ssm_kernel = "triton_fused"
        elif model in DELTA_MODELS:
            ssm_kernel = "fla"
        for index, experiment in enumerate(experiments, start=1):
            for seed in seeds:
                data_seed = (
                    args.data_seed
                    if args.data_seed is not None
                    else train.get("data_seed")
                )
                if data_seed is None:
                    data_seed = seed
                run_dir = run_dir_for(
                    args, model, index, experiment, seed, data_seed, dtype, config
                )
                if model in older_configs and not run_dir.exists():
                    archived_dir = run_dir_for(
                        args,
                        model,
                        index,
                        experiment,
                        seed,
                        data_seed,
                        dtype,
                        older_configs[model],
                    )
                    if archived_dir.is_dir():
                        run_dir = archived_dir
                if not uses_hashed_run_dirs(args, model) and not args.smoke:
                    check_legacy_identity(
                        run_dir, config, experiment, seed, data_seed, dtype
                    )
                command = command_for(args, model, experiment, run_dir, seed, data_seed)
                jobs.append(
                    Job(
                        model,
                        index,
                        len(experiments),
                        run_dir,
                        tuple(command),
                        experiment,
                        seed,
                        data_seed,
                        dtype,
                        ssm_kernel,
                        max_iters=max_iters,
                    )
                )
    return jobs


def visible_devices(gpus):
    if gpus is None:
        return [None]
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return [str(gpu) for gpu in gpus]
    visible = [device.strip() for device in mask.split(",") if device.strip()]
    if any(gpu >= len(visible) for gpu in gpus):
        raise ValueError(
            "--gpus are indices within the current CUDA_VISIBLE_DEVICES mask"
        )
    devices = [visible[gpu] for gpu in gpus]
    if len(devices) != len(set(devices)):
        raise ValueError("selected --gpus resolve to duplicate CUDA devices")
    return devices


def assigned_command(job, gpu):
    if gpu is None:
        return job.command
    return (*job.command, "--set", "hardware.device=gpu", "--set", "hardware.gpu=0")


def write_status(job, **fields):
    path = job.run_dir / "run_status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(fields) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def writer_lock(path):
    """Keep the lock file in place so every writer locks the same inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise SystemExit(f"Another process holds the writer lock {path}") from None
        yield handle.fileno() if os.name != "nt" else None


def run_job(job, active_processes, gpu, run_lock_fd=None):
    """Run one experiment, streaming labeled output and retaining a local log."""
    job.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = job.run_dir / "process.log"
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    command = assigned_command(job, gpu)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {shlex.join(command)}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            # Keep the run-root locked while a worker outlives its parent.
            pass_fds=() if run_lock_fd is None else (run_lock_fd,),
        )
        active_processes.add(process)
        try:
            with process.stdout:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    with OUTPUT_LOCK:
                        print(f"[{job.label}] {line}", end="", flush=True)
            return process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            active_processes.discard(process)


def run_jobs(args, jobs, devices, run_lock_fd=None):
    """Run a bounded queue and return the first nonzero child exit status."""
    pending = [job for job in jobs if not completed(job.run_dir, job.max_iters)]
    if not pending:
        return 0
    active_processes = ActiveProcesses()
    failures = []
    next_job = iter(pending)
    slots = deque(device for device in devices for _ in range(args.jobs))

    def submit_available(executor, futures):
        while slots:
            try:
                job = next(next_job)
            except StopIteration:
                break
            gpu = slots.popleft()
            job.run_dir.mkdir(parents=True, exist_ok=True)
            write_status(job, status="running", gpu=gpu)
            print(f"START {job.label} gpu={gpu} {job.run_dir}", flush=True)
            started = time.monotonic()
            future = executor.submit(run_job, job, active_processes, gpu, run_lock_fd)
            futures[future] = (job, gpu, started)

    executor = ThreadPoolExecutor(max_workers=len(slots))
    futures = {}
    try:
        submit_available(executor, futures)
        collect(args, jobs)
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                job, gpu, started = futures.pop(future)
                slots.append(gpu)
                try:
                    returncode = future.result()
                except Exception as error:
                    returncode = 1
                    print(
                        f"FAILED {job.label}: {type(error).__name__}: {error}",
                        flush=True,
                    )
                status = (
                    successful_exit_status(job.run_dir, job.max_iters)
                    if returncode == 0
                    else "failed"
                )
                if returncode == 0 and status == "failed":
                    print(
                        f"FAILED {job.label}: no final summary or recorded early/eval-only exit",
                        flush=True,
                    )
                    returncode = 1
                write_status(
                    job,
                    status=status,
                    gpu=gpu,
                    wall_seconds=round(time.monotonic() - started, 2),
                    exit_code=returncode,
                )
                if status == "complete":
                    job.run_dir.mkdir(parents=True, exist_ok=True)
                    (job.run_dir / COMPLETION_MARKER).write_text(
                        "complete\n", encoding="utf-8"
                    )
                    print(f"DONE {job.label}: {job.run_dir}", flush=True)
                elif returncode != 0:
                    failures.append(returncode)
                    print(
                        f"FAILED {job.label} (exit {returncode}): {job.run_dir}",
                        flush=True,
                    )
                else:
                    print(f"DONE {job.label} ({status}): {job.run_dir}", flush=True)
            if not failures or args.keep_going:
                submit_available(executor, futures)
            collect(args, jobs)
    except KeyboardInterrupt:
        print("\nInterrupted; terminating active experiments...", file=sys.stderr)
        active_processes.terminate_all()
        for future, (job, gpu, started) in futures.items():
            future.cancel()
            write_status(
                job,
                status="interrupted",
                gpu=gpu,
                wall_seconds=round(time.monotonic() - started, 2),
            )
        collect(args, jobs)
        return 130
    except BaseException:
        active_processes.terminate_all()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return failures[0] if failures else 0


def main():
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    gpus = args.gpus or ([] if args.gpu is None else [args.gpu])
    if any(gpu < 0 for gpu in gpus) or len(gpus) != len(set(gpus)):
        raise ValueError("GPU indices must be nonnegative and unique")
    if args.gpus and args.device not in (None, "gpu"):
        raise ValueError("--gpus requires CUDA")
    if args.seeds and len(args.seeds) != len(set(args.seeds)):
        raise ValueError("--seeds must be unique")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    args.manifest = (PROJECT_ROOT / args.manifest).resolve()
    args.run_root = (
        args.run_root if args.run_root.is_absolute() else PROJECT_ROOT / args.run_root
    )
    args.output = (
        args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    )
    if args.smoke:
        args.output = args.output.with_name(
            args.output.stem + "-smoke" + args.output.suffix
        )
    defaults = tuple(MODEL_CONFIGS)
    models = list(dict.fromkeys(args.models or defaults))
    if args.csv_format is None:
        args.csv_format = (
            "full"
            if any(uses_hashed_run_dirs(args, model) for model in models)
            else "legacy"
        )
    model_configs = {
        model: yaml.safe_load(
            model_config_path(args, model).read_text(encoding="utf-8")
        )
        or {}
        for model in models
    }
    experiments = load_experiments(args.manifest)
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be nonnegative")
        experiments = experiments[: args.limit]
    if args.dry_run:
        jobs = build_jobs(args, experiments, model_configs)
        devices = visible_devices(args.gpus)
        if args.csv_format == "full":
            print(f"{len(jobs)} planned runs")
        for index, job in enumerate(jobs):
            if args.csv_format == "legacy" and completed(job.run_dir, job.max_iters):
                print(f"SKIP complete: {job.run_dir}")
                continue
            gpu = devices[index % len(devices)]
            prefix = (
                f"CUDA_VISIBLE_DEVICES={shlex.quote(gpu)} " if gpu is not None else ""
            )
            print(prefix + shlex.join(assigned_command(job, gpu)))
        return 0

    with ExitStack() as locks:
        run_lock_fd = None
        if not args.collect_only:
            devices = visible_devices(args.gpus)
            run_lock_fd = locks.enter_context(
                writer_lock(args.run_root / ".runner.lock")
            )
        output = args.output.resolve()
        locks.enter_context(writer_lock(output.with_name(f".{output.name}.lock")))
        jobs = build_jobs(args, experiments, model_configs)
        if args.collect_only:
            collect(args, jobs)
            return 0
        returncode = run_jobs(args, jobs, devices, run_lock_fd)
        collect(args, jobs)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
