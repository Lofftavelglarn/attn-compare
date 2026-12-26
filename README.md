# Attention and recurrent sequence experiments

This snapshot contains training recipes, task generators, evaluation and single-GPU benchmarks.
It excludes weights, measured results, the machine-specific scheduler and installed packages.
The catalogue describes configurations to replay. Its counts do not certify that a job finished.
Older experiments used different machines and revisions. Replaying a configuration with this
snapshot can change random streams, validation data or numerical results.

## Environment

Run from the repository root on Linux. The reference environment used Python 3.12,
PyTorch 2.10.0+cu128 and an A100 80 GB. Use a matching CUDA toolkit with nvcc and a C++ compiler
for extension builds. The base install is sufficient for the CPU checks and ordinary RNNs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

For all model families, also install the following. Choose a new checkout directory for GDN2.
External code remains subject to each upstream license.

```bash
python -m pip install ninja packaging setuptools wheel -r requirements-delta.txt -r requirements-xlstm.txt
python -m pip install --no-build-isolation -r requirements-mamba3.txt
git clone https://github.com/NVlabs/GatedDeltaNet-2.git ../gdn2-source
git -C ../gdn2-source checkout de8476de0fecae08fc16f0bf3154900244c61c73
python scripts/prepare_deps.py --gdn2 ../gdn2-source --carry
export PYTHONPATH="$PWD/.deps:$PWD"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Set CUDA_VISIBLE_DEVICES to the UUID of one allocated GPU before any GPU command.
```

Repeat the exports in each shell. The preparation script verifies three NVlabs sources by SHA-256
and copies them under .deps. The optional --carry step derives an inference-only FlashRNN kernel
with FP32 state stores for the xLSTM cache experiments. It leaves installed packages untouched.

## Training and evaluation

The main catalogue has 960 configurations. The ten models are LSTM and GRU, their reference
variants, Mamba2, Mamba3 SISO, GDN, GDN2, KDA and xLSTM with sLSTM blocks. Each uses depths
1–4, width 128, seed/data_seed pairs 0/0, 42/42, 1337/1337, AMP-BF16, batch 256, AdamW,
peak LR 0.0005 and 50,000 steps. These are matched settings, not equal parameter counts.
C5, S5, state-based recall, Maze, KV retrieval, Sorting, RULER and Selective Count are defined
in configs/architecture_comparison/experiments_recurrent_full.yaml. Block size is sequence capacity.
Model-specific settings live in configs/models.yaml.

```bash
python reproduce.py main
# One complete run. Reuse these filters to inspect or evaluate the same configuration.
python reproduce.py main --model gru --task kv_retrieval --depth 3 --seed 42 --action train
python reproduce.py main --action collect
python reproduce.py main --action evaluate
```

Listing is the default. Training is serial and expensive. Omitting all filters trains the entire
selected suite. Each run has a lock, recipe, process log, metrics and checkpoints under runs/.
Repeating a command resumes interrupted runs and skips completed ones. Use disjoint filters on
different GPUs. Run a single collector after training. Collect reads final summaries. Evaluate
scores last.pt on all 1,000 held-out items per data seed and records the pool hash. Both actions
skip unfinished runs and replace results/SUITE/ACTION.csv. Use --output for filtered tables.
The lower-level main.py and scripts/run_architecture_experiments.py support YAML and manifest
workflows with their own directory layout. Avoid scheduling the same recipes through both paths.

* controls expands configs/controls.csv into 1,549 entries including deliberate repeats,
  crossed seeds, precision, learning rate, head or state size, task and Sorting interventions.
  IDs 1–32 follow the full manifest. The remainder use configs/additional_tasks.yaml.
  Filter with --tag, --model, --task, --depth, --seed and --data-seed.
  Float32 disables autocast. TF32 and lower-precision internal fused operations can still apply.
* extensions lists 87 jobs from configs/attention_and_kv.yaml. Each top-level key is also a
  series name. Run and evaluate named series separately to produce the per-series CSVs below.
  Named and aggregate selectors share checkpoint directories.

```bash
python reproduce.py controls --tag study22_sort
python reproduce.py extensions
python reproduce.py v2_full --action train
python reproduce.py v2_full --action evaluate
# Set RUN to a completed AMP-BF16 Sorting directory. For KV use kv_gap or kv_load.
python -m benchmarks.transfer "$RUN" sort_prefix results/probe.csv
```

The transfer probes vary KV load, delay and distractors or Sorting order and shared prefixes.
sort_order measures teacher-forced predictions. sort_prefix includes greedy generation.

## A100 benchmarks

Use an idle, exclusive A100. Record driver, clocks and software versions with results.
The speed suite uses the PyTorch flash SDPA backend for full attention and compiled FlexAttention
for full-mask, window and sparse controls. The causal window covers 256 positions. Sparse adds
the first 128 positions of every 2,048-token segment. Short quality runs use an explicit SDPA
mask with leading global tokens. Their training times do not measure FlexAttention performance.

```bash
python -m benchmarks.validate
python -m benchmarks.check_blocks
for group in 0 1 2; do python -m benchmarks.speed "$group"; done
python -m benchmarks.summarize
```

Groups are workload partitions, independent of GPU indices. The paired plan has 1,476 measurements
at width 512 with three repetitions. Summarize reports missing measurements and exports CSVs
under results/paired. Treat failures and OOMs as missing. MFU is an estimate.
The queue skips successful records on restart and checks results/STOP between jobs.

| Module after python -m benchmarks. | Purpose and prerequisites |
| --- | --- |
| bench 1 or bench 4 | Pilot by batch size |
| long | Long-context prefill and decode |
| extended 0, 1, 2 | Three decode partitions including the carry diagnostic |
| grid | KV and Count replay after main collect. Records whether trained weights were available |
| trained | KV64 trained attention after main, v2_full, v2_window and v2_sparse evaluate |
| cost 0, 1, 2 | KV128 checkpoint cost by seed. Evaluate all named series listed in benchmarks/design.py first |
| audit and generate | xLSTM cache and free generation diagnostics after main collect with checkpoints |

Run each module separately. Raw timing samples are written under results/speed or results/paired.
Keep evaluation tables and checkpoints together. Historical caches and server paths are unnecessary.
