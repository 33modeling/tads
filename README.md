# TADS — Trajectory-Anchored Data Selection

> **Coding agents** · Read [AGENTS.md](./AGENTS.md) before making changes. Check for more specific guidance in the directories you will edit. If your tool skips project instructions, start with `Read AGENTS.md at the repository root and any applicable subdirectory guides before editing.`

A research framework for selecting instruction-tuning data. At every epoch TADS scores the candidate pool and trains on the highest-scoring examples. The repository also contains six baselines (NAIT, Data Agent, SelectIT, Q2Q/Cherry-LLM, LIMA, AlpaGasus) and evaluators for MMLU, MMLU-Pro, GSM8K, SVAMP, HumanEval, MBPP, TyDiQA, XQuAD and BBH.

## Quick start

Python 3.10 or later and a CUDA GPU are required.

```bash
pip install -e .
source scripts/setup_env.sh      # set model and data paths before sourcing
CUDA_VISIBLE_DEVICES=0 python -m tads.train \
    --config configs/experiments/main_05b/qwen25/tads_10.yaml
```

See [docs/USAGE.md](docs/USAGE.md) for paths, data preparation, evaluation and troubleshooting, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design (both in Korean).

<!-- code-structure:begin -->
## Code structure

[**Data flow, change impact, tests and maintenance →**](./docs/code-atlas.md)

![tads · Code structure](./docs/code-structure.svg)

[Full-size SVG](./docs/code-structure.svg) · [Source tree `5d96e5e5d2`](https://github.com/33modeling/tads/tree/5d96e5e5d2497f06914fd464c30bf1abb3fa737c)

<details>
<summary>Source paths and references</summary>

- [`tads/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py)
  - [L126](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L126) imports → [`tads/data/alpaca.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/data/alpaca.py)
  - [L127](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L127) imports → [`tads/modeling/loader.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/modeling/loader.py)
  - [L128](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L128) imports → [`tads/pipelines/selection.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/pipelines/selection.py)
- [`baselines/q2q/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py)
  - [L48](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L48) imports → [`tads/core/data_io.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/data_io.py)
  - [L49](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L49) imports → [`tads/core/schedulers.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/schedulers.py)
  - [L61](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L61) imports → [`tads/pipelines/sft.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/pipelines/sft.py)
- [`baselines/lima/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py)
  - [L55](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py#L55) imports → [`tads/core/timing.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/timing.py)
  - [L63](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py#L63) imports → [`tads/modeling/loader.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/modeling/loader.py)
  - [L66](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py#L66) imports → [`baselines/lima/data.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/data.py)
- [`tads/train.py:251`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L251) · [`main`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L251)
  - [L282](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L282) calls → [`parse_args`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L143)
  - [L284](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L284) calls → [`_apply_overrides`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L181)
  - [L286](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L286) calls → [`_setup_ddp`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L230)

[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) · [docs/CODE.md](./docs/CODE.md)

The map shows selected references at this revision. Follow the linked lines for execution order and branches.

</details>
<!-- code-structure:end -->
