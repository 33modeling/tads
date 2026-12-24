# tads · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `5d96e5e5d2`](https://github.com/33modeling/tads/tree/5d96e5e5d2497f06914fd464c30bf1abb3fa737c)

Selected 79 of 80 candidate files. Links open that exact revision. This is a static analysis.

![tads · Maintenance review](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`tads/train.py:143`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L143) · `parse_args` [`baselines/q2q/train.py:95`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L95)
- **Process** · `json.dump` [`tads/train.py:137`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L137) · `json.dump` [`baselines/q2q/train.py:75`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L75)
- **Storage** · `save_pretrained` [`tads/train.py:811`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L811) · `save_pretrained` [`baselines/q2q/train.py:273`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L273)
- **Output** · `print` [`tads/train.py:303`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L303) · `Response` [`baselines/q2q/train.py:84`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L84)

## 02 · Call sequence

[`tads/train.py:251`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L251) · `main` · Call sites

1. [`disable_coredumps:258`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L258)
2. [`clear_runtime_caches:263`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L263)
3. [`setdefault:272`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L272)
4. [`quiet_repeated_warnings:280`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L280)
5. [`parse_args:282`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L282)
6. [`load_config:283`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L283)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`tads/core/utils.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/utils.py)** · Dependents 18 · [`baselines/alpagasus/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/alpagasus/train.py), [`baselines/data_agent/select.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/data_agent/select.py), [`baselines/data_agent/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/data_agent/train.py), [`baselines/lima/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py) …
  - Tests · [`tests/test_utils.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_utils.py)
- **[`tads/evals/base.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/base.py)** · Dependents 13 · [`tads/evals/__init__.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/__init__.py), [`tads/evals/bbh.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/bbh.py), [`tads/evals/gsm8k.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/gsm8k.py), [`tads/evals/humaneval.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/humaneval.py) …
  - Tests · [`tests/test_evals_registry.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_evals_registry.py)
- **[`tads/data/sft_prompts.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/data/sft_prompts.py)** · Dependents 22 · [`baselines/lima/data.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/data.py), [`baselines/nait/direction.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/nait/direction.py), [`baselines/q2q/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py), [`tads/data/alpaca.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/data/alpaca.py) …
  - Tests · [`tests/test_data.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_data.py), [`tests/test_evals_registry.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_evals_registry.py)
- **[`tads/modeling/loader.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/modeling/loader.py)** · Dependents 9 · [`baselines/alpagasus/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/alpagasus/train.py), [`baselines/data_agent/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/data_agent/train.py), [`baselines/lima/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py), [`baselines/nait/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/nait/train.py) …
- **[`tads/core/timing.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/timing.py)** · Dependents 8 · [`baselines/alpagasus/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/alpagasus/train.py), [`baselines/data_agent/select.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/data_agent/select.py), [`baselines/data_agent/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/data_agent/train.py), [`baselines/lima/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **Network** · `fetch` [`scripts/download_alpagasus.sh:36`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/scripts/download_alpagasus.sh#L36)

- [`tads/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py) → imports [`tads/data/alpaca.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/data/alpaca.py) · imports [`tads/modeling/loader.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/modeling/loader.py) · imports [`tads/pipelines/selection.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/pipelines/selection.py)
- [`baselines/q2q/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py) → imports [`tads/core/data_io.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/data_io.py) · imports [`tads/core/schedulers.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/schedulers.py) · imports [`tads/pipelines/sft.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/pipelines/sft.py)
- [`baselines/lima/train.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/train.py) → imports [`tads/core/timing.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/timing.py) · imports [`tads/modeling/loader.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/modeling/loader.py) · imports [`baselines/lima/data.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/lima/data.py)
- [`main:251`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L251) → calls [`parse_args:143`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L143) · calls [`_apply_overrides:181`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L181) · calls [`_setup_ddp:230`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L230)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `save_pretrained` [`tads/train.py:811`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L811) · `save_pretrained` [`baselines/q2q/train.py:273`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/baselines/q2q/train.py#L273)

## 07 · Build and release

Declaration order by file. Verify deployment status in the remote run history.

- [`pyproject.toml`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/pyproject.toml) · [`pyproject.toml:1`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/pyproject.toml#L1)
- [`requirements.txt`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/requirements.txt) · [`requirements.txt:1`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/requirements.txt#L1)

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

7 candidate test files · 7 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`tests/__init__.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/__init__.py), [`tests/test_broadcast_selection.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_broadcast_selection.py), [`tests/test_data.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_data.py), [`tests/test_evals_registry.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_evals_registry.py), [`tests/test_reward.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_reward.py), [`tests/test_scorer.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_scorer.py), [`tests/test_utils.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_utils.py)

- [`tests/test_data.py:11`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_data.py#L11) → [`tads/data/sft_prompts.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/data/sft_prompts.py)
- [`tests/test_utils.py:7`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_utils.py#L7) → [`tads/core/utils.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/utils.py)
- [`tests/test_scorer.py:13`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_scorer.py#L13) → [`tads/core/scorer.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/scorer.py)
- [`tests/test_evals_registry.py:6`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_evals_registry.py#L6) → [`tads/evals/__init__.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/__init__.py)
- [`tests/test_evals_registry.py:7`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_evals_registry.py#L7) → [`tads/evals/mmlu.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/mmlu.py)
- [`tests/test_broadcast_selection.py:43`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tests/test_broadcast_selection.py#L43) → [`tads/core/dist_utils.py`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/core/dist_utils.py)

## 10 · Maintenance review

0 reference cycles (strongly connected groups) · 0 byte-identical file groups of at least 1 KiB.

Of 260 named Python and JS/TS functions, 38 exceed 80 lines and 22 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`main:251`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L251) (667) · [`main:166`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/eval.py#L166) (398) · [`evaluate:335`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/mbpp.py#L335) (358)
- Branch score · [`main:251`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/train.py#L251) (100) · [`main:166`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/eval.py#L166) (56) · [`evaluate:164`](https://github.com/33modeling/tads/blob/5d96e5e5d2497f06914fd464c30bf1abb3fa737c/tads/evals/bbh.py#L164) (37)
