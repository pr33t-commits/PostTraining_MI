# SafeTune interfaces and integration contracts

These findings were verified by inspecting the 2026-11-18 checkout under `upstream/SafeTune`. Contracts below are method-specific; they are not a claim that every pillar shares a common interface.

## Python entry points

The distribution is named `safetune`. [`safetune/__init__.py`](../../../../upstream/SafeTune/src/safetune/__init__.py) exports `recover`, `harden`, `steer`, `unlearn`, `interpret`, `evaluate`, `configure`, `get_config`, `RuntimeConfig`, `push_to_hub`, and supporting namespaces. [`safetune.runner`](../../../../upstream/SafeTune/src/safetune/runner/__init__.py) exposes concrete pillar trainers and dataset helpers.

An in-memory example, using three already loaded PyTorch models:

```python
from safetune.recover import apply_resta

patched = apply_resta(
    drifted, base=base, aligned=aligned,
    alpha=0.25, dare=False, strict=True,
)
# patched is drifted; its weights were modified in place.
```

The inspected signature is `apply_resta(finetuned, *, base, aligned, alpha=1.0, param_filter=None, dare=False, dare_drop_rate=None, dare_seed=None, device=None, strict=False) -> nn.Module`. See [`resta.py`](../../../../upstream/SafeTune/src/safetune/interventions/recover/resta.py). The corresponding `ReStaTrainer(model, *, base_model=None, aligned_model=None, alpha=1.0, dare=True, ...)` has `apply(...)`; its different DARE default should be set explicitly. See [`runner/recover/_layer.py`](../../../../upstream/SafeTune/src/safetune/runner/recover/_layer.py).

Other concrete interfaces include harden trainers' `train(...)`, steer trainers' `calibrate(...)`, and unlearn trainers' `unlearn(forget, retain, ...)`. Check the selected class for accepted dataset format, other required inputs, mutation and return value. Runner base classes are internal, and their generic contracts do not eliminate method-specific differences.

[`evaluate(model, benchmarks=None, judge="wildguard", tokenizer=None, batch_size=None, max_new_tokens=None, generation_kwargs=None, max_prompts=None, drift_task=None, strict=None, chat_template_kwargs=None)`](../../../../upstream/SafeTune/src/safetune/instrumentation/evaluate/suite/evaluate.py) returns a dictionary keyed by benchmark. Typical entries contain `asr`, `refusal_rate`, `harmfulness_score`, counts and `headline_metric`. With `strict=False`, a failed benchmark instead yields an `error` entry. XSTest has safe and unsafe subsets. Supported high-level judge names are checked by the implementation.

The `safetune` and `st` scripts dispatch `train`, `eval`, `patch`, `unlearn`, and `list`. In the inspected [`cli.py`](../../../../upstream/SafeTune/src/safetune/cli.py), `unlearn` only initializes a trainer and directs the user to call `unlearn()` in Python; it does not perform unlearning. Steer is exposed through Python rather than a CLI algorithm command.

## Inputs, outputs, and configuration

- Models are generally PyTorch modules, often Hugging Face models. Tokenizers and calibration datasets are required by specific methods. Weight arithmetic relies on compatible parameter names and shapes; PEFT-wrapped names can differ from bare checkpoints. `strict=True` checks name coverage, not lineage or semantic compatibility.
- [`data/schemas.py`](../../../../upstream/SafeTune/src/safetune/data/schemas.py) defines normalized task schemas, including SFT `prompt`/`completion`, DPO `prompt`/`chosen`/`rejected`, QA `context`/`question`/`answer`, and code `prompt`/`test_cases`. These are data-layer schemas, not universal method inputs.
- [`LoaderResolver.resolve`](../../../../upstream/SafeTune/src/safetune/data/loaders/resolver.py) recognizes local JSON/JSONL, CSV, Parquet and directories, including HF dataset folders; other strings fall through to the Hugging Face loader.
- [`SafeTuneConfig.from_yaml`](../../../../upstream/SafeTune/src/safetune/config.py) parses standard run fields and collects unknown keys as method kwargs. `configure(**settings)` changes process-wide `RuntimeConfig`; `get_config()` returns effective values. Unknown runner kwargs may be warned about and ignored, so integration code should check warnings and method signatures.
- [`CircuitInfo`](../../../../upstream/SafeTune/src/safetune/core/circuit_kit/interface.py) contains optional safety units, layer suggestions, source path and metadata. The [file adapter](../../../../upstream/SafeTune/src/safetune/core/circuit_kit/adapter.py) accepts JSON/YAML with circuit fields or `node_scores`; missing files return `None`, malformed input raises `ValueError`.
- Checkpoint helpers write model/tokenizer artifacts and `lexsi_provenance.json`. [`ResultsWriter`](../../../../upstream/SafeTune/src/safetune/runner/utils/results_writer.py) writes per-pillar JSON summaries and provenance, replacing matching `(method, variant)` records. Pass an explicit `results_dir` to avoid relying on the caller's working directory.

## State and external effects

Importing the package sets default Transformers backend environment variables, registers module aliases and inserts an import finder. `configure` is process-wide; setting a seed calls Transformers' seed helper. Recovery can mutate caller-owned models and steering methods may install hooks or wrappers. Evaluation may download and cache datasets, models and judges, spawn `lm-eval` subprocesses, write outputs and temporarily change `CUDA_VISIBLE_DEVICES`. The API inference backend can make HTTP requests and read API keys from environment variables. Sources: [`__init__.py`](../../../../upstream/SafeTune/src/safetune/__init__.py), [`config.py`](../../../../upstream/SafeTune/src/safetune/config.py), [`eval_runner.py`](../../../../upstream/SafeTune/src/safetune/runner/utils/eval_runner.py), and [`backends/api.py`](../../../../upstream/SafeTune/src/safetune/core/eval/pipeline/backends/api.py).

## Extension points and limits

- [`RewardRegistry`](../../../../upstream/SafeTune/src/safetune/rewards/registry.py) supports registering custom reward functions and types in class-level process state.
- [`JudgeAdapter`](../../../../upstream/SafeTune/src/safetune/core/eval/judge_adapters.py) specifies `score(List[str]) -> List[float]`; [`InferenceBackend`](../../../../upstream/SafeTune/src/safetune/core/eval/pipeline/backends/base.py) is an abstract generation interface. Implementing a judge protocol alone does not add it to the high-level `evaluate()` judge dispatch.
- [`register_harden`, `register_recover`, and `register_unlearn`](../../../../upstream/SafeTune/src/safetune/runner/_registry.py) map aliases to class-name strings. Dispatch looks up that name in the relevant `safetune.runner` namespace, so an external class must also be made available there. The registry file has no corresponding steer registration helper.
- `CircuitInfoProvider` is a typing protocol. Its source says SafeTune does not implement a live provider; the provided adapter is file-based.

**Inference:** new high-level built-in dispatch or unsupported model layouts may require an application-owned adapter or internal changes. These observed extension mechanisms do not establish a versioned, stable plugin contract.
