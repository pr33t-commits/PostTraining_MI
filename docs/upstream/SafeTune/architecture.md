# SafeTune architecture

This document describes the SafeTune checkout at `upstream/SafeTune`, inspected from source on 2026-11-18. Links below point to that sibling checkout. Findings describe the inspected code, not a guarantee about other versions or the effectiveness of a safety method.

## Structure and responsibilities

- [`src/safetune/__init__.py`](../../../../upstream/SafeTune/src/safetune/__init__.py) exposes six pillar namespaces. `interventions/` contains **harden** (training-time), **recover** (post-training weight repair), **unlearn** (forget/retain training), and **steer** (inference-time) methods. `instrumentation/` contains **interpret** and **evaluate**. The methods within each pillar are alternatives, not required pipeline stages.
- `core/` supplies lower-level optimization, runtime, evaluation, circuit, and other primitives used by the pillar implementations. `data/` handles datasets and schemas; `rewards/` implements reward functions; `utils/` contains shared utilities.
- [`runner/`](../../../../upstream/SafeTune/src/safetune/runner/__init__.py) adapts many implementations to trainer-style interfaces and provides model loading, checkpointing, evaluation and results helpers. Concrete runner classes delegate to method implementations; their signatures and needs vary.
- [`cli.py`](../../../../upstream/SafeTune/src/safetune/cli.py) dispatches CLI commands to runner methods or evaluation. [`runner/_registry.py`](../../../../upstream/SafeTune/src/safetune/runner/_registry.py) maps harden, recover and unlearn aliases to trainer class names.
- [`core/circuit_kit/interface.py`](../../../../upstream/SafeTune/src/safetune/core/circuit_kit/interface.py) defines `CircuitInfo`, `SafetyRelevantUnits`, `LayerModuleSuggestions` and a provider protocol. [`adapter.py`](../../../../upstream/SafeTune/src/safetune/core/circuit_kit/adapter.py) reads and writes circuit JSON/YAML and can derive information from node scores.

The top-level pillar names are import aliases for packages physically under `interventions/` and `instrumentation/`. Package initialization also installs an import finder so submodules resolve to the same underlying modules. This is process-global import state, not merely a directory convention.

## Representative flow: ReSta recovery

1. External code creates or loads a fine-tuned target, base, and aligned `torch.nn.Module`. It calls `safetune.recover.apply_resta(...)` directly, or constructs `runner.recover.ReStaTrainer` and calls `apply()`.
2. [`ReStaTrainer.apply`](../../../../upstream/SafeTune/src/safetune/runner/recover/_layer.py) forwards the models and settings to [`apply_resta`](../../../../upstream/SafeTune/src/safetune/interventions/recover/resta.py). The runner defaults to `dare=True`; the direct function defaults to `False`.
3. [`require_matched`](../../../../upstream/SafeTune/src/safetune/interventions/recover/_invariant.py) checks parameter-name overlap; no match raises, and partial matching warns or raises when `strict=True`.
4. The implementation streams tensor deltas in float32. Without DARE, it adds `alpha * (aligned - base)` to the fine-tuned weights. With DARE it drops and rescales the fine-tuning delta before adding the safety vector. It casts back and updates the target in place, returning that same model.
5. A mutation-signature decorator warns if the weights appear unchanged; this is a diagnostic, not a correctness or safety guarantee. Saving is separate: the runner's `save_checkpoint` uses [`runner/utils/model_utils.py`](../../../../upstream/SafeTune/src/safetune/runner/utils/model_utils.py) to write a Hugging Face-style checkpoint and provenance.

The code assumes, for DARE, that the fine-tuned model derives from the aligned model. Name overlap does not prove compatible checkpoint lineage or semantic meaning. Model architecture and shape compatibility remain the caller's responsibility.

## Evaluation and interpretation

[`evaluate()`](../../../../upstream/SafeTune/src/safetune/instrumentation/evaluate/suite/evaluate.py) loads benchmark data, generates responses, scores them using a selected judge and returns per-benchmark metrics. Judges may load additional Hugging Face models and are cached in process. Interpretation functions in [`instrumentation/interpret/__init__.py`](../../../../upstream/SafeTune/src/safetune/instrumentation/interpret/__init__.py) expose safety-neuron and EAP circuit routines; the source explicitly labels some of these as heuristics or simplified methods.

**Inference for integration:** a component boundary around each chosen method is preferable to assuming one uniform SafeTune pipeline: model ownership, calibration data, output types and resource needs differ. Consult the method's implementation and the repository's [feature map](../../../../upstream/SafeTune/docs/reference/feature-map.md) before claiming fidelity to a paper.
