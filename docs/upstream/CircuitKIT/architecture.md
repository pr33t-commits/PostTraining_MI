# CircuitKIT architecture

This document describes the source inspected at upstream commit `601a5d392bab32aa600de5db12abea1cd6b2b6ec` (package version `0.2.4`). Paths below link to the sibling `upstream/CircuitKIT` checkout; they depend on that workspace layout. The observations are from source inspection, not a runtime validation.

## Purpose and capabilities

CircuitKIT provides transformer circuit discovery, faithfulness evaluation, and circuit-informed interventions. Its algorithm registry lists 13 discovery algorithms across the EAP family, ACDC, IBCircuit, and CD-T; the default is `eap-ig`. It distinguishes stable and research tiers, and explicitly describes research variants as validated only on GPT-2 IOI. Discovery can produce node-level or, for supported methods, neuron-level selections. See [`backends/__init__.py`: `ALGORITHMS`](../../../../upstream/CircuitKIT/src/circuitkit/backends/__init__.py) and [`api.py`: `discover_circuit`](../../../../upstream/CircuitKIT/src/circuitkit/api.py).

The implementation also includes faithfulness evaluation, circuit-guided pruning and quantization, selective fine-tuning selection, steering, knowledge editing, checkpoint export, benchmarking, and visualization. The flat `prune` operation masks weights with zeros and keeps tensor shapes; physical removal is a separate export concern. See [`quick.py`: `prune`, `export_checkpoint`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py) and the [`applications` package](../../../../upstream/CircuitKIT/src/circuitkit/applications/).

## Main components

| Component | Responsibility |
| --- | --- |
| [`src/circuitkit/__init__.py`](../../../../upstream/CircuitKIT/src/circuitkit/__init__.py) | Package facade, lazy public exports, and installation of the TransformerLens import hook. |
| [`quick.py`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py) | Flat convenience API. `discover` builds config and delegates to the core engine while reusing the supplied model. |
| [`api.py`](../../../../upstream/CircuitKIT/src/circuitkit/api.py) | Dict/YAML configuration, task resolution, discovery dispatch, artifact writing, and evaluation orchestration. |
| [`pipeline.py`](../../../../upstream/CircuitKIT/src/circuitkit/pipeline.py) | Stateful orchestration retaining lazily loaded model, circuit, report, intervention, artifact path, and operation history. |
| [`circuit.py`](../../../../upstream/CircuitKIT/src/circuitkit/circuit.py), [`artifacts/scores.py`](../../../../upstream/CircuitKIT/src/circuitkit/artifacts/scores.py) | `Circuit` wraps pruning selections and optional scores; `CircuitScores` defines score metadata and serialization. |
| [`tasks/specs.py`](../../../../upstream/CircuitKIT/src/circuitkit/tasks/specs.py), [`tasks/registry.py`](../../../../upstream/CircuitKIT/src/circuitkit/tasks/registry.py) | `TaskSpec` protocol and process-local registry connect tasks to dataloaders, metrics, and validation. |
| [`backends`](../../../../upstream/CircuitKIT/src/circuitkit/backends/) | Discovery algorithms, including EAP graph construction and attribution, and TransformerLens compatibility code. |
| [`data`](../../../../upstream/CircuitKIT/src/circuitkit/data/) | Dataset adapters, normalized contrastive records, corruption strategies, and built-in task data. |
| [`evaluation`](../../../../upstream/CircuitKIT/src/circuitkit/evaluation/), [`applications`](../../../../upstream/CircuitKIT/src/circuitkit/applications/) | Faithfulness pillars and downstream model interventions. |

## Representative execution: EAP-IG node discovery

1. `quick.discover(model, task, ...)` validates the shortcut arguments, builds a nested configuration, and calls `api.discover_circuit(config, _model=model)` to avoid reloading the supplied TransformerLens model.
2. `discover_circuit` bootstraps built-in tasks, merges and validates config, resolves the task, and prepares model hook flags. The task supplies a dataloader and metric.
3. For EAP, `Graph.from_model` builds a graph and `attribute_node` computes attribution using the model, data, metric, method, and IG step count.
4. The engine converts scores into `CircuitScores`, writes score sidecars, selects low-scoring nodes according to target sparsity and scope, and writes and returns the node list.
5. `quick.discover` loads the artifact and score sidecars into a `Circuit`, using the in-memory returned list for its nodes. The list represents **nodes selected for pruning**, whereas scores are separately required by several consumers.

These steps are visible in [`quick.py`: `build_discovery_config`, `discover`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py) and [`api.py`: `discover_circuit`](../../../../upstream/CircuitKIT/src/circuitkit/api.py).

## Integration implications

**Observed:** The in-process discovery shortcut accepts a TransformerLens `HookedTransformer`, not an arbitrary Hugging Face or PyTorch model object. Importing CircuitKIT installs a process-wide TransformerLens patch hook, and importing TransformerLens first can raise an error. Discovery and some downstream workflows rely on saved artifacts and score sidecars. See [`quick.py`: `load_model`, `discover`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py) and [`_tl_patches/__init__.py`: `install`](../../../../upstream/CircuitKIT/src/circuitkit/_tl_patches/__init__.py).

**Inference:** A separate worker process may be a useful integration boundary if the host already imports TransformerLens, needs incompatible dependencies, or needs isolation from CircuitKIT's global logging and registry state. This architecture has not been implemented or validated in PostTraining_MI.
