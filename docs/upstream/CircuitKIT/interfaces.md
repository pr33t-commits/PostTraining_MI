# CircuitKIT interfaces and contracts

Source observations refer to upstream commit `601a5d392bab32aa600de5db12abea1cd6b2b6ec`. No examples below were executed during the investigation. Links assume the sibling `upstream/CircuitKIT` checkout.

## Python entry points

The package root lazily exports the APIs below. The package also declares a `circuitkit` CLI and supports `python -m circuitkit`. See [`__init__.py`](../../../../upstream/CircuitKIT/src/circuitkit/__init__.py), [`pyproject.toml`](../../../../upstream/CircuitKIT/pyproject.toml), and [`__main__.py`](../../../../upstream/CircuitKIT/src/circuitkit/__main__.py).

| Interface | Input and output |
| --- | --- |
| `load_model(name, *, dtype="bfloat16", device=None, algorithm=None, ... )` | Loads and configures a TransformerLens `HookedTransformer`; `name` may be a supported model identifier or local checkpoint. Additional loading kwargs are forwarded. |
| `discover(model, task, *, algorithm="eap-ig", level="node", n_examples=128, batch_size=4, sparsity=0.3, scope="both", output_path="./circuit_discovery_results.pt", **kw)` | Uses the supplied `HookedTransformer` and a registered task; returns a `Circuit`. Extra keywords are merged into the discovery block. |
| `discover_circuit(config, _model=None)` | Accepts a dict or YAML path and returns a raw node list or neuron dict. `_model` is documented as internal; external callers should prefer `discover` for reuse of an existing model. |
| `faithfulness(model, circuit, task, *, pillars=None, n_examples=256, batch_size=16, **kw)` | Requires a circuit carrying node scores; returns `FaithfulnessReport`. Default pillars are patching and ablation; `"all"` requests the full path. |
| `evaluate_circuit(config, pruned_artifact_path=None, scores_path=None, _model=None)` | Loads config and artifact paths and returns a `FaithfulnessReport`; `_model` is internal. |
| `load_circuit(path)` / `load_scores(path, *, scores_path=None)` | The former returns the raw pruning list/dict; the latter returns a rich `Circuit` with available scores and metadata. |
| `prune(model, circuit, *, sparsity=0.3, scope="both", protect_layers=None, inplace=False, ...)` | Masks selected node-level model weights; returns a model. Default operates on a deep copy. |
| `quantize`, `export_checkpoint`, `benchmark`, `selective_finetune`, `visualize_circuit` | Downstream shortcuts; exact model types, optional dependencies, and arguments differ by operation and backend. |
| `Pipeline(model_name, *, task=None, precision="bfloat16", device=None, output_dir="./pipeline_output")` | Stateful workflow with lazy model loading and methods for discovery, evaluation, interventions, export, benchmarking, and visualization. |

See [`quick.py`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py), [`api.py`](../../../../upstream/CircuitKIT/src/circuitkit/api.py), and [`pipeline.py`](../../../../upstream/CircuitKIT/src/circuitkit/pipeline.py) for complete signatures and constraints.

Example integration shape:

```python
# CircuitKIT must be imported before transformer_lens in this process.
import circuitkit as ck

model = ck.load_model("gpt2", dtype="float32", device="cpu")
circuit = ck.discover(model, "ioi", n_examples=32, batch_size=2,
                      ig_steps=2, output_path="./results/ioi.pt")
report = ck.faithfulness(model, circuit, "ioi", n_examples=32)
```

## Configurations and data

- Core discovery takes a dict or YAML with `model`, `discovery`, `pruning`, and output settings. `load_and_validate_config` merges defaults and validates values; options can be algorithm-specific. See [`utils/config.py`](../../../../upstream/CircuitKIT/src/circuitkit/utils/config.py) and [`examples/02-discover-python-api.py`](../../../../upstream/CircuitKIT/examples/02-discover-python-api.py).
- `Pipeline.from_custom_data` accepts a CSV path and format-string templates. `clean_prompt` and `clean_answer` are required; paired algorithms need `corrupt_prompt` and `corrupt_answer`. Applicable clean-only algorithms can omit the corrupt pair. See [`pipeline.py`](../../../../upstream/CircuitKIT/src/circuitkit/pipeline.py) and [`examples/08-custom-data.py`](../../../../upstream/CircuitKIT/examples/08-custom-data.py).
- `ContrastiveRecord` holds `record_id`, clean prompt and answer, optional corrupt prompt and answer, contrast source, metadata, and optional named character spans. `NormalizedDataset` wraps records. See [`data/normalized.py`](../../../../upstream/CircuitKIT/src/circuitkit/data/normalized.py).
- Node-level pruning artifacts are lists of node names; neuron-level artifacts are dictionaries with `mlp`, `heads`, and `_meta`. `load_circuit` uses `torch.load(..., map_location="cpu", weights_only=True)`. Score sidecars include a JSON `CircuitScores` representation and a legacy `_scores.pt` representation. The JSON stores task, model, algorithm, level, nonnegative scores, timestamp, version, discovery config, and optional signed scores, plus interoperability fields. See [`api.py`](../../../../upstream/CircuitKIT/src/circuitkit/api.py) and [`artifacts/scores.py`](../../../../upstream/CircuitKIT/src/circuitkit/artifacts/scores.py).
- `FaithfulnessReport` exposes optional patching and ablation scores, pillar result dictionaries, and metadata; consumers should handle missing or invalid values. See [`evaluation/report.py`](../../../../upstream/CircuitKIT/src/circuitkit/evaluation/report.py).

## State and side effects

Importing CircuitKIT installs a `sys.meta_path` hook that patches TransformerLens modules in memory. With the targeted TransformerLens version, importing TransformerLens first causes an `ImportError`; `CIRCUITKIT_TL_MEMORY_PATCH=1` opts into an additional patch. The hook does not change installed source files. [`_tl_patches/__init__.py`: `install`](../../../../upstream/CircuitKIT/src/circuitkit/_tl_patches/__init__.py)

Importing `api.py` changes process-wide warning filters and logger levels. Task registration is process-global and duplicate names are rejected. Discovery may change model config flags, writes artifacts, and may load model or data from Hugging Face or local caches. When configured with a seed, discovery snapshots and restores Python, NumPy, and Torch RNG state. Dashboard mode launches a Streamlit subprocess; checkpoint Hub upload is opt-in. See [`api.py`](../../../../upstream/CircuitKIT/src/circuitkit/api.py), [`tasks/registry.py`](../../../../upstream/CircuitKIT/src/circuitkit/tasks/registry.py), and [`quick.py`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py).

## Extension points

- Implement the [`TaskSpec` protocol](../../../../upstream/CircuitKIT/src/circuitkit/tasks/specs.py) and call [`register_task`](../../../../upstream/CircuitKIT/src/circuitkit/tasks/registry.py); names must be unique case-insensitively.
- Implement [`DataAdapter` and register an adapter](../../../../upstream/CircuitKIT/src/circuitkit/data/adapters/base.py), or implement and register a [`CorruptionStrategy`](../../../../upstream/CircuitKIT/src/circuitkit/data/corruption/base.py). A new dataset shape may additionally need enum and detection changes.
- Discovery algorithm dispatch is explicit in [`api.py`](../../../../upstream/CircuitKIT/src/circuitkit/api.py), with names and tiers in [`backends/__init__.py`](../../../../upstream/CircuitKIT/src/circuitkit/backends/__init__.py). Adding an algorithm to the standard path requires internal changes rather than only registering a callable.
- New model architectures may require TransformerLens compatibility, hook/graph integration, and validation; the existing compatibility patches do not establish support for arbitrary architectures.
