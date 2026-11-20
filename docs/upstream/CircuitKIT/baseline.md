# CircuitKIT baseline and validation status

## Inspection baseline

- Inspected checkout: upstream commit `601a5d392bab32aa600de5db12abea1cd6b2b6ec`; package version `0.2.4` in [`src/circuitkit/__init__.py`](../../../../upstream/CircuitKIT/src/circuitkit/__init__.py).
- **Verified by source inspection:** the declared dependencies, interfaces, test organization, import hook, and example entry points described below exist in the checkout.
- **Not verified by execution:** installation, dependency resolution, tests, examples, model downloads, GPU operation, numerical outputs, and integration with PostTraining_MI. No benchmark or compatibility claim should be inferred from inspection alone.

## Installation and dependencies

[`pyproject.toml`](../../../../upstream/CircuitKIT/pyproject.toml) uses setuptools and declares Python `>=3.10`, `torch>=2.13.0`, `transformers>=5.15,<6`, `huggingface-hub>=1.5,<3`, and `transformer-lens==3.8.0`. The base dependency set also includes scientific, plotting, NLP, CLI, and pruning packages. The repository uses a `src` layout; its examples describe editable installation, for example `pip install -e .`. Installation was not attempted.

Optional extras include `dev` for pytest and development tools; `benchmarks` for `lm-eval` and datasets; `quantization` for `optimum-quanto`; `cdt` for Captum, LIME, and SHAP; and `gpu-cu126` with CUDA 12.6 Torch/torchvision pins. The `pruning` extra documents a separate manual LLM-Pruner checkout for particular scripts. Individual optional workflows may have further requirements; consult the relevant implementation. See [`pyproject.toml`](../../../../upstream/CircuitKIT/pyproject.toml).

**Documented environment conflict:** [`ENVIRONMENT.md`](../../../../upstream/CircuitKIT/ENVIRONMENT.md) records an experimental NeMo environment with Python 3.12, CUDA 13.0.1, an NVIDIA Torch 2.9 build, and Transformers 4.57.6. These differ from the current package metadata. It is a recorded experiment environment, not evidence that it satisfies this checkout's declared install constraints. Resolve and test the intended dependency set before combining it with other repositories.

CPU use is supported for small examples. Actual memory and runtime depend on model size, activations, gradients, hooks, batch size, and IG steps. The environment document records an H200 for large experiments; this is not a minimum requirement. Model and dataset access may require network access or populated local caches; gated models require appropriate Hugging Face credentials. The patch hook targets TransformerLens 3.8.0 and must be installed before TransformerLens is imported. See [`_tl_patches/__init__.py`](../../../../upstream/CircuitKIT/src/circuitkit/_tl_patches/__init__.py).

## Tests and examples present

The repository contains unit, integration, backend compatibility, data, corruption, application, and visualization tests. [`tests/conftest.py`](../../../../upstream/CircuitKIT/tests/conftest.py) tags slow, network, and gated tests; the fast tier sets Hugging Face offline environment variables. [`pytest.ini`](../../../../upstream/CircuitKIT/pytest.ini) contains the default selection and markers. The repository lists `pytest tests/` and narrower category commands in [`tests/README.md`](../../../../upstream/CircuitKIT/tests/README.md); heavyweight and gated tests require deliberate selection and suitable resources.

Examples include [`02-discover-python-api.py`](../../../../upstream/CircuitKIT/examples/02-discover-python-api.py), [`07-pipeline.py`](../../../../upstream/CircuitKIT/examples/07-pipeline.py), and [`08-custom-data.py`](../../../../upstream/CircuitKIT/examples/08-custom-data.py). Their presence is not a passing test result.

## Known limits and next validation

- The [algorithm registry](../../../../upstream/CircuitKIT/src/circuitkit/backends/__init__.py) labels several EAP variants research quality, with limited stated validation. Algorithm and architecture support cannot be assumed to generalize to the target model.
- Some discovery algorithms have narrower node/neuron-level support. Flat pruning masks weights and retains tensor shapes; it should not be assumed to provide physical parameter removal by itself. See [`api.py`](../../../../upstream/CircuitKIT/src/circuitkit/api.py) and [`quick.py`](../../../../upstream/CircuitKIT/src/circuitkit/quick.py).
- Integration should verify dependency compatibility, import order, a small representative discovery and evaluation, score-sidecar preservation, and behavior on the actual target model and dataset. These are proposed checks, not completed validation.
