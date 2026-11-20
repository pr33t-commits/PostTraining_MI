# SafeTune dependency and validation baseline

Source inspection date: 2026-11-18. This baseline describes the sibling `upstream/SafeTune` checkout, not a verified installation or benchmark result.

## Installation and declared dependencies

[`pyproject.toml`](../../../../upstream/SafeTune/pyproject.toml) declares a setuptools `src/`-layout distribution named `safetune`, version `0.1.12`, requiring Python `>=3.12`. A development installation can be made from the checkout with `pip install -e <path-to-SafeTune>`; installation was not performed during this investigation.

Declared core requirements include PyTorch `>=2.7.0`, Transformers `>=5.15,<6`, datasets `>=2.14,<6`, Accelerate `>=0.24,<2`, PEFT `>=0.6,<1`, bitsandbytes `>=0.41`, and TRL `>=0.12,<1.15`. Other required packages include NumPy, pandas, scikit-learn, Hugging Face Hub, PyYAML, requests, W&B, TensorBoard, `evaluate`, and `lm-eval`. The project file is authoritative for the full list and platform markers.

Optional extras include `dev`, `docs`, `vision`, `viz`, `vllm`, `vllm-lens`, `interpret`, `unsloth`, and `text-metrics`. The `interpret` extra includes TransformerLens; a project-file comment says CircuitKIT is currently installed separately from local source.

The metadata does not pin a universal CUDA toolkit or driver version. Compatible system and CUDA versions depend on the installed framework/backend builds. [`config.py`](../../../../upstream/SafeTune/src/safetune/config.py) can resolve CUDA, MPS, or CPU, but the existence of CPU/MPS resolution does not establish that every method or optional backend supports those devices.

## Resource and service dependencies

Requirements depend on the selected method and checkpoint. [`ReStaTrainer`](../../../../upstream/SafeTune/src/safetune/runner/recover/_layer.py) requires target, base and aligned models loaded simultaneously, although it streams delta tensors. Evaluation can load additional large judge models; [`evaluate.py`](../../../../upstream/SafeTune/src/safetune/instrumentation/evaluate/suite/evaluate.py) lists default WildGuard, HarmBench and Llama Guard judges, some of which can require gated Hugging Face access. Model and dataset downloads need access to their sources and appropriate credentials. Runner utility evaluation may spawn `lm-eval`; API backends may depend on external HTTP services. There is no verified general minimum memory or VRAM figure.

## Existing validation assets

- [`pytest.ini`](../../../../upstream/SafeTune/pytest.ini) configures test discovery and markers including `slow`, `integration`, `gpu`, `unsloth`, `wandb`, and framework-specific markers.
- [`tests/`](../../../../upstream/SafeTune/tests) contains audit, diagnostic, runtime, safety and integration suites, including method-focused and real-model smoke tests.
- [`examples/quickstart/`](../../../../upstream/SafeTune/examples/quickstart) and [`examples/runner/`](../../../../upstream/SafeTune/examples/runner) provide invocation examples. Many examples require model downloads and meaningful compute.
- The package and [feature map](../../../../upstream/SafeTune/docs/reference/feature-map.md) distinguish implementations by paper fidelity; successful execution alone does not establish faithful reproduction or safety effectiveness.

## What was verified

**Observed:** the findings in these documents come from reading repository source, packaging configuration, test inventory, and representative implementations. The initial environment reported Python 3.13.1 and discoverable `torch` and `transformers`, but not `pytest`, `datasets`, or `peft`.

**Not verified:** no dependencies were installed, no tests or runnable examples were executed, and no model, GPU, API, checkpoint, or safety/utility result was validated. Dependency discovery alone does not confirm compatible installed versions. Claims about integration suitability and resource sufficiency require validation in the target environment with the specific models, datasets and methods selected.
