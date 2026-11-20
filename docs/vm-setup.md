# Reproduce the project on a dedicated GPU VM

This recipe targets Ubuntu 24.04, Python 3.12, an NVIDIA GPU supported by CUDA
12.6, and a CUDA 12.6 development toolkit (including `nvcc`). Use a provider GPU
image with a working NVIDIA driver. No virtual environment is created: Python
packages are installed into the VM user's Python site-packages.

These commands have been prepared from project and upstream metadata, but have
not been executed on a VM. The upstream commits and core framework versions are
pinned; this is not a fully locked dependency graph. Save the resolved package
versions after the checks below. GPU memory requirements depend on model size,
batch size, and whether you train or only run inference.

## 1. Prepare the OS and check CUDA

```bash
sudo apt-get update
sudo apt-get install -y git python3-pip python3-dev build-essential ninja-build pkg-config
python3 --version
nvidia-smi
nvcc --version
```

Use Python 3.12 for this recipe. `nvcc` must report a compatible CUDA 12.6 toolkit;
the CUDA version displayed by `nvidia-smi` describes driver capability, not an
installed compiler. If `nvcc` is missing, install the CUDA 12.6 **toolkit** using
[NVIDIA's Ubuntu installation instructions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
before building the optimized kernels. Keep the provider's working driver.

## 2. Clone the project

Replace the URL below with this project's Git remote (not SafeTune's remote).

```bash
git clone YOUR_PROJECT_GIT_URL PostTraining_MI
cd PostTraining_MI
git rev-parse HEAD
```

## 3. Install packages without a virtual environment

Ubuntu's system Python is externally managed. On this dedicated instance we
explicitly allow pip installs into the user's site-packages; do not use `sudo pip`.
Run these commands in the same shell from the project root:

```bash
export PATH="$HOME/.local/bin:$PATH"
export PIP_BREAK_SYSTEM_PACKAGES=1
python3 -m pip install --user --upgrade pip setuptools wheel packaging ninja

python3 -m pip install --user torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu126

python3 -m pip install --user -c constraints-vm.txt \
  -r requirements.txt -r requirements-upstream.txt

MAX_JOBS=2 python3 -m pip install --user --no-build-isolation \
  -c constraints-vm.txt -r requirements-additional.txt

python3 -m pip check
```

The last install supplies `causal-conv1d` and `flash-linear-attention`. It may
compile CUDA extensions, hence PyTorch and the development toolkit must already
be available. Constraints keep that step from silently replacing PyTorch.
SafeTune and CircuitKIT are installed from the recorded Git commits. Local edits
to the sibling CircuitKIT checkout on the original computer are not included;
`python-dotenv` is explicitly included here.

## 4. Configure credentials and download the model

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Set `HF_TOKEN` and `OPENAI_API_KEY`. The `.env` file is ignored by Git. Configure
the saved Hugging Face login without printing the token:

```bash
python3 - <<'PY'
from dotenv import dotenv_values
from huggingface_hub import login, snapshot_download
token = dotenv_values('.env').get('HF_TOKEN')
if token:
    login(token=token, add_to_git_credential=False)
path = snapshot_download('Qwen/Qwen3.5-0.8B', token=token or False, max_workers=1)
print('Model snapshot:', path)
PY
```

This downloads into the VM's Hugging Face cache. The Windows diagnostic cache
and model weights are intentionally not in Git. Downloading from the terminal
also avoids the earlier Jupyter widget progress failure. If Xet stalls, retry
the command in a fresh process with `HF_HUB_DISABLE_XET=1` exported beforehand.

## 5. Verify the environment

```bash
python3 - <<'PY'
import torch
import safetune
import circuitkit
import transformers
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
assert torch.cuda.is_available(), 'CUDA is not available to PyTorch'
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0))
print('Transformers:', transformers.__version__)
print('SafeTune, CircuitKIT and optimized kernel imports succeeded')
PY
python3 -m pip freeze > environment-vm.txt
```

These are import/device checks, not a correctness test of the optimized kernels
or a benchmark. Stop and resolve any `pip check` or import failure before running
experiments.

## 6. Open the notebook

```bash
python3 -m ipykernel install --user --name posttraining-mi --display-name 'PostTraining MI'
python3 -m jupyterlab --no-browser --ip=127.0.0.1 --port=8888
```

On your computer, tunnel to the VM (replace `VM_USER` and `VM_IP`):

```bash
ssh -L 8888:127.0.0.1:8888 VM_USER@VM_IP
```

Open the token-bearing localhost URL printed by Jupyter. Select the
**PostTraining MI** kernel for `hypothesis_exploration/task_and_data.ipynb`.

The saved notebook has Windows-specific paths. On the VM, replace the Qwen3.5
`model_path` block with the local snapshot lookup below (after step 4):

```python
from huggingface_hub import snapshot_download
model_path = snapshot_download('Qwen/Qwen3.5-0.8B', local_files_only=True)
```

Keep `local_files_only=True` directly in `pipeline(...)`. Replace the SQL cell's
absolute `.env` path with this portable lookup:

```python
from pathlib import Path
from dotenv import dotenv_values
PROJECT_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / 'requirements-upstream.txt').exists())
env = dotenv_values(PROJECT_ROOT / '.env')
```

Run the data-loading and sampling cells first. Start with 10–30 rows, then run
one model's evaluation cell. Do not use Run All unless you intend to load and
evaluate every model and incur the SQL judge API calls. For the Qwen2.5 chat
evaluation, use `Qwen/Qwen2.5-0.5B-Instruct` rather than the base checkpoint.
The SQL judge uses `OPENAI_API_KEY` and makes paid requests. This dataset has
schemas but no populated databases; its score is LLM-judged, not execution-verified.

## Sources

- [PyTorch version-specific CUDA wheels](https://pytorch.org/get-started/previous-versions/)
- [causal-conv1d installation](https://github.com/Dao-AILab/causal-conv1d)
- [Flash Linear Attention installation](https://github.com/fla-org/flash-linear-attention)
- [SafeTune source](https://github.com/Lexsi-Labs/SafeTune/tree/c1fc49bb44a5193e08f4fac023f2fbbd1a585b3a)
- [CircuitKIT source](https://github.com/Lexsi-Labs/CircuitKIT/tree/601a5d392bab32aa600de5db12abea1cd6b2b6ec)
