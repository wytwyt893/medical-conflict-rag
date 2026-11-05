#!/usr/bin/env bash
# Create/install a project-local environment; never load model weights or use GPU.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
MODE="${1:---install}"
case "$MODE" in
    --create-only|--install) ;;
    *) echo 'Usage: bash scripts/prepare_environment.sh [--create-only|--install]' >&2; exit 2 ;;
esac

PROJECT_ENV="$PROJECT_ROOT/artifacts/envs/inference"
export XDG_CACHE_HOME="$PROJECT_ROOT/artifacts/cache/xdg"
export PIP_CACHE_DIR="$PROJECT_ROOT/artifacts/cache/pip"
export UV_CACHE_DIR="$PROJECT_ROOT/artifacts/cache/uv"
export HF_HOME="$PROJECT_ROOT/artifacts/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_TOKEN_PATH="$PROJECT_ROOT/artifacts/cache/auth/hf_token"
export TORCH_HOME="$PROJECT_ROOT/artifacts/cache/torch"
export TRITON_CACHE_DIR="$PROJECT_ROOT/artifacts/cache/triton"
export TMPDIR="$PROJECT_ROOT/artifacts/cache/tmp"
export PYTHONPYCACHEPREFIX="$PROJECT_ROOT/artifacts/cache/python"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_PROGRESS_BAR=off
export UV_HTTP_RETRIES=0
export UV_HTTP_TIMEOUT=60
export UV_NO_PROGRESS=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HOME" \
    "$PROJECT_ROOT/artifacts/cache/auth" "$PYTHONPYCACHEPREFIX"
chmod 700 "$PROJECT_ROOT/artifacts/cache/auth"

BASE_PYTHON="$(python3 -I -B -c 'import pathlib,tomllib; d=tomllib.loads(pathlib.Path("configs/local.toml").read_text()); print(d["environment"]["python_base"])')"
if [[ ! -x "$BASE_PYTHON" ]]; then
    echo 'Configured environment.python_base is not an executable interpreter.' >&2
    exit 1
fi
if [[ ! -f "$PROJECT_ENV/pyvenv.cfg" ]]; then
    if [[ -e "$PROJECT_ENV" ]]; then
        echo 'Environment directory exists without pyvenv.cfg; refusing to overwrite.' >&2
        exit 1
    fi
    "$BASE_PYTHON" -I -B -S -m venv "$PROJECT_ENV"
fi
PROJECT_PYTHON="$PROJECT_ENV/bin/python"
"$PROJECT_PYTHON" -I -B - "$PROJECT_ENV" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
assert sys.version_info[:2] == (3, 11), 'The initial environment requires Python 3.11.'
assert pathlib.Path(sys.prefix).resolve() == root.resolve()
assert sys.prefix != sys.base_prefix
cfg = (root / 'pyvenv.cfg').read_text().lower()
assert 'include-system-site-packages = false' in cfg
print(json.dumps({'environment': str(root), 'python': sys.version.split()[0],
                  'isolated_packages': True, 'model_loading': False, 'gpu_used': False}))
PY
if [[ "$MODE" == '--create-only' ]]; then
    exit 0
fi

"$PROJECT_PYTHON" -I -B -m pip --isolated install \
    --index-url https://pypi.org/simple --only-binary=:all: --retries 0 --timeout 60 \
    --disable-pip-version-check 'uv==0.13.6'
"$PROJECT_ENV/bin/uv" pip install --python "$PROJECT_PYTHON" \
    --index-url https://pypi.org/simple --only-binary=:all: \
    -r envs/inference-requirements.txt
"$PROJECT_PYTHON" -I -B -m pip check

"$PROJECT_PYTHON" -I -B - "$PROJECT_ENV" <<'PY'
import importlib.metadata, json, pathlib, sys
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sentence_transformers import SentenceTransformer
import accelerate, pandas, pysbd, sklearn
assert torch.tensor([1, 2], device='cpu').sum().item() == 3
names = ['torch', 'transformers', 'sentence-transformers', 'peft', 'accelerate',
         'huggingface-hub', 'safetensors', 'numpy', 'pandas', 'scikit-learn',
         'pysbd', 'openai', 'uv']
result = {'status': 'cpu_dependency_checks_passed', 'python': sys.version.split()[0],
          'packages': {name: importlib.metadata.version(name) for name in names},
          'torch_cuda_build': torch.version.cuda, 'model_loading': False,
          'gpu_used': False, 'gpu_inference_verified': False}
pathlib.Path(sys.argv[1], 'environment.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
PY
"$PROJECT_PYTHON" -I -B -m pip freeze --all > "$TMPDIR/inference-requirements.lock"
mv "$TMPDIR/inference-requirements.lock" "$PROJECT_ROOT/envs/inference-requirements.lock"
echo 'CPU dependency checks passed; GPU/model verification remains unapproved and untested.'
