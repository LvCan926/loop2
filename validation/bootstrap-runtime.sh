#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
local_site="$project/.venv/lib/python3.12/site-packages"
runtime="$project/validation/runtime-base"
export UV_PROJECT_ENVIRONMENT="$project/.venv"
export UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export UV_NO_INDEX=1 UV_FIND_LINKS="$project/validation/harness-wheels"
export UV_CACHE_DIR="$project/validation/uv-local-cache" UV_PYTHON_DOWNLOADS=never
export PYTHONDONTWRITEBYTECODE=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PATH="$project/.venv/bin:$runtime/bin:$PATH"
export PYTHONPATH="$local_site:$project/validation/wheel-site:$project/validation/mini-site:$project/src:$project/packages/prime-rl-configs/src:$project/deps/verifiers:$project/deps/verifiers/environments/reverse_text:$project/deps/renderers:$project/deps/pydantic-config/src:$project/deps/prime-kernels:$runtime:$project/validation/legacy-site"
export PYTHONPATH="$project/validation/fa4-site:$project/validation/prime-vllm-dist:$runtime/nvidia_cutlass_dsl/dsl_packages:$PYTHONPATH"
export PYTHONPATH="$project/validation/tasks:$PYTHONPATH"
for source in "$project"/validation/git-src/*; do
    [[ -d "$source" ]] || continue
    export PYTHONPATH="$PYTHONPATH:$source"
done
