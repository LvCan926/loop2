#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "${PRIME_PROJECT:-$HOME/prime-rl-loop2}"
source validation/bootstrap-runtime.sh
support="$HOME/.cache/loop2-setup/ifbench-dory"
export PYTHONPATH="$here:$PWD/validation/dory-transformers:$PYTHONPATH:$HOME/loop2/task_data/if_rlvr/verifier:$HOME/loop2_origin/data/ifbench/IFBench_repo:$support/scoring-site"
export NLTK_DATA="$support/nltk_data"
data="$PWD/validation/assets/ifbench-100"
base="$PWD/validation/assets/dory-loop4"
case "${1:-}" in
prepare)
    exec uv run --no-sync python "$here/prepare.py"
    ;;
report)
    exec uv run --no-sync python "$here/report.py" "${2:?Prime eval output directory required}" "$data/test.json"
    ;;
train|check|resume)
    action=$1
    root=$(realpath -m "${2:?New output directory required}")
    args=()
    if [[ $action == resume ]]; then
        step=${3:?Explicit checkpoint step required}
        test -s "$root/ifbench-grpo/checkpoints/step_$step/trainer/.metadata"
        test -s "$root/ifbench-grpo/checkpoints/step_$step/orchestrator/progress.pt"
        cmp "$data/manifest.json" "$root/manifest.json"
        args+=(--resume.step "$step")
    else
        mkdir "$root"
        # Apply the validated synchronous dispatch policy only to this run.
        mkdir -p "$root/code/prime_rl"
        cp -r src/prime_rl/orchestrator "$root/code/prime_rl/"
        patch --batch -s -d "$root/code" -p1 < "$here/strict-window.patch"
        cat > "$root/env.toml" <<CONFIG
[trainer.env_vars]
PYTHONPATH = "$PYTHONPATH"
[orchestrator.env_vars]
PYTHONPATH = "$root/code:$PYTHONPATH"
NLTK_DATA = "$NLTK_DATA"
CONFIG
        cp "$data/manifest.json" "$root/"
    fi
    if [[ $action == check ]]; then
        uv run --no-sync python "$here/verify.py"
        args+=(--dry-run)
    fi
    uv run --no-sync rl @ "$here/train.toml" @ "$root/env.toml" --output-dir "$root" "${args[@]}"
    if [[ $action == check ]]; then
        exec uv run --no-sync eval @ "$here/eval.toml" --model "$base" --output-dir "$root" --dry-run
    fi
    last=$(ls -d "$root"/ifbench-grpo/checkpoints/step_* 2>/dev/null | sed "s|.*/step_||" | sort -n | tail -1)
src="$root/ifbench-grpo/broadcasts/step_$last"
    test -f "$src/.finished"
    dst="$root/policy-step-$last"
    mkdir "$dst"
    cp "$base"/{config.json,generation_config.json,tokenizer.json,tokenizer_config.json,chat_template.jinja,special_tokens_map.json} "$dst/"
    cp --reflink=auto "$src"/model* "$dst/"
    exec bash "$here/run.sh" eval "$dst" "$root"
    ;;
eval)
    model=${2:?Model path or served model id required}
    root=$(realpath -m "${3:?Output parent directory required}")
    mkdir -p "$root"
    test ! -e "$root/ifbench-test" || { echo "Evaluation output already exists" >&2; exit 1; }
    endpoint=${4:-}
    if [[ -z $endpoint ]]; then
        endpoint=http://127.0.0.1:18943/v1
        setsid uv run --no-sync inference @ "$here/infer.toml" --vllm.model "$model" >"$root/ifbench-inference.log" 2>&1 &
        server=$!
        trap 'kill -- "-$server" 2>/dev/null || true; wait "$server" || true' EXIT
        ready=0
        for ((i=0; i<300; i++)); do
            kill -0 "$server" || exit 1
            if curl -fsS --max-time 2 "$endpoint/models" >/dev/null 2>&1; then ready=1; break; fi
            sleep 2
        done
        ((ready)) || { echo "Timed out waiting for the inference server" >&2; exit 1; }
    fi
    uv run --no-sync eval @ "$here/eval.toml" --model "$model" --client.base-url "$endpoint" --output-dir "$root"
    uv run --no-sync python "$here/report.py" "$root/ifbench-test" "$data/test.json"
    ;;
*) echo "Usage: $0 prepare | check NEW_DIR | train NEW_DIR | resume RUN_DIR STEP | eval MODEL OUTPUT_PARENT [ENDPOINT] | report EVAL_DIR" >&2; exit 2 ;;
esac
