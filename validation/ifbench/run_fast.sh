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
    shift 2
    args=()
    if [[ $action == resume ]]; then
        step=${1:?Explicit checkpoint step required}
        shift
        test -s "$root/ifbench-grpo-fast/checkpoints/step_$step/trainer/.metadata"
        test -s "$root/ifbench-grpo-fast/checkpoints/step_$step/orchestrator/progress.pt"
        cmp "$data/manifest.json" "$root/manifest.json"
        args+=(--resume.step "$step")
    else
        mkdir -p "$root"
        cat > "$root/env.toml" <<CONFIG
[trainer.env_vars]
PYTHONPATH = "$PYTHONPATH"
[orchestrator.env_vars]
PYTHONPATH = "$PYTHONPATH"
NLTK_DATA = "$NLTK_DATA"
CONFIG
        cp "$data/manifest.json" "$root/"
    fi
    if [[ $action == check ]]; then
        args+=(--dry-run)
    fi
    uv run --no-sync rl @ "$here/train_fast.toml" @ "$root/env.toml" --output-dir "$root" "${args[@]}" "$@"
    if [[ $action == check ]]; then
        exec uv run --no-sync eval @ "$here/eval.toml" --model "$base" --output-dir "$root" --dry-run
    fi
    last=$(ls -d "$root"/ifbench-grpo-fast/checkpoints/step_* 2>/dev/null | sed "s|.*/step_||" | sort -n | tail -1)
    if [[ -n "${last:-}" && -f "$root/ifbench-grpo-fast/broadcasts/step_$last/.finished" ]]; then
        src="$root/ifbench-grpo-fast/broadcasts/step_$last"
        dst="$root/policy-step-$last"
        mkdir -p "$dst"
        cp "$base"/{config.json,generation_config.json,tokenizer.json,tokenizer_config.json,chat_template.jinja,special_tokens_map.json} "$dst/"
        cp --reflink=auto "$src"/model* "$dst/"
        exec bash "$here/run.sh" eval "$dst" "$root"
    fi
    ;;
*) echo "Usage: $0 prepare | check NEW_DIR | train NEW_DIR [EXTRA_ARGS...] | resume RUN_DIR STEP [EXTRA_ARGS...] | report EVAL_DIR" >&2; exit 2 ;;
esac
