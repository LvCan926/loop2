#!/usr/bin/env bash
# Two downward-only rounds on the original Loop2 backend, plus a matched second RL update.
set -euo pipefail
umask 077
run=$(realpath "${1:?prepared run directory}")
here=$(cd "$(dirname "$0")" && pwd)
legacy=$HOME/loop2
prime=$HOME/prime-rl-loop2
base=$HOME/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
runtime=$HOME/.cache/loop2-setup/ifbench-dory
trainpy=$HOME/loop2_origin/.venv/bin/python
cd "$legacy"
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} MAX_JOBS=6
export PATH="$CUDA_HOME/bin:$PATH"
export GRPO_TRIM_PADDING=1 GRPO_DEFER_GRADIENT_SYNC=1 GRPO_FUSE_LOGPROB_DIAGNOSTICS=1
export FULL_VOCAB_KL_CHUNK_TOKENS=128
export OPD_PROBE_FILE="$run/probe16.json"
exec 9>"$run/pilot.lock"
flock -n 9 || exit 1

phase(){
    local name=$1 model=$2 batch=$3 depth=$4 samples=$5 seed=$6
    shift 6
    local dir="$run/$name" pids=() status=0
    mkdir -p "$dir"
    echo "$(date -Is) $name model=$model depth=$depth" >> "$run/phases.log"
    if [[ -s "$dir/updated/.grpo-training.json" && -s "$dir/updated/model.safetensors" && -s "$dir/updated/.grpo-training-state.pt" ]]; then
        cp "$dir/updated/.grpo-training.json" "$dir/training.json"
        return
    fi
    cp "$run/$batch.json" "$dir/train.json"
    if [[ ! -s "$dir/train.scored.jsonl" ]]; then
        for rank in 0 1 2 3; do
            CUDA_VISIBLE_DEVICES="$rank" PYTHONPATH="$legacy/baseline" "$runtime/vllm/venv/bin/python" baseline/rollout.py \
                --stage train --run "$dir" --model "$model" --tokenizer "$base" --rank "$rank" \
                --depth "$depth" --group-size "$samples" --max-tokens 16384 --seed-offset "$seed" \
                --gpu-memory-fraction 0.55 --max-num-seqs 16 --cuda-graphs >"$dir/rollout-$rank.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        ((status == 0))
        PYTHONPATH="$legacy/task_data/if_rlvr/verifier:$runtime/scoring-site" NLTK_DATA="$runtime/nltk_data" \
            "$trainpy" baseline/if_task.py "$dir" train >> "$dir/score.log"
    fi
    "$trainpy" - "$dir" "$samples" "$model" "$depth" <<'PY'
import json,sys
from pathlib import Path
d,n,m,depth=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])
keys={r["key"] for r in json.loads((d/"train.json").read_text())}
rows=[json.loads(l) for l in (d/"train.scored.jsonl").read_text().splitlines()]
assert len(keys)==8 and len(rows)==8*n and {(r["key"],r["sample"]) for r in rows}=={(k,i) for k in keys for i in range(n)}
assert all(r["model"]==m and r["depth"]==depth for r in rows)
PY
    local entry=$1
    shift
    CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$runtime/generation-site" \
        "$trainpy" -m torch.distributed.run --standalone --nproc-per-node=4 "baseline/$entry.py" \
        --run "$dir" --model "$model" --rollouts "$dir/train.scored.jsonl" --gradient-checkpointing "$@" >"$dir/update.log" 2>&1
}

r1="$run/rl1/updated"
o1="$run/opd1/updated"
r2="$run/rl2-after-opd/updated"
phase rl1 "$base" batch1 4 8 0 train_grpo --depth 4 --group-size 8 --optimizer-step 1
phase opd1 "$r1" batch1 1 1 1000000 train_opd --shallow-depth 1 --deep-depth 4 --pre-grpo "$base" --post-grpo "$r1" --alpha 1 --optimizer-step 1 --restore-model-state
phase rl2-after-opd "$o1" batch2 4 8 2000000 train_grpo --depth 4 --group-size 8 --optimizer-step 2 --optimizer-source "$r1"
phase opd2 "$r2" batch2 1 1 3000000 train_opd --shallow-depth 1 --deep-depth 4 --pre-grpo "$o1" --post-grpo "$r2" --alpha 1 --optimizer-step 2 --optimizer-source "$o1"
phase rl2-control "$r1" batch2 4 8 2000000 train_grpo --depth 4 --group-size 8 --optimizer-step 2
for depth in 1 4; do
    for phase_name in rl1 opd1 rl2-after-opd opd2 rl2-control; do
        d="$run/probes/d$depth/$phase_name"
        if [[ ! -f "$d/.complete" ]]; then
            if [[ -d "$d" ]]; then mv "$d" "$d.incomplete.$(date +%s)"; fi
            bash "$here/collect_opd_probe.sh" "$run/$phase_name/updated" "$depth" "$d" 16
            touch "$d/.complete"
        fi
    done
    d="$run/probes/d$depth"
    "$trainpy" "$here/opd_probe.py" --post-grpo "$d/rl1/train.scored.jsonl" --post-opd "$d/opd1/train.scored.jsonl" \
        --next-rl-with-opd "$d/rl2-after-opd/train.scored.jsonl" --next-rl-control "$d/rl2-control/train.scored.jsonl" > "$d/paired.json"
    "$trainpy" "$here/opd_probe.py" --post-grpo "$d/rl2-after-opd/train.scored.jsonl" --post-opd "$d/opd2/train.scored.jsonl" > "$d/second-opd.json"
done

"$trainpy" - "$run" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def load(path):
    return json.loads(path.read_text())
def inputs(phase):
    with (root/phase/"train.scored.jsonl").open() as stream:
        return {(r["key"], r["sample"]): r["seed"] for r in map(json.loads, stream)}
assert inputs("rl2-control") == inputs("rl2-after-opd")
phases = {name: load(root/name/"training.json") for name in
          ("rl1", "opd1", "rl2-after-opd", "opd2", "rl2-control")}
for name in ("rl1", "rl2-after-opd", "rl2-control"):
    assert phases[name]["residual_feedback_active"] is False
for name in ("opd1", "opd2"):
    assert phases[name]["objective"] == "residual_opd" and phases[name]["residual_alpha"] == 1.0
result = {"updates": phases, "holdout": {}}
for depth in (1, 4):
    directory = root/"probes"/f"d{depth}"
    result["holdout"][depth] = {"first_opd_and_next_rl":load(directory/"paired.json"),
                               "second_opd":load(directory/"second-opd.json")}
tmp = root/"summary.json.tmp"
tmp.write_text(json.dumps(result, indent=2)+"\n")
tmp.replace(root/"summary.json")
PY_SUMMARY
