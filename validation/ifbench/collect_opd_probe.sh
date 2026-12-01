#!/usr/bin/env bash
# Score fresh replies on fixed, held-out IF-RLVR prompts for one checkpoint and depth.
set -euo pipefail
umask 077
model=$(realpath "${1:?model directory required}")
depth=${2:?Dory depth required}
dest=$(realpath -m "${3:?new probe directory required}")
count=${4:-16}
[[ $depth == 1 || $depth == 4 ]]
[[ $count == 16 || $count == 64 ]]
prime=${PRIME_PROJECT:-$HOME/prime-rl-loop2}
legacy=${LOOP2_PROJECT:-$HOME/loop2}
runtime=$HOME/.cache/loop2-setup/ifbench-dory
read -r -a cards <<< "${PROBE_GPUS:-0 1 2 3}"
[[ ${#cards[@]} == 4 ]]
test -s "$model/config.json"
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
cd "$prime"
source validation/bootstrap-runtime.sh
uv run --no-sync python - "$dest" "$count" <<'PY'
import json, os, sys
from pathlib import Path
d, n = Path(sys.argv[1]), int(sys.argv[2])
rows = json.loads(Path(os.environ.get("OPD_PROBE_FILE", "validation/assets/ifbench-100/holdout.json")).read_text())
assert len(rows) >= n and len({r["key"] for r in rows}) == len(rows)
(d/"train.json").write_text(json.dumps(rows[:n], ensure_ascii=False))
PY
pids=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${cards[$rank]}" PYTHONPATH="$legacy/baseline" "$runtime/vllm/venv/bin/python" "$legacy/baseline/rollout.py" \
        --run "$dest" --stage train --rank "$rank" --model "$model" --tokenizer "$prime/validation/assets/dory-loop4" \
        --depth "$depth" --group-size 1 --seed-offset 7700000 --max-tokens 16000 \
        --gpu-memory-fraction 0.65 --max-num-seqs 16 >"$dest/rank-$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0))
export PYTHONPATH="$legacy/baseline:$PYTHONPATH:$legacy/task_data/if_rlvr/verifier:$runtime/scoring-site"
export NLTK_DATA="$runtime/nltk_data"
uv run --no-sync python "$legacy/baseline/if_task.py" "$dest" train
uv run --no-sync python - "$dest" "$count" "$depth" <<'PY'
import json, sys
from pathlib import Path
d, n, depth = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rows = [json.loads(l) for l in (d/"train.scored.jsonl").read_text().splitlines()]
expected = {r["key"] for r in json.loads((d/"train.json").read_text())}
assert len(rows) == n and {r["key"] for r in rows} == expected
assert all(r["depth"] == depth and r["sample"] == 0 for r in rows)
PY
