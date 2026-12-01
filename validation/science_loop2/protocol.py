"""Block schedule, prompt provenance and the downward teacher, shared by the Prime stages."""

import json
import subprocess
from collections import Counter, defaultdict, deque
from pathlib import Path


def schedule(smoke=False):
    if smoke:
        return [(0, 1, [1]), (1, 2, [])]
    length, rl, opd = 5, 20, 5
    return [
        (i * rl, (i + 1) * rl, [(i * rl) + (j + 1) * rl // opd for j in range(opd)]) for i in range(length)
    ]


def prompt_tokens(nodes):
    prefix = []
    for node in nodes:
        ids, mask = node["token_ids"], node["mask"]
        if len(ids) != len(mask):
            raise ValueError("Prime trace has inconsistent token and mask lengths")
        if any(mask):
            prefix.extend(ids[: mask.index(True)])
            if not prefix:
                raise ValueError("Empty rollout prefix")
            return prefix
        prefix.extend(ids)
    raise ValueError("Prime trace contains no sampled token")


def select_prompts(traces, steps):
    # With dynamic filtering Prime can draw several 8-group windows for a step.
    # Only the last window yielded this update. Uniform-reward groups were sampled
    # there too, although Prime does not send their zero gradients to the trainer.
    traces = Path(traces)
    trace_groups = {}
    with (traces / "stream.index.jsonl").open() as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["env"] == "nvidia-science-train":
                trace_groups.update((tid, entry["group"]) for tid in entry["trace_ids"])
    windows = {step: deque(maxlen=64) for step in steps}
    effective = {step: set() for step in steps}
    with (traces / "annotations/orchestrator.index.jsonl").open() as stream:
        for line in stream:
            entry = json.loads(line)
            group = trace_groups.get(entry["trace_id"])
            if group is None:
                continue
            info = entry["info"]
            arrival = info.get("arrival", {}).get("step")
            ship = info.get("ship", {}).get("step")
            if arrival in windows:
                windows[arrival].append(group)
            if ship in effective and info.get("effective"):
                effective[ship].add(group)
    selected = {step: set(window) for step, window in windows.items()}
    for step, window in windows.items():
        if (
            len(window) != 64
            or set(Counter(window).values()) != {8}
            or not effective[step]
            or not effective[step] <= selected[step]
        ):
            raise ValueError(f"Could not verify the accepted sampling window for step {step}")
    groups = {step: {} for step in steps}
    for path in sorted((Path(traces) / "stream").glob("*.jsonl*")):
        reader = (
            subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE) if path.suffix == ".zst" else None
        )
        with reader.stdout if reader else path.open("rb") as stream:
            for line in stream:
                episode = json.loads(line)
                work = episode["run"].get("work", {})
                step = work.get("step")
                if work.get("type") != "train" or step not in groups or not episode["ok"]:
                    continue
                if episode["env"]["name"] != "nvidia-science-train":
                    raise ValueError("Unexpected training source")
                group = episode["group"]["id"]
                if group not in selected[step] or group in groups[step]:
                    continue
                trace = episode["traces"][0]
                groups[step][group] = {
                    "group": group,
                    "effective_in_rl": group in effective[step],
                    "row_id": episode["task"]["data"]["row_id"],
                    "prompt": prompt_tokens(trace["nodes"]),
                    "rl_step": step,
                }
        if reader and reader.wait():
            raise ValueError(f"Invalid compressed trace {path}")
    for step, batch in groups.items():
        if len(batch) != 8:
            raise ValueError(f"RL step {step} has {len(batch)} prompt groups, expected 8")
    return [[batch[key] for key in sorted(batch)] for batch in groups.values()]


def question_scores(path):
    groups = defaultdict(list)
    for row in json.loads(Path(path).read_text()).values():
        groups[row["row_id"]].append(row["score"])
    if len(groups) != 198 or any(len(scores) != 8 for scores in groups.values()):
        raise ValueError("Expected 198 questions with 8 responses each")
    return {key: sum(values) / 8 for key, values in groups.items()}
