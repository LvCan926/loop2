import json


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def read_rollout_shards(run, stage):
    rows = []
    for rank in range(4):
        path = run / f"{stage}.{rank}.jsonl"
        rows.extend(read_jsonl(path))
    return sorted(rows, key=lambda row: (row["key"], row["sample"]))


def final_answer(row):
    _, boundary, answer = row["completion"].partition("</think>")
    return answer if boundary else "", bool(boundary)


def save_scores(run, stage, rows, extra=None):
    temporary = run / f".{stage}.scored.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(run / f"{stage}.scored.jsonl")
    stats = {
        "stage": stage,
        "trajectories": len(rows),
        "mean_reward": sum(row["reward"] for row in rows) / len(rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
    }
    if extra:
        stats.update(extra)
    print(json.dumps(stats), flush=True)
    return stats
