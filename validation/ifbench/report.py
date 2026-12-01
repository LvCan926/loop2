"""Summarize one Prime IFBench run, with one response per official prompt."""
import argparse
import json
import subprocess
from pathlib import Path


def summarize(checks):
    result = {}
    for variant in ("strict", "loose"):
        flags = [row[variant] for row in checks]
        result["prompt_" + variant] = sum(map(all, flags)) / len(flags)
        result["instruction_" + variant] = sum(map(sum, flags)) / sum(map(len, flags))
    return result


def episodes(path):
    if path.suffix == ".zst":
        with subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE) as proc:
            yield from map(json.loads, proc.stdout)
            if proc.wait():
                raise ValueError(f"Failed to read {path}")
    else:
        with path.open() as stream:
            yield from map(json.loads, stream)


def collect(run, test):
    expected = {row["key"]: row for row in json.loads(test.read_text())}
    checked = {}
    for path in sorted((run / "monitors/file/traces/stream").glob("*.jsonl*")):
        for episode in episodes(path):
            for trace in episode["traces"]:
                data = trace["task"]["data"]
                key = data["key"]
                row = expected[key]
                if key in checked or any(data[k] != row[k] for k in ("prompt", "instruction_ids", "kwargs")):
                    raise ValueError(f"Duplicate or changed test item: {key}")
                if not trace["ok"]:
                    raise ValueError(f"Failed evaluation for {key}: {trace['id']}")
                flags = trace["info"]["ifbench_constraints"]
                for v in ("strict", "loose"):
                    if len(flags[v]) != len(row["instruction_ids"]) or not all(type(x) is bool for x in flags[v]):
                        raise ValueError(f"Invalid {v} result for {key}")
                if float(all(flags["strict"])) != trace["reward"]:
                    raise ValueError(f"Strict reward mismatch for {key}")
                checked[key] = flags
    if checked.keys() != expected.keys() or len(checked) != 300:
        raise ValueError(f"Incomplete official evaluation: {len(checked)}/300")
    result = dict(prompts=len(checked), constraints=sum(len(c["strict"]) for c in checked.values()),
                  **summarize(checked.values()))
    path = run / "ifbench-summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("test", type=Path)
    args = p.parse_args()
    collect(args.run, args.test)
