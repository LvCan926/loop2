import argparse
import ast
import json
import random
from pathlib import Path

from task_io import final_answer, read_rollout_shards, save_scores


def parse_constraints(label):
    parsed = ast.literal_eval(label)[0]
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    keys = parsed["instruction_id"]
    arguments = parsed["kwargs"]
    if not keys or len(keys) != len(arguments):
        raise ValueError("Incomplete IF-RLVR labels")
    return keys, arguments


def prepare(data, ifbench, run, train_count, eval_count):
    import pyarrow.parquet as pq

    test = [json.loads(line) for line in (ifbench / "data/IFBench_test.jsonl").read_text().splitlines()]
    if not 0 < eval_count <= len(test):
        raise ValueError("IFBench evaluation size exceeds the test split")
    held_out = {row["prompt"].strip() for row in test}
    table = pq.read_table(data / "train-00000-of-00001.parquet",
                          columns=["key", "messages", "ground_truth"])
    with (data / "versions.txt").open() as versions:
        source = versions.read()
    order = list(range(table.num_rows))
    random.Random(42).shuffle(order)
    selected = []
    seen = set()
    for index in order:
        row = table.slice(index, 1).to_pylist()[0]
        messages = row["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user":
            continue
        prompt = messages[0]["content"]
        normalized = prompt.strip()
        if not normalized or normalized in held_out or normalized in seen:
            continue
        keys, kwargs = parse_constraints(row["ground_truth"])
        selected.append({"id": str(index), "key": f"train/{index}", "prompt": prompt,
                         "source_id": row["key"], "instruction_ids": keys, "kwargs": kwargs})
        seen.add(normalized)
        if len(selected) == train_count:
            break
    if len(selected) != train_count:
        raise ValueError("Insufficient distinct IF-RLVR training prompts")

    test = random.Random(43).sample(test, eval_count) if eval_count < len(test) else test
    evaluation = [{"id": str(row["key"]), "key": f"valid/{row['key']}", "prompt": row["prompt"],
                   "instruction_ids": row["instruction_id_list"], "kwargs": row["kwargs"]}
                  for row in test]
    for name, rows in (("train", selected), ("valid", evaluation)):
        (run / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    (run / "if-rlvr-source.txt").write_text(source)


def training_reward(row, answer, instructions):
    scores = []
    for key, args in zip(row["instruction_ids"], row["kwargs"], strict=True):
        rule = instructions[key](key)
        rule.build_description(**{k: v for k, v in (args or {}).items() if v is not None})
        scores.append(bool(answer.strip() and rule.check_following(answer)))
    return scores


def score(run, stage):
    rows = read_rollout_shards(run, stage)
    if stage == "eval":
        import evaluation_lib
    else:
        from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT

    for row in rows:
        answer, closed = final_answer(row)
        row["thinking_closed"] = closed
        if stage == "eval":
            item = evaluation_lib.InputExample(key=row["id"], prompt=row["prompt"],
                instruction_id_list=row["instruction_ids"],
                kwargs=[{k: v for k, v in (rule or {}).items() if v is not None}
                        for rule in row["kwargs"]])
            predictions = {row["prompt"]: answer}
            strict = evaluation_lib.test_instruction_following_strict(item, predictions)
            loose = evaluation_lib.test_instruction_following_loose(item, predictions)
            row["ifbench_strict"] = strict.follow_instruction_list
            row["ifbench_loose"] = loose.follow_instruction_list
            row["reward"] = float(strict.follow_all_instructions)
        else:
            checks = training_reward(row, answer, INSTRUCTION_DICT)
            row["constraint_passes"] = checks
            row["reward"] = sum(checks) / len(checks)
    metrics = None
    if stage == "eval":
        metrics = {}
        for variant in ("strict", "loose"):
            flags = [row[f"ifbench_{variant}"] for row in rows]
            metrics[f"prompt_{variant}"] = sum(all(trial) for trial in flags) / len(flags)
            metrics[f"instruction_{variant}"] = sum(map(sum, flags)) / sum(map(len, flags))
    stats = save_scores(run, stage, rows, metrics)
    (run / f"{stage}.metrics.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("prepare", "train", "eval"))
    p.add_argument("--data", type=Path)
    p.add_argument("--ifbench-repo", type=Path)
    p.add_argument("--train-prompts", type=int, default=8)
    p.add_argument("--valid-prompts", type=int, default=4)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.ifbench_repo, args.run, args.train_prompts, args.valid_prompts)
    else:
        score(args.run, args.action)
