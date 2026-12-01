"""Compare matched IF-RLVR held-out rollouts from the same Dory depth."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    scores = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        key = (row["key"], row["sample"])
        if key in scores:
            raise ValueError(f"Duplicate rollout {key} in {path}")
        checks = row.get("constraint_passes", row.get("ifbench_strict"))
        if not checks:
            raise ValueError(f"Missing constraint checks for {key}")
        scores[key] = (
            (row["prompt"], row["depth"], row["seed"], row["instruction_ids"], row["kwargs"]),
            {"constraint_reward": mean(checks), "all_pass": int(all(checks)),
             "truncated": int(row["finish_reason"] == "length"), "thinking_closed": int(row["thinking_closed"]),
             "output_tokens": len(row["response_ids"])},
        )
    if not scores:
        raise ValueError(f"No rollouts in {path}")
    return scores


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("Mismatched probe or response coverage")
    diffs = []
    grouped_rewards = defaultdict(list)
    for key, (signature, old) in before.items():
        actual, new = after[key]
        if signature != actual:
            raise ValueError(f"Unpaired prompt, constraints, depth or seed for {key}")
        diffs.append({k: new[k] - v for k, v in old.items()})
        grouped_rewards[key[0]].append(new["constraint_reward"] - old["constraint_reward"])
    per_prompt = [mean(grouped_rewards[k]) for k in sorted(grouped_rewards)]
    if len({len(group) for group in grouped_rewards.values()}) != 1:
        raise ValueError("Probe prompts must have the same response count")
    rng = random.Random(42)
    bootstrap = sorted(sum(rng.choices(per_prompt, k=len(per_prompt))) / len(per_prompt) for _ in range(2000))
    return {"responses": len(diffs), "prompts": len({k[0] for k in before}),
            "constraint_reward_delta_paired_ci95": [bootstrap[49], bootstrap[1949]],
            "delta": {k: mean(row[k] for row in diffs) for k in diffs[0]},
            "all_pass_gained": sum(row["all_pass"] > 0 for row in diffs),
            "all_pass_lost": sum(row["all_pass"] < 0 for row in diffs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post-grpo", type=Path, required=True)
    parser.add_argument("--post-opd", type=Path, required=True)
    parser.add_argument("--next-rl-with-opd", type=Path)
    parser.add_argument("--next-rl-control", type=Path)
    args = parser.parse_args()
    if args.next_rl_control and not args.next_rl_with_opd:
        parser.error("The next-RL comparison needs both branches")
    start, opd = read(args.post_grpo), read(args.post_opd)
    report = {"immediate_opd": compare(start, opd)}
    if args.next_rl_with_opd:
        after = read(args.next_rl_with_opd)
        report["rl_after_opd"] = compare(opd, after)
        if args.next_rl_control:
            control = read(args.next_rl_control)
            report["rl_without_opd"] = compare(start, control)
            report["after_equal_rl_updates"] = compare(control, after)
            report["difference_in_rl_gains"] = {
                k: v - report["rl_without_opd"]["delta"][k]
                for k, v in report["rl_after_opd"]["delta"].items()
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
