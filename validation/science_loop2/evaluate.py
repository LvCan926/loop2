"""Evaluate staged Dory policies with the completed GRPO run's GPQA protocol."""

import gzip
import json
import random
from pathlib import Path
from statistics import mean

from protocol import question_scores
from runtime import (
    BASE,
    BIN,
    URL,
    inference,
    json_write,
    read_config,
    run,
    sample,
    write_config,
)


def gpqa(out, model):
    with inference(out / "server", model, gpqa=True) as served:
        cfg = read_config(BASE / "gpqa-launch/eval.toml")
        cfg.update(model=str(served), output_dir=str(out))
        cfg["run"]["name"] = "gpqa"
        cfg["client"]["base_url"] = URL + "/v1"
        write_config(out / "eval.toml", cfg)
        run([BIN / "eval", "@", out / "eval.toml"], out / "eval.log")
    result = out / "gpqa"
    run([BIN / "python", BASE / "gpqa-launch/collect.py", result], out / "collect.log")
    scores = result / "episode-scores.json"
    return {"scores": str(scores), "avg8": mean(question_scores(scores).values())}


def science(out, model, depth):
    from loop2_gpqa import extract_answer
    from transformers import AutoTokenizer

    cfg = read_config(BASE / "rl.toml")
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"]["name"])
    with gzip.open(cfg["orchestrator"]["eval"]["source"][0]["env"]["taskset"]["data_path"], "rt") as stream:
        items = json.load(stream)
    prompts = []
    for row in items:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
            return_dict=False,
        )
        prompts.append({"row_id": row["row_id"], "prompt": prompt})
    with inference(out / "server", model, depth=depth) as served:
        rows = sample(served, prompts, 100000, tokenizer)
    answers = {}
    for row, item in zip(rows, items, strict=True):
        pred = extract_answer(tokenizer.decode(row["completion"], skip_special_tokens=False))
        answers[row["row_id"]] = {
            "score": int(pred == item["gold"]),
            "parsed": pred is not None,
            "capped": row["finish_reason"] == "length",
            "tokens": len(row["completion"]),
        }
    if len(answers) != 32:
        raise ValueError("Expected 32 distinct validation questions")
    json_write(out / "answers.json", answers)
    return {"scores": str(out / "answers.json"), "accuracy": mean(r["score"] for r in answers.values())}


def paired(before, after):
    if before.keys() != after.keys():
        raise ValueError("Mismatched question IDs")
    values = [100 * (after[k] - before[k]) for k in sorted(before)]
    rng = random.Random(42)
    boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return {
        "delta_pp": mean(values),
        "question_bootstrap_95_pp": [boot[249], boot[9749]],
        "improved": sum(d > 0 for d in values),
        "declined": sum(d < 0 for d in values),
    }


def evaluate_all(root, blocks, stage):
    labels = [
        f"{kind}-{end:03}" for _, end, steps in blocks for kind in (("rl", "opd") if steps else ("rl",))
    ]
    policies = {name: Path(json.loads((root / (name + ".json")).read_text())["policy"]) for name in labels}
    report, scores, probes = {}, {}, {}
    for name, model in policies.items():
        result = stage(root, "gpqa-" + name, gpqa, model)
        scores[name] = question_scores(result["scores"])
        report[name] = {"gpqa_avg8_pct": 100 * result["avg8"]}
        for depth in (1, 4):
            probe = stage(root, f"science-d{depth}-" + name, science, model, depth)
            rows = json.loads(Path(probe["scores"]).read_text())
            probes[name, depth] = {k: r["score"] for k, r in rows.items()}
            report[name][f"science32_d{depth}_pct"] = 100 * probe["accuracy"]
        json_write(root / "scores.json", report)
    comparisons = {}
    for _, end, steps in blocks:
        if not steps:
            continue
        a, b = f"rl-{end:03}", f"opd-{end:03}"
        comparisons[b] = {"gpqa": paired(scores[a], scores[b])}
        for depth in (1, 4):
            comparisons[b][f"science32_d{depth}"] = paired(probes[a, depth], probes[b, depth])
    baseline = BASE / "gpqa-step-100/episode-scores.json"
    if blocks[-1][1] == 100:
        comparisons["final_vs_grpo100"] = paired(question_scores(baseline), scores[labels[-1]])
    json_write(root / "comparisons.json", comparisons)
