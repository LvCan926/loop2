"""Prime-only scientific QA Loop². Invoke through loop2.sh in the Prime checkout."""

import argparse
import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

from protocol import schedule, select_prompts
from runtime import (
    BASE,
    BIN,
    REPO,
    inference,
    json_write,
    model_files,
    policy_assets,
    read_config,
    reload_policy,
    run,
    sample,
    write_config,
)


def rl_config(out, work, end, previous=None, *, online_eval=True):
    cfg = read_config(BASE / "rl.toml")
    cfg.update(max_steps=end, output_dir=str(work))
    cfg["run"]["name"] = "science"
    cfg["ckpt"].update(interval=end, keep_interval=end, keep_last=1, output_dir=str(out / "state"))
    if not online_eval:
        cfg["orchestrator"].pop("eval", None)
    if previous:
        cfg["resume"] = {"dir": previous["rl_checkpoint"]}
        cfg["trainer"]["resume_model_weights"] = str(Path(previous["update"]) / "trainer")
    return cfg


def train_rl(out, end, steps, previous, online_eval=True):
    # A fresh run directory forces Prime to synchronize inference with the startup
    # broadcast, including when the RL step number is reused after distillation.
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="science-loop2-rl-") as scratch:
        work = Path(scratch)
        cfg = rl_config(out, work, end, previous, online_eval=online_eval)
        write_config(out / "rl.toml", cfg)
        tree = work / "science"
        try:
            run(
                [BIN / "rl", "@", out / "rl.toml", "@", BASE / "env.toml"],
                out / "rl.log",
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"},
            )
        finally:
            for name in ("logs", "configs", "monitors"):
                if (tree / name).exists():
                    shutil.copytree(tree / name, out / name, symlinks=True)
        ck = out / "state/checkpoints" / f"step_{end}"
        for part in ("trainer/.metadata", "orchestrator/progress.pt"):
            if not (ck / part).is_file():
                raise ValueError(f"Incomplete RL checkpoint {ck}")
        src = tree / "broadcasts" / f"step_{end}"
        if not (src / ".finished").is_file():
            raise ValueError("Missing final Prime broadcast")
        policy = out / "policy"
        policy_assets(Path(cfg["model"]["name"]), policy, 4)
        weights = model_files(src)
        if not weights:
            raise ValueError("Empty final Prime broadcast")
        for item in weights:
            shutil.copyfile(item, policy / item.name)
    batches = select_prompts(out / "monitors/file/traces", steps) if steps else []
    json_write(out / "prompts.json", batches)
    return {"policy": str(policy), "rl_checkpoint": str(ck), "batches": str(out / "prompts.json")}


def train_opd(out, rl, previous, block):
    from transformers import AutoTokenizer

    cfg = read_config(BASE / "rl.toml")
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"]["name"])
    post = Path(rl["policy"])
    pre = Path(previous["policy"] if previous else cfg["model"]["name"])
    weights = Path(rl["rl_checkpoint"]) / "trainer"
    opt = Path(previous["update"]) / "opd-optimizer.pt" if previous else None
    batches = json.loads(Path(rl["batches"]).read_text())
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm", prefix="science-loop2-opd-") as scratch,
        inference(out / "shallow", post, depth=1) as served,
    ):
        for i, prompts in enumerate(batches, 1):
            index = block * len(batches) + i
            if i > 1:
                reload_policy(weights.parent / "policy", index - 1)
            rows = sample(served, prompts, index, tokenizer, expected_version=index - 1 if i > 1 else None)
            trace = out / f"rollouts-{i}.json"
            json_write(trace, rows)
            update = out / "update" if i == len(batches) else Path(scratch) / f"update-{i}"
            cmd = [
                BIN / "torchrun",
                "--standalone",
                "--nproc-per-node=4",
                "--module",
                "prime_rl.trainer.loop2",
                "--pre",
                pre,
                "--post",
                post,
                "--weights",
                weights,
                "--rollouts",
                trace,
                "--output",
                update,
            ]
            settings = cfg["trainer"]["optim"]
            cmd.extend(
                [
                    "--lr",
                    settings["lr"],
                    "--weight-decay",
                    settings["weight_decay"],
                    "--max-norm",
                    settings["max_norm"],
                ]
            )
            if opt:
                cmd += ["--optimizer", opt]
            trainer_env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "4,5,6,7",
                "PYTHONPATH": str(REPO / "validation/dory-transformers") + ":" + os.environ["PYTHONPATH"],
            }
            run(cmd, out / f"trainer-{i}.log", env=trainer_env)
            policy_assets(post, update / "policy", 4)
            if not (update / "trainer/.metadata").is_file():
                raise ValueError(f"Incomplete OPD checkpoint {update}")
            shutil.copyfile(update / "metrics.json", out / f"metrics-{i}.json")
            weights, opt = update / "trainer", update / "opd-optimizer.pt"
    return {
        "policy": str(out / "update/policy"),
        "update": str(out / "update"),
        "rl_checkpoint": rl["rl_checkpoint"],
    }


def stage(root, label, action, *args):
    marker = root / f"{label}.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    attempt = Path(tempfile.mkdtemp(prefix=label + "-", dir=root))
    result = action(attempt, *args)
    json_write(marker, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "train", "evaluate", "all"])
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="one RL step, one OPD update, and one resumed RL step"
    )
    args = parser.parse_args()
    root = args.output.resolve()
    blocks = schedule(args.smoke)
    if args.action == "plan":
        print(json.dumps(blocks, indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = {"blocks": [list(b) for b in blocks], "grpo_baseline": str(BASE)}
        if (root / "plan.json").exists() and json.loads((root / "plan.json").read_text()) != spec:
            raise ValueError("Output directory belongs to another schedule")
        if args.action in ("train", "all"):
            json_write(root / "plan.json", spec)
            previous = None
            for block, (_, end, steps) in enumerate(blocks):
                rl = stage(root, f"rl-{end:03}", train_rl, end, steps, previous, not args.smoke)
                if steps:
                    previous = stage(root, f"opd-{end:03}", train_opd, rl, previous, block)
        if args.action in ("evaluate", "all"):
            from evaluate import evaluate_all

            evaluate_all(root, blocks, stage)


if __name__ == "__main__":
    main()
