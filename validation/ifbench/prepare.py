"""Prepare one fixed IF-RLVR schedule, a held-out split, and the official IFBench test."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from loop2_ifbench.legacy_scoring import prepare

HOME = Path.home()
PROJECT = HOME / "prime-rl-loop2"
OLD = Path("/mnt/afs/can.lv/loop2-runs/if-grpo-loop4-n8-32p-100s-20261126-002101")
SOURCE = HOME / "loop2/task_data/if_rlvr"
OFFICIAL = HOME / "loop2_origin/data/ifbench/IFBench_repo"
DATA = PROJECT / "validation/assets/ifbench-100"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    dest = parser.parse_args().output
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        prepare(SOURCE, OFFICIAL, work, 3264, 300)
        rows = json.loads((work / "train.json").read_text())
        test = json.loads((work / "valid.json").read_text())
        if rows[:3200] != json.loads((OLD / "train.json").read_text()) or test != json.loads((OLD / "valid.json").read_text()):
            raise ValueError("The pinned training pool or official test set has changed")
        if len({r["prompt"].strip() for r in rows + test}) != 3564:
            raise ValueError("Duplicate prompts between training, validation or test")
        target = work / "prepared"
        target.mkdir()
        # 过滤超长 prompt：4096 + max_completion 8192 = 12288 上下文上限
        from transformers import AutoTokenizer

        _tok = AutoTokenizer.from_pretrained(PROJECT / "validation/assets/dory-tokenizer",
                                             local_files_only=True)

        def _plen(row):
            return len(_tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=True,
                add_generation_prompt=True, enable_thinking=True, return_dict=False))

        _before = len(rows)
        rows = [r for r in rows if _plen(r) <= 4096]
        print("prompt 长度过滤: %d -> %d 题" % (_before, len(rows)))

        splits = {"train": rows[:3000], "holdout": rows[3000:], "test": test}
        files = {}
        for name, split in splits.items():
            path = target / (name + ".json")
            path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n")
            files[name] = {"count": len(split), "sha256": digest(path)}
        manifest = dict(splits=files, seed=42, train_pool=3200, step_size=8, group_size=8,
                        source=(SOURCE / "versions.txt").read_text().splitlines(),
                        official_test_sha256=digest(OFFICIAL / "data/IFBench_test.jsonl"))
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if dest.exists():
            for path in target.iterdir():
                if digest(path) != digest(dest / path.name):
                    raise ValueError(f"Existing split differs: {dest / path.name}")
        else:
            target.rename(dest)
        print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()
