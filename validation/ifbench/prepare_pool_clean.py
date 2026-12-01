"""CPU-only full cleaning, deduplication, and validation of the 95k IF-RLVR pool."""
import ast
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT
from transformers import AutoTokenizer

HOME = Path.home()
PROJECT = HOME / "prime-rl-loop2"
PARQUET = HOME / "loop2/task_data/if_rlvr/train-00000-of-00001.parquet"
OFFICIAL_TEST = HOME / "loop2_origin/data/ifbench/IFBench_repo/data/IFBench_test.jsonl"
CUR_TRAIN = PROJECT / "validation/assets/ifbench-100/train.json"
TOKENIZER_DIR = PROJECT / "validation/assets/dory-tokenizer"
OUT_DIR = Path("/mnt/afs/can.lv/loop2-data/ifbench-pool-clean")


def parse_constraints(label):
    parsed = ast.literal_eval(label)[0]
    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    keys = parsed["instruction_id"]
    arguments = parsed["kwargs"]
    if not keys or len(keys) != len(arguments):
        raise ValueError("Incomplete IF-RLVR labels")
    return keys, arguments


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_rows = [json.loads(l) for l in OFFICIAL_TEST.read_text().splitlines() if l.strip()]
    held_out = {r["prompt"].strip() for r in test_rows}
    held_out_lower = {p.lower() for p in held_out}
    cur_train_prompts = {r["prompt"].strip() for r in json.loads(CUR_TRAIN.read_text())}

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    table = pq.read_table(PARQUET, columns=["key", "messages", "ground_truth"])
    rows_raw = table.to_pylist()
    total = len(rows_raw)

    stats = Counter()
    stats["raw_total"] = total
    seen = set()
    seen_lower = set()
    cleaned = []
    num_constraints_dist = Counter()
    instr_types = Counter()
    prompt_lens = []

    # Deterministic shuffle order (seed=42)
    order = list(range(total))
    random.Random(42).shuffle(order)

    for idx in order:
        row = rows_raw[idx]
        msgs = row["messages"]
        if not msgs or len(msgs) != 1 or msgs[0].get("role") != "user":
            stats["drop_not_single_user"] += 1
            continue
        prompt = msgs[0].get("content") or ""
        norm = prompt.strip()
        if not norm:
            stats["drop_empty"] += 1
            continue
        norm_lower = norm.lower()
        if norm in held_out or norm_lower in held_out_lower:
            stats["drop_in_ifbench_test"] += 1
            continue
        if norm in seen or norm_lower in seen_lower:
            stats["drop_duplicate"] += 1
            continue

        # Validate constraints & verifier build_description
        try:
            keys, kwargs = parse_constraints(row["ground_truth"])
            for k, kw in zip(keys, kwargs, strict=True):
                if k not in INSTRUCTION_DICT:
                    raise KeyError(f"Unknown instruction: {k}")
                rule = INSTRUCTION_DICT[k](k)
                rule.build_description(**{a: v for a, v in (kw or {}).items() if v is not None})
        except Exception:
            stats["drop_invalid_constraint"] += 1
            continue

        # Exact Dory chat template token length
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
            return_dict=False,
        )
        plen = len(ids)
        if plen > 4096:
            stats["drop_too_long_gt_4096"] += 1
            continue

        seen.add(norm)
        seen_lower.add(norm_lower)
        prompt_lens.append(plen)
        num_constraints_dist[len(keys)] += 1
        for k in keys:
            instr_types[k.split(":")[0]] += 1

        cleaned.append({
            "id": str(idx),
            "key": f"train/{idx}",
            "prompt": prompt,
            "source_id": row["key"],
            "instruction_ids": keys,
            "kwargs": kwargs,
            "prompt_tokens": plen,
            "in_cur_3000": norm in cur_train_prompts,
        })

    stats["kept_clean"] = len(cleaned)
    stats["overlap_with_cur_3000"] = sum(1 for r in cleaned if r["in_cur_3000"])
    prompt_lens.sort()
    n = len(prompt_lens)
    len_summary = {
        "min": prompt_lens[0] if n else 0,
        "p50": prompt_lens[n // 2] if n else 0,
        "p90": prompt_lens[int(n * 0.90)] if n else 0,
        "p99": prompt_lens[int(n * 0.99)] if n else 0,
        "max": prompt_lens[-1] if n else 0,
    }

    # Save clean full pool (strip helper fields for PrimeRL taskset compatibility)
    def strip_row(r):
        return {k: r[k] for k in ("id", "key", "prompt", "source_id", "instruction_ids", "kwargs")}

    full_path = OUT_DIR / "candidates_all.json"
    full_path.write_text(json.dumps([strip_row(r) for r in cleaned], ensure_ascii=False) + "\n")

    sub12k_path = OUT_DIR / "candidates_12k.json"
    sub12k_path.write_text(json.dumps([strip_row(r) for r in cleaned[:12000]], ensure_ascii=False) + "\n")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "funnel": dict(stats),
        "prompt_tokens": len_summary,
        "num_constraints_dist": dict(sorted(num_constraints_dist.items())),
        "top_instruction_families": dict(instr_types.most_common(15)),
        "outputs": {
            "candidates_all": {"path": str(full_path), "count": len(cleaned), "sha256": hashlib.sha256(full_path.read_bytes()).hexdigest()},
            "candidates_12k": {"path": str(sub12k_path), "count": min(12000, len(cleaned)), "sha256": hashlib.sha256(sub12k_path.read_bytes()).hexdigest()},
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
