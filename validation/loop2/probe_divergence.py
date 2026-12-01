"""Calibrate Loop² First-hit divergence threshold xi on real Dory trajectories.

Computes exact per-token TV(S_t, D_t) between shallow depth d and deep depth K on real
completions and reports hit_rate, hit_pos distribution, and delta_t* across candidate xi.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from prime_rl.loop2.upward import DualDepthScorer


def load_samples_from_stream(
    stream_path: Path,
    max_samples: int,
    max_completion_tokens: int,
    tokenizer_path: Path,
) -> list[tuple[list[int], list[int]]]:
    samples: list[tuple[list[int], list[int]]] = []
    tokenizer = None
    raw_f = None
    if stream_path.suffix == ".zst":
        import zstandard as zstd

        raw_f = stream_path.open("rb")
        f_ctx = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(raw_f), encoding="utf-8")
    else:
        f_ctx = stream_path.open("r", encoding="utf-8")
    try:
        with f_ctx as f:
            for line in f:
                if not line.strip():
                    continue
                ep = json.loads(line)
                traces = ep.get("traces") or []
                if not traces:
                    continue
                nodes = traces[0].get("nodes") or []
                prompt: list[int] = []
                comp: list[int] = []
                found = False
                for node in nodes:
                    ids = node.get("token_ids") or []
                    mask = node.get("mask") or []
                    if ids and len(ids) == len(mask):
                        if any(mask):
                            first = mask.index(True)
                            prompt.extend(ids[:first])
                            comp.extend(tid for tid, m in zip(ids[first:], mask[first:]) if m)
                            found = True
                            break
                        prompt.extend(ids)
                if not found:
                    # Fallback for eval traces where token_ids are omitted: reconstruct from messages
                    user_msg = None
                    asst_msg = None
                    for node in nodes:
                        msg = node.get("message") or {}
                        role = msg.get("role")
                        if role == "user" and user_msg is None:
                            user_msg = msg
                        elif role == "assistant" and asst_msg is None:
                            asst_msg = msg
                    if user_msg and asst_msg:
                        if tokenizer is None:
                            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
                        enc = tokenizer.apply_chat_template(
                            [{"role": "user", "content": user_msg.get("content") or ""}],
                            tokenize=True,
                            add_generation_prompt=True,
                            enable_thinking=True,
                        )
                        prompt = list(enc["input_ids"]) if hasattr(enc, "keys") else list(enc)
                        reasoning = asst_msg.get("reasoning_content") or asst_msg.get("reasoning") or ""
                        content = asst_msg.get("content") or ""
                        text = f"{reasoning}</think>\n{content}" if reasoning else content
                        comp = list(tokenizer.encode(text, add_special_tokens=False))
                        found = bool(prompt and comp)
                if found and prompt and comp:
                    samples.append((prompt, comp[:max_completion_tokens]))
                    if len(samples) >= max_samples:
                        break
    finally:
        if raw_f is not None:
            raw_f.close()
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/home/can.lv/prime-rl-loop2/validation/assets/dory-loop4"))
    p.add_argument("--tokenizer", type=Path, default=Path("/home/can.lv/prime-rl-loop2/validation/assets/dory-tokenizer"))
    p.add_argument("--stream", type=Path, required=True, help="Path to stream/00000.jsonl(.zst) from a rollout/eval run")
    p.add_argument("--max-samples", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--shallow-depth", type=int, default=1)
    p.add_argument("--deep-depth", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attn", default="auto")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    samples = load_samples_from_stream(args.stream, args.max_samples, args.max_tokens, args.tokenizer)
    if not samples:
        raise RuntimeError(f"No valid token trajectories found in {args.stream}")
    print(f"Loaded {len(samples)} trajectories (mean comp len={np.mean([len(c) for _, c in samples]):.0f})")

    scorer = DualDepthScorer.from_checkpoint(
        args.model,
        device=args.device,
        shallow_depth=args.shallow_depth,
        deep_depth=args.deep_depth,
        attn_implementation=args.attn,
    )

    profiles = []
    for i, (prompt, comp) in enumerate(samples):
        tv = scorer.compute_tv_profile(prompt, comp)
        profiles.append(tv)
        print(f"  [{i+1:2d}/{len(samples)}] len={len(tv):4d}  tv_mean={tv.mean():.3f}  tv_p90={np.percentile(tv, 90):.3f}  tv_max={tv.max():.3f}")

    all_tv = np.concatenate(profiles)
    pcts = {f"p{q}": float(np.percentile(all_tv, q)) for q in (50, 75, 90, 95, 99)}
    pcts["mean"] = float(all_tv.mean())
    pcts["max"] = float(all_tv.max())
    print("\nOverall token-level TV(S_t, D_t) distribution:")
    print(json.dumps(pcts, indent=2))

    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    sweep = []
    print("\nFirst-hit calibration sweep:")
    print(f"  {'xi':>5s}  {'hit_rate':>8s}  {'med_pos':>8s}  {'p25_pos':>8s}  {'p75_pos':>8s}  {'mean_delta*':>11s}")
    for xi in thresholds:
        hits = []
        deltas = []
        for tv in profiles:
            idx = np.flatnonzero(tv >= xi)
            if idx.size > 0:
                t = int(idx[0])
                hits.append(t)
                deltas.append(float(tv[t]))
        hit_rate = len(hits) / len(profiles)
        rec = {
            "xi": xi,
            "hit_rate": hit_rate,
            "med_pos": float(np.median(hits)) if hits else -1.0,
            "p25_pos": float(np.percentile(hits, 25)) if hits else -1.0,
            "p75_pos": float(np.percentile(hits, 75)) if hits else -1.0,
            "mean_delta_star": float(np.mean(deltas)) if deltas else 0.0,
        }
        sweep.append(rec)
        print(
            f"  {xi:5.2f}  {hit_rate*100:7.1f}%  {rec['med_pos']:8.1f}  {rec['p25_pos']:8.1f}  "
            f"{rec['p75_pos']:8.1f}  {rec['mean_delta_star']:11.3f}"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"token_tv": pcts, "sweep": sweep, "num_samples": len(samples)}, indent=2))
        print(f"\nSaved probe report to {args.output}")


if __name__ == "__main__":
    main()
