"""Synchronous Downward Residual OPD update (Loop² Section 5.1) using Prime's native Dory.

Supports:
  1. Single-step mode (--rollouts flat JSON list, backward-compatible with test_downward.py).
  2. Multi-step offline/batched mode (--rollouts with --batch-size or list-of-batches).
  3. Multi-step live on-policy mode (--prompts-file + --shallow-infer-url), loading pre/post/student
     once in a single torchrun process and reloading updated student weights into shallow vLLM
     between steps.
  4. Fixed-probe diagnostics per step: shallow Reverse KL & absorption ratio, deep self-drift KL
     D_KL(p_theta^(K) || p_post^(K)), and shallow-vs-deep TV(S_t, D_t) distribution.
  5. Optional intermediate checkpoint saving via --save-steps (e.g. "2,4,8,12") for OPD step sweeps.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import logging
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from prime_rl.loop2.downward import dual_depth_hidden, residual_target, reverse_kl
from prime_rl.trainer.models.dory import DoryForCausalLM
from prime_rl.trainer.utils import setup_torch_distributed
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.weights import save_state_dict
from safetensors.torch import load_file
from transformers import AutoConfig

logger = logging.getLogger(__name__)


def native_model(path, device, attn_implementation: str = "auto"):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    dev = torch.device(device)
    if attn_implementation == "auto":
        attn_implementation = "flash_attention_4" if dev.type == "cuda" else "sdpa"
    with torch.device("meta"):
        model = DoryForCausalLM.from_config(config, attn_implementation=attn_implementation, dtype=torch.bfloat16)
    model.to_empty(device=dev)
    model.init_buffers_post_meta()
    state = {}
    for shard in sorted(Path(path).glob("model*.safetensors")):
        state.update(load_file(str(shard)))
    model.load_state_dict(model.convert_to_prime(state), strict=True)
    return model


def hidden(model, depth, inputs, first):
    model.model.config.n_recurrent_loops = depth
    return model.model(input_ids=inputs).last_hidden_state[0, first:]


def copy_policy_assets(model_dir: Path, dst: Path, depth: int) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        cfg["n_recurrent_loops"] = depth
        (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    for name in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ):
        src = model_dir / name
        if src.exists():
            shutil.copyfile(src, dst / name)


def parse_save_steps(raw: str | list[int] | set[int] | None) -> set[int]:
    if not raw:
        return set()
    if isinstance(raw, (list, set, tuple)):
        return {int(x) for x in raw if int(x) > 0}
    out: set[int] = set()
    for part in str(raw).split(","):
        part = part.strip()
        if part:
            val = int(part)
            if val > 0:
                out.add(val)
    return out


def accumulate(
    student,
    pre,
    post,
    row,
    global_tokens,
    device,
    *,
    alpha: float = 1.0,
    shallow_depth: int = 1,
    deep_depth: int = 4,
    chunk_size: int = 64,
):
    prompt, completion = row["prompt"], row["completion"]
    inputs = torch.tensor([prompt + completion[:-1]], device=device)
    first = len(prompt) - 1
    with torch.no_grad():
        pre_s, pre_d = dual_depth_hidden(pre, inputs, shallow_depth, deep_depth, first=first)
        post_s, post_d = dual_depth_hidden(post, inputs, shallow_depth, deep_depth, first=first)
    output = hidden(student, shallow_depth, inputs, first)
    # Detach at the head so every vocabulary chunk can release its softmax graph
    # immediately. Send the accumulated gradient through the backbone once.
    leaf = output.detach().requires_grad_()
    total = torch.zeros((), device=device)
    for start in range(0, len(completion), chunk_size):
        sl = slice(start, start + chunk_size)
        with torch.no_grad():
            z_pre_d = pre.lm_head(pre_d[sl])["logits"]
            z_pre_s = pre.lm_head(pre_s[sl])["logits"]
            z_post_d = post.lm_head(post_d[sl])["logits"]
            z_post_s = post.lm_head(post_s[sl])["logits"]
            target = residual_target(z_pre_d, z_pre_s, z_post_d, z_post_s, alpha=alpha)
        loss = reverse_kl(student.lm_head(leaf[sl])["logits"], target).sum()
        (loss / global_tokens).backward()
        total += loss.detach()
    output.backward(leaf.grad)
    return total


def prepare_probe_cache(
    probe_rows: list[dict],
    rank: int,
    world_size: int,
    pre,
    post,
    device,
    *,
    shallow_depth: int,
    deep_depth: int,
) -> list[dict]:
    """Precompute pre/post dual-depth hidden states for the fixed probe trajectories (kept on CPU)."""
    cache: list[dict] = []
    with torch.no_grad():
        for row in probe_rows[rank::world_size]:
            prompt, completion = row["prompt"], row["completion"]
            inputs = torch.tensor([prompt + completion[:-1]], device=device)
            first = len(prompt) - 1
            pre_s, pre_d = dual_depth_hidden(pre, inputs, shallow_depth, deep_depth, first=first)
            post_s, post_d = dual_depth_hidden(post, inputs, shallow_depth, deep_depth, first=first)
            cache.append(
                {
                    "inputs": inputs.cpu(),
                    "first": first,
                    "comp_len": len(completion),
                    "pre_s": pre_s.detach().cpu(),
                    "pre_d": pre_d.detach().cpu(),
                    "post_s": post_s.detach().cpu(),
                    "post_d": post_d.detach().cpu(),
                }
            )
    return cache


def evaluate_probe(
    probe_cache: list[dict],
    student,
    pre,
    post,
    device,
    *,
    alpha: float,
    shallow_depth: int,
    deep_depth: int,
    chunk_size: int,
    threshold_xi: float,
    baseline_shallow_rkl: float | None = None,
) -> dict[str, float | int]:
    """Compute exact fixed-probe diagnostics across all ranks without extra peak VRAM."""
    was_training = student.training
    student.eval()
    shallow_rkl_sum = torch.zeros((), device=device, dtype=torch.float64)
    deep_self_kl_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)
    local_tv_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for item in probe_cache:
            inputs = item["inputs"].to(device)
            first = item["first"]
            comp_len = item["comp_len"]
            pre_s = item["pre_s"].to(device)
            pre_d = item["pre_d"].to(device)
            post_s = item["post_s"].to(device)
            post_d = item["post_d"].to(device)
            stu_s, stu_d = dual_depth_hidden(student, inputs, shallow_depth, deep_depth, first=first)
            for start in range(0, comp_len, chunk_size):
                sl = slice(start, start + chunk_size)
                z_pre_d = pre.lm_head(pre_d[sl])["logits"]
                z_pre_s = pre.lm_head(pre_s[sl])["logits"]
                z_post_d = post.lm_head(post_d[sl])["logits"]
                z_post_s = post.lm_head(post_s[sl])["logits"]
                z_target = residual_target(z_pre_d, z_pre_s, z_post_d, z_post_s, alpha=alpha)
                z_stu_s = student.lm_head(stu_s[sl])["logits"]
                z_stu_d = student.lm_head(stu_d[sl])["logits"]

                shallow_rkl_sum += reverse_kl(z_stu_s, z_target).sum().double()
                deep_self_kl_sum += reverse_kl(z_stu_d, z_post_d).sum().double()
                token_count += float(z_stu_s.shape[0])

                p_s = z_stu_s.float().softmax(-1)
                p_d = z_stu_d.float().softmax(-1)
                tv = 0.5 * (p_s - p_d).abs().sum(-1)
                local_tv_chunks.append(tv.cpu().numpy().astype(np.float32))

    student.train(was_training)

    is_dist = dist.is_initialized() and dist.get_world_size() > 1
    if is_dist:
        dist.all_reduce(shallow_rkl_sum)
        dist.all_reduce(deep_self_kl_sum)
        dist.all_reduce(token_count)
        local_tv = np.concatenate(local_tv_chunks) if local_tv_chunks else np.empty((0,), dtype=np.float32)
        gathered: list[np.ndarray | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_tv)
        all_tv = np.concatenate([arr for arr in gathered if arr is not None and arr.size > 0])
    else:
        all_tv = np.concatenate(local_tv_chunks) if local_tv_chunks else np.empty((0,), dtype=np.float32)

    n_tok = max(float(token_count.item()), 1.0)
    probe_rkl = float(shallow_rkl_sum.item() / n_tok)
    deep_self_kl = float(deep_self_kl_sum.item() / n_tok)
    if baseline_shallow_rkl is None:
        absorption = 0.0
    else:
        absorption = float(1.0 - probe_rkl / max(baseline_shallow_rkl, 1e-12))

    if all_tv.size > 0:
        tv_mean = float(all_tv.mean())
        tv_p90 = float(np.percentile(all_tv, 90))
        tv_max = float(all_tv.max())
        tv_ge_xi = float((all_tv >= threshold_xi).mean())
    else:
        tv_mean = tv_p90 = tv_max = tv_ge_xi = 0.0

    return {
        "probe_shallow_rev_kl": probe_rkl,
        "probe_absorption_ratio": absorption,
        "probe_deep_self_kl": deep_self_kl,
        "probe_tv_mean": tv_mean,
        "probe_tv_p90": tv_p90,
        "probe_tv_max": tv_max,
        "probe_tv_ge_xi": tv_ge_xi,
        "probe_tokens": int(round(token_count.item())),
    }


def _sample_shallow_batch(
    infer_url: str,
    served_model: str,
    prompts: list[dict],
    *,
    seed: int,
    eos_token_id: int,
    max_tokens: int = 16384,
) -> list[dict]:
    import httpx
    from renderers.client import parse_generate_response

    base = infer_url.rstrip("/")

    def draw(pair):
        idx, row = pair
        body = {
            "model": served_model,
            "token_ids": row["prompt"],
            "cache_salt": f"opd-{seed}",
            "sampling_params": {
                "max_tokens": max_tokens,
                "temperature": 1.0,
                "top_p": 1.0,
                "seed": seed * 64 + idx,
                "stop_token_ids": [eos_token_id],
            },
        }
        r = httpx.post(f"{base}/inference/v1/generate", json=body, timeout=3600.0)
        r.raise_for_status()
        ch = parse_generate_response(r.content)["choices"][0]
        return {**row, "completion": ch["token_ids"], "finish_reason": ch["finish_reason"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(draw, enumerate(prompts)))


async def _reload_shallow_server(infer_url: str, weights_dir: Path, step: int) -> None:
    from prime_rl.configs.shared import PolicyClientConfig
    from prime_rl.orchestrator.clients import AdminPlane

    base = infer_url.rstrip("/")
    plane = AdminPlane(PolicyClientConfig(base_url=f"{base}/v1"))
    try:
        await plane.update_weights(weights_dir, transport="filesystem", step=step)
    finally:
        for c in plane.clients:
            await c.aclose()


def _save_opd_checkpoint(
    dst: Path,
    *,
    masters: dict[str, torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    student,
    post_dir: Path,
    deep_depth: int,
    stats: dict,
    history: list[dict] | None = None,
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cpu = {n: p.detach().cpu() for n, p in masters.items()}
    dcp.save({"app": {"model": cpu}}, checkpoint_id=dst / "trainer", no_dist=True)
    torch.save({"names": list(masters), "optimizer": optimizer.state_dict()}, dst / "opd-optimizer.pt")
    weights = student.convert_to_hf({n: p.bfloat16() for n, p in cpu.items()})
    save_state_dict(weights, dst / "policy")
    copy_policy_assets(post_dir, dst / "policy", deep_depth)
    (dst / "metrics.json").write_text(json.dumps(stats, indent=2))
    if history is not None:
        (dst / "diagnostics.json").write_text(json.dumps(history, indent=2))


def _load_offline_batches(rollouts_path: Path, batch_size: int | None, max_steps: int | None) -> list[list[dict]]:
    raw = json.loads(rollouts_path.read_text())
    if not raw:
        raise ValueError("Expected non-empty rollouts file")
    if isinstance(raw[0], list):
        batches = raw
    elif batch_size is not None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        batches = [raw[i : i + batch_size] for i in range(0, len(raw), batch_size) if len(raw[i : i + batch_size]) == batch_size]
        if not batches:
            raise ValueError(f"Not enough rollouts ({len(raw)}) for batch_size={batch_size}")
    else:
        batches = [raw]
    if max_steps is not None:
        batches = batches[:max_steps]
    return batches


def main(args):
    setup_logger("INFO")
    setup_torch_distributed(timeout=timedelta(minutes=45))
    rank = get_world().local_rank
    device = torch.device("cuda", rank)
    update(args, rank, device)
    dist.destroy_process_group()


def update(args, rank, device):
    is_dist = dist.is_initialized()
    world_size = dist.get_world_size() if is_dist else 1

    alpha = float(getattr(args, "alpha", 1.0))
    shallow_depth = int(getattr(args, "shallow_depth", 1))
    deep_depth = int(getattr(args, "deep_depth", 4))
    chunk_size = int(getattr(args, "chunk_size", 64))
    attn_impl = str(getattr(args, "attn", "auto"))
    batch_size = getattr(args, "batch_size", None)
    max_steps = getattr(args, "steps", None)
    save_steps = parse_save_steps(getattr(args, "save_steps", ""))
    probe_size = int(getattr(args, "probe_size", 8))
    threshold_xi = float(getattr(args, "threshold_xi", 0.45))

    prompts_file = getattr(args, "prompts_file", None)
    shallow_infer_url = getattr(args, "shallow_infer_url", None)
    served_model = getattr(args, "served_model", None)
    eos_token_id = getattr(args, "eos_token_id", None)
    sample_seed_base = int(getattr(args, "sample_seed_base", 0))
    sample_max_tokens = int(getattr(args, "sample_max_tokens", 16384))
    rollouts_out_dir = getattr(args, "rollouts_out_dir", None)
    reload_step_offset = int(getattr(args, "reload_step_offset", 0))

    live_mode = prompts_file is not None
    if live_mode:
        if not shallow_infer_url or not served_model or eos_token_id is None:
            raise ValueError("--prompts-file requires --shallow-infer-url, --served-model, and --eos-token-id")
        prompt_batches: list[list[dict]] = json.loads(Path(prompts_file).read_text())
        if max_steps is not None:
            prompt_batches = prompt_batches[:max_steps]
        if not prompt_batches:
            raise ValueError("Expected non-empty prompt batches")
        total_steps = len(prompt_batches)
        offline_batches = None
    else:
        if getattr(args, "rollouts", None) is None:
            raise ValueError("Must provide either --rollouts or --prompts-file")
        offline_batches = _load_offline_batches(Path(args.rollouts), batch_size, max_steps)
        prompt_batches = None
        total_steps = len(offline_batches)

    pre = native_model(args.pre, device, attn_implementation=attn_impl).eval().requires_grad_(False)
    post = native_model(args.post, device, attn_implementation=attn_impl).eval().requires_grad_(False)
    student = native_model(args.post, device, attn_implementation=attn_impl).train()
    student.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # The FP32 master also preserves sub-BF16 changes when handing the result to GRPO.
    masters = {name: torch.nn.Parameter(p.detach().float()) for name, p in student.named_parameters()}
    template = {"app": {"model": {name: p.detach() for name, p in masters.items()}}}
    dcp.load(template, checkpoint_id=args.weights, no_dist=True)

    def sync_student_from_masters() -> None:
        with torch.no_grad():
            for name, param in student.named_parameters():
                param.copy_(masters[name])

    sync_student_from_masters()

    optimizer = torch.optim.AdamW(
        list(masters.values()), lr=args.lr, weight_decay=args.weight_decay, fused=torch.device(device).type == "cuda"
    )
    if args.optimizer:
        state = torch.load(args.optimizer, map_location="cpu", weights_only=True, mmap=True)
        if list(masters) != state["names"]:
            raise ValueError("OPD optimizer parameter order changed")
        optimizer.load_state_dict(state["optimizer"])
        del state

    probe_cache: list[dict] | None = None
    baseline_probe_rkl: float | None = None
    history: list[dict] = []
    final_stats: dict | None = None

    reload_tmp_ctx = tempfile.TemporaryDirectory(dir="/dev/shm", prefix="loop2-opd-reload-") if (live_mode and rank == 0) else None
    reload_root = Path(reload_tmp_ctx.name) if reload_tmp_ctx is not None else None

    try:
        for step_idx in range(1, total_steps + 1):
            if live_mode:
                assert prompt_batches is not None
                if step_idx > 1:
                    if rank == 0:
                        assert reload_root is not None
                        step_reload_dir = reload_root / f"step_{step_idx - 1}"
                        cpu = {n: p.detach().cpu().bfloat16() for n, p in masters.items()}
                        hf_w = student.convert_to_hf(cpu)
                        save_state_dict(hf_w, step_reload_dir)
                        copy_policy_assets(Path(args.post), step_reload_dir, shallow_depth)
                        asyncio.run(
                            _reload_shallow_server(
                                shallow_infer_url,
                                step_reload_dir,
                                step=reload_step_offset + step_idx - 1,
                            )
                        )
                        prev_dir = reload_root / f"step_{step_idx - 2}"
                        if prev_dir.exists():
                            shutil.rmtree(prev_dir, ignore_errors=True)
                    if is_dist:
                        dist.barrier()

                if rank == 0:
                    sampled_rows = _sample_shallow_batch(
                        shallow_infer_url,
                        served_model,
                        prompt_batches[step_idx - 1],
                        seed=sample_seed_base + step_idx,
                        eos_token_id=int(eos_token_id),
                        max_tokens=sample_max_tokens,
                    )
                    if rollouts_out_dir is not None:
                        out_dir = Path(rollouts_out_dir)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        (out_dir / f"rollouts-{step_idx}.json").write_text(
                            json.dumps(sampled_rows, indent=2, ensure_ascii=False)
                        )
                else:
                    sampled_rows = None

                if is_dist:
                    obj_list = [sampled_rows]
                    dist.broadcast_object_list(obj_list, src=0)
                    rows = obj_list[0]
                else:
                    rows = sampled_rows
            else:
                assert offline_batches is not None
                rows = offline_batches[step_idx - 1]

            if not rows or any(not r.get("completion") or not r.get("prompt") for r in rows):
                raise ValueError(f"Expected non-empty complete shallow trajectories at OPD step {step_idx}")
            if len(rows) < world_size:
                raise ValueError(f"OPD batch size ({len(rows)}) must be >= world_size ({world_size})")

            # Build fixed probe cache from step 1's trajectories and record step-0 baseline once.
            if probe_size > 0 and probe_cache is None:
                probe_rows = rows[: min(probe_size, len(rows))]
                probe_cache = prepare_probe_cache(
                    probe_rows,
                    rank,
                    world_size,
                    pre,
                    post,
                    device,
                    shallow_depth=shallow_depth,
                    deep_depth=deep_depth,
                )
                step0_diag = evaluate_probe(
                    probe_cache,
                    student,
                    pre,
                    post,
                    device,
                    alpha=alpha,
                    shallow_depth=shallow_depth,
                    deep_depth=deep_depth,
                    chunk_size=chunk_size,
                    threshold_xi=threshold_xi,
                    baseline_shallow_rkl=None,
                )
                baseline_probe_rkl = float(step0_diag["probe_shallow_rev_kl"])
                step0_entry = {"step": 0, **step0_diag}
                history.append(step0_entry)
                if rank == 0:
                    logger.info(
                        "OPD step 0/%d (baseline) | probe_rkl=%.4f deep_self_kl=%.5f tv_mean=%.3f tv_p90=%.3f tv>=%.2f:%.1f%%",
                        total_steps,
                        step0_diag["probe_shallow_rev_kl"],
                        step0_diag["probe_deep_self_kl"],
                        step0_diag["probe_tv_mean"],
                        step0_diag["probe_tv_p90"],
                        threshold_xi,
                        100.0 * float(step0_diag["probe_tv_ge_xi"]),
                    )

            total_tokens = sum(len(row["completion"]) for row in rows)
            loss_sum = torch.zeros((), device=device)
            for row in rows[rank::world_size]:
                loss_sum += accumulate(
                    student,
                    pre,
                    post,
                    row,
                    total_tokens,
                    device,
                    alpha=alpha,
                    shallow_depth=shallow_depth,
                    deep_depth=deep_depth,
                    chunk_size=chunk_size,
                )
            if is_dist:
                dist.all_reduce(loss_sum)
            for name, param in student.named_parameters():
                grad = param.grad
                if grad is None:
                    grad = torch.zeros_like(param)
                master = masters[name]
                master.grad = grad.float()
                if is_dist:
                    dist.all_reduce(master.grad)
                param.grad = None
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(masters.values()), args.max_norm, error_if_nonfinite=True
            )
            if not torch.isfinite(loss_sum):
                raise FloatingPointError(f"Non-finite downward KL at OPD step {step_idx}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # Sync BF16 student weights immediately so post-step probe & next step see updated params.
            sync_student_from_masters()

            step_stats: dict = {
                "step": step_idx,
                "total_steps": total_steps,
                "reverse_kl": loss_sum.item() / total_tokens,
                "response_tokens": total_tokens,
                "num_trajectories": len(rows),
                "grad_norm": grad_norm.item(),
                "capped": sum(r.get("finish_reason") == "length" for r in rows),
                "alpha": alpha,
                "shallow_depth": shallow_depth,
                "deep_depth": deep_depth,
            }

            if probe_cache is not None:
                post_diag = evaluate_probe(
                    probe_cache,
                    student,
                    pre,
                    post,
                    device,
                    alpha=alpha,
                    shallow_depth=shallow_depth,
                    deep_depth=deep_depth,
                    chunk_size=chunk_size,
                    threshold_xi=threshold_xi,
                    baseline_shallow_rkl=baseline_probe_rkl,
                )
                step_stats.update(post_diag)
                if rank == 0:
                    logger.info(
                        "OPD step %d/%d | train_rkl=%.4f grad=%.3f | probe_rkl=%.4f (absorb=%.1f%%) deep_self_kl=%.5f tv_mean=%.3f tv_p90=%.3f tv>=%.2f:%.1f%%",
                        step_idx,
                        total_steps,
                        step_stats["reverse_kl"],
                        step_stats["grad_norm"],
                        post_diag["probe_shallow_rev_kl"],
                        100.0 * float(post_diag["probe_absorption_ratio"]),
                        post_diag["probe_deep_self_kl"],
                        post_diag["probe_tv_mean"],
                        post_diag["probe_tv_p90"],
                        threshold_xi,
                        100.0 * float(post_diag["probe_tv_ge_xi"]),
                    )
            elif rank == 0:
                logger.info(
                    "OPD step %d/%d | train_rkl=%.4f grad=%.3f tokens=%d",
                    step_idx,
                    total_steps,
                    step_stats["reverse_kl"],
                    step_stats["grad_norm"],
                    total_tokens,
                )

            history.append(step_stats)
            final_stats = step_stats

            if rank == 0 and step_idx in save_steps and step_idx < total_steps:
                _save_opd_checkpoint(
                    Path(args.output) / f"step_{step_idx}",
                    masters=masters,
                    optimizer=optimizer,
                    student=student,
                    post_dir=Path(args.post),
                    deep_depth=deep_depth,
                    stats=step_stats,
                    history=history,
                )
            if is_dist:
                dist.barrier()

        if rank == 0 and final_stats is not None:
            _save_opd_checkpoint(
                Path(args.output),
                masters=masters,
                optimizer=optimizer,
                student=student,
                post_dir=Path(args.post),
                deep_depth=deep_depth,
                stats=final_stats,
                history=history,
            )
            if total_steps in save_steps:
                step_link = Path(args.output) / f"step_{total_steps}"
                if not step_link.exists():
                    step_link.mkdir(parents=True, exist_ok=True)
                    for sub in ("policy", "trainer", "opd-optimizer.pt", "metrics.json", "diagnostics.json"):
                        src = Path(args.output) / sub
                        if src.exists():
                            (step_link / sub).symlink_to(src.resolve())
        if is_dist:
            dist.barrier()
    finally:
        if reload_tmp_ctx is not None:
            reload_tmp_ctx.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("pre", "post", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, default=None)
    parser.add_argument("--prompts-file", type=Path, default=None)
    parser.add_argument("--shallow-infer-url", type=str, default=None)
    parser.add_argument("--served-model", type=str, default=None)
    parser.add_argument("--eos-token-id", type=int, default=None)
    parser.add_argument("--sample-seed-base", type=int, default=0)
    parser.add_argument("--sample-max-tokens", type=int, default=16384)
    parser.add_argument("--rollouts-out-dir", type=Path, default=None)
    parser.add_argument("--reload-step-offset", type=int, default=0)
    parser.add_argument("--optimizer", type=Path, default=None)
    for name in ("lr", "weight-decay", "max-norm"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--save-steps", type=str, default="")
    parser.add_argument("--probe-size", type=int, default=8)
    parser.add_argument("--threshold-xi", type=float, default=0.45)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--shallow-depth", type=int, default=1)
    parser.add_argument("--deep-depth", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--attn", type=str, default="auto", choices=("auto", "sdpa", "flash_attention_4", "dory_fast"))
    main(parser.parse_args())
