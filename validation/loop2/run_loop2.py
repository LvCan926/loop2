"""Task-agnostic Loop² block-wise alternating driver (Method Section 5.3).

Supports a single unified TOML config (--config validation/loop2/loop2_experiment.toml)
controlling RL, Downward Residual OPD, Upward Single-intervention Exploration, depths,
schedule, and online 32k eval. CLI flags override config values when explicitly supplied.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

import httpx
import tomli_w
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / ".venv/bin"
SUPPORT = Path.home() / ".cache/loop2-setup/ifbench-dory"
DEFAULT_CONFIG_TOML = REPO / "validation/loop2/configs/b300/ifbench_loop2.toml"
DEFAULT_ROUND0_TOML = REPO / "validation/ifbench/train_v2.toml"
DEFAULT_UPWARD_TOML = REPO / "validation/loop2/ifbench_loop2_upward.toml"
OPD_INFER_PORT = 18971
PROXY_PORT = 18944
VLLM_RL_PORT = 18941


def build_env() -> dict[str, str]:
    here_if = REPO / "validation/ifbench"
    py_parts = [
        str(here_if),
        str(REPO / "validation/dory-transformers"),
        str(REPO / "validation/tasks"),
        str(REPO / "validation/fa4-site"),
        str(REPO / "validation/prime-vllm-dist"),
        str(REPO / "validation/runtime-base/nvidia_cutlass_dsl/dsl_packages"),
        str(REPO / ".venv/lib/python3.12/site-packages"),
        str(REPO / "validation/wheel-site"),
        str(REPO / "validation/mini-site"),
        str(REPO / "src"),
        str(REPO / "packages/prime-rl-configs/src"),
        str(REPO / "deps/verifiers"),
        str(REPO / "deps/renderers"),
        str(REPO / "deps/pydantic-config/src"),
        str(REPO / "deps/prime-kernels"),
        str(REPO / "validation/runtime-base"),
        str(REPO / "validation/legacy-site"),
        str(Path.home() / "loop2/task_data/if_rlvr/verifier"),
        str(Path.home() / "loop2_origin/data/ifbench/IFBench_repo"),
        str(SUPPORT / "scoring-site"),
    ]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        py_parts.append(existing)
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join(py_parts)
    env["NLTK_DATA"] = str(SUPPORT / "nltk_data")
    return env


def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def _resolve_repo_path(val: str | Path | None) -> Path | None:
    if val is None or str(val).strip() == "":
        return None
    p = Path(val)
    return p if p.is_absolute() else (REPO / p)


def policy_assets(model: Path, dst: Path, depth: int, *, copy_weights: bool = False) -> None:
    dst.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((model / "config.json").read_text())
    cfg["n_recurrent_loops"] = depth
    json_write(dst / "config.json", cfg)
    for name in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ):
        src = model / name
        if src.exists():
            shutil.copyfile(src, dst / name)
    if copy_weights:
        for src in [*model.glob("model*.safetensors"), *model.glob("model*.index.json")]:
            target = dst / src.name
            if not target.exists():
                target.symlink_to(src.resolve())


def run_cmd(argv: list[str], log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as stream:
        subprocess.run(argv, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env)


def assert_ports_free(ports: list[int], label: str) -> None:
    """Fail fast if any required port already has a listener (guards against orphan SO_REUSEPORT servers)."""
    busy: list[int] = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(port)
    if busy:
        raise RuntimeError(
            f"[{label}] Ports already in use: {busy}. "
            f"Kill orphan VLLM::APIServer / explore_proxy / PRL processes before starting!"
        )


def wait_http(url: str, proc: subprocess.Popen, timeout: float = 900.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Process exited early (code={proc.returncode}) while waiting for {url}")
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code < 500:
                return
        except httpx.RequestError:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {url}")


@contextmanager
def launch_explore_proxy(
    out_dir: Path,
    model_path: Path,
    env: dict[str, str],
    *,
    num_normal: int,
    num_explore: int,
    threshold_xi: float,
    shallow_depth: int,
    deep_depth: int,
    chunk_sizes: list[int],
    stop_token_ids: list[int],
    device: str = "cuda:0",
    attn: str = "flash_attention_4",
):
    log_path = out_dir / "explore_proxy.log"
    records_path = out_dir / "explore_records.jsonl"
    cmd = [
        str(BIN / "python"),
        "-m",
        "prime_rl.loop2.explore_proxy",
        "--host",
        "127.0.0.1",
        "--port",
        str(PROXY_PORT),
        "--upstream",
        f"http://127.0.0.1:{VLLM_RL_PORT}",
        "--model",
        str(model_path),
        "--device",
        device,
        "--attn",
        attn,
        "--shallow-depth",
        str(shallow_depth),
        "--deep-depth",
        str(deep_depth),
        "--num-normal",
        str(num_normal),
        "--num-explore",
        str(num_explore),
        "--threshold-xi",
        str(threshold_xi),
        "--chunk-sizes",
        ",".join(str(x) for x in chunk_sizes),
        "--stop-token-ids",
        ",".join(str(x) for x in stop_token_ids),
        "--records-log",
        str(records_path),
    ]
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_http(f"http://127.0.0.1:{PROXY_PORT}/loop2/stats", proc, timeout=300.0)
            yield f"http://127.0.0.1:{PROXY_PORT}"
        finally:
            try:
                stats = httpx.get(f"http://127.0.0.1:{PROXY_PORT}/loop2/stats", timeout=5.0).json()
                json_write(out_dir / "explore_stats.json", stats)
            except Exception:
                pass
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def sample_opd_prompts(data_path: Path, tokenizer, num_batches: int, batch_size: int, seed: int) -> list[list[dict]]:
    """Sample prompt-deduplicated OPD batches uniformly without replacement."""
    rows = json.loads(data_path.read_text())
    deduped: list[dict] = []
    seen_prompts: set[str] = set()
    for row in rows:
        text = str(row.get("prompt", "")).strip()
        if not text or text in seen_prompts:
            continue
        seen_prompts.add(text)
        deduped.append(row)

    rng = random.Random(seed)
    needed = num_batches * batch_size
    if len(deduped) >= needed:
        chosen = rng.sample(deduped, needed)
    else:
        chosen = list(deduped)
        rng.shuffle(chosen)

    batches: list[list[dict]] = []
    for i in range(0, len(chosen), batch_size):
        chunk = chosen[i : i + batch_size]
        if len(chunk) < batch_size:
            break
        batch = []
        for row in chunk:
            enc = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            prompt_ids = list(enc["input_ids"]) if hasattr(enc, "keys") else list(enc)
            batch.append({"key": row.get("key", row.get("id", "")), "prompt": prompt_ids})
        batches.append(batch)
    return batches


@contextmanager
def shallow_inference(directory: Path, model: Path, depth: int, env: dict[str, str], gpus: str = "0,1,2,3", gpu_memory_utilization: float = 0.85):
    served = directory / "model"
    policy_assets(model, served, depth, copy_weights=True)
    size = len(gpus.split(","))
    cfg = {
        "router": "None",
        "server": {"host": "127.0.0.1", "port": OPD_INFER_PORT},
        "weight_broadcast": {"type": "filesystem"},
        "vllm": {
            "model": str(served),
            "tokenizer": str(REPO / "validation/assets/dory-tokenizer"),
            "data_parallel_size": size,
            "data_parallel_size_local": size,
            "enable_flashinfer_autotune": False,
            "enable_prefix_caching": True,
            "enforce_eager": False,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": 20480,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 16384,
        },
    }
    cfg_path = directory / "infer.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(tomli_w.dumps(cfg))
    with (directory / "inference.log").open("w") as log:
        proc = subprocess.Popen(
            [str(BIN / "inference"), "@", str(cfg_path)],
            cwd=REPO,
            env={**env, "CUDA_VISIBLE_DEVICES": gpus},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_http(f"http://127.0.0.1:{OPD_INFER_PORT}/v1/models", proc, timeout=900.0)
            yield served
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def run_rl_block(
    out: Path,
    round_idx: int,
    end_step: int,
    previous: dict | None,
    args,
    env: dict[str, str],
) -> dict:
    use_upward = round_idx >= 1 and args.upward_enabled and args.upward_lambda > 0.0 and args.num_explore > 0
    assert_ports_free([VLLM_RL_PORT, VLLM_RL_PORT + 1, PROXY_PORT] if use_upward else [VLLM_RL_PORT, VLLM_RL_PORT + 1], f"rl-r{round_idx:02d}")
    base_toml = args.upward_toml if use_upward else args.round0_toml
    cfg = tomllib.loads(base_toml.read_text())

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix=f"loop2-rl-r{round_idx}-") as scratch:
        work = Path(scratch)
        cfg["max_steps"] = end_step
        cfg["output_dir"] = str(work)
        cfg["run"]["name"] = args.run_name
        if args.base_model:
            cfg["model"]["name"] = str(args.base_model)
        if args.tokenizer:
            cfg["tokenizer"]["name"] = str(args.tokenizer)
        cfg["weight_broadcast"] = {"type": "filesystem"}
        cfg["ckpt"].update(
            interval=end_step, keep_interval=end_step, keep_last=2, async_save=False, output_dir=str(out / "state")
        )
        # Apply unified hardware, RL, and eval parameters from config / CLI
        cfg["deployment"]["num_infer_gpus"] = args.num_infer_gpus
        cfg["deployment"]["num_train_gpus"] = args.num_train_gpus
        cfg["trainer"]["model"]["attn"] = args.hw_attn
        cfg["trainer"]["model"]["offload"] = args.trainer_offload
        cfg["inference"]["vllm"]["data_parallel_size"] = args.num_infer_gpus
        cfg["inference"]["vllm"]["data_parallel_size_local"] = args.num_infer_gpus
        cfg["inference"]["vllm"]["gpu_memory_utilization"] = args.vllm_gpu_memory_utilization
        cfg["inference"]["vllm"]["max_num_seqs"] = args.vllm_max_num_seqs
        cfg["inference"]["vllm"]["max_num_batched_tokens"] = args.vllm_max_num_batched_tokens
        cfg["trainer"]["optim"]["lr"] = args.rl_lr
        cfg["orchestrator"]["batch_size"] = args.rl_batch_size
        conc = cfg["orchestrator"].setdefault("concurrency", {})
        conc["initial_inflight"] = max(int(conc.get("initial_inflight", 128)), int(args.rl_batch_size))
        conc["max_inflight"] = max(int(conc.get("max_inflight", 128)), int(args.rl_batch_size))
        if args.rl_max_passes is not None:
            cfg["orchestrator"]["train"]["source"][0].setdefault("curriculum", {}).setdefault("sampler", {})["max_passes"] = int(args.rl_max_passes)
        cfg["orchestrator"]["train"]["group_size"] = args.rl_group_size
        cfg["orchestrator"]["train"]["sampling"]["max_completion_tokens"] = args.rl_max_completion_tokens
        if args.length_penalty_weight is not None:
            if args.length_penalty_weight > 0:
                cfg["orchestrator"]["train"]["algo"]["length_penalty"] = {
                    "type": "linear",
                    "num_output_tokens_weight": float(args.length_penalty_weight),
                    "num_input_tokens_weight": 0.0,
                    "num_turns_weight": 0.0,
                }
            else:
                cfg["orchestrator"]["train"]["algo"].pop("length_penalty", None)
        if args.data_path:
            cfg["orchestrator"]["train"]["source"][0]["env"]["taskset"]["data_path"] = str(args.data_path)
        cfg["inference"]["vllm"]["max_model_len"] = args.eval_vllm_max_model_len
        if args.smoke or not args.eval_enabled:
            cfg["orchestrator"].pop("eval", None)
        elif "eval" in cfg["orchestrator"]:
            cfg["orchestrator"]["eval"]["interval"] = args.eval_interval
            cfg["orchestrator"]["eval"]["group_size"] = args.eval_group_size
            cfg["orchestrator"]["eval"]["sampling"]["max_completion_tokens"] = args.eval_max_completion_tokens

        if use_upward:
            cfg["orchestrator"]["max_staleness"] = args.max_staleness
            cfg["orchestrator"]["train"]["algo"]["upward_lambda"] = args.upward_lambda
            cfg["orchestrator"]["train"]["algo"]["upward_norm_mode"] = args.upward_norm_mode
            cfg["orchestrator"]["train"]["algo"]["explore_proxy_url"] = f"http://127.0.0.1:{PROXY_PORT}"
            cfg["orchestrator"]["model"]["client"]["base_url"] = f"http://127.0.0.1:{PROXY_PORT}/v1"
        else:
            cfg["orchestrator"]["max_staleness"] = args.max_staleness_round0

        if previous:
            cfg["resume"] = {"dir": previous["rl_checkpoint"]}
            cfg["trainer"]["resume_model_weights"] = str(Path(previous["update"]) / "trainer")

        env_toml = out / "env.toml"
        env_toml.write_text(
            tomli_w.dumps(
                {
                    "trainer": {"env_vars": {"PYTHONPATH": env["PYTHONPATH"]}},
                    "orchestrator": {"env_vars": {"PYTHONPATH": env["PYTHONPATH"], "NLTK_DATA": env["NLTK_DATA"]}},
                }
            )
        )
        rl_toml = out / "rl.toml"
        rl_toml.write_text(tomli_w.dumps(cfg))

        tree = work / args.run_name
        start_policy = Path(previous["policy"]) if previous else Path(cfg["model"]["name"])
        tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"]["name"], local_files_only=True)
        stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

        def launch_rl():
            run_cmd([str(BIN / "rl"), "@", str(rl_toml), "@", str(env_toml)], out / "rl.log", env)

        try:
            if use_upward:
                with launch_explore_proxy(
                    out,
                    start_policy,
                    env,
                    num_normal=args.num_normal,
                    num_explore=args.num_explore,
                    threshold_xi=args.threshold_xi,
                    shallow_depth=args.shallow_depth,
                    deep_depth=args.deep_depth,
                    chunk_sizes=args.chunk_sizes,
                    stop_token_ids=stop_ids,
                    device=args.explore_proxy_device,
                    attn=args.hw_attn,
                ):
                    launch_rl()
            else:
                launch_rl()
        finally:
            for name in ("logs", "configs", "monitors"):
                if (tree / name).exists():
                    shutil.copytree(tree / name, out / name, symlinks=True, dirs_exist_ok=True)

        ck = out / "state/checkpoints" / f"step_{end_step}"
        src = tree / "broadcasts" / f"step_{end_step}"
        policy = out / "policy"
        policy_assets(Path(cfg["model"]["name"]), policy, args.deep_depth)
        copied = 0
        for item in [*src.glob("model*.safetensors"), *src.glob("model*.index.json")]:
            shutil.copyfile(item, policy / item.name)
            copied += 1
        if copied == 0:
            raise RuntimeError(f"No model safetensors found in broadcast dir {src}")

    return {
        "round": round_idx,
        "end_step": end_step,
        "upward_enabled": use_upward,
        "policy": str(policy),
        "rl_checkpoint": str(ck),
    }


def run_opd_block(out: Path, round_idx: int, rl: dict, previous: dict | None, args, env: dict[str, str]) -> dict:
    assert_ports_free([OPD_INFER_PORT], f"opd-r{round_idx:02d}")
    base_cfg = tomllib.loads(args.round0_toml.read_text())
    tok_path = str(args.tokenizer) if args.tokenizer else base_cfg["tokenizer"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
    data_path = Path(args.data_path or base_cfg["orchestrator"]["train"]["source"][0]["env"]["taskset"]["data_path"])
    post = Path(rl["policy"])
    pre = Path(previous["policy"] if previous else (args.base_model or base_cfg["model"]["name"]))
    weights = Path(rl["rl_checkpoint"]) / "trainer"
    opt = None if args.opd_reset_optimizer else (Path(previous["update"]) / "opd-optimizer.pt" if previous else None)

    opd_steps = 1 if args.smoke else args.opd_steps
    opd_batch_size = 4 if args.smoke else args.opd_batch_size
    batches = sample_opd_prompts(data_path, tokenizer, opd_steps, opd_batch_size, seed=1000 + round_idx)
    prompts_path = out / "prompts.json"
    json_write(prompts_path, batches)

    optim = base_cfg["trainer"]["optim"]
    opd_lr = args.opd_lr if args.opd_lr is not None else args.rl_lr
    update_dir = out / "update"

    with shallow_inference(out / "shallow", post, args.shallow_depth, env, gpus=args.opd_infer_gpus, gpu_memory_utilization=args.opd_vllm_gpu_memory_utilization) as served:
        cmd = [
            str(BIN / "torchrun"),
            "--standalone",
            f"--nproc-per-node={len(args.opd_train_gpus.split(','))}",
            "--module",
            "prime_rl.trainer.loop2",
            "--pre",
            str(pre),
            "--post",
            str(post),
            "--weights",
            str(weights),
            "--prompts-file",
            str(prompts_path),
            "--shallow-infer-url",
            f"http://127.0.0.1:{OPD_INFER_PORT}",
            "--served-model",
            str(served),
            "--eos-token-id",
            str(tokenizer.eos_token_id),
            "--sample-seed-base",
            str(round_idx * 100),
            "--sample-max-tokens",
            str(args.opd_sample_max_tokens),
            "--reload-step-offset",
            str(round_idx * opd_steps),
            "--rollouts-out-dir",
            str(out / "rollouts"),
            "--output",
            str(update_dir),
            "--lr",
            str(opd_lr),
            "--weight-decay",
            str(optim["weight_decay"]),
            "--max-norm",
            str(optim["max_norm"]),
            "--alpha",
            str(args.alpha),
            "--shallow-depth",
            str(args.shallow_depth),
            "--deep-depth",
            str(args.deep_depth),
            "--probe-size",
            str(min(args.opd_probe_size, opd_batch_size)),
            "--threshold-xi",
            str(args.threshold_xi),
            "--chunk-size",
            str(args.opd_chunk_size),
            "--attn",
            args.hw_attn,
        ]
        if args.opd_save_steps:
            cmd += ["--save-steps", args.opd_save_steps]
        if opt:
            cmd += ["--optimizer", str(opt)]
        run_cmd(cmd, out / "trainer.log", {**env, "CUDA_VISIBLE_DEVICES": args.opd_train_gpus})

    shutil.copyfile(update_dir / "metrics.json", out / "metrics.json")
    if (update_dir / "diagnostics.json").exists():
        shutil.copyfile(update_dir / "diagnostics.json", out / "diagnostics.json")

    return {
        "round": round_idx,
        "policy": str(update_dir / "policy"),
        "update": str(update_dir),
        "diagnostics": str(out / "diagnostics.json"),
        "rl_checkpoint": rl["rl_checkpoint"],
    }


def stage(root: Path, label: str, fn, *args):
    marker = root / f"{label}.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    attempt = root / label
    attempt.mkdir(parents=True, exist_ok=True)
    result = fn(attempt, *args)
    json_write(marker, result)
    return result


def parse_args(argv: list[str] | None = None):
    # Pre-parse --config so TOML values become the defaults and explicit CLI flags override them.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_ns, _ = pre.parse_known_args(argv)

    defaults: dict = {
        "run_name": "ifbench-loop2",
        "base_model": REPO / "validation/assets/dory-loop4",
        "tokenizer": REPO / "validation/assets/dory-tokenizer",
        "data_path": None,
        "round0_toml": DEFAULT_ROUND0_TOML,
        "upward_toml": DEFAULT_UPWARD_TOML,
        "rounds": 4,
        "rl_steps": 15,
        "opd_steps": 12,
        "run_final_opd": False,
        "shallow_depth": 1,
        "deep_depth": 4,
        "rl_lr": 1e-6,
        "rl_batch_size": 128,
        "rl_group_size": 8,
        "rl_max_completion_tokens": 16384,
        "max_staleness_round0": 1,
        "max_staleness": 0,
        "length_penalty_weight": 0.05,
        "rl_max_passes": 4,
        "alpha": 1.0,
        "opd_lr": 1e-6,
        "opd_batch_size": 16,
        "opd_probe_size": 8,
        "opd_save_steps": "",
        "opd_sample_max_tokens": 24576,
        "opd_reset_optimizer": True,
        "upward_enabled": True,
        "num_normal": 6,
        "num_explore": 2,
        "threshold_xi": 0.60,
        "upward_lambda": 0.5,
        "upward_norm_mode": "per_token_mean",
        "chunk_sizes": [512, 1024, 2048, 4096, 8192],
        "eval_enabled": True,
        "eval_interval": 15,
        "eval_group_size": 1,
        "eval_max_completion_tokens": 32768,
        "eval_vllm_max_model_len": 36864,
        "hw_profile": "b300",
        "hw_attn": "flash_attention_4",
        "num_infer_gpus": 5,
        "num_train_gpus": 3,
        "trainer_offload": "none",
        "vllm_gpu_memory_utilization": 0.78,
        "vllm_max_num_seqs": 128,
        "vllm_max_num_batched_tokens": 16384,
        "explore_proxy_device": "cuda:0",
        "opd_infer_gpus": "0,1,2,3",
        "opd_train_gpus": "4,5,6,7",
        "opd_vllm_gpu_memory_utilization": 0.85,
        "opd_chunk_size": 64,
    }

    if pre_ns.config is not None:
        cfg_path = _resolve_repo_path(pre_ns.config)
        assert cfg_path is not None
        raw = tomllib.loads(cfg_path.read_text())
        exp = raw.get("experiment", {})
        sched = raw.get("schedule", {})
        depths = raw.get("depths", {})
        rl_cfg = raw.get("rl", {})
        opd_cfg = raw.get("downward_opd", {})
        up_cfg = raw.get("upward_explore", {})
        ev_cfg = raw.get("eval", {})
        hw_cfg = raw.get("hardware", {})

        mapping = {
            "run_name": exp.get("name"),
            "base_model": _resolve_repo_path(exp.get("base_model")),
            "tokenizer": _resolve_repo_path(exp.get("tokenizer")),
            "data_path": _resolve_repo_path(exp.get("data_path")),
            "round0_toml": _resolve_repo_path(exp.get("round0_toml")),
            "upward_toml": _resolve_repo_path(exp.get("upward_toml")),
            "rounds": sched.get("rounds"),
            "rl_steps": sched.get("rl_steps"),
            "opd_steps": sched.get("opd_steps"),
            "run_final_opd": sched.get("run_final_opd"),
            "shallow_depth": depths.get("shallow_depth"),
            "deep_depth": depths.get("deep_depth"),
            "rl_lr": rl_cfg.get("lr"),
            "rl_batch_size": rl_cfg.get("batch_size"),
            "rl_group_size": rl_cfg.get("group_size"),
            "rl_max_completion_tokens": rl_cfg.get("max_completion_tokens"),
            "max_staleness_round0": rl_cfg.get("max_staleness_round0"),
            "max_staleness": rl_cfg.get("max_staleness_upward"),
            "length_penalty_weight": rl_cfg.get("length_penalty_weight"),
            "rl_max_passes": rl_cfg.get("max_passes"),
            "alpha": opd_cfg.get("alpha"),
            "opd_lr": opd_cfg.get("opd_lr"),
            "opd_batch_size": opd_cfg.get("opd_batch_size"),
            "opd_probe_size": opd_cfg.get("opd_probe_size"),
            "opd_save_steps": opd_cfg.get("opd_save_steps"),
            "opd_sample_max_tokens": opd_cfg.get("sample_max_tokens"),
            "opd_reset_optimizer": opd_cfg.get("reset_optimizer"),
            "upward_enabled": up_cfg.get("enabled"),
            "num_normal": up_cfg.get("num_normal"),
            "num_explore": up_cfg.get("num_explore"),
            "threshold_xi": up_cfg.get("threshold_xi"),
            "upward_lambda": up_cfg.get("upward_lambda"),
            "upward_norm_mode": up_cfg.get("upward_norm_mode"),
            "chunk_sizes": up_cfg.get("chunk_sizes"),
            "eval_enabled": ev_cfg.get("enabled"),
            "eval_interval": ev_cfg.get("interval"),
            "eval_group_size": ev_cfg.get("group_size"),
            "eval_max_completion_tokens": ev_cfg.get("max_completion_tokens"),
            "eval_vllm_max_model_len": ev_cfg.get("vllm_max_model_len"),
            "hw_profile": hw_cfg.get("profile"),
            "hw_attn": hw_cfg.get("attn"),
            "num_infer_gpus": hw_cfg.get("num_infer_gpus"),
            "num_train_gpus": hw_cfg.get("num_train_gpus"),
            "trainer_offload": hw_cfg.get("trainer_offload"),
            "vllm_gpu_memory_utilization": hw_cfg.get("vllm_gpu_memory_utilization"),
            "vllm_max_num_seqs": hw_cfg.get("vllm_max_num_seqs"),
            "vllm_max_num_batched_tokens": hw_cfg.get("vllm_max_num_batched_tokens"),
            "explore_proxy_device": hw_cfg.get("explore_proxy_device"),
            "opd_infer_gpus": hw_cfg.get("opd_infer_gpus"),
            "opd_train_gpus": hw_cfg.get("opd_train_gpus"),
            "opd_vllm_gpu_memory_utilization": hw_cfg.get("opd_vllm_gpu_memory_utilization"),
            "opd_chunk_size": hw_cfg.get("opd_chunk_size"),
        }
        for k, v in mapping.items():
            if v is not None:
                defaults[k] = v

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--config", type=Path, default=pre_ns.config, help="Unified Loop² TOML config file")
    p.add_argument("--run-name", type=str, default=defaults["run_name"])
    p.add_argument("--base-model", type=Path, default=defaults["base_model"])
    p.add_argument("--tokenizer", type=Path, default=defaults["tokenizer"])
    p.add_argument("--rounds", type=int, default=defaults["rounds"])
    p.add_argument("--rl-steps", type=int, default=defaults["rl_steps"])
    p.add_argument("--opd-steps", type=int, default=defaults["opd_steps"])
    p.add_argument("--opd-batch-size", type=int, default=defaults["opd_batch_size"])
    p.add_argument("--opd-lr", type=float, default=defaults["opd_lr"])
    p.add_argument("--opd-probe-size", type=int, default=defaults["opd_probe_size"])
    p.add_argument("--opd-save-steps", type=str, default=defaults["opd_save_steps"])
    p.add_argument("--opd-sample-max-tokens", type=int, default=defaults["opd_sample_max_tokens"])
    p.add_argument("--keep-opd-optimizer", dest="opd_reset_optimizer", action="store_false", default=defaults["opd_reset_optimizer"])
    p.add_argument("--run-final-opd", action="store_true", default=defaults["run_final_opd"])
    p.add_argument("--alpha", type=float, default=defaults["alpha"])
    p.add_argument("--shallow-depth", type=int, default=defaults["shallow_depth"])
    p.add_argument("--deep-depth", type=int, default=defaults["deep_depth"])
    p.add_argument("--rl-lr", type=float, default=defaults["rl_lr"])
    p.add_argument("--rl-batch-size", type=int, default=defaults["rl_batch_size"])
    p.add_argument("--rl-group-size", type=int, default=defaults["rl_group_size"])
    p.add_argument("--rl-max-completion-tokens", type=int, default=defaults["rl_max_completion_tokens"])
    p.add_argument("--max-staleness-round0", type=int, default=defaults["max_staleness_round0"])
    p.add_argument("--max-staleness", type=int, default=defaults["max_staleness"])
    p.add_argument("--length-penalty-weight", type=float, default=defaults["length_penalty_weight"])
    p.add_argument("--rl-max-passes", type=int, default=defaults["rl_max_passes"])
    p.add_argument("--disable-upward", dest="upward_enabled", action="store_false", default=defaults["upward_enabled"])
    p.add_argument("--num-normal", type=int, default=defaults["num_normal"])
    p.add_argument("--num-explore", type=int, default=defaults["num_explore"])
    p.add_argument("--threshold-xi", type=float, default=defaults["threshold_xi"])
    p.add_argument("--upward-lambda", type=float, default=defaults["upward_lambda"])
    p.add_argument("--upward-norm-mode", default=defaults["upward_norm_mode"], choices=("per_token_mean", "token_sum"))
    p.add_argument("--disable-eval", dest="eval_enabled", action="store_false", default=defaults["eval_enabled"])
    p.add_argument("--eval-interval", type=int, default=defaults["eval_interval"])
    p.add_argument("--eval-group-size", type=int, default=defaults["eval_group_size"])
    p.add_argument("--eval-max-completion-tokens", type=int, default=defaults["eval_max_completion_tokens"])
    p.add_argument("--eval-vllm-max-model-len", type=int, default=defaults["eval_vllm_max_model_len"])
    p.add_argument("--round0-toml", type=Path, default=defaults["round0_toml"])
    p.add_argument("--upward-toml", type=Path, default=defaults["upward_toml"])
    p.add_argument("--data-path", type=Path, default=defaults["data_path"])
    p.add_argument("--hw-profile", type=str, default=defaults["hw_profile"])
    p.add_argument("--hw-attn", type=str, default=defaults["hw_attn"], choices=("auto", "sdpa", "flash_attention_4", "dory_fast"))
    p.add_argument("--num-infer-gpus", type=int, default=defaults["num_infer_gpus"])
    p.add_argument("--num-train-gpus", type=int, default=defaults["num_train_gpus"])
    p.add_argument("--trainer-offload", type=str, default=defaults["trainer_offload"])
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=defaults["vllm_gpu_memory_utilization"])
    p.add_argument("--vllm-max-num-seqs", type=int, default=defaults["vllm_max_num_seqs"])
    p.add_argument("--vllm-max-num-batched-tokens", type=int, default=defaults["vllm_max_num_batched_tokens"])
    p.add_argument("--explore-proxy-device", type=str, default=defaults["explore_proxy_device"])
    p.add_argument("--opd-infer-gpus", type=str, default=defaults["opd_infer_gpus"])
    p.add_argument("--opd-train-gpus", type=str, default=defaults["opd_train_gpus"])
    p.add_argument("--opd-vllm-gpu-memory-utilization", type=float, default=defaults["opd_vllm_gpu_memory_utilization"])
    p.add_argument("--opd-chunk-size", type=int, default=defaults["opd_chunk_size"])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    args.chunk_sizes = [int(x) for x in defaults["chunk_sizes"]]
    return args


def dump_resolved_experiment(root: Path, args) -> None:
    resolved = {
        "experiment": {
            "name": args.run_name,
            "base_model": str(args.base_model),
            "tokenizer": str(args.tokenizer),
            "data_path": str(args.data_path or ""),
            "round0_toml": str(args.round0_toml),
            "upward_toml": str(args.upward_toml),
        },
        "hardware": {
            "profile": args.hw_profile,
            "attn": args.hw_attn,
            "num_infer_gpus": args.num_infer_gpus,
            "num_train_gpus": args.num_train_gpus,
            "trainer_offload": args.trainer_offload,
            "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
            "vllm_max_num_seqs": args.vllm_max_num_seqs,
            "vllm_max_num_batched_tokens": args.vllm_max_num_batched_tokens,
            "explore_proxy_device": args.explore_proxy_device,
            "opd_infer_gpus": args.opd_infer_gpus,
            "opd_train_gpus": args.opd_train_gpus,
            "opd_vllm_gpu_memory_utilization": args.opd_vllm_gpu_memory_utilization,
            "opd_chunk_size": args.opd_chunk_size,
        },
        "schedule": {
            "rounds": args.rounds,
            "rl_steps": args.rl_steps,
            "opd_steps": args.opd_steps,
            "run_final_opd": args.run_final_opd,
        },
        "depths": {
            "shallow_depth": args.shallow_depth,
            "deep_depth": args.deep_depth,
        },
        "rl": {
            "lr": args.rl_lr,
            "batch_size": args.rl_batch_size,
            "group_size": args.rl_group_size,
            "max_completion_tokens": args.rl_max_completion_tokens,
            "max_staleness_round0": args.max_staleness_round0,
            "max_staleness_upward": args.max_staleness,
            "length_penalty_weight": args.length_penalty_weight,
            "max_passes": args.rl_max_passes,
        },
        "downward_opd": {
            "alpha": args.alpha,
            "opd_lr": args.opd_lr,
            "opd_batch_size": args.opd_batch_size,
            "opd_probe_size": args.opd_probe_size,
            "opd_save_steps": args.opd_save_steps,
            "sample_max_tokens": args.opd_sample_max_tokens,
            "reset_optimizer": args.opd_reset_optimizer,
        },
        "upward_explore": {
            "enabled": args.upward_enabled,
            "num_normal": args.num_normal,
            "num_explore": args.num_explore,
            "threshold_xi": args.threshold_xi,
            "upward_lambda": args.upward_lambda,
            "upward_norm_mode": args.upward_norm_mode,
            "chunk_sizes": args.chunk_sizes,
        },
        "eval": {
            "enabled": args.eval_enabled,
            "interval": args.eval_interval,
            "group_size": args.eval_group_size,
            "max_completion_tokens": args.eval_max_completion_tokens,
            "vllm_max_model_len": args.eval_vllm_max_model_len,
        },
    }
    (root / "experiment_resolved.toml").write_text(tomli_w.dumps(resolved))


def main():
    args = parse_args()

    if args.smoke:
        args.rounds = 2
        args.rl_steps = 1
        args.opd_steps = 1
        args.opd_batch_size = 4

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    dump_resolved_experiment(root, args)
    env = build_env()

    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        for r in range(args.rounds):
            end_step = (r + 1) * args.rl_steps
            rl = stage(root, f"rl-r{r:02d}-s{end_step:03d}", run_rl_block, r, end_step, previous, args, env)
            should_run_opd = (r < args.rounds - 1) or args.run_final_opd or (args.rounds == 1 and bool(args.opd_save_steps))
            if should_run_opd:
                previous = stage(root, f"opd-r{r:02d}-s{end_step:03d}", run_opd_block, r, rl, previous, args, env)
        print(f"Loop² finished {args.rounds} rounds in {root}")


if __name__ == "__main__":
    main()
