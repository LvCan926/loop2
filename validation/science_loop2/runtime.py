import asyncio
import concurrent.futures
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

import httpx
import tomli_w

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BIN = REPO / ".venv/bin"
BASE = Path("/mnt/afs/can.lv/loop2-runs/nvidia-science-v2-grpo100-BGPKTm")
PORT = 18971
URL = f"http://127.0.0.1:{PORT}"


def read_config(file):
    return tomllib.loads(Path(file).read_text())


def write_config(file, config):
    Path(file).write_text(tomli_w.dumps(config))


def json_write(file, value):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(file)


def model_files(model):
    return [*model.glob("model*.safetensors"), *model.glob("model*.index.json")]


def policy_assets(model, dst, depth, *, copy_weights=False):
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
        shutil.copyfile(model / name, dst / name)
    if copy_weights:
        paths = model_files(model)
        if not paths:
            raise ValueError(f"Missing weights in {model}")
        for src in paths:
            (dst / src.name).symlink_to(src.resolve())


def run(argv, log, **kw):
    with log.open("w") as stream:
        subprocess.run(
            list(map(str, argv)), cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True, **kw
        )


@contextmanager
def inference(directory, model, *, gpqa=False, depth=4, gpus=None):
    directory.mkdir(parents=True, exist_ok=True)
    served = directory / "model"
    policy_assets(model, served, depth, copy_weights=True)
    cfg = read_config(BASE / "gpqa-launch/infer.toml")
    cfg["server"]["port"] = PORT
    cfg["weight_broadcast"] = {"type": "filesystem"}
    if not gpqa:
        cfg["vllm"].update(read_config(BASE / "rl.toml")["inference"]["vllm"])
    if gpus is None:
        gpus = "0,1,2,3,4,5,6,7" if gpqa else "0,1,2,3"
    size = len(gpus.split(","))
    cfg["vllm"].update(model=str(served), data_parallel_size=size, data_parallel_size_local=size)
    write_config(directory / "infer.toml", cfg)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", PORT))
    with (directory / "inference.log").open("w") as log:
        proc = subprocess.Popen(
            [BIN / "inference", "@", directory / "infer.toml"],
            cwd=REPO,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Prime inference exited, see {log.name}")
                try:
                    r = httpx.get(URL + "/v1/models", timeout=3)
                    if r.is_success and str(served) in {m["id"] for m in r.json()["data"]}:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Prime inference startup, see {log.name}")
            yield served
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def reload_policy(weights, step):
    from prime_rl.configs.shared import PolicyClientConfig
    from prime_rl.orchestrator.clients import AdminPlane

    async def update():
        plane = AdminPlane(PolicyClientConfig(base_url=URL + "/v1"))
        try:
            await plane.update_weights(weights, transport="filesystem", step=step)
        finally:
            for client in plane.clients:
                await client.aclose()

    asyncio.run(update())


def sample(served, prompts, seed, tokenizer, cap=32768, expected_version=None):
    from renderers.client import parse_generate_response

    def draw(pair):
        index, row = pair
        body = {
            "model": str(served),
            "token_ids": row["prompt"],
            "cache_salt": f"opd-{seed}",
            "sampling_params": {
                "max_tokens": cap,
                "temperature": 1.0,
                "top_p": 1.0,
                "seed": seed * 16 + index,
                "stop_token_ids": [tokenizer.eos_token_id],
            },
        }
        r = httpx.post(URL + "/inference/v1/generate", json=body, timeout=3600)
        r.raise_for_status()
        choice = parse_generate_response(r.content)["choices"][0]
        if not choice["token_ids"] or choice["finish_reason"] not in ("length", "stop"):
            raise ValueError(f"Incomplete shallow trajectory for {row['row_id']}")
        spans = choice.get("weight_versions")
        if expected_version is not None:
            cursor = 0
            for span in spans or ():
                if str(span["version"]) != str(expected_version) or span["start"] != cursor:
                    raise ValueError("Shallow inference returned a stale or discontinuous policy version")
                cursor = span["end"]
            if cursor != len(choice["token_ids"]):
                raise ValueError("Shallow inference did not label the full response after weight reload")
        return {
            **row,
            "completion": choice["token_ids"],
            "finish_reason": choice["finish_reason"],
            "weight_versions": spans,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(draw, enumerate(prompts)))
