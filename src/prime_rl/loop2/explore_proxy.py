"""Lightweight HTTP proxy adding Loop² single-intervention exploration in front of vLLM.

For each prompt at a given policy version:
  - First ``num_normal`` requests (N_K) are forwarded verbatim to upstream vLLM.
  - Next ``num_explore`` requests (N_exp) run ChunkedFirstHitExplorer using upstream vLLM
    for deep drafts/continuations and an in-process DualDepthScorer synced to the exact
    same weights on every ``/update_weights`` call.
  - Exploration metadata is stored in an LRU map keyed by ``trajectory_key(prompt, comp)``
    and exposed at ``GET /loop2/lookup?key=...`` for ``Loop2GRPOAlgorithm.score_episode``.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pybase64
import uvicorn
from fastapi import FastAPI, Request, Response

from prime_rl.loop2.upward import (
    ChunkedFirstHitExplorer,
    DualDepthScorer,
    ExplorationRecord,
    GenerateChunkResult,
    prompt_key,
    trajectory_key,
)


def _encode_f32_array(arr: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return {
        "data": pybase64.b64encode(memoryview(arr)).decode("ascii"),
        "shape": list(arr.shape),
        "dtype": "float32",
    }


def _decode_f32_array(payload: dict[str, Any] | None, length: int) -> np.ndarray:
    if not payload or "data" not in payload:
        return np.zeros((length,), dtype=np.float32)
    raw = pybase64.b64decode(payload["data"])
    dtype = np.dtype(payload.get("dtype", "float32"))
    arr = np.frombuffer(raw, dtype=dtype).astype(np.float32, copy=True)
    if arr.size != length:
        raise ValueError(f"Expected {length} logprobs, got {arr.size}")
    return arr


class Loop2ExploreState:
    def __init__(
        self,
        upstream_url: str,
        scorer: DualDepthScorer,
        *,
        num_normal: int = 6,
        num_explore: int = 2,
        threshold_xi: float = 0.45,
        chunk_sizes: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
        stop_token_ids: set[int] | None = None,
        records_log: Path | None = None,
        max_cached_records: int = 200_000,
    ):
        self.upstream_url = upstream_url.rstrip("/")
        self.scorer = scorer
        self.explorer = ChunkedFirstHitExplorer(
            scorer,
            threshold_xi=threshold_xi,
            chunk_sizes=chunk_sizes,
            stop_token_ids=stop_token_ids,
        )
        self.num_normal = int(num_normal)
        self.num_explore = int(num_explore)
        self.group_size = self.num_normal + self.num_explore
        self.records_log = records_log
        self.max_cached_records = max_cached_records

        self._lock = threading.Lock()
        self._prompt_counts: dict[tuple[int, str], int] = defaultdict(int)
        self._records: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._stats = {
            "normal_requests": 0,
            "explore_requests": 0,
            "explore_hits": 0,
            "explore_no_hits": 0,
            "sum_delta_hit": 0.0,
            "sum_hit_pos": 0.0,
            "sum_weight": 0.0,
        }

    def assign_role(self, prompt_ids: list[int]) -> str:
        if self.num_explore <= 0:
            with self._lock:
                self._stats["normal_requests"] += 1
            return "normal"
        pk = prompt_key(prompt_ids)
        with self._lock:
            key = (self.scorer.policy_version, pk)
            idx = self._prompt_counts[key]
            self._prompt_counts[key] = idx + 1
            slot = idx % self.group_size
            if slot >= self.num_normal:
                self._stats["explore_requests"] += 1
                return "explore"
            self._stats["normal_requests"] += 1
            return "normal"

    def record_exploration(self, prompt_ids: list[int], completion_ids: list[int], rec: ExplorationRecord) -> str:
        tkey = trajectory_key(prompt_ids, completion_ids)
        data = rec.to_dict()
        data["policy_version"] = self.scorer.policy_version
        with self._lock:
            self._records[tkey] = data
            self._records.move_to_end(tkey)
            while len(self._records) > self.max_cached_records:
                self._records.popitem(last=False)
            if rec.hit:
                self._stats["explore_hits"] += 1
                self._stats["sum_delta_hit"] += rec.delta_hit
                self._stats["sum_hit_pos"] += float(rec.hit_pos or 0)
            else:
                self._stats["explore_no_hits"] += 1
            self._stats["sum_weight"] += rec.importance_weight
            if self.records_log is not None:
                self.records_log.parent.mkdir(parents=True, exist_ok=True)
                with self.records_log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"key": tkey, **data}) + "\n")
        return tkey

    def lookup(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._records.get(key)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self._stats)
            hits = max(s["explore_hits"], 1)
            tot_exp = max(s["explore_hits"] + s["explore_no_hits"], 1)
            return {
                **s,
                "policy_version": self.scorer.policy_version,
                "hit_rate": s["explore_hits"] / tot_exp,
                "mean_delta_hit": s["sum_delta_hit"] / hits if s["explore_hits"] else 0.0,
                "mean_hit_pos": s["sum_hit_pos"] / hits if s["explore_hits"] else 0.0,
                "mean_weight": s["sum_weight"] / tot_exp,
            }

    def run_explore_sync(self, body: dict[str, Any]) -> dict[str, Any]:
        prompt_ids = list(body["token_ids"])
        sp = dict(body.get("sampling_params") or {})
        max_tokens = int(sp.get("max_tokens", 16384))
        temperature = float(sp.get("temperature", 1.0))
        stop_ids = sp.get("stop_token_ids") or []
        base_seed = sp.get("seed")
        chunk_counter = [0]
        last_raw_resp: list[dict[str, Any]] = []

        with httpx.Client(timeout=3600.0) as client:
            def generate_fn(prefix: list[int], budget: int) -> GenerateChunkResult:
                call_body = dict(body)
                call_sp = dict(sp)
                call_sp["max_tokens"] = int(budget)
                if base_seed is not None:
                    call_sp["seed"] = int(base_seed) + chunk_counter[0] * 9973
                chunk_counter[0] += 1
                call_body["token_ids"] = prefix
                call_body["sampling_params"] = call_sp
                resp = client.post(f"{self.upstream_url}/inference/v1/generate", json=call_body)
                resp.raise_for_status()
                payload = resp.json()
                last_raw_resp[:] = [payload]
                ch = payload["choices"][0]
                tids = list(ch.get("token_ids") or [])
                lps = _decode_f32_array(ch.get("completion_logprobs"), len(tids))
                return GenerateChunkResult(
                    token_ids=tids,
                    logprobs=lps,
                    finish_reason=str(ch.get("finish_reason") or "stop"),
                    weight_versions=ch.get("weight_versions"),
                )

            result, rec = self.explorer.explore(
                prompt_ids,
                generate_fn,
                max_tokens=max_tokens,
                temperature=temperature,
                stop_token_ids=stop_ids,
            )

        self.record_exploration(prompt_ids, result.token_ids, rec)
        out = dict(last_raw_resp[0]) if last_raw_resp else {"choices": [{}]}
        choice = dict(out["choices"][0])
        choice["token_ids"] = result.token_ids
        choice["finish_reason"] = result.finish_reason
        choice["completion_logprobs"] = _encode_f32_array(result.logprobs)
        if result.weight_versions is not None:
            choice["weight_versions"] = result.weight_versions
        out["choices"] = [choice]
        if "usage" in out and isinstance(out["usage"], dict):
            out["usage"] = {
                **out["usage"],
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(result.token_ids),
                "total_tokens": len(prompt_ids) + len(result.token_ids),
            }
        return out


def create_app(state: Loop2ExploreState) -> FastAPI:
    app = FastAPI(title="Loop2ExploreProxy")
    # Separate high-capacity generate pool from dedicated admin pool so paused
    # /inference/v1/generate requests can NEVER exhaust connections for /pause /update_weights /resume.
    gen_client = httpx.AsyncClient(
        timeout=3600.0,
        limits=httpx.Limits(max_connections=1024, max_keepalive_connections=256),
    )
    admin_client = httpx.AsyncClient(
        timeout=3600.0,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
    )
    explore_executor = ThreadPoolExecutor(max_workers=256, thread_name_prefix="loop2-explore")
    reload_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="loop2-reload")

    @app.on_event("shutdown")
    async def _close():
        await gen_client.aclose()
        await admin_client.aclose()
        explore_executor.shutdown(wait=False, cancel_futures=True)
        reload_executor.shutdown(wait=False, cancel_futures=True)

    @app.get("/loop2/lookup")
    async def lookup(key: str):
        rec = state.lookup(key)
        return {"found": rec is not None, "record": rec}

    @app.get("/loop2/stats")
    async def stats():
        return state.stats()

    @app.post("/inference/v1/generate")
    async def generate(request: Request):
        raw = await request.body()
        body = json.loads(raw)
        prompt_ids = body.get("token_ids")
        # Never intervene on prefill/prompt_logprobs scoring calls or missing token_ids
        sp = body.get("sampling_params") or {}
        is_scoring = sp.get("prompt_logprobs") is not None and int(sp.get("max_tokens", 1)) <= 1
        if not prompt_ids or is_scoring or state.assign_role(prompt_ids) == "normal":
            upstream = await gen_client.post(
                f"{state.upstream_url}/inference/v1/generate",
                content=raw,
                headers={"content-type": "application/json"},
            )
            return Response(content=upstream.content, status_code=upstream.status_code, media_type="application/json")

        payload = await asyncio.get_running_loop().run_in_executor(explore_executor, state.run_explore_sync, body)
        return payload

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    async def proxy_all(path: str, request: Request):
        raw = await request.body()
        query = f"?{request.url.query}" if request.url.query else ""
        url = f"{state.upstream_url}/{path}{query}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        upstream = await admin_client.request(request.method, url, content=raw, headers=headers)

        # Keep DualDepthScorer bit-exact with vLLM after filesystem weight updates.
        if request.method == "POST" and ("update_weights" in path or "reload_weights" in path) and upstream.is_success:
            try:
                req_json = json.loads(raw) if raw else {}
                model_path = req_json.get("weight_dir") or req_json.get("model_path") or req_json.get("weights_path")
                step = req_json.get("weight_version") if "weight_version" in req_json else req_json.get("step")
                if model_path and Path(model_path).exists():
                    await asyncio.get_running_loop().run_in_executor(reload_executor, state.scorer.reload_weights, model_path, step)
                    print(f"[Loop2ExploreProxy] Reloaded DualDepthScorer from {model_path} (version={step})", flush=True)
            except Exception as exc:
                print(f"[Loop2ExploreProxy] WARNING: failed to reload DualDepthScorer: {exc}", flush=True)

        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type"),
        )

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18944)
    p.add_argument("--upstream", required=True, help="Upstream vLLM server root URL, e.g. http://127.0.0.1:18941")
    p.add_argument("--model", type=Path, required=True, help="Initial HF checkpoint path for DualDepthScorer")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attn", default="auto", choices=("auto", "sdpa", "flash_attention_4", "dory_fast"))
    p.add_argument("--shallow-depth", type=int, default=1)
    p.add_argument("--deep-depth", type=int, default=4)
    p.add_argument("--num-normal", type=int, default=6)
    p.add_argument("--num-explore", type=int, default=2)
    p.add_argument("--threshold-xi", type=float, default=0.45)
    p.add_argument("--chunk-sizes", default="512,1024,2048,4096,8192")
    p.add_argument("--stop-token-ids", default="")
    p.add_argument("--records-log", type=Path, default=None)
    args = p.parse_args()

    chunks = tuple(int(x) for x in args.chunk_sizes.split(",") if x.strip())
    stops = {int(x) for x in args.stop_token_ids.split(",") if x.strip()}
    scorer = DualDepthScorer.from_checkpoint(
        args.model,
        device=args.device,
        shallow_depth=args.shallow_depth,
        deep_depth=args.deep_depth,
        attn_implementation=args.attn,
    )
    state = Loop2ExploreState(
        args.upstream,
        scorer,
        num_normal=args.num_normal,
        num_explore=args.num_explore,
        threshold_xi=args.threshold_xi,
        chunk_sizes=chunks,
        stop_token_ids=stops,
        records_log=args.records_log,
    )
    app = create_app(state)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
