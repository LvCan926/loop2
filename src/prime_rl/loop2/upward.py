"""Loop² Section 5.2: Upward Single-intervention Complementary Exploration."""

from __future__ import annotations

import hashlib
import struct
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

from prime_rl.loop2.downward import dual_depth_hidden


@dataclass(frozen=True)
class FirstHit:
    """First generation position where TV(S_t, D_t) >= threshold_xi."""

    pos: int
    delta: float
    p_shallow: torch.Tensor
    p_deep: torch.Tensor
    q_star: torch.Tensor
    log_p_deep: torch.Tensor
    log_q_star: torch.Tensor


@dataclass(frozen=True)
class InterventionResult:
    """Single-point Minimax sampling outcome (Section 5.2d-5.2e)."""

    hit: bool
    hit_pos: int | None
    token_id: int | None
    delta_hit: float
    importance_weight: float
    deep_logprob: float | None
    proposal_logprob: float | None


@dataclass(frozen=True)
class ExplorationRecord:
    """Metadata recorded for an exploration trajectory and queried by Loop2GRPOAlgorithm."""

    role: str
    hit: bool
    hit_pos: int | None
    delta_hit: float
    importance_weight: float
    deep_logprob: float | None
    proposal_logprob: float | None
    num_draft_chunks: int = 0
    draft_tokens_before_hit: int = 0
    total_completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def trajectory_key(prompt_ids: Sequence[int], completion_ids: Sequence[int]) -> str:
    """Stable hash of (prompt_ids, completion_ids) for matching proxy metadata to traces."""
    h = hashlib.sha256()
    h.update(struct.pack("<II", len(prompt_ids), len(completion_ids)))
    if prompt_ids:
        h.update(np.asarray(prompt_ids, dtype=np.int32).tobytes())
    if completion_ids:
        h.update(np.asarray(completion_ids, dtype=np.int32).tobytes())
    return h.hexdigest()


def prompt_key(prompt_ids: Sequence[int]) -> str:
    """Stable hash of prompt_ids for per-prompt Normal/Explore group partitioning."""
    h = hashlib.sha256()
    h.update(struct.pack("<I", len(prompt_ids)))
    if prompt_ids:
        h.update(np.asarray(prompt_ids, dtype=np.int32).tobytes())
    return h.hexdigest()


def tv_distance_from_probs(p_shallow: torch.Tensor, p_deep: torch.Tensor) -> torch.Tensor:
    """Exact total variation distance D_TV(S, D) = 0.5 * sum_v |S(v) - D(v)| in FP32."""
    return 0.5 * (p_shallow.float() - p_deep.float()).abs().sum(dim=-1)


def minimax_proposal(p_shallow: torch.Tensor, p_deep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct the Minimax joint-coverage exploration distribution (Theorem I).

    q*(v) = max(S(v), D(v)) / (1 + D_TV(S, D))
    Returns (q_star, delta).
    """
    ps = p_shallow.float()
    pd = p_deep.float()
    upper = torch.maximum(ps, pd)
    norm = upper.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    q_star = upper / norm
    delta = (norm.squeeze(-1) - 1.0).clamp(0.0, 1.0)
    return q_star, delta


def find_first_hit_from_logits(
    logits_shallow: torch.Tensor,
    logits_deep: torch.Tensor,
    threshold_xi: float,
    *,
    temperature: float = 1.0,
    chunk_size: int = 64,
) -> FirstHit | None:
    """Find the earliest position t* with D_TV(S_t, D_t) >= threshold_xi in chunked FP32."""
    if logits_shallow.shape != logits_deep.shape:
        raise ValueError(f"Mismatched logit shapes: {logits_shallow.shape} vs {logits_deep.shape}")
    if logits_shallow.ndim != 2:
        raise ValueError(f"Expected 2D [T, V] logits, got {logits_shallow.shape}")
    total_t = logits_shallow.shape[0]
    if total_t == 0:
        return None
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    for start in range(0, total_t, chunk_size):
        end = min(start + chunk_size, total_t)
        zs = logits_shallow[start:end].float() * inv_temp
        zd = logits_deep[start:end].float() * inv_temp
        log_ps = zs.log_softmax(dim=-1)
        log_pd = zd.log_softmax(dim=-1)
        ps = log_ps.exp()
        pd = log_pd.exp()
        deltas = tv_distance_from_probs(ps, pd)
        hits = torch.nonzero(deltas >= threshold_xi, as_tuple=False)
        if hits.numel() > 0:
            local_idx = int(hits[0].item())
            ps_t = ps[local_idx]
            pd_t = pd[local_idx]
            q_star, delta_t = minimax_proposal(ps_t, pd_t)
            log_q_star = torch.log(q_star.clamp_min(1e-30))
            return FirstHit(
                pos=start + local_idx,
                delta=float(delta_t.item()),
                p_shallow=ps_t,
                p_deep=pd_t,
                q_star=q_star,
                log_p_deep=log_pd[local_idx],
                log_q_star=log_q_star,
            )
    return None


def sample_single_intervention(
    first_hit: FirstHit | None,
    *,
    generator: torch.Generator | None = None,
) -> InterventionResult:
    """Sample y_{t*} ~ q* and compute the exact bounded trajectory weight W(tau) in [0, 2]."""
    if first_hit is None:
        return InterventionResult(
            hit=False,
            hit_pos=None,
            token_id=None,
            delta_hit=0.0,
            importance_weight=1.0,
            deep_logprob=None,
            proposal_logprob=None,
        )
    token_id = int(torch.multinomial(first_hit.q_star, num_samples=1, generator=generator).item())
    deep_prob = float(first_hit.p_deep[token_id].item())
    prop_prob = float(first_hit.q_star[token_id].item())
    weight = deep_prob / max(prop_prob, 1e-30)
    upper = 1.0 + first_hit.delta
    if weight < -1e-6 or weight > min(upper, 2.0) + 1e-4:
        raise RuntimeError(
            f"Importance weight out of theoretical bound [0, 1+delta<=2]: W={weight:.6f}, delta={first_hit.delta:.6f}"
        )
    weight = max(0.0, min(weight, 2.0))
    return InterventionResult(
        hit=True,
        hit_pos=first_hit.pos,
        token_id=token_id,
        delta_hit=first_hit.delta,
        importance_weight=weight,
        deep_logprob=float(first_hit.log_p_deep[token_id].item()),
        proposal_logprob=float(first_hit.log_q_star[token_id].item()),
    )


class DualDepthScorer:
    """Computes exact dual-depth (shallow d, deep K) First-hit checks on a frozen Dory policy."""

    def __init__(
        self,
        model,
        *,
        shallow_depth: int = 1,
        deep_depth: int = 4,
        logit_chunk_size: int = 64,
    ):
        self.model = model
        self.shallow_depth = shallow_depth
        self.deep_depth = deep_depth
        self.logit_chunk_size = logit_chunk_size
        self.policy_version: int = 0
        self._lock = threading.Lock()

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str | Path,
        device: str | torch.device = "cuda:0",
        *,
        shallow_depth: int = 1,
        deep_depth: int = 4,
        attn_implementation: str = "auto",
        logit_chunk_size: int = 64,
    ) -> "DualDepthScorer":
        from prime_rl.trainer.loop2 import native_model

        model = native_model(model_path, device, attn_implementation=attn_implementation).eval().requires_grad_(False)
        return cls(
            model,
            shallow_depth=shallow_depth,
            deep_depth=deep_depth,
            logit_chunk_size=logit_chunk_size,
        )

    def reload_weights(self, weights_dir: str | Path, policy_version: int | None = None) -> None:
        """Hot-reload HF safetensors weights in-place to stay bit-exact with vLLM."""
        shards = sorted(Path(weights_dir).glob("model*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No model*.safetensors found in {weights_dir}")
        state: dict[str, torch.Tensor] = {}
        for shard in shards:
            state.update(load_file(str(shard)))
        prime_state = self.model.convert_to_prime(state)
        with self._lock, torch.no_grad():
            self.model.load_state_dict(prime_state, strict=True)
            if policy_version is not None:
                self.policy_version = int(policy_version)
            else:
                self.policy_version += 1

    @torch.no_grad()
    def find_first_hit(
        self,
        prompt_ids: Sequence[int],
        draft_ids: Sequence[int],
        start_completion_pos: int,
        threshold_xi: float,
        *,
        temperature: float = 1.0,
    ) -> FirstHit | None:
        """Check completion positions [start_completion_pos, len(draft_ids)) for First-hit.

        Causal alignment: hidden state at sequence index ``len(prompt_ids) - 1 + j``
        predicts completion token ``j`` given context ``prompt_ids + draft_ids[:j]``.
        """
        if not draft_ids or start_completion_pos >= len(draft_ids):
            return None
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        device = next(self.model.parameters()).device
        seq = list(prompt_ids) + list(draft_ids[:-1])
        first = len(prompt_ids) - 1 + start_completion_pos
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)

        with self._lock:
            h_s, h_d = dual_depth_hidden(
                self.model,
                input_ids,
                self.shallow_depth,
                self.deep_depth,
                first=first,
            )
            num_pos = h_s.shape[0]
            inv_temp = 1.0 / max(float(temperature), 1e-6)
            for offset in range(0, num_pos, self.logit_chunk_size):
                sl = slice(offset, offset + self.logit_chunk_size)
                zs = self.model.lm_head(h_s[sl])["logits"].float() * inv_temp
                zd = self.model.lm_head(h_d[sl])["logits"].float() * inv_temp
                log_ps = zs.log_softmax(dim=-1)
                log_pd = zd.log_softmax(dim=-1)
                ps = log_ps.exp()
                pd = log_pd.exp()
                deltas = tv_distance_from_probs(ps, pd)
                hits = torch.nonzero(deltas >= threshold_xi, as_tuple=False)
                if hits.numel() > 0:
                    local_idx = int(hits[0].item())
                    ps_t = ps[local_idx].cpu()
                    pd_t = pd[local_idx].cpu()
                    q_star, delta_t = minimax_proposal(ps_t, pd_t)
                    log_q_star = torch.log(q_star.clamp_min(1e-30))
                    return FirstHit(
                        pos=start_completion_pos + offset + local_idx,
                        delta=float(delta_t.item()),
                        p_shallow=ps_t,
                        p_deep=pd_t,
                        q_star=q_star,
                        log_p_deep=log_pd[local_idx].cpu(),
                        log_q_star=log_q_star,
                    )
        return None

    @torch.no_grad()
    def compute_tv_profile(
        self,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Compute exact per-token TV(S_t, D_t) across an entire completion for xi calibration."""
        if not completion_ids:
            return np.zeros((0,), dtype=np.float32)
        device = next(self.model.parameters()).device
        seq = list(prompt_ids) + list(completion_ids[:-1])
        first = len(prompt_ids) - 1
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)
        inv_temp = 1.0 / max(float(temperature), 1e-6)
        out = []
        with self._lock:
            h_s, h_d = dual_depth_hidden(
                self.model, input_ids, self.shallow_depth, self.deep_depth, first=first
            )
            for offset in range(0, h_s.shape[0], self.logit_chunk_size):
                sl = slice(offset, offset + self.logit_chunk_size)
                zs = self.model.lm_head(h_s[sl])["logits"].float() * inv_temp
                zd = self.model.lm_head(h_d[sl])["logits"].float() * inv_temp
                deltas = tv_distance_from_probs(zs.softmax(dim=-1), zd.softmax(dim=-1))
                out.append(deltas.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)


@dataclass
class GenerateChunkResult:
    """Normalized result of one deep-policy generation call."""

    token_ids: list[int]
    logprobs: np.ndarray  # float32 [len(token_ids)]
    finish_reason: str
    weight_versions: list[dict[str, Any]] | None = None


def _shift_weight_versions(
    spans: list[dict[str, Any]] | None,
    offset: int,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if not spans:
        return []
    shifted = []
    for span in spans:
        s = int(span["start"])
        e = int(span["end"])
        if limit is not None:
            if s >= limit:
                continue
            e = min(e, limit)
        if e > s:
            shifted.append({"version": span["version"], "start": s + offset, "end": e + offset})
    return shifted


def _merge_weight_versions(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for span in spans:
        if merged and str(merged[-1]["version"]) == str(span["version"]) and merged[-1]["end"] == span["start"]:
            merged[-1]["end"] = span["end"]
        else:
            merged.append(dict(span))
    return merged


class ChunkedFirstHitExplorer:
    """Two-phase exact First-hit + Minimax single-intervention explorer.

    Mathematically identical to online step-by-step First-hit:
      1. Generate deep draft chunks (geometric schedule, prefix-cached in vLLM).
      2. Run exact dual-depth First-hit check on each new chunk.
      3. At first t* with D_TV(S_{t*}, D_{t*}) >= xi, sample y_{t*} ~ q* and record W(tau)
         plus exact deep logprob log D_{t*}(y_{t*}) (NEVER log q*, avoiding double-correction
         or IcePop masking of complementary tokens).
      4. Continue generating t*+1 .. EOS/max_tokens via native deep vLLM (prefix cached).
    """

    def __init__(
        self,
        scorer: DualDepthScorer,
        *,
        threshold_xi: float = 0.45,
        chunk_sizes: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
        stop_token_ids: set[int] | None = None,
    ):
        self.scorer = scorer
        self.threshold_xi = float(threshold_xi)
        self.chunk_sizes = tuple(chunk_sizes)
        self.stop_token_ids = set(stop_token_ids or ())

    def explore(
        self,
        prompt_ids: Sequence[int],
        generate_fn: Callable[[list[int], int], GenerateChunkResult],
        *,
        max_tokens: int,
        temperature: float = 1.0,
        stop_token_ids: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[GenerateChunkResult, ExplorationRecord]:
        """Run one single-intervention complementary exploration trajectory."""
        stops = set(self.stop_token_ids)
        if stop_token_ids:
            stops.update(int(x) for x in stop_token_ids)

        prompt = list(prompt_ids)
        draft_ids: list[int] = []
        draft_lps: list[np.ndarray] = []
        draft_spans: list[dict[str, Any]] = []
        num_chunks = 0
        finish_reason = "length"

        hit_result: InterventionResult | None = None
        while len(draft_ids) < max_tokens:
            chunk_idx = min(num_chunks, len(self.chunk_sizes) - 1)
            chunk_budget = min(self.chunk_sizes[chunk_idx], max_tokens - len(draft_ids))
            prev_len = len(draft_ids)
            chunk = generate_fn(prompt + draft_ids, chunk_budget)
            num_chunks += 1
            if not chunk.token_ids:
                finish_reason = chunk.finish_reason
                break
            draft_ids.extend(chunk.token_ids)
            draft_lps.append(np.asarray(chunk.logprobs, dtype=np.float32))
            draft_spans.extend(_shift_weight_versions(chunk.weight_versions, prev_len))
            finish_reason = chunk.finish_reason

            first_hit = self.scorer.find_first_hit(
                prompt, draft_ids, prev_len, self.threshold_xi, temperature=temperature
            )
            if first_hit is not None:
                hit_result = sample_single_intervention(first_hit, generator=generator)
                break
            if chunk.finish_reason == "stop":
                break

        flat_draft_lps = np.concatenate(draft_lps, axis=0) if draft_lps else np.zeros((0,), dtype=np.float32)

        if hit_result is None or not hit_result.hit:
            record = ExplorationRecord(
                role="explore",
                hit=False,
                hit_pos=None,
                delta_hit=0.0,
                importance_weight=1.0,
                deep_logprob=None,
                proposal_logprob=None,
                num_draft_chunks=num_chunks,
                draft_tokens_before_hit=len(draft_ids),
                total_completion_tokens=len(draft_ids),
            )
            return (
                GenerateChunkResult(
                    token_ids=draft_ids,
                    logprobs=flat_draft_lps,
                    finish_reason=finish_reason,
                    weight_versions=_merge_weight_versions(draft_spans) or None,
                ),
                record,
            )

        assert hit_result.hit_pos is not None and hit_result.token_id is not None and hit_result.deep_logprob is not None
        t_star = hit_result.hit_pos
        prefix_ids = draft_ids[:t_star]
        prefix_lps = flat_draft_lps[:t_star]
        prefix_spans = _shift_weight_versions(draft_spans, 0, limit=t_star)

        intervened_id = hit_result.token_id
        intervened_lp = np.asarray([hit_result.deep_logprob], dtype=np.float32)
        ver_label = str(self.scorer.policy_version)
        if prefix_spans:
            ver_label = str(prefix_spans[-1]["version"])
        intervened_span = [{"version": ver_label, "start": t_star, "end": t_star + 1}]

        remaining = max_tokens - (t_star + 1)
        if intervened_id in stops or remaining <= 0:
            cont_ids: list[int] = []
            cont_lps = np.zeros((0,), dtype=np.float32)
            cont_spans: list[dict[str, Any]] = []
            final_finish = "stop" if intervened_id in stops else "length"
        else:
            cont = generate_fn(prompt + prefix_ids + [intervened_id], remaining)
            cont_ids = list(cont.token_ids)
            cont_lps = np.asarray(cont.logprobs, dtype=np.float32)
            cont_spans = _shift_weight_versions(cont.weight_versions, t_star + 1)
            final_finish = cont.finish_reason

        full_ids = prefix_ids + [intervened_id] + cont_ids
        full_lps = np.concatenate([prefix_lps, intervened_lp, cont_lps], axis=0)
        full_spans = _merge_weight_versions(prefix_spans + intervened_span + cont_spans)

        record = ExplorationRecord(
            role="explore",
            hit=True,
            hit_pos=t_star,
            delta_hit=hit_result.delta_hit,
            importance_weight=hit_result.importance_weight,
            deep_logprob=hit_result.deep_logprob,
            proposal_logprob=hit_result.proposal_logprob,
            num_draft_chunks=num_chunks,
            draft_tokens_before_hit=t_star,
            total_completion_tokens=len(full_ids),
        )
        return (
            GenerateChunkResult(
                token_ids=full_ids,
                logprobs=full_lps,
                finish_reason=final_finish,
                weight_versions=full_spans or None,
            ),
            record,
        )
