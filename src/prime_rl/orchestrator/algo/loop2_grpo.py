"""Loop² Joint Policy Optimization (Section 5.2f): Normal GRPO + Upward Complementary Exploration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import verifiers.v1 as vf

from prime_rl.configs.algorithm import LinearSubagentLengthPenaltyConfig, Loop2GRPOAlgoConfig
from prime_rl.loop2.upward import trajectory_key
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantage, assign_rl_weight

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead
    from prime_rl.orchestrator.clients import InferenceClient


class Loop2GRPOAlgorithm(Algorithm):
    """Joint Deep RL objective: L_RL = L_GRPO^(K) + lambda * L_up (Section 5.2f).

    - Normal rollouts (N_K): scored strictly by group-relative GRPO without mixing exploration
      rollouts into their baseline or length shaping.
    - Exploration rollouts (N_exp): scored by importance-corrected advantage
      A_up(tau) = W(tau) * (R(tau) - b(x)), where b(x) is the mean raw task reward of the same
      prompt's Normal rollouts and W(tau) = D_{t*}(y_{t*}) / q*(y_{t*}) in [0, 2].
    - Even when Normal rollouts have zero variance (all pass or all fail), Exploration rollouts
      with R(tau) != b(x) receive nonzero A_up(tau) and are preserved for training.
    """

    def __init__(self, config: Loop2GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation
        self.upward_lambda = float(config.upward_lambda)
        self.upward_norm_mode = config.upward_norm_mode
        self.explore_proxy_url = config.explore_proxy_url.rstrip("/") if config.explore_proxy_url else None
        self._lookup_client: httpx.AsyncClient | None = None

    def reconfigure(self, config: Loop2GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty
        self.upward_lambda = float(config.upward_lambda)

    async def score_episode(self, episode: vf.Episode) -> None:
        if not self.explore_proxy_url:
            return
        if self._lookup_client is None:
            self._lookup_client = httpx.AsyncClient(timeout=10.0)
        for _, trace in iter_trainable_traces([episode]):
            if "loop2_role" in trace.info:
                continue
            branch = trace.branches[-1]
            mask = branch.sampled_mask
            token_ids = branch.token_ids
            if not len(token_ids) or not mask.any():
                continue
            first_sampled = int(mask.argmax())
            prompt_ids = token_ids[:first_sampled].tolist()
            comp_ids = token_ids[mask].tolist()
            tkey = trajectory_key(prompt_ids, comp_ids)
            resp = await self._lookup_client.get(f"{self.explore_proxy_url}/loop2/lookup", params={"key": tkey})
            resp.raise_for_status()
            data = resp.json()
            if data.get("found") and data.get("record"):
                rec = data["record"]
                trace.info["loop2_role"] = rec.get("role", "explore")
                trace.info["loop2_hit"] = bool(rec.get("hit", False))
                trace.info["loop2_hit_pos"] = rec.get("hit_pos")
                trace.info["loop2_delta"] = float(rec.get("delta_hit", 0.0))
                trace.info["loop2_importance_weight"] = float(rec.get("importance_weight", 1.0))
                trace.info["loop2_deep_logprob"] = rec.get("deep_logprob")
                trace.info["loop2_proposal_logprob"] = rec.get("proposal_logprob")
            else:
                trace.info["loop2_role"] = "normal"

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        import torch

        all_traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if not all_traces:
            return

        normal_traces = [t for t in all_traces if t.info.get("loop2_role") != "explore"]
        explore_traces = [t for t in all_traces if t.info.get("loop2_role") == "explore"]

        # 1. Normal rollouts: standard GRPO strictly isolated from exploration rollouts.
        normal_tokens = sum(t.trainable_tokens for t in normal_traces)
        normal_mean_len = normal_tokens / max(len(normal_traces), 1)
        if normal_traces:
            rewards = torch.tensor([t.reward for t in normal_traces], dtype=torch.float32)
            length_penalty = self.length_penalty
            if length_penalty is None:
                shaped = rewards
            else:
                subagent_weight = (
                    length_penalty.subagent_token_weight
                    if isinstance(length_penalty, LinearSubagentLengthPenaltyConfig)
                    else 1.0
                )
                lengths = [t.length_tokens for t in normal_traces]
                output = torch.tensor(
                    [l.output + subagent_weight * l.subagent_output for l in lengths], dtype=rewards.dtype
                )
                inp = torch.tensor(
                    [l.input + subagent_weight * l.subagent_input for l in lengths], dtype=rewards.dtype
                )
                turns = torch.tensor([t.trainable_turns for t in normal_traces], dtype=rewards.dtype)
                penalty_frac = (
                    length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                    + length_penalty.num_input_tokens_weight * (inp / inp.max().clamp(min=1))
                    + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
                )
                shaped = rewards - rewards.mean() * penalty_frac

            if self.length_weighted_baseline and normal_tokens > 0:
                tok_lens = torch.tensor([t.trainable_tokens for t in normal_traces], dtype=rewards.dtype)
                baseline = (tok_lens * shaped).sum() / tok_lens.sum()
            else:
                baseline = shaped.mean()

            advantages = shaped - baseline
            for trace, adv in zip(normal_traces, advantages.tolist(), strict=True):
                assign_advantage(trace, adv)
                if self.loss_aggregation == "prompt" and normal_tokens > 0:
                    assign_rl_weight(trace, 1.0 / normal_tokens)

        # 2. Exploration rollouts: independent Normal baseline b(x) & bounded W(tau) in [0, 2].
        if not explore_traces:
            return
        if not normal_traces or self.upward_lambda <= 0.0:
            for trace in explore_traces:
                assign_advantage(trace, 0.0)
            return

        # Independent raw task-reward baseline from Normal rollouts (Section 5.2f Step 2).
        b_x = sum(float(t.reward) for t in normal_traces) / len(normal_traces)
        n_exp = len(explore_traces)

        for trace in explore_traces:
            raw_w = float(trace.info.get("loop2_importance_weight", 1.0))
            weight_w = max(0.0, min(raw_w, 2.0))
            adv_up = weight_w * (float(trace.reward) - b_x)
            assign_advantage(trace, adv_up)

            tok_len = max(int(trace.trainable_tokens), 1)
            if self.upward_norm_mode == "per_token_mean":
                if self.loss_aggregation == "prompt":
                    # Normal group weights sum to 1.0; explore group weights sum to upward_lambda.
                    assign_rl_weight(trace, self.upward_lambda / (n_exp * tok_len))
                else:
                    assign_rl_weight(trace, self.upward_lambda * (normal_mean_len / tok_len))
            else:
                # Strict Theorem III unnormalized token-sum scaling relative to prompt/token scale.
                if self.loss_aggregation == "prompt" and normal_tokens > 0:
                    assign_rl_weight(trace, self.upward_lambda / (n_exp * max(normal_mean_len, 1.0)))
                else:
                    assign_rl_weight(trace, self.upward_lambda / n_exp)
