"""Comprehensive CPU unit tests for Loop² (Downward Residual OPD + Upward Complementary Exploration)."""

from __future__ import annotations

import asyncio
import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from transformers.models.dory.configuration_dory import DoryConfig

from prime_rl.configs.algorithm import LinearLengthPenaltyConfig, Loop2GRPOAlgoConfig
from prime_rl.env.heads import AgentHead, EpisodeHead, LengthTokens, TaskHead, TraceHead, trace_head
from prime_rl.loop2.downward import dual_depth_hidden, residual_target, reverse_kl
from prime_rl.loop2.explore_proxy import Loop2ExploreState
from prime_rl.loop2.upward import (
    ChunkedFirstHitExplorer,
    DualDepthScorer,
    ExplorationRecord,
    GenerateChunkResult,
    find_first_hit_from_logits,
    minimax_proposal,
    sample_single_intervention,
    trajectory_key,
    tv_distance_from_probs,
)
from prime_rl.orchestrator.algo.loop2_grpo import Loop2GRPOAlgorithm
from prime_rl.orchestrator.algo.routing import is_trainable
from prime_rl.orchestrator.credit import ADVANTAGE_KEY, RL_WEIGHT_KEY
from prime_rl.trainer.loop2 import hidden
from prime_rl.trainer.models.dory import DoryForCausalLM


def make_tiny_dory(seed: int = 0) -> DoryForCausalLM:
    torch.manual_seed(seed)
    cfg = DoryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        n_input_layers=4,
        n_recurrent_layers=4,
        n_output_layers=4,
        n_recurrent_loops=4,
        sliding_window=16,
        layer_types=["sliding_attention", "mlp"] * 6,
    )
    cfg._attn_implementation = "sdpa"
    model = DoryForCausalLM(cfg).eval()
    return model


def make_trace_head(tid: str, reward: float, tokens: int, role: str = "normal", weight_w: float = 1.0) -> EpisodeHead:
    info = {"loop2_role": role}
    if role == "explore":
        info["loop2_importance_weight"] = weight_w
    th = TraceHead(
        id=tid,
        task=TaskHead(key="k1", type="test", hash="h1"),
        agent=AgentHead(name="agent", trainable=True),
        info=info,
        ok=True,
        reward=reward,
        num_turns=1,
        trainable_turns=1,
        trainable_tokens=tokens,
        has_sampled_tokens=True,
        token_layout={0: [tokens]},
        length_tokens=LengthTokens(output=float(tokens), input=10.0),
    )
    return EpisodeHead(id=f"ep-{tid}", task=th.task, traces=[th], ok=True)


class Loop2MathAndEngineTests(unittest.TestCase):
    def test_downward_relative_preference_preservation(self):
        """Method 5.1a Theoretical Result II: log(p_K^+/q_d^*) = log(p_K^-/p_d^-) + C."""
        torch.manual_seed(1)
        z_k_minus = torch.randn(32)
        z_d_minus = torch.randn(32)
        z_k_plus = z_k_minus + 0.5 * torch.randn(32)
        z_d_plus = z_d_minus + 0.2 * torch.randn(32)
        z_target = residual_target(z_k_minus, z_d_minus, z_k_plus, z_d_plus, alpha=1.0)

        log_p_k_plus = z_k_plus.log_softmax(-1)
        log_q_d_star = z_target.log_softmax(-1)
        log_p_k_minus = z_k_minus.log_softmax(-1)
        log_p_d_minus = z_d_minus.log_softmax(-1)

        diff = (log_p_k_plus - log_q_d_star) - (log_p_k_minus - log_p_d_minus)
        # Must be constant across all tokens v
        self.assertLess((diff - diff.mean()).abs().max().item(), 1e-5)
        self.assertGreater(reverse_kl(z_d_plus, z_target).item(), 0.0)

    def test_dual_depth_hidden_exact_parity_with_separate_forwards(self):
        """Single-pass dual_depth_hidden must be bit-identical to two separate forwards."""
        model = make_tiny_dory(seed=7)
        inputs = torch.randint(0, 64, (1, 14))
        with torch.no_grad():
            h_s_dual, h_d_dual = dual_depth_hidden(model, inputs, shallow_depth=1, deep_depth=4, first=4)
            h_s_sep = hidden(model, 1, inputs, 4)
            h_d_sep = hidden(model, 4, inputs, 4)
        torch.testing.assert_close(h_s_dual, h_s_sep, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(h_d_dual, h_d_sep, atol=1e-6, rtol=1e-6)

    def test_minimax_proposal_optimality_and_bounded_weight(self):
        """Theorem I (worst-case ratio == 1+delta) & Theorem II (0 <= W <= 1+delta <= 2)."""
        torch.manual_seed(2)
        ps = torch.randn(100).softmax(-1)
        pd = torch.randn(100).softmax(-1)
        q_star, delta = minimax_proposal(ps, pd)
        tv = tv_distance_from_probs(ps, pd)

        self.assertAlmostEqual(q_star.sum().item(), 1.0, places=6)
        self.assertAlmostEqual(delta.item(), tv.item(), places=6)
        worst_ratio = torch.maximum(ps / q_star, pd / q_star).max().item()
        self.assertAlmostEqual(worst_ratio, 1.0 + delta.item(), places=5)

        # Any other valid distribution q must have >= worst-case ratio
        for _ in range(20):
            q_alt = (q_star + 0.05 * torch.rand_like(q_star))
            q_alt = q_alt / q_alt.sum()
            alt_ratio = torch.maximum(ps / q_alt, pd / q_alt).max().item()
            self.assertGreaterEqual(alt_ratio + 1e-6, worst_ratio)

        # Degenerate case S == D => q* == D, delta == 0
        q_eq, d_eq = minimax_proposal(pd, pd)
        self.assertAlmostEqual(d_eq.item(), 0.0, places=6)
        torch.testing.assert_close(q_eq, pd, atol=1e-6, rtol=1e-6)

        # Sample 500 times and verify W <= 1 + delta <= 2
        fh = find_first_hit_from_logits(ps.log().unsqueeze(0), pd.log().unsqueeze(0), threshold_xi=0.0)
        assert fh is not None
        gen = torch.Generator().manual_seed(123)
        for _ in range(500):
            res = sample_single_intervention(fh, generator=gen)
            self.assertTrue(res.hit)
            self.assertGreaterEqual(res.importance_weight, 0.0)
            self.assertLessEqual(res.importance_weight, 1.0 + fh.delta + 1e-5)
            self.assertLessEqual(res.importance_weight, 2.0 + 1e-5)

    def test_theorem_iii_unbiased_gradient_expectation(self):
        """Exact analytical check: E_{P_B}[W(tau) g(tau)] == E_{P_D}[g(tau)]."""
        torch.manual_seed(3)
        V = 5
        # Learnable deep logits at t=0 and t=1 (conditioned on y0)
        z_d0 = torch.randn(V, requires_grad=True)
        z_d1 = torch.randn(V, V, requires_grad=True)
        z_s0 = torch.randn(V)  # shallow at t=0 (intervention point t*=0)
        rewards = torch.randn(V, V)
        baseline = 0.25

        p_d0 = z_d0.detach().softmax(-1)
        p_s0 = z_s0.softmax(-1)
        q_star0, _ = minimax_proposal(p_s0, p_d0)
        p_d1 = z_d1.detach().softmax(-1)

        # 1. Exact expected gradient under P_D
        log_d0 = z_d0.log_softmax(-1)
        log_d1 = z_d1.log_softmax(-1)
        obj_D = torch.zeros(())
        for y0 in range(V):
            for y1 in range(V):
                prob_D = p_d0[y0] * p_d1[y0, y1]
                adv = rewards[y0, y1] - baseline
                obj_D = obj_D + prob_D * adv * (log_d0[y0] + log_d1[y0, y1])
        g0_D, g1_D = torch.autograd.grad(obj_D, (z_d0, z_d1), retain_graph=True)

        # 2. Exact expected importance-corrected gradient under P_B (intervene at t=0 only)
        obj_B = torch.zeros(())
        for y0 in range(V):
            w_tau = p_d0[y0] / q_star0[y0]
            for y1 in range(V):
                prob_B = q_star0[y0] * p_d1[y0, y1]
                adv_up = w_tau * (rewards[y0, y1] - baseline)
                obj_B = obj_B + prob_B * adv_up * (log_d0[y0] + log_d1[y0, y1])
        g0_B, g1_B = torch.autograd.grad(obj_B, (z_d0, z_d1))

        torch.testing.assert_close(g0_B, g0_D, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(g1_B, g1_D, atol=1e-6, rtol=1e-6)

    def test_chunked_first_hit_explorer_hit_and_no_hit(self):
        """Verify chunked First-hit sets exact deep logprob at t* (never q* logprob) & handles no-hit."""
        model = make_tiny_dory(seed=11)
        scorer = DualDepthScorer(model, shallow_depth=1, deep_depth=4, logit_chunk_size=4)
        prompt = [1, 2, 3, 4]

        # Compute actual TV profile of a deterministic sequence to pick an exact mid-sequence xi
        seq_tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        tv_prof = scorer.compute_tv_profile(prompt, seq_tokens)
        # Pick threshold so hit occurs cleanly
        target_xi = float(np.median(tv_prof))

        def fake_gen(prefix: list[int], budget: int) -> GenerateChunkResult:
            n = min(budget, 5)
            out_ids = [(len(prefix) + i) % 60 + 2 for i in range(n)]
            lps = np.full((n,), -1.234, dtype=np.float32)
            fin = "stop" if len(prefix) + n >= len(prompt) + 10 else "length"
            return GenerateChunkResult(token_ids=out_ids, logprobs=lps, finish_reason=fin, weight_versions=[{"version": "0", "start": 0, "end": n}])

        explorer = ChunkedFirstHitExplorer(scorer, threshold_xi=target_xi, chunk_sizes=(4, 4, 4))
        gen = torch.Generator().manual_seed(99)
        res, rec = explorer.explore(prompt, fake_gen, max_tokens=10, generator=gen)

        self.assertTrue(rec.hit)
        assert rec.hit_pos is not None and rec.deep_logprob is not None
        self.assertGreaterEqual(rec.delta_hit, target_xi - 1e-6)
        self.assertGreaterEqual(rec.importance_weight, 0.0)
        self.assertLessEqual(rec.importance_weight, 1.0 + rec.delta_hit + 1e-5)
        self.assertEqual(len(res.token_ids), len(res.logprobs))
        # Critical: logprob at t* MUST be deep_logprob, NOT proposal_logprob
        self.assertAlmostEqual(float(res.logprobs[rec.hit_pos]), rec.deep_logprob, places=5)
        if rec.proposal_logprob is not None and abs(rec.deep_logprob - rec.proposal_logprob) > 1e-4:
            self.assertNotAlmostEqual(float(res.logprobs[rec.hit_pos]), rec.proposal_logprob, places=4)

        # No-hit fallback when xi > 1.0
        explorer_nohit = ChunkedFirstHitExplorer(scorer, threshold_xi=1.01, chunk_sizes=(4, 4, 4))
        res2, rec2 = explorer_nohit.explore(prompt, fake_gen, max_tokens=10, generator=gen)
        self.assertFalse(rec2.hit)
        self.assertIsNone(rec2.hit_pos)
        self.assertEqual(rec2.importance_weight, 1.0)
        self.assertEqual(len(res2.token_ids), len(res2.logprobs))

    def test_explore_proxy_group_partition_and_lookup(self):
        """Verify 6 normal + 2 explore partition per prompt & trajectory lookup."""
        model = make_tiny_dory(seed=5)
        scorer = DualDepthScorer(model, shallow_depth=1, deep_depth=4)
        state = Loop2ExploreState("http://127.0.0.1:18941", scorer, num_normal=6, num_explore=2)
        p = [1, 2, 3]
        roles = [state.assign_role(p) for _ in range(8)]
        self.assertEqual(roles, ["normal"] * 6 + ["explore"] * 2)

        rec = ExplorationRecord(
            role="explore", hit=True, hit_pos=5, delta_hit=0.5, importance_weight=0.8,
            deep_logprob=-2.0, proposal_logprob=-1.78,
        )
        tkey = state.record_exploration(p, [10, 20, 30], rec)
        self.assertEqual(tkey, trajectory_key(p, [10, 20, 30]))
        got = state.lookup(tkey)
        assert got is not None
        self.assertAlmostEqual(got["importance_weight"], 0.8)
        self.assertAlmostEqual(state.stats()["hit_rate"], 1.0)

    def test_loop2_grpo_isolation_weights_and_zero_var_preservation(self):
        """Verify Normal isolation, exact A_up = W*(R - b(x)), rl_weights, and zero-var preservation."""
        cfg = Loop2GRPOAlgoConfig(
            loss_aggregation="prompt",
            length_weighted_baseline=False,
            length_penalty=None,
            upward_lambda=0.5,
            upward_norm_mode="per_token_mean",
        )
        algo = Loop2GRPOAlgorithm(cfg, clients=None)  # type: ignore[arg-type]

        # Case 1: Normal mixed rewards + Explore rollouts with known W
        eps = [
            make_trace_head("n0", 1.0, 100, "normal"),
            make_trace_head("n1", 0.5, 200, "normal"),
            make_trace_head("n2", 0.0, 100, "normal"),
            make_trace_head("e0", 1.0, 400, "explore", weight_w=0.6),
            make_trace_head("e1", 0.0, 200, "explore", weight_w=1.4),
        ]
        asyncio.run(algo.score_group(eps))
        # Normal mean = 0.5 (strictly unaffected by e0, e1)
        self.assertAlmostEqual(eps[0].traces[0].info[ADVANTAGE_KEY], 0.5, places=6)
        self.assertAlmostEqual(eps[1].traces[0].info[ADVANTAGE_KEY], 0.0, places=6)
        self.assertAlmostEqual(eps[2].traces[0].info[ADVANTAGE_KEY], -0.5, places=6)
        # Explore advantages = W * (R - 0.5)
        self.assertAlmostEqual(eps[3].traces[0].info[ADVANTAGE_KEY], 0.6 * (1.0 - 0.5), places=6)
        self.assertAlmostEqual(eps[4].traces[0].info[ADVANTAGE_KEY], 1.4 * (0.0 - 0.5), places=6)
        # Total normal rl_weight sum == 1.0, total explore rl_weight sum == upward_lambda (0.5)
        norm_w_sum = sum(eps[i].traces[0].info[RL_WEIGHT_KEY] * eps[i].traces[0].trainable_tokens for i in range(3))
        exp_w_sum = sum(eps[i].traces[0].info[RL_WEIGHT_KEY] * eps[i].traces[0].trainable_tokens for i in range(3, 5))
        self.assertAlmostEqual(norm_w_sum, 1.0, places=6)
        self.assertAlmostEqual(exp_w_sum, 0.5, places=6)

        # Case 2: Normal ALL ZERO (zero-variance), Explore finds reward 1.0 => MUST be preserved!
        eps2 = [
            make_trace_head(f"nz{i}", 0.0, 100, "normal") for i in range(6)
        ] + [
            make_trace_head("ez0", 1.0, 250, "explore", weight_w=0.75),
            make_trace_head("ez1", 0.0, 250, "explore", weight_w=1.2),
        ]
        asyncio.run(algo.score_group(eps2))
        for i in range(6):
            self.assertFalse(is_trainable(eps2[i].traces[0]))
        self.assertTrue(is_trainable(eps2[6].traces[0]))
        self.assertAlmostEqual(eps2[6].traces[0].info[ADVANTAGE_KEY], 0.75, places=6)
        self.assertFalse(is_trainable(eps2[7].traces[0]))

    def test_loop2_grpo_token_sum_mode_and_length_penalty_isolation(self):
        """Verify token_sum mode and that length_penalty only shapes Normal, not Explore b(x)."""
        cfg = Loop2GRPOAlgoConfig(
            loss_aggregation="prompt",
            length_weighted_baseline=True,
            length_penalty=LinearLengthPenaltyConfig(
                num_output_tokens_weight=0.1, num_input_tokens_weight=0.0, num_turns_weight=0.0
            ),
            upward_lambda=0.4,
            upward_norm_mode="token_sum",
        )
        algo = Loop2GRPOAlgorithm(cfg, clients=None)  # type: ignore[arg-type]
        eps = [
            make_trace_head("n0", 1.0, 100, "normal"),
            make_trace_head("n1", 1.0, 200, "normal"),
            make_trace_head("e0", 0.5, 300, "explore", weight_w=0.8),
        ]
        asyncio.run(algo.score_group(eps))
        # Normal group: shorter n0 > longer n1 because of length_penalty
        self.assertGreater(eps[0].traces[0].info[ADVANTAGE_KEY], eps[1].traces[0].info[ADVANTAGE_KEY])
        # Explore b(x) uses RAW Normal reward (1.0), NOT length-penalized reward
        self.assertAlmostEqual(eps[2].traces[0].info[ADVANTAGE_KEY], 0.8 * (0.5 - 1.0), places=6)
        # In token_sum mode, weight per token is independent of e0's own length (scales with total tokens = 300)
        w_per_tok = eps[2].traces[0].info[RL_WEIGHT_KEY]
        self.assertAlmostEqual(w_per_tok * 300, 0.4 * (300 / 150.0), places=6)


    def test_multistep_opd_diagnostics_and_save_steps(self):
        """Verify single-process multi-step OPD, fixed-probe diagnostics, and --save-steps."""
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        import torch.distributed.checkpoint as dcp
        from prime_rl.trainer.loop2 import update as opd_update
        from prime_rl.utils.weights import save_state_dict

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pre_dir, post_dir, weights_dir, out_dir = root / "pre", root / "post", root / "weights", root / "out"
            pre_model = make_tiny_dory(seed=11)
            post_model = make_tiny_dory(seed=11)
            with torch.no_grad():
                g = torch.Generator().manual_seed(99)
                for name, p in post_model.named_parameters():
                    if "layers" in name:
                        p.add_(0.15 * torch.randn(p.shape, generator=g, dtype=p.dtype))

            for m, d in ((pre_model, pre_dir), (post_model, post_dir)):
                d.mkdir(parents=True, exist_ok=True)
                m.config.save_pretrained(d)
                hf = m.convert_to_hf({n: p.detach().bfloat16() for n, p in m.named_parameters()})
                save_state_dict(hf, d)

            dcp.save(
                {"app": {"model": {n: p.detach().float() for n, p in post_model.named_parameters()}}},
                checkpoint_id=weights_dir,
                no_dist=True,
            )

            rows = [
                {"prompt": [1, 2, 3, 4], "completion": [5, 6, 7, 8, 9, 10], "finish_reason": "stop"},
                {"prompt": [2, 3, 4, 5], "completion": [11, 12, 13, 14, 15, 16], "finish_reason": "stop"},
                {"prompt": [3, 4, 5, 6], "completion": [17, 18, 19, 20, 21, 22], "finish_reason": "stop"},
                {"prompt": [4, 5, 6, 7], "completion": [23, 24, 25, 26, 27, 28], "finish_reason": "stop"},
            ]
            rollouts_path = root / "rollouts.json"
            rollouts_path.write_text(json.dumps(rows))

            args = SimpleNamespace(
                pre=pre_dir,
                post=post_dir,
                weights=weights_dir,
                rollouts=rollouts_path,
                output=out_dir,
                optimizer=None,
                lr=1e-4,
                weight_decay=0.0,
                max_norm=1.0,
                batch_size=2,
                steps=2,
                save_steps="1,2",
                probe_size=2,
                threshold_xi=0.2,
                alpha=1.0,
                shallow_depth=1,
                deep_depth=4,
                chunk_size=4,
                attn="sdpa",
            )
            opd_update(args, rank=0, device=torch.device("cpu"))

            diag = json.loads((out_dir / "diagnostics.json").read_text())
            self.assertEqual([d["step"] for d in diag], [0, 1, 2])
            self.assertLess(diag[0]["probe_deep_self_kl"], 1e-5)
            self.assertAlmostEqual(diag[0]["probe_absorption_ratio"], 0.0, places=6)
            self.assertGreater(diag[0]["probe_shallow_rev_kl"], 0.0)
            # Step 1 trains on the fixed probe batch so probe Reverse KL must strictly drop
            self.assertLess(diag[1]["probe_shallow_rev_kl"], diag[0]["probe_shallow_rev_kl"])
            self.assertGreater(diag[1]["probe_absorption_ratio"], 0.0)
            # Step 2 updates weights further (confirming BF16 sync between steps)
            self.assertGreater(diag[1]["probe_deep_self_kl"], diag[0]["probe_deep_self_kl"])
            self.assertNotAlmostEqual(diag[2]["probe_deep_self_kl"], diag[1]["probe_deep_self_kl"], places=7)
            for entry in diag:
                self.assertGreaterEqual(entry["probe_tv_mean"], 0.0)
                self.assertLessEqual(entry["probe_tv_mean"], 1.0)
                self.assertGreaterEqual(entry["probe_tv_p90"], 0.0)
                self.assertLessEqual(entry["probe_tv_p90"], 1.0)
            # Intermediate & final checkpoints exist
            self.assertTrue((out_dir / "step_1/policy/config.json").is_file())
            self.assertTrue((out_dir / "step_1/metrics.json").is_file())
            self.assertTrue((out_dir / "step_2/metrics.json").is_file())
            self.assertTrue((out_dir / "policy/config.json").is_file())
            self.assertTrue((out_dir / "metrics.json").is_file())

    def test_sample_opd_prompts_dedup(self):
        """Verify sample_opd_prompts deduplicates identical prompt texts cleanly."""
        import json
        import tempfile
        from pathlib import Path
        from validation.loop2.run_loop2 import sample_opd_prompts

        class DummyTok:
            def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True):
                return [ord(c) for c in msgs[0]["content"]]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.json"
            data = [
                {"key": "a1", "prompt": "alpha"},
                {"key": "a2", "prompt": "alpha"},
                {"key": "b1", "prompt": "beta"},
                {"key": "c1", "prompt": "gamma"},
                {"key": "d1", "prompt": "delta"},
                {"key": "d2", "prompt": "  delta  "},
            ]
            p.write_text(json.dumps(data))
            batches = sample_opd_prompts(p, DummyTok(), num_batches=2, batch_size=2, seed=42)
            self.assertEqual(len(batches), 2)
            flat_prompts = [tuple(r["prompt"]) for b in batches for r in b]
            self.assertEqual(len(flat_prompts), 4)
            self.assertEqual(len(set(flat_prompts)), 4)

if __name__ == "__main__":
    unittest.main()
