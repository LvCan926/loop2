"""Loop² (Learning Looped Agents in a Loop): downward residual OPD and upward complementary exploration."""

from prime_rl.loop2.downward import dual_depth_hidden, residual_target, reverse_kl
from prime_rl.loop2.upward import (
    ChunkedFirstHitExplorer,
    DualDepthScorer,
    ExplorationRecord,
    FirstHit,
    GenerateChunkResult,
    InterventionResult,
    find_first_hit_from_logits,
    minimax_proposal,
    prompt_key,
    sample_single_intervention,
    trajectory_key,
    tv_distance_from_probs,
)

__all__ = [
    "ChunkedFirstHitExplorer",
    "DualDepthScorer",
    "ExplorationRecord",
    "FirstHit",
    "GenerateChunkResult",
    "InterventionResult",
    "dual_depth_hidden",
    "find_first_hit_from_logits",
    "minimax_proposal",
    "prompt_key",
    "residual_target",
    "reverse_kl",
    "sample_single_intervention",
    "trajectory_key",
    "tv_distance_from_probs",
]
