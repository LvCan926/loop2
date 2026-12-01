"""Loop² Section 5.1: Downward Residual Distillation primitives."""

from __future__ import annotations

import torch


def residual_target(
    pre_deep: torch.Tensor,
    pre_shallow: torch.Tensor,
    post_deep: torch.Tensor,
    post_shallow: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Construct the downward residual teacher logits (Section 5.1b).

    r_down = (z_K^+ - z_K^-) - (z_d^+ - z_d^-)
    z_down = z_d^+ + alpha * r_down
    """
    return post_shallow + alpha * ((post_deep - pre_deep) - (post_shallow - pre_shallow))


def reverse_kl(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Token-level reverse KL divergence D_KL(p_student || sg[q_target]) in FP32."""
    logp = logits.float().log_softmax(-1)
    logq = target.detach().float().log_softmax(-1)
    return (logp.exp() * (logp - logq)).sum(-1)


def _prepare_dory_forward_kwargs(
    backbone,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
):
    """Build attention masks, RoPE position embeddings, and packed metadata for DoryModel."""
    from prime_rl.trainer.models.dory import _COMPILED_CREATE_BM, _ensure_dory_fast_attention
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    device = input_ids.device
    width = input_ids.shape[-1]
    if position_ids is None:
        position_ids = torch.arange(width, device=device).unsqueeze(0)

    inputs_embeds = backbone.embed_tokens(input_ids)
    attn_impl = getattr(backbone.config, "_attn_implementation", "sdpa")
    extra_kwargs: dict = {}

    if attn_impl == "dory_fast":
        _ensure_dory_fast_attention()
        from prime_rl.trainer.models import dory as dory_mod

        if seq_lens is None:
            seq_lens_i32 = torch.tensor([width], device=device, dtype=torch.int32)
        else:
            seq_lens_i32 = seq_lens.to(device=device, dtype=torch.int32)
        docs = torch.repeat_interleave(
            torch.arange(seq_lens_i32.numel(), device=device, dtype=torch.int32),
            seq_lens_i32,
            output_size=width,
        )
        sw = backbone.config.sliding_window

        def sw_mask(b, h, q_idx, kv_idx):
            return (docs[q_idx] == docs[kv_idx]) & (q_idx >= kv_idx) & (q_idx - kv_idx < sw)

        block_mask = dory_mod._COMPILED_CREATE_BM(sw_mask, B=1, H=None, Q_LEN=width, KV_LEN=width, device=device)
        cu_seqlens = torch.cat(
            [torch.zeros(1, device=device, dtype=torch.int32), seq_lens_i32.cumsum(0, dtype=torch.int32)]
        )
        causal_mask_mapping = {"full_attention": None, "sliding_attention": block_mask}
        extra_kwargs["cu_seqlens"] = cu_seqlens
        extra_kwargs["max_seqlen"] = int(seq_lens_i32.max().item())
    elif seq_lens is not None and seq_lens.numel() > 1:
        docs = torch.repeat_interleave(
            torch.arange(seq_lens.numel(), device=device), seq_lens, output_size=width
        )
        positions = torch.arange(width, device=device)
        distance = positions[:, None] - positions[None, :]
        causal = (docs[:, None] == docs[None, :]) & (distance >= 0)
        causal_mask_mapping = {
            "full_attention": causal[None, None],
            "sliding_attention": (causal & (distance < backbone.config.sliding_window))[None, None],
        }
    else:
        mask_kwargs = {
            "config": backbone.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

    position_embeddings = {
        attention_type: backbone.rotary_emb(inputs_embeds, position_ids, attention_type)
        for attention_type in {layer.attention_type for layer in backbone.layers}
    }
    return inputs_embeds, causal_mask_mapping, position_embeddings, extra_kwargs


def dual_depth_hidden(
    model,
    input_ids: torch.Tensor,
    shallow_depth: int,
    deep_depth: int,
    first: int = 0,
    position_ids: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact hidden states at both ``shallow_depth`` and ``deep_depth`` in a single pass.

    Shares the input layers and the first ``shallow_depth`` recurrent iterations, then runs
    the output layers independently for each depth so output-layer attention is bit-for-bit
    identical to running two separate full forwards.
    """
    if not (0 < shallow_depth < deep_depth):
        raise ValueError(f"Expected 0 < shallow_depth < deep_depth, got ({shallow_depth}, {deep_depth})")

    backbone = model.model
    cfg = backbone.config
    inputs_embeds, masks, pos_embs, extra = _prepare_dory_forward_kwargs(
        backbone, input_ids, position_ids=position_ids, seq_lens=seq_lens
    )

    recurrent_start = cfg.n_input_layers
    recurrent_end = recurrent_start + cfg.n_recurrent_layers
    output_start = cfg.num_hidden_layers - cfg.n_output_layers

    h = inputs_embeds
    for layer in backbone.layers[:recurrent_start]:
        h = layer(
            h,
            attention_mask=masks[layer.attention_type],
            position_embeddings=pos_embs[layer.attention_type],
            cache=None,
            **extra,
        )

    input_hidden = backbone.norm(h)
    shallow_rec = None
    for loop_idx in range(deep_depth):
        h = backbone.norm(h) + input_hidden
        for layer in backbone.layers[recurrent_start:recurrent_end]:
            h = layer(
                h,
                attention_mask=masks[layer.attention_type],
                position_embeddings=pos_embs[layer.attention_type],
                cache=None,
                **extra,
            )
        if loop_idx + 1 == shallow_depth:
            shallow_rec = h

    assert shallow_rec is not None
    h_shallow = shallow_rec
    for layer in backbone.layers[output_start:]:
        h_shallow = layer(
            h_shallow,
            attention_mask=masks[layer.attention_type],
            position_embeddings=pos_embs[layer.attention_type],
            cache=None,
            **extra,
        )
    h_shallow = backbone.norm(h_shallow)

    h_deep = h
    for layer in backbone.layers[output_start:]:
        h_deep = layer(
            h_deep,
            attention_mask=masks[layer.attention_type],
            position_embeddings=pos_embs[layer.attention_type],
            cache=None,
            **extra,
        )
    h_deep = backbone.norm(h_deep)

    return h_shallow[0, first:], h_deep[0, first:]
