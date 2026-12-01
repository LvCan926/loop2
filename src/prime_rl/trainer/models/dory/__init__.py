"""Dory support for PrimeRL's native trainer and vLLM weight export."""

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.dory.modeling_dory import DoryLMHead, DoryModel

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.models.conversion_ops import ConvOp, PrefixRename, Rename
from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput, cross_entropy_sum

_DORY_FAST_REGISTERED = False
_COMPILED_FLEX = None
_COMPILED_CREATE_BM = None


def _ensure_dory_fast_attention() -> None:
    global _DORY_FAST_REGISTERED, _COMPILED_FLEX, _COMPILED_CREATE_BM
    if _DORY_FAST_REGISTERED:
        return
    from flash_attn.cute.interface import flash_attn_varlen_func
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    _COMPILED_FLEX = torch.compile(flex_attention, dynamic=True)
    _COMPILED_CREATE_BM = torch.compile(create_block_mask, dynamic=True)

    def dory_fast_attention(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask,
        scaling: float,
        dropout: float = 0.0,
        sliding_window: int | None = None,
        **kwargs,
    ):
        if sliding_window is None:
            cu_seqlens = kwargs.get("cu_seqlens")
            max_seqlen = kwargs.get("max_seqlen")
            qt = query.squeeze(0).transpose(0, 1).contiguous()
            kt = key.squeeze(0).transpose(0, 1).contiguous()
            vt = value.squeeze(0).transpose(0, 1).contiguous()
            if cu_seqlens is None:
                length = qt.shape[0]
                cu_seqlens = torch.tensor([0, length], device=qt.device, dtype=torch.int32)
                max_seqlen = length
            out, _ = flash_attn_varlen_func(
                qt,
                kt,
                vt,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=scaling,
                causal=True,
            )
            return out.unsqueeze(0), None
        out = _COMPILED_FLEX(query, key, value, block_mask=attention_mask, scale=scaling, enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register("dory_fast", dory_fast_attention)
    _DORY_FAST_REGISTERED = True


class PackedDoryModel(DoryModel):
    def forward(
        self,
        input_ids=None,
        position_ids=None,
        *,
        seq_lens=None,
        seq_lens_are_pre_shard=False,
        **kwargs,
    ):
        if seq_lens_are_pre_shard:
            raise ValueError("Dory does not support context parallelism")

        attn_impl = getattr(self.config, "_attn_implementation", "sdpa")
        if attn_impl == "dory_fast":
            _ensure_dory_fast_attention()
            if input_ids is not None:
                if input_ids.shape[0] != 1:
                    raise ValueError(f"dory_fast expects packed batch size 1, got {input_ids.shape[0]}")
                width = input_ids.shape[-1]
                device = input_ids.device
            else:
                inputs_embeds = kwargs["inputs_embeds"]
                if inputs_embeds.shape[0] != 1:
                    raise ValueError(f"dory_fast expects packed batch size 1, got {inputs_embeds.shape[0]}")
                width = inputs_embeds.shape[1]
                device = inputs_embeds.device

            if seq_lens is None:
                seq_lens_i32 = torch.tensor([width], device=device, dtype=torch.int32)
            else:
                seq_lens_i32 = seq_lens.to(device=device, dtype=torch.int32)

            docs = torch.repeat_interleave(
                torch.arange(seq_lens_i32.numel(), device=device, dtype=torch.int32),
                seq_lens_i32,
                output_size=width,
            )
            sw = self.config.sliding_window

            def sw_mask(b, h, q_idx, kv_idx):
                return (docs[q_idx] == docs[kv_idx]) & (q_idx >= kv_idx) & (q_idx - kv_idx < sw)

            block_mask = _COMPILED_CREATE_BM(sw_mask, B=1, H=None, Q_LEN=width, KV_LEN=width, device=device)
            cu_seqlens = torch.cat(
                [torch.zeros(1, device=device, dtype=torch.int32), seq_lens_i32.cumsum(0, dtype=torch.int32)]
            )
            kwargs["attention_mask"] = {"full_attention": None, "sliding_attention": block_mask}
            kwargs["cu_seqlens"] = cu_seqlens
            kwargs["max_seqlen"] = int(seq_lens_i32.max().item())
            return super().forward(input_ids=input_ids, position_ids=position_ids, use_cache=False, **kwargs)

        if seq_lens is not None and seq_lens.numel() > 1:
            width = input_ids.shape[-1]
            docs = torch.repeat_interleave(
                torch.arange(seq_lens.numel(), device=input_ids.device), seq_lens, output_size=width,
            )
            positions = torch.arange(width, device=input_ids.device)
            distance = positions[:, None] - positions[None, :]
            causal = (docs[:, None] == docs[None, :]) & (distance >= 0)
            kwargs["attention_mask"] = {
                "full_attention": causal[None, None],
                "sliding_attention": (causal & (distance < self.config.sliding_window))[None, None],
            }
        return super().forward(input_ids=input_ids, position_ids=position_ids, use_cache=False, **kwargs)


class PrimeDoryHead(DoryLMHead):
    def forward(self, hidden_states, labels=None, temperature=None, support=None):
        logits = super().forward(hidden_states)
        if labels is not None and temperature is None:
            return PrimeLmOutput(loss=cross_entropy_sum(logits, labels))
        return PrimeLmOutput(logits=logits)


class DoryForCausalLM(PreTrainedModelPrimeRL):
    # Its learned vocabulary scale belongs to the projection and must reach vLLM.
    preserve_lm_head = True

    def __init__(self, config):
        if getattr(config, "_attn_implementation", None) in ("flash_attention_4", "dory_fast"):
            _ensure_dory_fast_attention()
            config._attn_implementation = "dory_fast"
        super().__init__(config)
        self.model = PackedDoryModel(config)
        self.lm_head = PrimeDoryHead(config)

    @classmethod
    def cp_blocker(cls, config, cp: int) -> str | None:
        return "Dory requires cp=1"

    @classmethod
    def is_hf_state_dict(cls, state_dict) -> bool:
        return any(key.startswith("backbone.") for key in state_dict)

    @classmethod
    def is_prime_state_dict(cls, state_dict) -> bool:
        return any(key.startswith("model.") for key in state_dict)

    @classmethod
    def conversion_chain(cls, config) -> list[ConvOp]:
        ops: list[ConvOp] = [Rename("backbone.embeddings.weight", "model.embed_tokens.weight")]
        for layer in range(config.num_hidden_layers):
            attention = f"backbone.layers.{2 * layer}"
            mlp = f"backbone.layers.{2 * layer + 1}"
            target = f"model.layers.{layer}"
            ops.extend(
                [
                    PrefixRename(f"{attention}.mixer.", f"{target}.self_attn."),
                    PrefixRename(f"{target}.self_attn.g_proj.", f"{target}.self_attn.gate_proj."),
                    PrefixRename(f"{mlp}.mixer.", f"{target}.mlp."),
                    Rename(f"{attention}.attn_alpha", f"{target}.lambda_1"),
                    Rename(f"{mlp}.mlp_alpha", f"{target}.lambda_2"),
                ]
            )
        return ops

    @torch.no_grad()
    def init_buffers_post_meta(self):
        self.model._init_weights(self.model.rotary_emb)
