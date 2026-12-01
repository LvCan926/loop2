"""Opt-in probes for the single-step Dory integration validation."""

import hashlib
import json
import os
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from prime_rl.trainer.model import forward


@torch.no_grad()
def snapshot(model, probe_path: Path, phase: str, step: int, optimizer_seconds=None):
    prefix = json.loads((probe_path.parent / "dory-fixed-prefix.json").read_text())
    recurrent = model.config.n_input_layers
    name = f"model.layers.{recurrent}.self_attn.q_proj.weight"
    weight = dict(model.named_parameters())[name].detach()
    if isinstance(weight, DTensor):
        weight = weight.full_tensor()
    flat = weight.float().cpu().contiguous().view(-1)
    fingerprint = hashlib.sha256(flat.numpy().tobytes()).hexdigest()
    ids = torch.tensor([prefix["prompt_ids"]], device="cuda")
    positions = torch.arange(ids.shape[-1], device="cuda")[None, :]
    seq_lens = torch.tensor([ids.shape[-1]], device="cuda")
    logits = forward(model, ids, positions, seq_lens=seq_lens)["logits"][0, -1].float()
    logprob = logits.log_softmax(-1)[prefix["fixed_token"]].item()
    if torch.distributed.get_rank() == 0:
        result = dict(
            phase=phase, step=step, pid=os.getpid(), depth=model.config.n_recurrent_loops,
            parameter=name, parameter_hash=fingerprint, parameter_dtype=str(weight.dtype),
            parameter_sample=flat[:64].tolist(), prompt_ids=prefix["prompt_ids"],
            fixed_token=prefix["fixed_token"], fixed_logprob=logprob,
            optimizer_seconds=optimizer_seconds,
        )
        with probe_path.open("a") as out:
            out.write(json.dumps(result) + "\n")
