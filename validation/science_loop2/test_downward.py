"""CPU checks for the Prime native downward path, including Dory weight format."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from prime_rl.trainer.loop2 import (
    accumulate,
    hidden,
    native_model,
    residual_target,
    reverse_kl,
    update,
)
from prime_rl.trainer.models.dory import DoryForCausalLM
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.weights import save_state_dict
from protocol import prompt_tokens
from transformers.models.dory.configuration_dory import DoryConfig


def cpu_worker(rank, root):
    from prime_rl.trainer.ckpt import _load_app_state

    torch.set_num_threads(1)
    setup_logger("WARNING")
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2)
    device = torch.device("cpu")
    opts = SimpleNamespace(
        lr=2e-6,
        weight_decay=0.01,
        max_norm=1.0,
        pre=root,
        post=root / "post",
        weights=root / "rl-weights",
        optimizer=None,
        rollouts=root / "rollouts.json",
        output=root / "opd1",
    )
    update(opts, rank, device)
    opts.weights = opts.output / "trainer"
    opts.optimizer = opts.output / "opd-optimizer.pt"
    opts.output = root / "opd2"
    update(opts, rank, device)
    model = native_model(root / "post", device).float()
    rl_optim = torch.optim.AdamW(model.parameters(), lr=2e-6)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    rl_optim.step()
    saved = copy.deepcopy(rl_optim.state_dict())
    _load_app_state(opts.output / "trainer", model, [rl_optim], None, model_only=True)
    torch.testing.assert_close(saved, rl_optim.state_dict())
    reference = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    dcp.load({"app": {"model": reference}}, checkpoint_id=opts.output / "trainer", no_dist=True)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, reference[k], rtol=0, atol=0)
    if rank == 0:
        opd = torch.load(opts.output / "opd-optimizer.pt", weights_only=True)["optimizer"]["state"]
        assert all(int(s["step"]) == 2 for s in opd.values())
        assert json.loads((opts.output / "metrics.json").read_text())["grad_norm"] > 0
        exported = native_model_with_assets(root, opts.output / "policy")
        for k, v in exported.state_dict().items():
            torch.testing.assert_close(v, reference[k].bfloat16(), rtol=0, atol=0)
    dist.barrier()
    dist.destroy_process_group()


def native_model_with_assets(root, policy):
    import shutil

    shutil.copyfile(root / "config.json", policy / "config.json")
    return native_model(policy, "cpu")


class DownwardTest(unittest.TestCase):
    def test_smoke_keeps_each_stage_checkpoint(self):
        from prime_rl.utils.pathing import kept_ckpt_steps
        from protocol import schedule
        from run import rl_config

        self.assertEqual(schedule(True), [(0, 1, [1]), (1, 2, [])])
        for _, end, _ in schedule(True):
            cfg = rl_config(Path("state"), Path("work"), end, online_eval=False)
            self.assertNotIn("eval", cfg["orchestrator"])
            ckpt = cfg["ckpt"]
            self.assertIn(end, kept_ckpt_steps([end], ckpt["keep_last"], ckpt["keep_interval"]))

    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_mask_and_teacher(self):
        self.assertEqual(prompt_tokens([{"token_ids": [2, 5, 8], "mask": [False, False, True]}]), [2, 5])
        x, y, z, t = (torch.randn(2, 13) for _ in range(4))
        torch.testing.assert_close(residual_target(x, y, z, t, 0), t)
        torch.testing.assert_close(residual_target(x, y, z, t), z - x + y)

    def test_native_dory_update(self):
        setup_logger("WARNING")
        cfg = DoryConfig(
            vocab_size=96,
            hidden_size=32,
            head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=64,
            num_hidden_layers=3,
            n_input_layers=1,
            n_recurrent_layers=1,
            n_output_layers=1,
            n_recurrent_loops=4,
            layer_types=["full_attention"] * 3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.save_pretrained(root)
            seed = DoryForCausalLM.from_config(cfg, attn_implementation="sdpa", dtype=torch.bfloat16)
            save_state_dict(seed.convert_to_hf(dict(seed.state_dict())), root)
            pre = native_model(root, "cpu").eval()
            for key, value in seed.state_dict().items():
                torch.testing.assert_close(pre.state_dict()[key], value)
            post = copy.deepcopy(pre)
            with torch.no_grad():
                post.model.layers[1].mlp.down_proj.weight.add_(
                    0.03 * torch.randn_like(post.model.layers[1].mlp.down_proj.weight)
                )
            student = copy.deepcopy(post).train()
            direct = copy.deepcopy(student)
            # More than one head chunk and a nonempty prompt.
            row = {"prompt": [3, 6, 8], "completion": [9, 10, 13] * 23}
            ids = torch.tensor([row["prompt"] + row["completion"][:-1]])
            with torch.no_grad():
                target = residual_target(
                    *[
                        m.lm_head(hidden(m, depth, ids, 2))["logits"]
                        for m, depth in ((pre, 4), (pre, 1), (post, 4), (post, 1))
                    ]
                )
            expected = reverse_kl(direct.lm_head(hidden(direct, 1, ids, 2))["logits"], target).mean()
            expected.backward()
            student.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            n = len(row["completion"])
            actual = accumulate(student, pre, post, row, n, "cpu") / n
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            for (key, p), q in zip(student.named_parameters(), direct.parameters(), strict=True):
                self.assertIsNotNone(p.grad, key)
                torch.testing.assert_close(p.grad.float(), q.grad.float(), atol=2e-5, rtol=0.03)
            self.assertGreater(sum(float(p.grad.float().norm()) for p in student.parameters()), 0)
            # End at the same DCP keyspace that Prime's normal trainer resumes.
            state = {n: p.detach().float() for n, p in student.named_parameters()}
            dcp.save({"app": {"model": state}}, checkpoint_id=root / "dcp", no_dist=True)
            blank = {k: torch.zeros_like(v) for k, v in state.items()}
            dcp.load({"app": {"model": blank}}, checkpoint_id=root / "dcp", no_dist=True)
            for k, value in state.items():
                torch.testing.assert_close(value, blank[k])
            (root / "post").mkdir()
            cfg.save_pretrained(root / "post")
            save_state_dict(post.convert_to_hf(dict(post.state_dict())), root / "post")
            native_weights = {k: v.detach().float() for k, v in post.named_parameters()}
            dcp.save({"app": {"model": native_weights}}, checkpoint_id=root / "rl-weights", no_dist=True)
            batch = [{"prompt": [2, 6], "completion": [8 + i, 14], "finish_reason": "stop"} for i in range(8)]
            (root / "rollouts.json").write_text(json.dumps(batch))
            torch.multiprocessing.spawn(cpu_worker, args=(root,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
