import json
import os
from functools import lru_cache
from pathlib import Path

import verifiers.v1 as vf
from transformers import PreTrainedTokenizerFast
from math_utils.answer_parsing import MATH_VERIFY_AVAILABLE
from math_utils.reward import compute_math_reward
from task_io import final_answer


@lru_cache(maxsize=1)
def get_tokenizer():
    model = Path.home() / "models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    return PreTrainedTokenizerFast.from_pretrained(model)


class MathData(vf.TaskData):
    gold: str
    row_id: str


class MathTask(vf.Task[MathData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def exact_math(self, trace: vf.Trace) -> float:
        if not MATH_VERIFY_AVAILABLE:
            raise RuntimeError("The original math_verify dependency is required")
        branch = trace.branches[-1]
        action_ids = branch.token_ids[branch.sampled_mask].tolist()
        if action_ids:
            answer_ids = action_ids[:-1] if action_ids[-1] in (2, 11) else action_ids
            completion = get_tokenizer().decode(answer_ids, skip_special_tokens=False)
        else:
            # Online evaluation can return the raw completion without token IDs.
            completion = trace.last_reply
        answer, closed = final_answer({"completion": completion})
        reward = float(compute_math_reward("math", answer, self.data.gold)) if closed else 0.0
        log_path = os.getenv("PRIME_DORY_REWARD_LOG")
        if log_path:
            row = dict(row_id=self.data.row_id, final=answer, reward=reward,
                       action_tokens=len(action_ids), thinking_closed=closed, completion=completion,
                       policy_spans=[span.model_dump() for node in branch.nodes
                                     for span in (node.weight_versions or [])])
            with Path(log_path).open("a") as f:
                f.write(json.dumps(row) + "\n")
        return reward


class MathConfig(vf.TasksetConfig):
    data_path: Path


class MathTaskset(vf.Taskset[MathTask, MathConfig]):
    def load(self):
        rows = json.loads(self.config.data_path.read_text())
        return [MathTask(MathData(prompt=row["prompt"], gold=row["gold"], row_id=row["id"]), self.config.task)
                for row in rows]


__all__ = ["MathTaskset"]
