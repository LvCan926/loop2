import json
import os
import time
from functools import lru_cache
from pathlib import Path

import verifiers.v1 as vf
from transformers import PreTrainedTokenizerFast

from task_io import final_answer

from .legacy_scoring import training_reward


@lru_cache(maxsize=1)
def get_tokenizer():
    model = Path(__file__).resolve().parents[2] / "assets/dory-tokenizer"
    return PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)


class IFBenchData(vf.TaskData):
    key: str
    instruction_ids: list[str]
    kwargs: list[dict | None]


class IFBenchTask(vf.Task[IFBenchData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def exact_if(self, trace: vf.Trace) -> float:
        from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT

        start_epoch = time.time()
        branch = trace.branches[-1]
        ids = branch.token_ids[branch.sampled_mask].tolist()
        answer_ids = ids[:-1] if ids and ids[-1] in (2, 11) else ids
        completion = get_tokenizer().decode(
            answer_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        answer, closed = final_answer({"completion": completion})
        checks = training_reward(self.data.model_dump(), answer, INSTRUCTION_DICT)
        reward = sum(checks) / len(checks)
        log_path = os.getenv("PRIME_IFBENCH_SCORE_LOG")
        if log_path:
            spans = [span.model_dump() for node in branch.nodes for span in (node.weight_versions or ())]
            row = dict(
                trace_id=trace.id, task=self.data.key, reward=reward, action_tokens=len(ids),
                prompt_tokens=int(len(branch.token_ids) - len(ids)), thinking_closed=closed,
                constraint_passes=checks, scoring_start=start_epoch, scoring_end=time.time(),
                policy_spans=spans,
            )
            with Path(log_path).open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        return reward


class IFBenchConfig(vf.TasksetConfig):
    data_path: Path


class IFBenchTaskset(vf.Taskset[IFBenchTask, IFBenchConfig]):
    def load(self):
        rows = json.loads(self.config.data_path.read_text())
        return [IFBenchTask(IFBenchData(
            prompt=row["prompt"], key=row["key"],
            instruction_ids=row["instruction_ids"], kwargs=row["kwargs"],
        ), self.config.task) for row in rows]


__all__ = ["IFBenchTaskset"]
