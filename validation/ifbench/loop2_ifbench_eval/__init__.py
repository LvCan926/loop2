"""Official IFBench test scoring for standalone Prime evals."""
import json
from typing import Literal

import verifiers.v1 as vf
from loop2_ifbench import IFBenchConfig, IFBenchData
from loop2_ifbench.legacy_scoring import training_reward


RuleSet = Literal["ifbench", "if_rlvr"]


class EvalData(IFBenchData):
    rule_set: RuleSet


class EvalConfig(IFBenchConfig):
    rule_set: RuleSet = "ifbench"


def visible_answer(content, reasoning):
    # A Dory completion can contain raw thinking tags or separate reasoning/content.
    if "</think>" in content:
        return content.partition("</think>")[2]
    if "<think>" in content:
        return ""
    return content if reasoning is not None else ""


def check_constraints(data, answer):
    import evaluation_lib as official

    example = official.InputExample(
        key=data.key, prompt=data.prompt, instruction_id_list=data.instruction_ids,
        kwargs=[{k: v for k, v in (opts or {}).items() if v is not None} for opts in data.kwargs],
    )
    responses = {data.prompt: answer}
    return {
        "strict": official.test_instruction_following_strict(example, responses).follow_instruction_list,
        "loose": official.test_instruction_following_loose(example, responses).follow_instruction_list,
    }


class IFBenchEvalTask(vf.Task[EvalData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def instruction_following(self, trace: vf.Trace) -> float:
        message = trace.assistant_messages[-1]
        answer = visible_answer(message.content or "", message.reasoning_content)
        if self.data.rule_set == "if_rlvr":
            from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT

            flags = training_reward(self.data.model_dump(), answer, INSTRUCTION_DICT)
            trace.info["if_rlvr_constraints"] = flags
            return sum(flags) / len(flags)
        checks = check_constraints(self.data, answer)
        trace.info["ifbench_constraints"] = checks
        return float(all(checks["strict"]))


class IFBenchEvalTaskset(vf.Taskset[IFBenchEvalTask, EvalConfig]):
    def load(self):
        rows = json.loads(self.config.data_path.read_text())
        return [
            IFBenchEvalTask(
                EvalData(prompt=row["prompt"], key=row["key"], instruction_ids=row["instruction_ids"],
                         kwargs=row["kwargs"], rule_set=self.config.rule_set),
                self.config.task,
            )
            for row in rows
        ]


__all__ = ["IFBenchEvalTaskset"]
