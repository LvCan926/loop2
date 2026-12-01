"""GPQA Diamond single-turn tasks for the Prime evaluation launcher."""

import gzip
import json
import re
from pathlib import Path

import verifiers.v1 as vf


# Final-letter rules from NVIDIA-NeMo/Gym resources_servers/gpqa_diamond/app.py.
BOXED = re.compile(r"\\boxed\{([^}]*)\}", re.DOTALL)
LETTER = re.compile(r"\b([A-Z])\b")
ANSWER = re.compile(r"(?i)[*_]{0,2}Answer[*_]{0,2}\s*:[\s*_]{0,2}\s*([A-Z])(?![a-zA-Z0-9])")


def extract_answer(completion, *, structured_final=False):
    _, marker, final = completion.partition("</think>")
    if not marker:
        if not structured_final:
            return None
        final = completion
    boxes = BOXED.findall(final)
    if boxes:
        value = boxes[-1].strip()
        matches = [value] if len(value) == 1 and value.isupper() else LETTER.findall(value)
        if matches:
            return matches[-1] if matches[-1] in "ABCD" else None
    labels = ANSWER.findall(final)
    if labels:
        value = labels[-1].upper()
        return value if value in "ABCD" else None
    return None


class GPQAData(vf.TaskData):
    row_id: str
    gold: str
    domain: str


class GPQATask(vf.Task[GPQAData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def exact_choice(self, trace: vf.Trace) -> float:
        messages = trace.assistant_messages
        message = messages[-1] if messages else None
        answer = extract_answer(trace.last_reply, structured_final=bool(message and message.reasoning_content))
        return float(answer == self.data.gold)


class GPQAConfig(vf.TasksetConfig):
    data_path: Path


class GPQATaskset(vf.Taskset[GPQATask, GPQAConfig]):
    def load(self):
        with gzip.open(self.config.data_path, "rt", encoding="utf-8") as stream:
            rows = json.load(stream)
        return [GPQATask(GPQAData.model_validate(row), self.config.task) for row in rows]


__all__ = ["GPQATaskset"]
