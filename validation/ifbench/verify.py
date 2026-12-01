"""Check the frozen IFBench schedule, token budgets and the native sampler's resume cursor."""
import json
import tomllib
from pathlib import Path

from loop2_ifbench import IFBenchConfig, IFBenchTaskset, get_tokenizer
from loop2_ifbench_eval import EvalConfig, IFBenchEvalTaskset
from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT
from prime_rl.orchestrator.curriculum.samplers.standard import StandardSampler

from prepare import DATA, digest


def verify():
    info = json.loads((DATA / "manifest.json").read_text())
    here = Path(__file__).resolve().parent
    train = tomllib.loads((here / "train.toml").read_text())
    evaluation = tomllib.loads((here / "eval.toml").read_text())
    infer = tomllib.loads((here / "infer.toml").read_text())
    tasks = {}
    tokenizer = get_tokenizer()
    report = {}
    for name in ("train", "holdout", "test"):
        path = DATA / (name + ".json")
        if digest(path) != info["splits"][name]["sha256"]:
            raise ValueError(f"Changed data file: {path}")
        if name == "train":
            dataset = IFBenchTaskset(IFBenchConfig(data_path=path))
        else:
            rules = "if_rlvr" if name == "holdout" else "ifbench"
            dataset = IFBenchEvalTaskset(EvalConfig(data_path=path, rule_set=rules))
        tasks[name] = list(dataset)
        keys = [task.key for task in tasks[name]]
        assert len(keys) == len(set(keys)) == info["splits"][name]["count"]
        longest = 0
        for task in tasks[name]:
            row = task.data
            if name != "test":
                for key, kwargs in zip(row.instruction_ids, row.kwargs, strict=True):
                    INSTRUCTION_DICT[key](key).build_description(**{k:v for k,v in (kwargs or {}).items() if v is not None})
            ids = tokenizer.apply_chat_template([{"role": "user", "content": row.prompt}], tokenize=True,
                                               add_generation_prompt=True, enable_thinking=True, return_dict=False)
            longest = max(longest, len(ids))
        if name == "test":
            sampling = evaluation["sampling"]
            context = infer["vllm"]["max_model_len"]
        else:
            phase = "train" if name == "train" else "eval"
            sampling = train["orchestrator"][phase]["sampling"]
            context = min(train["seq_len"], train["inference"]["vllm"]["max_model_len"])
        assert longest + sampling["max_completion_tokens"] <= context, (name, longest)
        report[name] = {"prompts": len(keys), "largest_prompt_tokens": longest}
    sampler = StandardSampler(tasks["train"], max_passes=1)
    first = [next(sampler).data.key for _ in range(40)]
    resumed = StandardSampler(tasks["train"], max_passes=1)
    resumed.load_state_dict(sampler.state_dict())
    order = first + [task.data.key for task in resumed]
    expected = [task.data.key for task in tasks["train"]]
    assert len(order) == len(expected) and order == expected
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    verify()
