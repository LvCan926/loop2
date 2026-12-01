# Loop²

Implementation of **Loop²** (alternating **Downward Residual On-Policy Distillation** and **Upward Single-Intervention Exploration** for looped language models such as Dory1.0-4B), built on top of [Prime RL](README_PRIME_RL.md).

## Core Code Map

### Algorithm & Trainer (`src/prime_rl/`)
- `src/prime_rl/loop2/downward.py` — Residual downward OPD objective (`d < K` shallow depth absorbing deep-depth RL improvements without overwriting base knowledge)
- `src/prime_rl/loop2/upward.py` — `DualDepthScorer`, TV divergence detection (`delta_t = TV(p_K || p_d) >= xi`), single-intervention exploration, and divergence-weighted advantage scaling
- `src/prime_rl/loop2/explore_proxy.py` — Async FastAPI inference proxy (`6 Normal + 2 Explore`, isolated data/control HTTP & thread pools, live `/update_weights` hot-reload)
- `src/prime_rl/trainer/loop2.py` — Multi-step true on-policy OPD trainer with fixed-probe KL/absorption/TV diagnostics and intermediate checkpointing
- `src/prime_rl/orchestrator/algo/loop2_grpo.py` — Loop² GRPO advantage & upward-weight integration
- `src/prime_rl/trainer/models/dory/` — Native Dory looped transformer integration (`d` / `K` depth control)

### Unified Experiment Driver & Hardware Configs (`validation/loop2/`)
- `validation/loop2/run_loop2.py` — Block-wise alternating driver (`RL -> OPD -> RL -> ...`) with `--config` loading, port-conflict preflight guard, and resumable stages
- `validation/loop2/configs/b300/ifbench_loop2.toml` — Unified config for **8× B300 (275 GB)** (`flash_attention_4`, 5 infer + 3 train, `explore_proxy` on `cuda:7`, 32k eval)
- `validation/loop2/configs/a100/ifbench_loop2.toml` — Unified config for **8× A100 (80 GB)** (`sdpa`, 4 infer + 4 train, `opd_chunk_size=32`, 32k eval)
- `validation/loop2/configs/README.md` — Config documentation and hardware profile switching guide
- `validation/loop2/probe_divergence.py` — Offline dual-depth TV divergence calibration tool (for choosing `threshold_xi`)
- `validation/loop2/test_loop2.py` — Loop² unit test suite

### Task Environments & Evaluation (`validation/ifbench/`, `validation/science_loop2/`, `validation/tasks/`)
- `validation/ifbench/` — IFBench training, 32k evaluation configs, data preparation (`prepare_pool_clean.py`), and 4-metric official scorer (`report.py`)
- `validation/science_loop2/` — Downward OPD regression tests (`test_downward.py`) and science benchmark helpers

## Quick Start

```bash
# Run with B300 hardware profile
uv run --no-sync python validation/loop2/run_loop2.py /path/to/output \
  --config validation/loop2/configs/b300/ifbench_loop2.toml

# Run with A100 hardware profile
uv run --no-sync python validation/loop2/run_loop2.py /path/to/output \
  --config validation/loop2/configs/a100/ifbench_loop2.toml

# Unit tests
uv run --no-sync pytest validation/loop2/test_loop2.py
```

## Notes
- This repository contains **code and configs only**; datasets, model weights, checkpoints, and run logs are excluded via `.gitignore`.
- To inspect all modifications relative to the Prime RL baseline (`9dfa7c7`), run:
  ```bash
  git diff HEAD~1 HEAD --stat
  ```
- Original Prime RL documentation is preserved in [README_PRIME_RL.md](README_PRIME_RL.md).
