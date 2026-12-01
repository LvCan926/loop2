# Prime 与 Dory 单步验证

在 h21-01 的 `/home/can.lv/prime-rl-loop2` 运行。上游提交为
`9dfa7c7db4c5283062214949092866de956f19bf`，工作分支为 `loop2-integration`。
子模块版本见 `submodules.txt`，实际依赖版本见 `versions.txt`。

## 运行环境

`bootstrap-runtime.sh` 使用本工程的 Python 3.12 环境和离线包。该环境沿用 h21-01 上
已验证的 CUDA 13.0 二进制组件，并叠加所需的锁定依赖。Dory 的训练与编排进程
另外加载 Transformers 5.24.1。Null Harness 的 PEP 723 小程序由项目内的 uv
从 `harness-wheels` 安装，验证日志在 `harness-offline-test-v2.log`。

原有 Dory 训练走 `~/loop2_origin/.venv/bin/python`，由 `generation-site` 加载
Transformers 5.24.1，使用 PyTorch 2.9.0+cu128 和 verl 0.6.1。原推理走
`~/.cache/loop2-setup/ifbench-dory/vllm/venv/bin/python` 和同级 `site`，使用
PyTorch 2.14.0+cu130、Transformers 5.22.2、vLLM 0.34.0。旧脚本使用 thinking chat
template、EOS 2 和 11，并在两端设置固定 `n_recurrent_loops`。旧工程和源模型只读。

## 复跑命令

在工程根目录执行。以下 GPU 编号对应本次验证分配，复跑时按实际空闲情况指定。

```bash
source validation/bootstrap-runtime.sh
CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync rl @ validation/reverse-smoke.toml --run.name reverse-repro
CUDA_VISIBLE_DEVICES=2,3 bash validation/run-dory-grpo.sh --run.name dory-grpo-repro
```

深度验证的每个推理服务独立启动。在另一终端发送固定 token IDs。

```bash
CUDA_VISIBLE_DEVICES=3 bash validation/run-dory-infer.sh 1 18591
CUDA_VISIBLE_DEVICES=2 bash validation/run-dory-infer.sh 4 18594
uv run --no-sync python validation/dory-infer-request.py 1 18591
uv run --no-sync python validation/dory-infer-request.py 4 18594
```

训练侧使用实际的 Prime 模型初始化和 FSDP 路径。下面两条命令顺序执行。

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PWD/validation/dory-transformers:$PYTHONPATH" \
  uv run --no-sync torchrun --standalone --nproc-per-node 1 validation/dory-train-forward.py 1
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PWD/validation/dory-transformers:$PYTHONPATH" \
  uv run --no-sync torchrun --standalone --nproc-per-node 1 validation/dory-train-forward.py 4
uv run --no-sync python validation/check-dory-depth.py
```

`dory-depth-summary.json` 记录两个后端的计数和固定 token 概率。
`dory-keys-check.log` 记录 Prime 与 vLLM 的 507 个权重名称映射检查。
`runs/<run>/configs/attempt_1/resolved/` 保存实际解析后的配置。
日志和轨迹分别位于同一运行目录的 `logs/latest/` 和 `monitors/file/`。

本次用官方 Reverse Text 环境和官方小模型。Wiki Search 需要裁判端点凭据，
其搜索调用路径留待后续验证。Dory 验证使用原 MATH 数据的固定小批次和原数学评分器。

## 单题 GRPO 与重载

首批广抽样记录在 `dory-grpo-rewards.jsonl`，其中题号 206 的 4 条奖励是
`[1, 0, 0, 0]`。`check-dory-rewards.py` 复核了同一评分器和原 EOS 处理结果。
Prime 默认在凑齐 batch 前滤掉零优势组。单步验证用 `dory-grpo-focused.toml`
把目标 batch 缩为一个四轨迹组，并对题号 206 重新 on-policy 采样。

```bash
# 终端 1
CUDA_VISIBLE_DEVICES=1 bash validation/run-dory-infer.sh 4 18595 --vllm.max-model-len 1536

# 终端 2
source validation/bootstrap-runtime.sh
curl -fsS http://127.0.0.1:18595/weight_fingerprint/model \
  > validation/dory-focused-inference-v0-fingerprint.json
CUDA_VISIBLE_DEVICES=0 bash validation/run-dory-grpo.sh @ validation/dory-grpo-focused.toml

# 完成更新后
run=validation/runs/dory-grpo-focused
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PWD/validation/dory-transformers:$PYTHONPATH" \
  uv run --no-sync torchrun --standalone --nproc-per-node 1 validation/dory-reload.py \
  "$run/checkpoints/step_1/trainer" validation/dory-grpo-focused-probe.jsonl
uv run --no-sync python validation/dory-new-policy.py 18595 "$run/broadcasts/step_1" \
  validation/dory-focused-inference-v0-fingerprint.json
```

## 本次完成的运行

- `runs/reverse-local` 完成一轮真实训练，并分别评测策略 v0 和 v1。
- `dory-depth-summary.json` 核对同一 32-token prefix。推理和训练侧均测得深度 1 调用一次、深度 4 调用四次。推理每种深度记录了 17 次前向。
- `runs/dory-grpo-focused` 完成一次全参数 GRPO。原生 `grpo` 使用组均值优势，trainer 使用默认 `ipo` loss。实际训练组和步骤指标见 `dory-update-summary.json`。
- `runs/dory-grpo-focused/checkpoints/step_1/trainer` 保存了训练 checkpoint。独立进程的权重重载日志为 `dory-focused-reload.log`，探针为 `dory-grpo-reload.jsonl`。
- `dory-new-policy.json` 保存策略 v1 的 4 条轨迹与引擎前后权重指纹。每条轨迹采到 1024 个动作 token，评分均为零。此批验证策略版本与采样接口。
- `dory-broadcast-summary.json` 给出原生 v0 和 v1 两次 BF16 权重导出的对应 recurrent 权重差异。

移植 Loop² 的第一项是固定前缀的跨深度评分接口。验证同 checkpoint、同 token IDs、
同位置的完整词表 logits 与 logprob，再用于 OPD 和残差。当前单 token 探针上，
训练端与 vLLM 的绝对 logprob 差约 0.12；两条路径的 recurrent 输入归一化实现有差异。
本次验证覆盖单卡训练和单卡推理、checkpoint 模型权重重载。多卡训练、优化器断点续训、
Wiki Search 工具调用以及 Loop² 的 OPD 和残差反馈留待后续。
