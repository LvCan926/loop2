# 在 h21-01 上使用 Prime 训练和评测 IFBench

入口位于 `~/prime-rl-loop2/validation/ifbench/run.sh`。使用已安装的 Dory loop-4 模型、Prime 运行时、IF-RLVR 训练规则和 AllenAI IFBench 评分器。

```bash
cd ~/prime-rl-loop2
bash validation/ifbench/run.sh prepare
bash validation/ifbench/run.sh check /tmp/ifbench-config-check-01
```

准备程序会核对旧实验的 3,200 道训练题，取前 800 道并保留原顺序，再从其后的 IF-RLVR 数据中留出 64 道验证题。固定顺序供 GRPO 和 Loop² 对照使用。当前训练入口运行 GRPO。每步 8 道题，每题采样 8 次，100 步恰好遍历一次。训练生成上限为 16,384 tokens，训练和中途验证的上下文窗口为 24,576 tokens。中途验证在第 25、50、75、100 步运行，以每个回答满足的训练约束比例计分。

```bash
bash validation/ifbench/run.sh train /path/to/new-run
bash validation/ifbench/run.sh resume /path/to/new-run 20
```

训练使用 4 张卡生成和 4 张卡更新，沿用同步权重发布。每 20 步保留一份完整 checkpoint，包含优化器和调度器状态。按同模型的实测，5 份约占 225 GiB，输出目录还需要容纳日志和模型导出。恢复时使用与原实验相同的代码和数据，显式指定已落盘的步数。训练成功结束后，入口导出第 100 步的模型并调用正式评测。

```bash
bash validation/ifbench/run.sh eval /path/to/model /path/to/new-eval-parent
bash validation/ifbench/run.sh eval SERVED_MODEL_ID /path/to/new-eval-parent http://127.0.0.1:8000/v1
bash validation/ifbench/run.sh report /path/to/new-eval-parent/ifbench-test
```

正式评测使用 300 道官方测试题，每题回答一次，温度 1，top-p 1，最多生成 16,000 tokens。默认启动八卡 Dory 服务。提供 endpoint 时复用该服务，模型标识须匹配。回答解析兼容 Dory 原始思考标签及分离的 reasoning/content。运行完成后，`ifbench-test/ifbench-summary.json` 包含 prompt strict、instruction strict、prompt loose 和 instruction loose 四项比例。逐题判定保存在 Prime traces 的 `info.ifbench_constraints` 中。

### 测量向下 OPD 对后续 RL 的影响

在同一个深层 GRPO 更新后的 checkpoint 分叉。A 直接在下一批做 GRPO，B 先做向下残差 OPD，再在相同的下一批做 GRPO。两支继承同一份 GRPO 优化器状态，使用相同题序、采样预算和种子，各自用当前策略重新生成训练回答。OPD 使用单独的优化器，关闭向上反馈。记录 OPD 更新次数、生成 token 数和 GPU 时间，便于和同 RL 步数的基线一起解读。

对四个时间点分别评测浅层 depth 1 和深层 depth 4：共用的分叉点、B 的 OPD 后、A 的下一步 GRPO 后、B 的下一步 GRPO 后。使用相同的 16 道 IF-RLVR 留出题做快速诊断，里程碑扩大到全部 64 道。采样参数和单题种子固定；每支独立作答。正式 IFBench 300 题留到最终比较。

```bash
bash validation/ifbench/collect_opd_probe.sh MODEL_DIR 4 NEW_PROBE_DIR 16
uv run --no-sync python validation/ifbench/opd_probe.py \
  --post-grpo SHARED/train.scored.jsonl --post-opd B_AFTER_OPD/train.scored.jsonl \
  --next-rl-with-opd B_AFTER_RL/train.scored.jsonl --next-rl-control A_AFTER_RL/train.scored.jsonl
```

报告包括逐题配对的约束通过比例、全部约束通过率、截断率、思考闭合率、回答 token 数以及整题从错变对和从对变错的数量。每个深度单独汇总。OPD 后减分叉点衡量即时影响；下一步后 B 减 A 衡量一次后续 RL 后仍有多少差异；比较两支各自的 RL 增量可检查下一步学习幅度有无变化。16 题的结果用于发现明显回退。正式效果比较需更大验证集和重复种子。训练日志另保留 OPD 的固定目标 KL 前后值、梯度范数与下一步 GRPO 的混合奖励题组占比。
