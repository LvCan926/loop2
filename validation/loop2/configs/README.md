# Loop² 统一实验配置目录

按硬件型号分目录管理，所有实验参数（数据、轮次、深度、RL、向下 OPD、向上探索、32k 评测、硬件显存与 Attention 后端）均收拢在单个 TOML 文件中：

- `b300/ifbench_loop2.toml`：8 × B300（275 GB，sm100 Blackwell，`flash_attention_4`，5 推理 + 3 训练）
- `a100/ifbench_loop2.toml`：8 × A100（80 GB，sm80 Ampere，`sdpa`，4 推理 + 4 训练，低显存分块）

## 启动方式

```bash
# B300
uv run --no-sync python validation/loop2/run_loop2.py /path/to/output \
    --config validation/loop2/configs/b300/ifbench_loop2.toml

# A100
uv run --no-sync python validation/loop2/run_loop2.py /path/to/output \
    --config validation/loop2/configs/a100/ifbench_loop2.toml
```

命令行传参（如 `--opd-steps 8`、`--disable-upward`、`--rounds 4`）会覆盖配置文件对应字段，且最终生效配置会自动保存为 `<output>/experiment_resolved.toml`。
