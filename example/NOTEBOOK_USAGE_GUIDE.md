# experiment.ipynb 使用指南

## ✅ 已应用的改进

experiment.ipynb 已经更新，应用了所有高优先级改进：

1. ✅ **参数重命名** - 使用更直观的命名
2. ✅ **自动路径生成** - 不再需要手动指定日志路径
3. ✅ **统一目录结构** - 一个实验一个文件夹
4. ✅ **向后兼容** - 旧配置方式仍然可用

---

## 🚀 快速开始

### 方式 1: 新配置系统（推荐）

只需修改两个地方，其他路径自动生成：

```python
# 1. 设置实验名称（自动添加时间戳）
RUN_NAME = f"qwen2.5-7b_medqa_thr1500_{datetime.now():%m%d_%H%M}"

# 2. 设置实验根目录
EXPERIMENTS_ROOT = "/lvs0/rccs-hpbdrt/minqiu/experiments"

# 3. 使用新配置
config = config_new

# 4. 运行训练 cell 即可！
```

**目录结构自动生成为**:
```
/lvs0/rccs-hpbdrt/minqiu/experiments/
└── qwen2.5-7b_medqa_thr1500_0109_0134/
    ├── checkpoints/         # 模型保存
    ├── logs/                # 训练日志（统一命名）
    │   ├── layer_update_mag.jsonl
    │   ├── layer_weight_max.jsonl
    │   ├── checkpoint_threshold.jsonl
    │   └── checkpoint_flags.jsonl
    ├── analysis/            # 后处理分析
    └── config.json          # 配置备份
```

### 方式 2: 旧配置系统（向后兼容）

如果需要手动控制路径，可以使用旧方式：

```python
# 使用旧配置
config = config_legacy

# 手动指定所有路径
config_legacy = {
    "output_dir": "/lvs0/.../Output-Qwen2.5-7B/test",
    "update_log_path": "logs_new/updates.jsonl",
    # ... 其他路径
}
```

---

## 📝 参数变化

### ✅ 新参数名称

| 旧名称 | 新名称 | 说明 |
|--------|--------|------|
| `threshold` | `checkpoint_threshold` | Checkpoint 触发阈值 |
| `weight_tie` | `model_ties_embeddings` | 模型是否共享 embeddings |

**注意**: 旧参数名仍然可用（会发出警告），但推荐使用新名称。

### 🆕 新参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `experiments_root` | `None` | 实验根目录（指定后启用新配置系统）|

---

## 🎯 典型使用场景

### 场景 1: 新实验（推荐）

```python
# 设置实验名称和根目录
RUN_NAME = f"qwen2.5-7b_test_{datetime.now():%m%d_%H%M}"
EXPERIMENTS_ROOT = "/lvs0/rccs-hpbdrt/minqiu/experiments"

# 使用新配置
config = config_new

# 调整需要的参数
config["checkpoint_threshold"] = 2000  # 修改阈值
config["num_train_epochs"] = 2  # 修改训练轮数

# 运行训练
```

### 场景 2: 续训

```python
# 方式 A: 从指定 checkpoint 续训
config["resume_from_checkpoint"] = "/path/to/checkpoint-500"

# 方式 B: 从上次实验的最新 checkpoint 续训
prev_exp = "/lvs0/.../experiments/qwen2.5-7b_medqa_0108_1234"
latest_ckpt = f"{prev_exp}/checkpoints/checkpoint-500"
config["resume_from_checkpoint"] = latest_ckpt
```

### 场景 3: 调试（快速测试）

```python
# 使用较小的参数快速测试
config["max_steps"] = 10  # 只训练 10 步
config["per_device_train_batch_size"] = 2  # 减小 batch size
config["save_steps"] = 5  # 更频繁地保存

# 可选：使用旧配置避免创建新的实验文件夹
config = config_legacy
config["output_dir"] = "/tmp/debug_output"
```

### 场景 4: 对比实验

```python
# 实验 A: 阈值 1000
RUN_NAME = "qwen2.5-7b_medqa_thr1000"
config["checkpoint_threshold"] = 1000

# 实验 B: 阈值 2000
RUN_NAME = "qwen2.5-7b_medqa_thr2000"
config["checkpoint_threshold"] = 2000

# 所有实验都在 experiments/ 下，便于对比
```

---

## 📊 训练后处理

### 1. 查看训练日志

```python
import json
from pathlib import Path

# 新配置系统
exp_dir = Path(EXPERIMENTS_ROOT) / RUN_NAME
log_dir = exp_dir / "logs"

# 读取更新幅度日志
with open(log_dir / "layer_update_mag.jsonl") as f:
    updates = [json.loads(line) for line in f]

# 读取 checkpoint 标志
with open(log_dir / "checkpoint_flags.jsonl") as f:
    flags = [json.loads(line) for line in f]

print(f"总步数: {len(updates)}")
print(f"触发 checkpoint 次数: {len(flags)}")
```

### 2. 风险指数分析

```python
# 使用你的 risk_logs 分析脚本
UPDATE_JSONL = exp_dir / "logs/layer_update_mag.jsonl"
OUT_DIR = exp_dir / "analysis"
OUT_NAME = "risk_index.json"
THRESHOLD = config["checkpoint_threshold"]

# 运行分析...
```

### 3. 合并 Checkpoint（LLMTailor）

```bash
# 进入 StreamingCheck 目录
cd /home/users/u0001609/StreamingCheck

# 修改 LLMTailor/examples/start_merge.sh 中的路径
# INPUT_DIR = {experiments_root}/{run_name}/checkpoints
# OUTPUT_DIR = {experiments_root}/{run_name}/checkpoints/merged

# 运行合并
bash LLMTailor/examples/start_merge.sh
```

---

## 🔧 常见问题

### Q1: 如何切换回旧配置？

```python
# 只需修改这一行
config = config_legacy  # 而不是 config_new
```

### Q2: 旧参数名会报错吗？

不会报错，但会发出 DeprecationWarning。建议更新为新名称：
- `threshold` → `checkpoint_threshold`
- `weight_tie` → `model_ties_embeddings`

### Q3: 可以混用新旧配置吗？

可以！你可以指定 `experiments_root` 使用新系统，但手动覆盖某些路径：

```python
config = config_new
# 手动覆盖日志路径（通常不需要）
config["update_log_path"] = "/custom/path/updates.jsonl"
```

### Q4: 如何查看自动生成的路径？

运行配置 cell 后，会打印完整的目录结构。或者：

```python
from streamingcheck.integration.experiment_config import create_experiment_config

exp_config = create_experiment_config(
    run_name=RUN_NAME,
    experiments_root=EXPERIMENTS_ROOT
)

print(exp_config)
print(f"Checkpoints: {exp_config.checkpoints_dir}")
print(f"Logs: {exp_config.logs_dir}")
```

---

## 📚 相关文档

1. **HIGH_PRIORITY_IMPROVEMENTS.md** - 详细的改进说明
2. **ADAMW_MIGRATION.md** - AdamW 迁移指南
3. **experiment_config_example.py** - 完整的配置示例
4. **CHANGES_SUMMARY.md** - 所有改动总结

---

## ✅ 检查清单

开始新实验前：

- [ ] 设置了有意义的 `RUN_NAME`
- [ ] 指定了 `EXPERIMENTS_ROOT`（使用新系统）或 `output_dir`（使用旧系统）
- [ ] 更新了 `checkpoint_threshold`（旧名: `threshold`）
- [ ] 确认了 `model_ties_embeddings`（旧名: `weight_tie`）
- [ ] 检查了其他训练参数（lr, epochs, batch_size 等）
- [ ] 运行了配置 cell，查看了生成的目录结构

---

**更新日期**: 2026-01-09
**版本**: v2.0（新配置系统）

祝训练顺利！🚀
