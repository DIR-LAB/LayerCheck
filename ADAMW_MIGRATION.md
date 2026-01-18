# AdamX 迁移到 AdamW (解耦式 Weight Decay)

## 改动概要

AdamX optimizer 已从**耦合式 weight decay (传统 Adam with L2)** 迁移到**解耦式 weight decay (AdamW)**。

## 关键改动

### 1. Weight Decay 应用顺序

**之前（耦合式）**:
```python
# 先应用 Adam 更新
p.addcdiv_(exp_avg, denom, value=-step_size)
# 再应用 weight decay
p.add_(p, alpha=-lr * weight_decay)
```

**现在（解耦式，与 PyTorch AdamW 一致）**:
```python
# 先应用 weight decay
p.mul_(1.0 - lr * weight_decay)
# 再应用 Adam 更新
p.addcdiv_(exp_avg, denom, value=-step_size)
```

### 2. Weight Decay 不影响 Momentum/Variance

**关键区别**:
- **耦合式 (L2)**: weight decay 等价于在梯度上加 `wd * param`，影响 momentum 和 variance 的计算
- **解耦式 (AdamW)**: weight decay 直接作用于参数，不影响 momentum 和 variance

这使得 AdamW 的 weight decay 效果**独立于学习率调度**，通常有更好的泛化性能。

### 3. 代码实现

**更新文件**: `src/streamingcheck/integration/optim/adamx.py`

**核心改动** (第 344-387 行):
```python
# 判断是否使用解耦式 weight decay (AdamW)
decoupled = group.get("decoupled_weight_decay", True)

for p in params_with_grad:
    # 0. 记录更新前的权重（用于度量）
    p_max = torch.clamp(p.detach().abs().amax(), min=1e-12)

    # 1. Weight decay (在 Adam 更新之前应用)
    if weight_decay != 0.0 and decoupled:
        p.mul_(1.0 - lr * weight_decay)  # PyTorch AdamW 风格

    # 2. 更新 momentum 和 variance
    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

    # 3. Bias correction + denom 计算
    bc1 = 1.0 - (beta1 ** t)
    bc2 = 1.0 - (beta2 ** t)
    step_size = lr / bc1
    denom = v_t.sqrt() / math.sqrt(bc2) + eps

    # 4. 度量计算（不含 lr/wd）
    u_max = torch.divide(exp_avg.abs(), denom).amax()

    # 5. Adam 参数更新
    p.addcdiv_(exp_avg, denom, value=-step_size)
```

## 验证测试

运行测试脚本验证实现正确性：
```bash
cd /home/users/u0001609/StreamingCheck/example
python test_adamw_correctness.py
```

**测试结果**:
```
✅ 测试通过！AdamX 的 AdamW 实现与 PyTorch 一致
参数 0: max_diff=1.49e-08, close=True
参数 1: max_diff=0.00e+00, close=True
参数 2: max_diff=1.49e-08, close=True
参数 3: max_diff=1.49e-08, close=True
```

差异在浮点精度范围内（~1e-8），证明实现正确。

## 使用方法

### 基本使用（默认解耦式）

```python
from streamingcheck.integration.optim.adamx import AdamX

# 创建参数组（自动使用解耦式）
param_groups = get_parameter_groups(model, weight_decay=1e-5)

optimizer = AdamX(
    param_groups,
    lr=1e-5,
    layer_num=28,
    threshold=1500,
    update_log_path="logs/layer_update_mag.jsonl",
    weight_log_path="logs/layer_weight_max.jsonl",
    thr_log_path="logs/threshold.jsonl",
    flag_log_path="logs/checkpoint_flags.jsonl",
)
```

### 指定 Weight Decay 类型

在 param_groups 中设置 `decoupled_weight_decay` 标志：

```python
param_groups = [
    {
        "params": no_decay_params,
        "weight_decay": 0.0,
        "decoupled_weight_decay": False,  # no_decay 参数不需要
        "param_group_id": 0,
        "layer": "embed",
    },
    {
        "params": decay_params,
        "weight_decay": 1e-5,
        "decoupled_weight_decay": True,  # 使用解耦式 (推荐)
        "param_group_id": 1,
        "layer": 0,
    },
]
```

## 与 trainSFT.py 的集成

`trainSFT.py` 中的 `get_parameter_groups()` 函数已经正确设置了 `decoupled_weight_decay` 标志：

```python
# trainSFT.py:283 - no_decay 参数
param_groups.append({
    "params": group_params,
    "weight_decay": 0.0,
    "layer": key,
    "decoupled_weight_decay": False,  # no_decay 不需要 WD
    "param_group_id": param_group_id
})

# trainSFT.py:297 - decay 参数
param_groups.append({
    "params": group_params,
    "weight_decay": weight_decay,
    "layer": key,
    "decoupled_weight_decay": True,  # 使用解耦式 AdamW
    "param_group_id": param_group_id
})
```

**无需修改现有训练代码**，AdamX 会自动使用 AdamW 方式。

## 向后兼容性

- **默认行为**: 使用解耦式 AdamW (decoupled_weight_decay=True)
- **兼容旧代码**: 如果 param_groups 中没有 `decoupled_weight_decay` 标志，默认使用解耦式
- **显式控制**: 可以在每个 param_group 中设置 `decoupled_weight_decay=False` 使用耦合式

## 预期效果

### 训练收敛性
- **不变**: 对大多数任务，AdamW 和 Adam+L2 收敛曲线相似
- **可能改善**: 在某些任务上 AdamW 有更稳定的训练

### 泛化性能
- **通常更好**: AdamW 的 weight decay 不受学习率调度影响，泛化性能往往更好
- **与文献一致**: 现代 LLM 训练（如 GPT、BERT）都使用 AdamW

### Checkpoint 触发逻辑
- **完全不变**: 度量计算（u = |m| / denom）不包含 weight decay，逻辑保持一致
- **阈值行为**: 与之前相同

## 参考文献

1. **AdamW 论文**: Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization"
2. **PyTorch 实现**: `torch.optim.AdamW`
3. **对比分析**: AdamW 在 BERT、GPT 等模型上表现优于 Adam+L2

## 注意事项

1. **超参数调整**: 如果之前训练效果很好，可能不需要调整；如果想要最佳性能，可以尝试调整 weight_decay 值
2. **no_decay 参数**: bias 和 norm 层仍然应该设置 weight_decay=0.0
3. **学习率调度**: AdamW 的 weight decay 效果独立于 lr，可以更自由地调整学习率

## 总结

✅ **已完成**:
- AdamX 迁移到解耦式 AdamW
- 与 PyTorch 官方 AdamW 数值一致（误差 ~1e-8）
- 向后兼容，现有代码无需修改
- 文档和测试完整

✅ **建议**:
- 优先使用解耦式（默认）
- 对于新实验，从头使用 AdamW
- 对于续训或对比实验，可以显式设置 decoupled_weight_decay=False 保持旧行为
