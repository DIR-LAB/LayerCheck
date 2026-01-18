"""
AdamX (AdamW 版本) 使用示例

演示如何在训练中使用 AdamX，包括：
1. 基本配置
2. 参数分组
3. 日志记录
4. Checkpoint 触发
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
sys.path.insert(0, '/home/users/u0001609/StreamingCheck/src')
from streamingcheck.integration.optim.adamx import AdamX


def simple_training_example():
    """简单训练示例：展示 AdamX 的基本用法"""

    print("=" * 60)
    print("AdamX (AdamW) 基本使用示例")
    print("=" * 60)

    # 1. 创建模型
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.LayerNorm(20),  # norm 层不应该有 weight decay
        nn.ReLU(),
        nn.Linear(20, 5)
    )

    # 2. 手动创建参数组（按 weight decay 分组）
    no_decay_params = []
    decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # LayerNorm 的参数不应该有 weight decay
        if 'norm' in name or 'bias' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
            "decoupled_weight_decay": False,  # no decay 不需要
            "param_group_id": 0,
            "layer": "no_decay",
        },
        {
            "params": decay_params,
            "weight_decay": 0.01,
            "decoupled_weight_decay": True,  # 使用 AdamW
            "param_group_id": 1,
            "layer": "decay",
        },
    ]

    print(f"参数分组:")
    print(f"  - no_decay 参数: {len(no_decay_params)} 个")
    print(f"  - decay 参数:    {len(decay_params)} 个")

    # 3. 创建日志目录
    log_dir = Path("/tmp/adamx_example_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    # 4. 创建 AdamX optimizer
    optimizer = AdamX(
        param_groups,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        layer_num=1,  # 简化示例，只有1层
        threshold=10.0,  # 设置较低阈值便于触发
        update_log_path=str(log_dir / "updates.jsonl"),
        weight_log_path=str(log_dir / "weights.jsonl"),
        thr_log_path=str(log_dir / "thresholds.jsonl"),
        flag_log_path=str(log_dir / "flags.jsonl"),
        only_rank0=True,
        weight_tie=False,
    )

    print(f"\nOptimizer 配置:")
    print(f"  - 学习率: {optimizer.defaults['lr']}")
    print(f"  - Weight decay: 解耦式 AdamW")
    print(f"  - Checkpoint 阈值: {optimizer.threshold}")
    print(f"  - 日志目录: {log_dir}")

    # 5. 模拟训练
    print("\n开始训练 10 步...\n")

    for step in range(10):
        # 生成随机数据
        x = torch.randn(4, 10)
        y = torch.randn(4, 5)

        # 前向传播
        output = model(x)
        loss = ((output - y) ** 2).mean()

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 优化器更新
        optimizer.step()

        # 检查是否触发 checkpoint
        if optimizer.layers_to_checkpoint:
            print(f"Step {step + 1}: loss={loss.item():.4f}, "
                  f"触发 checkpoint -> 层 {optimizer.layers_to_checkpoint}")
        else:
            print(f"Step {step + 1}: loss={loss.item():.4f}")

    # 6. 查看日志文件
    print("\n" + "=" * 60)
    print("生成的日志文件:")
    print("=" * 60)

    for log_file in sorted(log_dir.glob("*.jsonl")):
        size = log_file.stat().st_size
        with open(log_file) as f:
            lines = f.readlines()
        print(f"  - {log_file.name}: {len(lines)} 行, {size} 字节")

    print(f"\n查看日志示例:")
    print(f"  tail -5 {log_dir / 'updates.jsonl'}")

    # 7. 清理
    print(f"\n清理临时文件...")
    for f in log_dir.glob("*.jsonl"):
        f.unlink()
    log_dir.rmdir()

    print("✅ 示例完成！")


def compare_adamw_vs_adam_l2():
    """对比 AdamW 与 Adam+L2 的行为差异"""

    print("\n" + "=" * 60)
    print("AdamW vs Adam+L2 行为对比")
    print("=" * 60)

    torch.manual_seed(42)

    # 创建两个相同的模型
    model_adamw = nn.Linear(10, 5)
    model_adam_l2 = nn.Linear(10, 5)

    # 复制参数
    with torch.no_grad():
        for p1, p2 in zip(model_adamw.parameters(), model_adam_l2.parameters()):
            p2.data.copy_(p1.data)

    # AdamW
    param_groups_adamw = [{
        "params": list(model_adamw.parameters()),
        "weight_decay": 0.01,
        "decoupled_weight_decay": True,
        "param_group_id": 0,
        "layer": 0,
    }]

    optimizer_adamw = AdamX(
        param_groups_adamw,
        lr=1e-2,
        layer_num=1,
        threshold=1e10,
        update_log_path=None,
        thr_log_path=None,
        flag_log_path=None,
        weight_log_path=None,
    )

    # Adam + L2 (耦合式)
    param_groups_adam_l2 = [{
        "params": list(model_adam_l2.parameters()),
        "weight_decay": 0.01,
        "decoupled_weight_decay": False,
        "param_group_id": 0,
        "layer": 0,
    }]

    optimizer_adam_l2 = AdamX(
        param_groups_adam_l2,
        lr=1e-2,
        layer_num=1,
        threshold=1e10,
        update_log_path=None,
        thr_log_path=None,
        flag_log_path=None,
        weight_log_path=None,
    )

    print("\n训练 20 步，观察两种方式的差异...")
    print(f"{'Step':<6} {'AdamW Loss':<15} {'Adam+L2 Loss':<15} {'Param Diff':<15}")
    print("-" * 60)

    for step in range(20):
        torch.manual_seed(step)
        x = torch.randn(8, 10)
        y = torch.randn(8, 5)

        # AdamW
        optimizer_adamw.zero_grad()
        loss_adamw = ((model_adamw(x) - y) ** 2).mean()
        loss_adamw.backward()
        optimizer_adamw.step()

        # Adam + L2
        optimizer_adam_l2.zero_grad()
        loss_adam_l2 = ((model_adam_l2(x) - y) ** 2).mean()
        loss_adam_l2.backward()
        optimizer_adam_l2.step()

        # 计算参数差异
        param_diff = 0.0
        for p1, p2 in zip(model_adamw.parameters(), model_adam_l2.parameters()):
            param_diff += (p1 - p2).abs().max().item()

        print(f"{step + 1:<6} {loss_adamw.item():<15.6f} {loss_adam_l2.item():<15.6f} {param_diff:<15.6e}")

    print("\n说明:")
    print("  - AdamW 和 Adam+L2 在训练初期差异较小")
    print("  - 随着训练进行，差异会逐渐累积")
    print("  - AdamW 通常有更好的泛化性能")


if __name__ == "__main__":
    # 示例 1: 基本使用
    simple_training_example()

    # 示例 2: 对比 AdamW vs Adam+L2
    compare_adamw_vs_adam_l2()

    print("\n" + "=" * 60)
    print("所有示例完成！")
    print("=" * 60)
