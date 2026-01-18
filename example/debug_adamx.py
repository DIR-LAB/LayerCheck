#!/usr/bin/env python3
"""
AdamX 日志写入调试脚本
用于诊断为什么日志文件没有生成
"""
import sys
import os

# 添加项目路径
sys.path.insert(0, "/hs/work0/home/users/u0001609/StreamingCheck/src")

from streamingcheck.integration.optim.adamx import AdamX, _is_rank0
import torch
import torch.nn as nn

print("=" * 70)
print("AdamX 日志写入诊断")
print("=" * 70)

# 1. 检查 rank
print("\n1. 检查分布式环境:")
print(f"   torch.distributed.is_available(): {torch.distributed.is_available()}")
print(f"   torch.distributed.is_initialized(): {torch.distributed.is_initialized()}")
print(f"   _is_rank0(): {_is_rank0()}")

if torch.distributed.is_initialized():
    print(f"   torch.distributed.get_rank(): {torch.distributed.get_rank()}")
    print(f"   torch.distributed.get_world_size(): {torch.distributed.get_world_size()}")

# 2. 创建一个简单的模型和优化器
print("\n2. 创建测试模型:")
model = nn.Linear(10, 10)
param_groups = [
    {
        "params": list(model.parameters()),
        "weight_decay": 0.01,
        "layer": 0,
        "decoupled_weight_decay": True,
        "param_group_id": 0,
    }
]

# 3. 创建优化器并指定日志路径
test_log_dir = "/tmp/adamx_test"
os.makedirs(test_log_dir, exist_ok=True)

print(f"\n3. 创建 AdamX 优化器:")
print(f"   测试日志目录: {test_log_dir}")

optimizer = AdamX(
    param_groups,
    lr=1e-3,
    layer_num=1,
    checkpoint_threshold=1000,
    model_ties_embeddings=False,
    max_steps_without_checkpoint=250,
    update_log_path=f"{test_log_dir}/test_updates.jsonl",
    weight_log_path=f"{test_log_dir}/test_weights.jsonl",
    thr_log_path=f"{test_log_dir}/test_thr.jsonl",
    flag_log_path=f"{test_log_dir}/test_flags.jsonl",
    only_rank0=True,
)

print(f"   update_log_path: {optimizer.update_log_path}")
print(f"   weight_log_path: {optimizer.weight_log_path}")
print(f"   thr_log_path: {optimizer.thr_log_path}")
print(f"   flag_log_path: {optimizer.flag_log_path}")
print(f"   only_rank0: {optimizer.only_rank0}")
print(f"   _should_write(): {optimizer._should_write()}")

# 4. 执行一个优化步骤
print("\n4. 执行优化步骤:")
x = torch.randn(10, 10)
y = torch.randn(10, 10)

for step in range(5):
    optimizer.zero_grad()
    output = model(x)
    loss = nn.functional.mse_loss(output, y)
    loss.backward()
    optimizer.step()
    print(f"   Step {step}: loss={loss.item():.6f}")

# 5. 检查日志文件
print("\n5. 检查日志文件:")
for log_file in ["test_updates.jsonl", "test_weights.jsonl", "test_thr.jsonl", "test_flags.jsonl"]:
    path = f"{test_log_dir}/{log_file}"
    if os.path.exists(path):
        size = os.path.getsize(path)
        with open(path, "r") as f:
            lines = f.readlines()
        print(f"   ✓ {log_file}: {size} bytes, {len(lines)} lines")
        if lines:
            print(f"     First line: {lines[0][:100]}...")
    else:
        print(f"   ✗ {log_file}: 不存在")

print("\n" + "=" * 70)
print("诊断完成")
print("=" * 70)
