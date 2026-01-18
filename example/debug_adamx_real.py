#!/usr/bin/env python3
"""
使用真实的参数组配置测试 AdamX 日志写入
"""
import sys
import os
sys.path.insert(0, "/hs/work0/home/users/u0001609/StreamingCheck/src")

from streamingcheck.integration.optim.adamx import AdamX, _is_rank0
import torch
import torch.nn as nn

print("=" * 70)
print("AdamX 真实配置日志诊断")
print("=" * 70)

# 创建一个模拟 Qwen2.5-7B 的简单模型
class SimpleTransformer(nn.Module):
    def __init__(self, num_layers=3):
        super().__init__()
        self.embed_tokens = nn.Embedding(100, 32)
        self.layers = nn.ModuleList([
            nn.Linear(32, 32) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(32)
        self.lm_head = nn.Linear(32, 100, bias=False)

    def forward(self, x):
        x = self.embed_tokens(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)

# 创建模型
num_layers = 3
model = SimpleTransformer(num_layers=num_layers)

# 使用真实的 get_parameter_groups 逻辑
from collections import defaultdict
import re

def get_parameter_groups(model: nn.Module, weight_decay: float):
    no_decay = ["bias", "layernorm", "Layer_norm", "norm"]
    no_decay_dict = defaultdict(lambda: {"params": []})
    layer_decay_dict = defaultdict(lambda: {"params": []})

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        match = re.search(r'(?:^|\.)(layers\.(\d+))\.', name)
        layer_key = int(match.group(2)) if match else name

        if any(nd in name for nd in no_decay):
            no_decay_dict[layer_key]["params"].append(param)
        else:
            layer_decay_dict[layer_key]["params"].append(param)

    param_groups = []
    param_group_id = 0

    def sort_keys(x): return (isinstance(x, int), x)

    # no_decay groups
    sorted_keys = sorted(no_decay_dict.keys(), key=sort_keys)
    for key in sorted_keys:
        group_params = no_decay_dict[key]["params"]
        if group_params:
            param_groups.append({
                "params": group_params,
                "weight_decay": 0.0,
                "layer": key,
                "decoupled_weight_decay": False,
                "param_group_id": param_group_id
            })
            param_group_id += 1

    # decay groups
    sorted_keys = sorted(layer_decay_dict.keys(), key=sort_keys)
    for key in sorted_keys:
        group_params = layer_decay_dict[key]["params"]
        if group_params:
            param_groups.append({
                "params": group_params,
                "weight_decay": weight_decay,
                "layer": key,
                "decoupled_weight_decay": True,
                "param_group_id": param_group_id
            })
            param_group_id += 1

    return param_groups

param_groups = get_parameter_groups(model, weight_decay=0.01)

print(f"\n参数组统计:")
print(f"  总组数: {len(param_groups)}")
pgid_list = [g.get('param_group_id') for g in param_groups]
print(f"  param_group_id 范围: {min(pgid_list)} ~ {max(pgid_list)}")
print(f"  param_group_id 列表: {pgid_list}")

# 创建 AdamX
test_log_dir = "/tmp/adamx_real_test"
os.makedirs(test_log_dir, exist_ok=True)

print(f"\n创建 AdamX 优化器:")
print(f"  layer_num: {num_layers}")
print(f"  model_ties_embeddings: False")
print(f"  预期槽位数: {num_layers * 2 + 3}")

optimizer = AdamX(
    param_groups,
    lr=1e-3,
    layer_num=num_layers,
    checkpoint_threshold=1000,
    model_ties_embeddings=False,
    max_steps_without_checkpoint=250,
    update_log_path=f"{test_log_dir}/test_updates.jsonl",
    weight_log_path=f"{test_log_dir}/test_weights.jsonl",
    thr_log_path=f"{test_log_dir}/test_thr.jsonl",
    flag_log_path=f"{test_log_dir}/test_flags.jsonl",
    only_rank0=True,
)

print(f"  实际槽位数: {len(optimizer._layer)}")
print(f"  _should_write(): {optimizer._should_write()}")

# 执行训练步骤
print(f"\n执行训练步骤:")
x = torch.randint(0, 100, (4, 10))
y = torch.randint(0, 100, (4, 10))

for step in range(3):
    optimizer.zero_grad()
    output = model(x)
    loss = nn.functional.cross_entropy(output.view(-1, 100), y.view(-1))
    loss.backward()

    print(f"\n  Step {step}:")
    print(f"    loss: {loss.item():.6f}")

    # 检查优化前的槽位状态
    filled_before = sum(1 for i in range(len(optimizer._layer)) if optimizer._layer[i] != 0)
    print(f"    优化前填充槽位: {filled_before}/{len(optimizer._layer)}")

    optimizer.step()

    # 检查优化后的槽位状态
    filled_after = sum(1 for i in range(len(optimizer._layer)) if optimizer._layer[i] != 0)
    print(f"    优化后填充槽位: {filled_after}/{len(optimizer._layer)}")

    # 显示哪些槽位被填充了
    filled_slots = [i for i in range(len(optimizer._layer)) if optimizer._layer[i] != 0]
    print(f"    已填充槽位: {filled_slots}")

# 检查日志文件
print(f"\n检查日志文件:")
for log_file in ["test_updates.jsonl", "test_weights.jsonl", "test_thr.jsonl", "test_flags.jsonl"]:
    path = f"{test_log_dir}/{log_file}"
    if os.path.exists(path):
        size = os.path.getsize(path)
        with open(path, "r") as f:
            lines = f.readlines()
        print(f"  ✓ {log_file}: {size} bytes, {len(lines)} lines")
        if lines:
            print(f"    First line: {lines[0][:150]}...")
    else:
        print(f"  ✗ {log_file}: 不存在")

print("\n" + "=" * 70)
print("诊断完成")
print("=" * 70)
