"""
可视化 AdamW vs Adam+L2 的差异

通过简单的例子展示两种方法在训练过程中的行为差异
"""

import torch
import torch.nn as nn
import sys
sys.path.insert(0, '/home/users/u0001609/StreamingCheck/src')
from streamingcheck.integration.optim.adamx import AdamX


def visualize_weight_decay_effect():
    """可视化 weight decay 对参数更新的影响"""
    
    print("=" * 70)
    print("AdamW vs Adam+L2: Weight Decay 效果对比")
    print("=" * 70)
    
    # 创建简单模型：单个参数
    torch.manual_seed(42)
    param_adamw = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    param_adam_l2 = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    
    # 设置相同的初始梯度
    param_adamw.grad = torch.tensor([0.1, 0.1, 0.1])
    param_adam_l2.grad = torch.tensor([0.1, 0.1, 0.1])
    
    lr = 0.1
    wd = 0.1
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    
    print(f"\n初始配置:")
    print(f"  - 初始参数: {param_adamw.data.tolist()}")
    print(f"  - 梯度:      {param_adamw.grad.tolist()}")
    print(f"  - 学习率:    {lr}")
    print(f"  - Weight decay: {wd}")
    print(f"  - Beta:      ({beta1}, {beta2})")
    
    # 初始化动量和方差
    m_adamw = torch.zeros_like(param_adamw)
    v_adamw = torch.zeros_like(param_adamw)
    m_adam_l2 = torch.zeros_like(param_adam_l2)
    v_adam_l2 = torch.zeros_like(param_adam_l2)
    
    print("\n" + "=" * 70)
    print("第一步更新详解:")
    print("=" * 70)
    
    # === AdamW (解耦式) ===
    print("\n【AdamW - 解耦式】")
    print("-" * 70)
    
    # 保存更新前的参数
    p_before = param_adamw.data.clone()
    
    # 1. Weight decay (先应用)
    param_adamw.data.mul_(1 - lr * wd)
    print(f"1. Weight decay: p *= (1 - lr * wd) = (1 - {lr} * {wd})")
    print(f"   p: {p_before.tolist()} -> {param_adamw.data.tolist()}")
    wd_effect = (p_before - param_adamw.data).tolist()
    print(f"   效果: {wd_effect}")
    
    # 2. 更新 momentum
    grad = param_adamw.grad
    m_adamw.mul_(beta1).add_(grad, alpha=1 - beta1)
    print(f"\n2. Momentum: m = β₁*m + (1-β₁)*grad")
    print(f"   m: {m_adamw.tolist()}")
    
    # 3. 更新 variance
    v_adamw.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    print(f"\n3. Variance: v = β₂*v + (1-β₂)*grad²")
    print(f"   v: {v_adamw.tolist()}")
    
    # 4. Bias correction
    t = 1
    bc1 = 1 - beta1 ** t
    bc2 = 1 - beta2 ** t
    m_hat = m_adamw / bc1
    v_hat = v_adamw / bc2
    print(f"\n4. Bias correction:")
    print(f"   bc1={bc1:.4f}, bc2={bc2:.6f}")
    print(f"   m_hat: {m_hat.tolist()}")
    print(f"   v_hat: {v_hat.tolist()}")
    
    # 5. Adam 更新
    p_before_adam = param_adamw.data.clone()
    denom = v_hat.sqrt().add_(eps)
    step = lr * m_hat / denom
    param_adamw.data.sub_(step)
    print(f"\n5. Adam 更新: p -= lr * m_hat / (√v_hat + ε)")
    print(f"   step: {step.tolist()}")
    print(f"   p: {p_before_adam.tolist()} -> {param_adamw.data.tolist()}")
    
    print(f"\n【最终 AdamW 参数】: {param_adamw.data.tolist()}")
    
    # === Adam + L2 (耦合式) ===
    print("\n" + "=" * 70)
    print("【Adam + L2 - 耦合式】")
    print("-" * 70)
    
    # 1. 更新 momentum (包含 weight decay 效果)
    grad_with_wd = param_adam_l2.grad + wd * param_adam_l2.data
    m_adam_l2.mul_(beta1).add_(grad_with_wd, alpha=1 - beta1)
    print(f"1. Momentum (含 WD): m = β₁*m + (1-β₁)*(grad + wd*p)")
    print(f"   grad_with_wd: {grad_with_wd.tolist()}")
    print(f"   m: {m_adam_l2.tolist()}")
    
    # 2. 更新 variance (包含 weight decay 效果)
    v_adam_l2.mul_(beta2).addcmul_(grad_with_wd, grad_with_wd, value=1 - beta2)
    print(f"\n2. Variance (含 WD): v = β₂*v + (1-β₂)*(grad + wd*p)²")
    print(f"   v: {v_adam_l2.tolist()}")
    
    # 3. Bias correction
    m_hat_l2 = m_adam_l2 / bc1
    v_hat_l2 = v_adam_l2 / bc2
    print(f"\n3. Bias correction:")
    print(f"   m_hat: {m_hat_l2.tolist()}")
    print(f"   v_hat: {v_hat_l2.tolist()}")
    
    # 4. Adam 更新
    denom_l2 = v_hat_l2.sqrt().add_(eps)
    step_l2 = lr * m_hat_l2 / denom_l2
    param_adam_l2.data.sub_(step_l2)
    print(f"\n4. Adam 更新: p -= lr * m_hat / (√v_hat + ε)")
    print(f"   step: {step_l2.tolist()}")
    
    print(f"\n【最终 Adam+L2 参数】: {param_adam_l2.data.tolist()}")
    
    # 对比
    print("\n" + "=" * 70)
    print("对比结果:")
    print("=" * 70)
    diff = (param_adamw - param_adam_l2).abs()
    print(f"参数差异: {diff.tolist()}")
    print(f"最大差异: {diff.max().item():.6f}")
    
    print("\n关键差异:")
    print("  - AdamW: Weight decay 不影响 momentum 和 variance")
    print("  - Adam+L2: Weight decay 通过梯度影响 momentum 和 variance")
    print("  - 结果: AdamW 的 weight decay 效果更纯粹、更稳定")


if __name__ == "__main__":
    visualize_weight_decay_effect()
    
    print("\n" + "=" * 70)
    print("✅ 可视化完成！")
    print("=" * 70)
