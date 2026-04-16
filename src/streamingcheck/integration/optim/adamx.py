# streamingcheck/integration/optim/adamx.py
from __future__ import annotations
from typing import Iterable, Optional, Union, List, Any, Dict
import math, json, os
import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.optimizer import _use_grad_for_differentiable, _stack_if_compiling, _get_value

def _is_rank0() -> bool:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0

class AdamX(Optimizer):
    """
    AdamW (解耦式 weight decay) 的扩展版本，在标准 AdamW 基础上增加：
    1. 层级更新幅度监控
    2. 基于阈值的选择性 checkpoint 触发
    3. JSONL 格式的训练日志记录

    Weight Decay 实现：
    - 使用 PyTorch 风格的解耦式 weight decay: p <- p * (1 - lr * wd)
    - 在 Adam 更新之前应用（与 PyTorch 官方 AdamW 一致）
    - 不影响 momentum 和 variance 的计算（与传统 L2 正则化的区别）

    更新顺序（与 PyTorch AdamW 完全一致）：
      1. 应用 weight decay: p *= (1 - lr * wd)
      2. 更新 momentum: m = β₁*m + (1-β₁)*grad
      3. 更新 variance: v = β₂*v + (1-β₂)*grad²
      4. Adam 更新: p -= (lr/bc₁) * m / (√(v/bc₂) + ε)

    层级监控工作流程：
      1. 每个 param group 计算更新幅度 max(|u|)
         其中 u = m / (√(v_hat) + ε)，不含 lr 和 wd
      2. 使用 all_reduce(MAX) 在分布式训练中聚合各 GPU 的统计量
      3. 将统计量写入 layer[param_group_id] 槽位
      4. 当所有槽位都非零时（即一个完整训练步完成）：
         - 合并 no_decay 和 decay 组的统计量（取较大者）
         - 累积更新幅度，当超过累积阈值时触发 checkpoint
         - 记录到 JSONL 日志：updates, thresholds, flags
         - 重置槽位，准备下一步

    参数:
        params: 可迭代的参数或参数组字典（支持 decoupled_weight_decay 标志）
        lr: 学习率 (默认: 1e-3)
        betas: Adam 的 (β₁, β₂) 系数 (默认: (0.9, 0.999))
        eps: 数值稳定性常数 (默认: 1e-8)
        weight_decay: 解耦式 weight decay 系数 (默认: 0.0)
        layer_num: Transformer 层数 (默认: 32)
        checkpoint_threshold: 层级更新幅度阈值系数，累积阈值 = lr * checkpoint_threshold (默认: 1e5)
        update_log_path: 层级更新幅度日志路径
        thr_log_path: 阈值日志路径
        flag_log_path: checkpoint 标志日志路径
        model_ties_embeddings: 模型是否共享 input embeddings 和 output head 权重 (默认: False)
        max_steps_without_checkpoint: 强制 checkpoint 的最大步数间隔 (默认: 250)

    注意:
        - param_groups 中可以设置 decoupled_weight_decay=True/False 来选择解耦/耦合式
        - 默认使用解耦式（decoupled_weight_decay=True）
        - no_decay 参数组（如 bias, norm）应该设置 weight_decay=0.0
    """
    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        amsgrad: bool = False,
        maximize: bool = False,
        differentiable: bool = False,
        # --- 监控/写文件配置 ---
        layer_num: int = 32,                     # transformer 层数 L
        checkpoint_threshold: float = 1e5,      # 层级更新幅度阈值（中间层）
        embed_lm_head_checkpoint_threshold: Optional[float] = None,  # embed/lm_head 层阈值（None 则使用 checkpoint_threshold）
        layers_to_checkpoint: Optional[List[Any]] = None,  # 与其它模块交互
        update_log_path: Optional[str] = None,  # 写每一层更新分子 layer_u_max（JSON 行）
        thr_log_path: Optional[str] = None,     # 写 [thr]（JSON 行）
        flag_log_path: Optional[str] = None,    # 写 {"flag":[...], "step":t}（JSON 行）
        mean_weight_log_path: Optional[str] = None,  # 写每一层 mean weight（JSON 行）
        only_rank0: bool = True,                # 仅 rank0 写文件
        model_ties_embeddings: bool = False,    # 模型是否共享 embeddings 和 lm_head 权重
        max_steps_without_checkpoint: int = 250,  # 每层最大允许不保存的步数

    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad, maximize=maximize, differentiable=differentiable,
        )
        super().__init__(params, defaults)

        # 配置
        self.layer_num = int(layer_num)
        self.checkpoint_threshold = float(checkpoint_threshold)
        # embed/lm_head 单独阈值（默认使用 checkpoint_threshold）
        self.embed_lm_head_checkpoint_threshold = float(embed_lm_head_checkpoint_threshold) if embed_lm_head_checkpoint_threshold is not None else self.checkpoint_threshold
        self.layers_to_checkpoint = list(layers_to_checkpoint or [])
        self.update_log_path = update_log_path
        self.thr_log_path = thr_log_path
        self.flag_log_path = flag_log_path
        self.mean_weight_log_path = mean_weight_log_path
        self.only_rank0 = bool(only_rank0)
        self.model_ties_embeddings = bool(model_ties_embeddings)
        self.max_steps_without_checkpoint = int(max_steps_without_checkpoint)

        # 状态缓冲（对应你代码里的全局 max_layer / layer / flag）
        # 根据 model_ties_embeddings 动态设置数组大小
        if self.model_ties_embeddings:
            # 有 weight_tie: 使用 +2 和 +1
            self._layer = [0.0 for _ in range(self.layer_num * 2 + 2)]  # 临时存储 layer_u_max（更新分子）
            self._max_delta = [0.0 for _ in range(self.layer_num + 2)]  # 累积的 layer_u_max
            self._mean_weight_layer = [0.0 for _ in range(self.layer_num * 2 + 2)]  # 临时存储每层 mean weight
            num_layers_to_track = self.layer_num + 2
        else:
            # 没有 weight_tie: 使用 +3 和 +2
            self._layer = [0.0 for _ in range(self.layer_num * 2 + 3)]  # 临时存储 layer_u_max（更新分子）
            self._max_delta = [0.0 for _ in range(self.layer_num + 3)]  # 累积的 layer_u_max
            self._mean_weight_layer = [0.0 for _ in range(self.layer_num * 2 + 3)]  # 临时存储每层 mean weight
            num_layers_to_track = self.layer_num + 3            

        self._ensured = set()
        self._last_step_hint = 0  # 最后见到的 step，用于 flag 记录

        # # 累积阈值：初始值 = lr * checkpoint_threshold
        # self.threshold = float(lr) * self.checkpoint_threshold

        # 层级 checkpoint 跟踪：记录每层上次 checkpoint 的 step
        self._last_checkpoint_step = [0 for _ in range(num_layers_to_track)]

        # 记录实际的参数组数量，用于判断槽位是否填满
        self._num_param_groups = len(self.param_groups)

    # --------- 小工具 ----------
    def _should_write(self) -> bool:
        if not self.only_rank0:
            return True
        return _is_rank0()

    def _append_jsonl(self, path: Optional[str], obj: Any):
        if not path or not self._should_write():
            return
        d = os.path.dirname(path)
        if d and path not in self._ensured:
            os.makedirs(d, exist_ok=True)
            self._ensured.add(path)
        # 附带 layers_to_checkpoint 信息，方便后处理对齐
        with open(path, "a", encoding="utf-8") as f:
            json.dump(obj, f); f.write("\n")

    @_use_grad_for_differentiable
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

            beta1, beta2 = group['betas']
            eps = float(group['eps'])
            maximize_g = bool(group.get('maximize', False))

        with torch.no_grad():
            # 用于每个 group 的度量（在线求 max，不再二遍重建）
            for group_idx, group in enumerate(self.param_groups):
                beta1, beta2 = group['betas']
                eps = float(group['eps'])
                maximize_g = bool(group.get('maximize', False))
                params_with_grad = [p for p in group["params"] if p.grad is not None]

                # 如果这个组没有梯度，跳过
                if not params_with_grad:
                    continue

                lr = float(group["lr"])
                weight_decay = float(group["weight_decay"])
                amsgrad = bool(group.get("amsgrad", False))
                maximize_g = maximize_g

                # 记录 step hint（与原逻辑一致）
                for p in params_with_grad:
                    st = self.state[p]
                    if len(st) > 0 and "step" in st:
                        try:
                            self._last_step_hint = int(_get_value(torch.as_tensor(st["step"])))
                        except Exception:
                            pass
                        break

                # 初始化 state（与 torch.Adam 同步）
                for p in params_with_grad:
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        if amsgrad:
                            state["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                # -------- 单遍更新 + 在线度量 --------
                # A-metric: 计算真正的 update（包含 lr 和 wd）的均值
                # 累积 update 的绝对值和，用于计算均值
                total_u_abs_sum = 0.0
                total_u_numel = 0

                # 判断是否使用解耦式 weight decay (AdamW)
                decoupled = group.get("decoupled_weight_decay", True)

                # 【更新前】计算本 group 的 mean weight（用于 update/weight 比值）
                total_weight_sum = 0.0
                total_numel = 0
                for p in params_with_grad:
                    total_weight_sum += p.abs().sum().item()
                    total_numel += p.numel()
                group_mean_weight = total_weight_sum / total_numel if total_numel > 0 else 0.0

                for p in params_with_grad:
                    # ---- 1. Weight decay (PyTorch AdamW 风格: 在 Adam 更新之前应用) ----
                    if weight_decay != 0.0 and decoupled:
                        # PyTorch AdamW: p <- p * (1 - lr * wd)
                        p.mul_(1.0 - lr * weight_decay)

                    grad = p.grad
                    if maximize_g:
                        grad = -grad

                    state = self.state[p]
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                    state["step"] = int(state["step"]) + 1
                    t = state["step"]

                    # ---- 2. 一阶/二阶矩更新（仅用 grad，不包含 weight decay）----
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    if amsgrad:
                        max_exp_avg_sq = state["max_exp_avg_sq"]
                        torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                        v_t = max_exp_avg_sq
                    else:
                        v_t = exp_avg_sq

                    # ---- 3. Bias correction ----
                    bc1 = 1.0 - (beta1 ** t)
                    bc2 = 1.0 - (beta2 ** t)
                    step_size = lr / bc1
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                    # denom = sqrt(v_hat) + eps = sqrt(v_t/bc2) + eps
                    denom = v_t.sqrt().mul_(inv_sqrt_bc2).add_(eps)

                    # ---- 4. A-metric 度量：计算真正的 update 的均值 ----
                    # Adam 更新部分：step_size * exp_avg / denom = (lr/bc1) * m / denom
                    adam_update = (step_size * exp_avg) / denom

                    # 如果有 decoupled weight decay，加上 wd 部分
                    # 注意：此时 p 已经被 mul_(1 - lr*wd) 了，用当前 p 近似
                    if weight_decay != 0.0 and decoupled:
                        wd_update = lr * weight_decay * p
                        total_update = adam_update + wd_update
                    else:
                        total_update = adam_update

                    # total_update = (exp_avg / bc1) / denom

                    # 累积绝对值和（用于均值）
                    total_u_abs_sum += total_update.abs().sum().item()
                    total_u_numel += total_update.numel()

                    # ---- 5. Adam 参数更新 ----
                    p.addcdiv_(exp_avg, denom, value=-step_size)

                # 本 group 的层级度量：均值（先传绝对值和与元素数，规约后再除）
                group_u_abs_sum_tensor = torch.tensor(total_u_abs_sum, device=params_with_grad[0].device)
                group_u_numel_tensor = torch.tensor(float(total_u_numel), device=params_with_grad[0].device)

                # group_mean_weight 已在更新前计算
                group_mean_weight_tensor = torch.tensor(group_mean_weight, device=params_with_grad[0].device)

                # 分布式规约：绝对值和用 SUM，元素数用 SUM，然后除得到均值
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(group_u_abs_sum_tensor, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(group_u_numel_tensor, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(group_mean_weight_tensor, op=torch.distributed.ReduceOp.AVG)

                # 规约后除以总元素数得到均值
                group_u_mean = group_u_abs_sum_tensor.item() / group_u_numel_tensor.item() if group_u_numel_tensor.item() > 0 else 0.0

                # 写层槽
                pgid = group.get("param_group_id", None)
                max_pgid = self.layer_num * 2 + 1 if self.model_ties_embeddings else self.layer_num * 2 + 2

                if isinstance(pgid, int) and 0 <= pgid <= max_pgid:
                    self._layer[pgid] = group_u_mean
                    self._mean_weight_layer[pgid] = float(group_mean_weight_tensor.item())
                else:
                    # fallback 到槽位 0
                    self._layer[0] = group_u_mean
                    self._mean_weight_layer[0] = float(group_mean_weight_tensor.item())

            # ======= 汇总槽位 & 产出 flag =======
            # DeepSpeed ZeRO-3 会多次调用 step()，每次只传入一个参数组
            # 当所有参数组都处理完（所有槽位都被填充）时，才写入日志
            num_filled = sum(1 for i in range(len(self._layer)) if self._layer[i] != 0)
            if num_filled >= self._num_param_groups:
                flag: List[int] = []

                # # 【累积式计算】获取当前 lr 用于阈值累加
                # current_lr = float(self.param_groups[0]["lr"])

                # # 累积阈值：每步累加 current_lr * checkpoint_threshold
                # self.threshold += current_lr * self.checkpoint_threshold

                # # 【旧实现：累积 mean(update)】
                # # 更新分子 layer_u_max（累积式）
                # self._max_delta[0] += self._layer[0]
                # self._max_delta[self.layer_num + 1] += self._layer[self.layer_num + 1]

                # if self.model_ties_embeddings:
                #     # 有 weight_tie
                #     right = self._layer[self.layer_num + 2 : self.layer_num * 2 + 2]
                # else:
                #     # 没有 weight_tie: 需要处理额外的槽位
                #     self._max_delta[self.layer_num + 2] += self._layer[self.layer_num + 2]
                #     right = self._layer[self.layer_num + 3 : self.layer_num * 2 + 3]

                # left = self._layer[1 : self.layer_num + 1]

                # # 对更新分子 layer_u_max 取最大值后累积
                # for i in range(self.layer_num):
                #     # self._max_delta[i + 1] += left[i] if left[i] > right[i] else right[i]
                #     self._max_delta[i + 1] += (left[i] + right[i]) / 2

                # # 合并 mean weight（与 update 分子类似的合并逻辑）
                # mean_weight_merged = [0.0 for _ in range(len(self._max_delta))]
                # mean_weight_merged[0] = self._mean_weight_layer[0]
                # mean_weight_merged[self.layer_num + 1] = self._mean_weight_layer[self.layer_num + 1]

                # if self.model_ties_embeddings:
                #     mw_right = self._mean_weight_layer[self.layer_num + 2 : self.layer_num * 2 + 2]
                # else:
                #     mean_weight_merged[self.layer_num + 2] = self._mean_weight_layer[self.layer_num + 2]
                #     mw_right = self._mean_weight_layer[self.layer_num + 3 : self.layer_num * 2 + 3]

                # mw_left = self._mean_weight_layer[1 : self.layer_num + 1]

                # # 对 mean weight 取两个组的最大值（与 update 分子保持一致）
                # for i in range(self.layer_num):
                #     mean_weight_merged[i + 1] = (mw_left[i] + mw_right[i]) / 2

                # 【新实现：累积 mean(update) / mean(weight)】
                # 合并 update 分子（用于计算比值和日志）
                update_merged = [0.0 for _ in range(len(self._max_delta))]
                update_merged[0] = self._layer[0]
                update_merged[self.layer_num + 1] = self._layer[self.layer_num + 1]

                if self.model_ties_embeddings:
                    # 有 weight_tie
                    right = self._layer[self.layer_num + 2 : self.layer_num * 2 + 2]
                else:
                    # 没有 weight_tie: 需要处理额外的槽位
                    update_merged[self.layer_num + 2] = self._layer[self.layer_num + 2]
                    right = self._layer[self.layer_num + 3 : self.layer_num * 2 + 3]

                left = self._layer[1 : self.layer_num + 1]

                for i in range(self.layer_num):
                    update_merged[i + 1] = (left[i] + right[i]) / 2

                # 合并 mean weight
                mean_weight_merged = [0.0 for _ in range(len(self._max_delta))]
                mean_weight_merged[0] = self._mean_weight_layer[0]
                mean_weight_merged[self.layer_num + 1] = self._mean_weight_layer[self.layer_num + 1]

                if self.model_ties_embeddings:
                    mw_right = self._mean_weight_layer[self.layer_num + 2 : self.layer_num * 2 + 2]
                else:
                    mean_weight_merged[self.layer_num + 2] = self._mean_weight_layer[self.layer_num + 2]
                    mw_right = self._mean_weight_layer[self.layer_num + 3 : self.layer_num * 2 + 3]

                mw_left = self._mean_weight_layer[1 : self.layer_num + 1]

                for i in range(self.layer_num):
                    mean_weight_merged[i + 1] = (mw_left[i] + mw_right[i]) / 2

                # 累积 mean(update) / mean(weight) 比值
                for i in range(len(self._max_delta)):
                    if mean_weight_merged[i] > 0:
                        self._max_delta[i] += update_merged[i] / mean_weight_merged[i]
                    else:
                        self._max_delta[i] += update_merged[i]  # fallback if weight is 0

                # 写入JSON文件
                self._append_jsonl(self.update_log_path, self._max_delta)
                # self._append_jsonl(self.thr_log_path, [self.threshold])
                self._append_jsonl(self.thr_log_path, {
                    "embed_lm_head": self.embed_lm_head_checkpoint_threshold * lr,
                    "layers": self.checkpoint_threshold * lr,
                })
                self._append_jsonl(self.mean_weight_log_path, mean_weight_merged)


                for i in range(len(self._max_delta)):
                    # 根据层索引选择对应的阈值
                    # embed 或 lm_head (i=layer_num+2) 使用单独阈值
                    is_larger = (i == self.layer_num + 1)

                    if is_larger:
                        thr = self.embed_lm_head_checkpoint_threshold * lr
                    else:
                        thr = self.checkpoint_threshold * lr

                    if self._max_delta[i] >= thr:
                        flag.append(i)
                        self._max_delta[i] = 0.0


                # 检查每层距离上次 checkpoint 的步数，强制保存超时的层
                current_step = int(self._last_step_hint) + 1
                forced_checkpoint_layers = []
                for i in range(len(self._last_checkpoint_step)):
                    steps_since_last = current_step - self._last_checkpoint_step[i]
                    if steps_since_last >= self.max_steps_without_checkpoint:
                        if i not in flag:
                            forced_checkpoint_layers.append(i)
                            flag.append(i)
                        # 【累积式更新，所以需要清零】
                        self._max_delta[i] = 0.0  # 注释掉原来的清零逻辑

                if flag:
                    # 更新这些层的最后 checkpoint step
                    for layer_idx in flag:
                        if layer_idx < len(self._last_checkpoint_step):
                            self._last_checkpoint_step[layer_idx] = current_step

                    flag_info = {
                        "flag": flag,
                        "step": current_step,
                    }
                    if forced_checkpoint_layers:
                        flag_info["forced_by_max_steps"] = forced_checkpoint_layers
                        print(f"flag: {flag} (forced: {forced_checkpoint_layers})")
                    else:
                        print(f"flag: {flag}")

                    self.layers_to_checkpoint = list(flag)
                    self._append_jsonl(self.flag_log_path, flag_info)
                else:
                    self.layers_to_checkpoint = []

                # 清零本轮槽位
                for i in range(len(self._layer)):
                    self._layer[i] = 0.0
                    self._mean_weight_layer[i] = 0.0

        return loss
