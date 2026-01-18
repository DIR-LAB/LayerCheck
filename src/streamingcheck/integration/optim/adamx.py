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
      1. 每个 param group 计算更新幅度 max(|u|) 和权重最大值 max(|w|)
         其中 u = m / (√(v_hat) + ε)，不含 lr 和 wd
      2. 使用 all_reduce(MAX) 在分布式训练中聚合各 GPU 的统计量
      3. 将统计量写入 layer[param_group_id] 槽位
      4. 当所有槽位都非零时（即一个完整训练步完成）：
         - 合并 no_decay 和 decay 组的统计量（取较大者）
         - 记录到 JSONL 日志：updates, weights, thresholds, flags
         - 对超过阈值的层，设置 layers_to_checkpoint 标志
         - 重置槽位，准备下一步

    参数:
        params: 可迭代的参数或参数组字典（支持 decoupled_weight_decay 标志）
        lr: 学习率 (默认: 1e-3)
        betas: Adam 的 (β₁, β₂) 系数 (默认: (0.9, 0.999))
        eps: 数值稳定性常数 (默认: 1e-8)
        weight_decay: 解耦式 weight decay 系数 (默认: 0.0)
        layer_num: Transformer 层数 (默认: 32)
        checkpoint_threshold: 层级更新幅度阈值，超过此值触发 checkpoint (默认: 1000)
        update_log_path: 层级更新幅度日志路径
        weight_log_path: 层级权重最大值日志路径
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
        checkpoint_threshold: float = 1000,      # 层级更新幅度阈值
        layers_to_checkpoint: Optional[List[Any]] = None,  # 与其它模块交互
        update_log_path: Optional[str] = None,  # 写每一层更新分子 layer_u_max（JSON 行）
        thr_log_path: Optional[str] = None,     # 写 [thr]（JSON 行）
        flag_log_path: Optional[str] = None,    # 写 {"flag":[...], "step":t}（JSON 行）
        weight_log_path: Optional[str] = None,  # 写每一层权重最大值 layer_w_max（JSON 行）
        only_rank0: bool = True,                # 仅 rank0 写文件
        model_ties_embeddings: bool = False,    # 模型是否共享 embeddings 和 lm_head 权重
        max_steps_without_checkpoint: int = 250,  # 每层最大允许不保存的步数

        # --- 向后兼容（已弃用的参数）---
        threshold: Optional[float] = None,       # 已弃用，使用 checkpoint_threshold
        weight_tie: Optional[bool] = None,       # 已弃用，使用 model_ties_embeddings
    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad, maximize=maximize, differentiable=differentiable,
        )
        super().__init__(params, defaults)

        # 向后兼容处理
        if threshold is not None:
            import warnings
            warnings.warn(
                "参数 'threshold' 已弃用，请使用 'checkpoint_threshold'。"
                "将在未来版本中移除。",
                DeprecationWarning,
                stacklevel=2
            )
            checkpoint_threshold = threshold

        if weight_tie is not None:
            import warnings
            warnings.warn(
                "参数 'weight_tie' 已弃用，请使用 'model_ties_embeddings'。"
                "将在未来版本中移除。",
                DeprecationWarning,
                stacklevel=2
            )
            model_ties_embeddings = weight_tie

        # 配置
        self.layer_num = int(layer_num)
        self.checkpoint_threshold = float(checkpoint_threshold)
        self.layers_to_checkpoint = list(layers_to_checkpoint or [])
        self.update_log_path = update_log_path
        self.thr_log_path = thr_log_path
        self.flag_log_path = flag_log_path
        self.weight_log_path = weight_log_path
        self.only_rank0 = bool(only_rank0)
        self.model_ties_embeddings = bool(model_ties_embeddings)
        self.max_steps_without_checkpoint = int(max_steps_without_checkpoint)

        # 状态缓冲（对应你代码里的全局 max_layer / layer / flag）
        # 根据 model_ties_embeddings 动态设置数组大小
        if self.model_ties_embeddings:
            # 有 weight_tie: 使用 +2 和 +1
            self._layer = [0.0 for _ in range(self.layer_num * 2 + 2)]  # 临时存储 layer_u_max（更新分子）
            self._max_delta = [0.0 for _ in range(self.layer_num + 2)]  # 当前步的 layer_u_max（不累积）
            self._layer_weight = [0.0 for _ in range(self.layer_num * 2 + 2)]  # 临时存储 layer_w_max（权重最大值）
            self._max_weight = [0.0 for _ in range(self.layer_num + 2)]  # 当前步的 layer_w_max（不累积）
            num_layers_to_track = self.layer_num + 2
        else:
            # 没有 weight_tie: 使用 +3 和 +2
            self._layer = [0.0 for _ in range(self.layer_num * 2 + 3)]  # 临时存储 layer_u_max（更新分子）
            self._max_delta = [0.0 for _ in range(self.layer_num + 3)]  # 当前步的 layer_u_max（不累积）
            self._layer_weight = [0.0 for _ in range(self.layer_num * 2 + 3)]  # 临时存储 layer_w_max（权重最大值）
            self._max_weight = [0.0 for _ in range(self.layer_num + 3)]  # 当前步的 layer_w_max（不累积）
            num_layers_to_track = self.layer_num + 3            

        self._ensured = set()
        self._last_step_hint = 0  # 最后见到的 step，用于 flag 记录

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

        # beta1, beta2 = group["betas"]
        # maximize = bool(self.param_groups[0].get("maximize", False))
        # eps = float(self.param_groups[0]["eps"])

        # # 遍历每个 param group，计算该 group 的 max 更新幅度
        # for group_idx, group in enumerate(self.param_groups):
            beta1, beta2 = group['betas']
            eps = float(group['eps'])
            maximize_g = bool(group.get('maximize', False))
        #     params_with_grad = [p for p in group["params"] if p.grad is not None]
        #     if not params_with_grad:
        #         continue

        #     lr = float(group["lr"])
        #     weight_decay = float(group["weight_decay"])
        #     amsgrad = bool(group.get("amsgrad", False))
        #     maximize_g = maximize_g

        #     # 记录 step（从第一个 param 的 state 里拿）
        #     for p in params_with_grad:
        #         st = self.state[p]
        #         if len(st) > 0 and "step" in st:
        #             try:
        #                 self._last_step_hint = int(_get_value(torch.as_tensor(st["step"])))
        #             except Exception:
        #                 pass
        #             break

        #     # --- 初始化 state，与 torch.Adam 同步 ---
        #     for p in params_with_grad:
        #         state = self.state[p]
        #         if len(state) == 0:
        #             state["step"] = 0
        #             state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        #             state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        #             if amsgrad:
        #                 state["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

        #     # --- 真正的 Adam 更新（与 torch.Adam 一致） ---
        #     # 先做 weight decay（耦合式，与你给的分支一致；如需 decoupled，可自行切换）
        #     if weight_decay != 0:
        #         for p in params_with_grad:
        #             p.data.add_(p.data, alpha=-weight_decay * lr)

        #     # 更新一阶二阶矩
        #     for p in params_with_grad:
        #         grad = p.grad
        #         if maximize_g:
        #             grad = -grad
        #         state = self.state[p]
        #         exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        #         state["step"] = int(state["step"]) + 1

        #         exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        #         exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        #         # 偏置校正与更新
        #         bc1 = 1 - beta1 ** state["step"]
        #         bc2 = 1 - beta2 ** state["step"]
        #         step_size = lr / bc1
        #         denom = exp_avg_sq.sqrt().div_(math.sqrt(bc2)).add_(eps)
        #         p.data.addcdiv_(exp_avg, denom, value=-step_size)

        #     # --- 估计该 group 的“更新幅度 max”（与你提供的逻辑一致） ---
        #     # 使用刚刚的动量/分母估计：momentum = addcdiv(m, v, s) + (-lr*wd)*param
        #     # 这里我们重新按你的写法构造一次（不实际更新 param），只用于“度量”
        #     m_list, v_list, s_list, param_list = [], [], [], []
        #     for p in params_with_grad:
        #         st = self.state[p]
        #         bc1 = 1 - beta1 ** st["step"]
        #         bc2 = 1 - beta2 ** st["step"]
        #         step_size = (lr / bc1) * -1
        #         denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(eps)
        #         m_list.append(st["exp_avg"])
        #         v_list.append(denom)
        #         s_list.append(torch.as_tensor(step_size, dtype=denom.dtype, device=denom.device))
        #         param_list.append(p.data)

        #     # momentum = m / v * step_size  （注意 sign 与你的 foreach 分支一致）
        #     # 然后再加上 -lr*wd*param 的项
        #     momentum = [mi / vi * si for mi, vi, si in zip(m_list, v_list, s_list)]
        #     if weight_decay != 0:
        #         momentum = [mo + (-lr * weight_decay) * pp for mo, pp in zip(momentum, param_list)]

        #     # 取该 group 的 “|·|.max()”，并 all_reduce(MAX)
        #     max_vals = [x.abs().max() for x in momentum]
        #     try:
        #         group_delta_max = torch.stack(max_vals).max()
        #     except Exception:
        #         # 某些参数可能是空张量；做个兜底
        #         group_delta_max = torch.tensor(0.0, device=params_with_grad[0].device)

        #     if torch.distributed.is_available() and torch.distributed.is_initialized():
        #         torch.distributed.all_reduce(group_delta_max, op=torch.distributed.ReduceOp.MAX)

        #     # 写入 layer 槽位（param_group_id 优先；否则用组索引 0 的槽）
        #     pgid = group.get("param_group_id", None)
        #     if isinstance(pgid, int) and 0 <= pgid <= self.layer_num * 2 + 2:
        #         self._layer[pgid] = float(group_delta_max.item())
        #     else:
        #         self._layer[0] = float(group_delta_max.item())

        # # --- 当 layer 槽位齐全时做合并/写文件 ---
        # if all(self._layer[i] != 0 for i in range(self.layer_num * 2 + 3)):
        #     flag: List[int] = []

        #     # 累加特殊槽
        #     self._max_delta[0] += self._layer[0]
        #     self._max_delta[self.layer_num + 1] += self._layer[self.layer_num + 1]
        #     self._max_delta[self.layer_num + 2] += self._layer[self.layer_num + 2]

        #     # 左右两半逐元素取大并累加
        #     left = self._layer[1 : self.layer_num + 1]
        #     right = self._layer[self.layer_num + 3 : self.layer_num * 2 + 3]
        #     for i in range(self.layer_num):
        #         self._max_delta[i + 1] += left[i] if left[i] > right[i] else right[i]

        #     # 当前 lr（取所有 group 最大 lr）
        #     try:
        #         lr_now = max(float(g["lr"]) for g in self.param_groups)
        #     except Exception:
        #         lr_now = float(self.defaults["lr"])

        #     thr = float(self.threshold_end + lr_now * self.K)

        #     # 写三类 JSON（带上 layers_to_checkpoint）
        #     self._append_jsonl(self.update_log_path, self._max_delta)
        #     self._append_jsonl(self.thr_log_path, [thr])

        #     for i in range(len(self._max_delta)):
        #         if self._max_delta[i] >= thr:
        #             flag.append(i)
        #             self._max_delta[i] = 0.0

        #     # ---- after computing `flag` and writing JSON ----
        #     if flag:
        #         print(f"flag: {flag}")
        #         self.layers_to_checkpoint = list(flag)
        #         self._append_jsonl(self.flag_log_path, {"flag": flag, "step": int(self._last_step_hint)+1})
        #     else:
        #         # 没有新的 flag，就清空，避免下一步读到旧值
        #         self.layers_to_checkpoint = []

        #     # 重置 layer
        #     for i in range(self.layer_num * 2 + 3):
        #         self._layer[i] = 0.0

        # return loss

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
                # A-metric:  u = m / (sqrt(v_hat) + eps) ，并按 layer 做 max(u)/max(w_pre)
                #   - 不乘 lr / 不引入 weight_decay（使度量不随 schedule/WD 人为缩放）
                #   - 按层聚合：先分别取 max，再做除法（而不是 max( ratio )）
                layer_w_max = None  # max |w_pre| over tensors in this param group
                layer_u_max = None  # max |u|     over tensors in this param group

                # 判断是否使用解耦式 weight decay (AdamW)
                decoupled = group.get("decoupled_weight_decay", True)

                for p in params_with_grad:
                    # ---- 0. 先记录更新前的权重（用于度量）----
                    p_max = torch.clamp(p.detach().abs().amax(), min=1e-20)
                    if layer_w_max is None:
                        layer_w_max = p_max
                    else:
                        layer_w_max = torch.maximum(layer_w_max, p_max)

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

                    # ---- 4. A-metric 度量（NO lr / NO wd）----
                    u_max = torch.divide(exp_avg.abs()/bc1, denom).amax()
                    if layer_u_max is None:
                        layer_u_max = u_max
                    else:
                        layer_u_max = torch.maximum(layer_u_max, u_max)

                    # ---- 5. Adam 参数更新 ----
                    p.addcdiv_(exp_avg, denom, value=-step_size)

                # 【修改后的逻辑 - 分别存储 layer_u_max 和 layer_w_max】
                # 本 group 的层级度量
                # layer_u_max: 更新的分子（没有除以权重）
                # layer_w_max: 权重的最大值
                if layer_u_max is None or layer_w_max is None:
                    group_u_max = None  # 更新分子
                    group_w_max = None  # 权重最大值
                else:
                    group_u_max = layer_u_max  # 直接存储 u 的最大值，不除以 w
                    group_w_max = layer_w_max  # 权重的最大值

                # 分布式规约（MAX）- 对两个指标都进行规约
                if group_u_max is None:
                    group_u_max = torch.tensor(0.0, device=params_with_grad[0].device)
                    group_w_max = torch.tensor(0.0, device=params_with_grad[0].device)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(group_u_max, op=torch.distributed.ReduceOp.MAX)
                    torch.distributed.all_reduce(group_w_max, op=torch.distributed.ReduceOp.MAX)

                # 写层槽（保持你原逻辑）
                pgid = group.get("param_group_id", None)
                max_pgid = self.layer_num * 2 + 1 if self.model_ties_embeddings else self.layer_num * 2 + 2

                if isinstance(pgid, int) and 0 <= pgid <= max_pgid:
                    self._layer[pgid] = float(group_u_max.item())  # 存储 layer_u_max（更新分子）
                    self._layer_weight[pgid] = float(group_w_max.item())  # 存储 layer_w_max（权重最大值）
                else:
                    # fallback 到槽位 0
                    self._layer[0] = float(group_u_max.item())
                    self._layer_weight[0] = float(group_w_max.item())

            # ======= 汇总槽位 & 产出 flag =======
            # DeepSpeed ZeRO-3 会多次调用 step()，每次只传入一个参数组
            # 当所有参数组都处理完（所有槽位都被填充）时，才写入日志
            num_filled = sum(1 for i in range(len(self._layer)) if self._layer[i] != 0)
            if num_filled >= self._num_param_groups:
                flag: List[int] = []

                # 【修改：不再累积，直接赋值为当前步的值】
                # 更新分子 layer_u_max（不累积）
                self._max_delta[0] = self._layer[0]  # 注释掉原来的 +=
                self._max_delta[self.layer_num + 1] = self._layer[self.layer_num + 1]

                # 权重最大值 layer_w_max（不累积）
                self._max_weight[0] = self._layer_weight[0]
                self._max_weight[self.layer_num + 1] = self._layer_weight[self.layer_num + 1]

                if self.model_ties_embeddings:
                    # 有 weight_tie
                    right = self._layer[self.layer_num + 2 : self.layer_num * 2 + 2]
                    right_weight = self._layer_weight[self.layer_num + 2 : self.layer_num * 2 + 2]
                else:
                    # 没有 weight_tie: 需要处理额外的槽位
                    self._max_delta[self.layer_num + 2] = self._layer[self.layer_num + 2]  # 注释掉原来的 +=
                    self._max_weight[self.layer_num + 2] = self._layer_weight[self.layer_num + 2]
                    right = self._layer[self.layer_num + 3 : self.layer_num * 2 + 3]
                    right_weight = self._layer_weight[self.layer_num + 3 : self.layer_num * 2 + 3]

                left = self._layer[1 : self.layer_num + 1]
                left_weight = self._layer_weight[1 : self.layer_num + 1]

                # 对更新分子 layer_u_max 取最大值（左右两边，不累积历史）
                for i in range(self.layer_num):
                    self._max_delta[i + 1] = left[i] if left[i] > right[i] else right[i]  # 注释掉原来的 +=

                # 对权重最大值也取两边的最大值（独立于更新分子的选择）
                for i in range(self.layer_num):
                    self._max_weight[i + 1] = max(left_weight[i], right_weight[i])  # 注释掉原来的 +=

                try:
                    lr_now = max(float(g["lr"]) for g in self.param_groups)
                except Exception:
                    lr_now = float(self.defaults["lr"])
                # thr = float(self.threshold_end + lr_now * self.K)
                # thr = 1000000000

                # 写入JSON文件
                self._append_jsonl(self.update_log_path, self._max_delta)  # layer_u_max: 更新分子（修改后）
                self._append_jsonl(self.weight_log_path, self._max_weight)  # layer_w_max: 权重最大值（新增）
                self._append_jsonl(self.thr_log_path, [self.checkpoint_threshold])

                # 【修改：不再累积，所以阈值判断逻辑也调整】
                # 注释掉原来的累积判断逻辑
                # for i in range(len(self._max_delta)):
                #     if self._max_delta[i] >= self.threshold:
                #         flag.append(i)
                #         self._max_delta[i] = 0.0

                # 现在每步都是独立的值，直接判断当前步是否超过阈值
                for i in range(len(self._max_delta)):
                    if self._max_delta[i] >= self.checkpoint_threshold:
                        flag.append(i)
                        # 不需要清零，因为下一步会直接覆盖

                # 检查每层距离上次 checkpoint 的步数，强制保存超时的层
                current_step = int(self._last_step_hint) + 1
                forced_checkpoint_layers = []
                for i in range(len(self._last_checkpoint_step)):
                    steps_since_last = current_step - self._last_checkpoint_step[i]
                    if steps_since_last >= self.max_steps_without_checkpoint:
                        if i not in flag:
                            forced_checkpoint_layers.append(i)
                            flag.append(i)
                        # 【修改：不再累积，所以不需要清零】
                        # self._max_delta[i] = 0.0  # 注释掉原来的清零逻辑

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
                # for i in range(layer_len):  # 原来用 layer_len
                for i in range(len(self._layer)):  # 【修复】遍历整个数组
                    self._layer[i] = 0.0
                    self._layer_weight[i] = 0.0

        return loss
