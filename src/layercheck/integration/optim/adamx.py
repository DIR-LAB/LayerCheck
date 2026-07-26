# layercheck/integration/optim/adamx.py
from __future__ import annotations
from typing import Iterable, Optional, List, Any
import math, json, os
import torch
from torch.optim import Optimizer
from torch.optim.optimizer import _use_grad_for_differentiable, _get_value

def _is_rank0() -> bool:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0

class AdamX(Optimizer):
    """
    AdamW with decoupled weight decay, extended with:
    1. per-layer update-magnitude monitoring
    2. threshold-driven selective checkpoint triggering
    3. JSONL training logs

    Weight decay follows PyTorch AdamW: p <- p * (1 - lr * wd), applied before the
    Adam update, and it leaves momentum and variance untouched.

    Update order, matching PyTorch AdamW:
      1. weight decay: p *= (1 - lr * wd)
      2. momentum:     m = b1*m + (1-b1)*grad
      3. variance:     v = b2*v + (1-b2)*grad^2
      4. Adam step:    p -= (lr/bc1) * m / (sqrt(v/bc2) + eps)

    Monitoring workflow:
      1. each param group computes its update magnitude from u = m / (sqrt(v_hat) + eps),
         which excludes lr and wd
      2. all_reduce(MAX) aggregates the statistic across ranks
      3. the result lands in slot layer[param_group_id]
      4. once every slot is filled, meaning one full training step finished:
         - merge the no_decay and decay groups, taking the larger
         - accumulate the magnitude and trigger a checkpoint once it crosses the threshold
         - append updates, thresholds and flags to the JSONL logs
         - clear the slots for the next step

    Args:
        params: iterable of parameters or param-group dicts, honouring decoupled_weight_decay
        lr: learning rate, default 1e-3
        betas: Adam (b1, b2), default (0.9, 0.999)
        eps: numerical stability constant, default 1e-8
        weight_decay: decoupled weight-decay coefficient, default 0.0
        layer_num: number of transformer layers, default 32
        checkpoint_threshold: threshold coefficient. The effective threshold is
            lr * checkpoint_threshold, so it decays with the schedule. Default 1e5
        update_log_path: per-layer update-magnitude log
        thr_log_path: threshold log
        flag_log_path: checkpoint-flag log
        model_ties_embeddings: whether input embeddings and the output head share weights,
            default False
        max_steps_without_checkpoint: forced checkpoint interval per layer, default 250

    Notes:
        - a param group may set decoupled_weight_decay=True/False; the default is True
        - no_decay groups such as bias and norm should carry weight_decay=0.0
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
        # --- monitoring and logging ---
        layer_num: int = 32,                     # number of transformer layers
        checkpoint_threshold: float = 1e5,      # drift threshold for transformer layers
        embed_lm_head_checkpoint_threshold: Optional[float] = None,  # threshold for embed/lm_head; None reuses checkpoint_threshold
        layers_to_checkpoint: Optional[List[Any]] = None,  # shared with the trainer callback
        update_log_path: Optional[str] = None,  # per-layer layer_u_max, one JSON per line
        thr_log_path: Optional[str] = None,     # thresholds, one JSON per line
        flag_log_path: Optional[str] = None,    # {"flag":[...], "step":t}, one JSON per line
        mean_weight_log_path: Optional[str] = None,  # per-layer mean weight, one JSON per line
        only_rank0: bool = True,                # only rank 0 writes logs
        model_ties_embeddings: bool = False,    # embeddings and lm_head share weights
        max_steps_without_checkpoint: int = 250,  # max steps a layer may go unsaved

    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad, maximize=maximize, differentiable=differentiable,
        )
        super().__init__(params, defaults)

        # configuration
        self.layer_num = int(layer_num)
        self.checkpoint_threshold = float(checkpoint_threshold)
        # embed/lm_head get their own threshold, defaulting to checkpoint_threshold
        self.embed_lm_head_checkpoint_threshold = float(embed_lm_head_checkpoint_threshold) if embed_lm_head_checkpoint_threshold is not None else self.checkpoint_threshold
        self.layers_to_checkpoint = list(layers_to_checkpoint or [])
        self.update_log_path = update_log_path
        self.thr_log_path = thr_log_path
        self.flag_log_path = flag_log_path
        self.mean_weight_log_path = mean_weight_log_path
        self.only_rank0 = bool(only_rank0)
        self.model_ties_embeddings = bool(model_ties_embeddings)
        self.max_steps_without_checkpoint = int(max_steps_without_checkpoint)

        # Slot buffers. Their length depends on whether embeddings are tied.
        if self.model_ties_embeddings:
            # tied embeddings: one shared slot
            self._layer = [0.0 for _ in range(self.layer_num * 2 + 2)]  # scratch slots for layer_u_max
            self._max_delta = [0.0 for _ in range(self.layer_num + 2)]  # accumulated layer_u_max
            self._mean_weight_layer = [0.0 for _ in range(self.layer_num * 2 + 2)]  # scratch slots for per-layer mean weight
            num_layers_to_track = self.layer_num + 2
        else:
            # untied embeddings: embed and lm_head need separate slots
            self._layer = [0.0 for _ in range(self.layer_num * 2 + 3)]  # scratch slots for layer_u_max
            self._max_delta = [0.0 for _ in range(self.layer_num + 3)]  # accumulated layer_u_max
            self._mean_weight_layer = [0.0 for _ in range(self.layer_num * 2 + 3)]  # scratch slots for per-layer mean weight
            num_layers_to_track = self.layer_num + 3            

        self._ensured = set()
        self._last_step_hint = 0  # most recent step seen, stamped onto flag records

        # Step at which each layer was last checkpointed.
        self._last_checkpoint_step = [0 for _ in range(num_layers_to_track)]

        # Slots are complete once this many groups have reported.
        self._num_param_groups = len(self.param_groups)

    # --------- helpers ----------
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
            # Per-group statistics, accumulated in one pass.
            for group_idx, group in enumerate(self.param_groups):
                beta1, beta2 = group['betas']
                eps = float(group['eps'])
                maximize_g = bool(group.get('maximize', False))
                params_with_grad = [p for p in group["params"] if p.grad is not None]

                # skip groups with no gradient
                if not params_with_grad:
                    continue

                lr = float(group["lr"])
                weight_decay = float(group["weight_decay"])
                amsgrad = bool(group.get("amsgrad", False))
                maximize_g = maximize_g

                # remember the step for flag records
                for p in params_with_grad:
                    st = self.state[p]
                    if len(st) > 0 and "step" in st:
                        try:
                            self._last_step_hint = int(_get_value(torch.as_tensor(st["step"])))
                        except Exception:
                            pass
                        break

                # initialise state, matching torch.Adam
                for p in params_with_grad:
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        if amsgrad:
                            state["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                # -------- update and measure in one pass --------
                # A-metric: mean of the real update, including lr and wd.
                # Sum the absolute values here and divide after the reduction.
                total_u_abs_sum = 0.0
                total_u_numel = 0

                # decoupled weight decay is the AdamW behaviour
                decoupled = group.get("decoupled_weight_decay", True)

                # Mean weight before the update, the denominator of the drift ratio.
                total_weight_sum = 0.0
                total_numel = 0
                for p in params_with_grad:
                    total_weight_sum += p.abs().sum().item()
                    total_numel += p.numel()
                group_mean_weight = total_weight_sum / total_numel if total_numel > 0 else 0.0

                for p in params_with_grad:
                    # ---- 1. weight decay, applied before the Adam step ----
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

                    # ---- 2. moments, from grad alone ----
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

                    # ---- 4. A-metric: mean of the real update ----
                    # Adam part: step_size * exp_avg / denom = (lr/bc1) * m / denom
                    adam_update = (step_size * exp_avg) / denom

                    # Add the wd part. p was already scaled by (1 - lr*wd), so the
                    # current p is an approximation of the pre-decay value.
                    if weight_decay != 0.0 and decoupled:
                        wd_update = lr * weight_decay * p
                        total_update = adam_update + wd_update
                    else:
                        total_update = adam_update

                    # total_update = (exp_avg / bc1) / denom

                    # accumulate |update| for the mean
                    total_u_abs_sum += total_update.abs().sum().item()
                    total_u_numel += total_update.numel()

                    # ---- 5. apply the Adam step ----
                    p.addcdiv_(exp_avg, denom, value=-step_size)

                # Reduce the sum and the count, then divide, so the mean is exact.
                group_u_abs_sum_tensor = torch.tensor(total_u_abs_sum, device=params_with_grad[0].device)
                group_u_numel_tensor = torch.tensor(float(total_u_numel), device=params_with_grad[0].device)

                # group_mean_weight was measured before the update
                group_mean_weight_tensor = torch.tensor(group_mean_weight, device=params_with_grad[0].device)

                # all_reduce both sums, then divide
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(group_u_abs_sum_tensor, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(group_u_numel_tensor, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(group_mean_weight_tensor, op=torch.distributed.ReduceOp.AVG)

                # divide by the total element count
                group_u_mean = group_u_abs_sum_tensor.item() / group_u_numel_tensor.item() if group_u_numel_tensor.item() > 0 else 0.0

                # write the layer slot
                pgid = group.get("param_group_id", None)
                max_pgid = self.layer_num * 2 + 1 if self.model_ties_embeddings else self.layer_num * 2 + 2

                if isinstance(pgid, int) and 0 <= pgid <= max_pgid:
                    self._layer[pgid] = group_u_mean
                    self._mean_weight_layer[pgid] = float(group_mean_weight_tensor.item())
                else:
                    # fall back to slot 0
                    self._layer[0] = group_u_mean
                    self._mean_weight_layer[0] = float(group_mean_weight_tensor.item())

            # ======= merge slots and emit flags =======
            # ZeRO-3 calls step() once per param group, so wait until every slot
            # is filled before writing logs.
            num_filled = sum(1 for i in range(len(self._layer)) if self._layer[i] != 0)
            if num_filled >= self._num_param_groups:
                flag: List[int] = []

                # Accumulate mean(update) / mean(weight). Merge the numerator first.
                update_merged = [0.0 for _ in range(len(self._max_delta))]
                update_merged[0] = self._layer[0]
                update_merged[self.layer_num + 1] = self._layer[self.layer_num + 1]

                if self.model_ties_embeddings:
                    # tied embeddings
                    right = self._layer[self.layer_num + 2 : self.layer_num * 2 + 2]
                else:
                    # untied embeddings use one extra slot
                    update_merged[self.layer_num + 2] = self._layer[self.layer_num + 2]
                    right = self._layer[self.layer_num + 3 : self.layer_num * 2 + 3]

                left = self._layer[1 : self.layer_num + 1]

                for i in range(self.layer_num):
                    update_merged[i + 1] = (left[i] + right[i]) / 2

                # merge the denominator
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

                # accumulate the drift ratio
                for i in range(len(self._max_delta)):
                    if mean_weight_merged[i] > 0:
                        self._max_delta[i] += update_merged[i] / mean_weight_merged[i]
                    else:
                        self._max_delta[i] += update_merged[i]  # fallback if weight is 0

                # append to the JSONL logs
                self._append_jsonl(self.update_log_path, self._max_delta)
                # self._append_jsonl(self.thr_log_path, [self.threshold])
                self._append_jsonl(self.thr_log_path, {
                    "embed_lm_head": self.embed_lm_head_checkpoint_threshold * lr,
                    "layers": self.checkpoint_threshold * lr,
                })
                self._append_jsonl(self.mean_weight_log_path, mean_weight_merged)


                for i in range(len(self._max_delta)):
                    # embed and lm_head (i = layer_num + 2) use their own threshold
                    is_larger = (i == self.layer_num + 1)

                    if is_larger:
                        thr = self.embed_lm_head_checkpoint_threshold * lr
                    else:
                        thr = self.checkpoint_threshold * lr

                    if self._max_delta[i] >= thr:
                        flag.append(i)
                        self._max_delta[i] = 0.0


                # Force a save for any layer that has gone too long unsaved.
                current_step = int(self._last_step_hint) + 1
                forced_checkpoint_layers = []
                for i in range(len(self._last_checkpoint_step)):
                    steps_since_last = current_step - self._last_checkpoint_step[i]
                    if steps_since_last >= self.max_steps_without_checkpoint:
                        if i not in flag:
                            forced_checkpoint_layers.append(i)
                            flag.append(i)
                        self._max_delta[i] = 0.0   # reset the accumulator

                if flag:
                    # record when these layers were saved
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

                # clear the slots for the next step
                for i in range(len(self._layer)):
                    self._layer[i] = 0.0
                    self._mean_weight_layer[i] = 0.0

        return loss
