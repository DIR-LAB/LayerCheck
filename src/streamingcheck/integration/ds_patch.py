# streamingcheck/integration/ds_patch.py
from __future__ import annotations
import types
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

def patched__save_zero_checkpoint(self, save_path, tag):
    zero_checkpoint_name = self._get_zero_ckpt_name(save_path, tag)

    save_layers = getattr(self, "should_save_layers", None)
    print(f"save_optimzier_state: {save_layers}")
    if dist.is_initialized() and dist.get_world_size() > 1:
        obj_list = [save_layers]
        dist.broadcast_object_list(obj_list, src=0)
        save_layers = obj_list[0]

    if save_layers:
        # 0) 先准备 “应该保留哪些层”
        real_layers = [i for i in save_layers]

        # 动态获取 param group 数量
        full_optim_sd = self.optimizer.state_dict()
        num_param_groups = len(full_optim_sd['optimizer_state_dict']["param_groups"])
        bias = num_param_groups // 2

        # If weight_tying is True, use the following code
        # fixed_keys = [0, bias]
        # half_layers = [i + bias for i in real_layers if i not in fixed_keys]

        # If weight_tying is False, use the following code
        fixed_keys = [0, bias, bias+1]
        half_layers = [i + bias + 1 for i in real_layers if i not in fixed_keys]

        idx_list = real_layers + half_layers
        idx_set = set(idx_list)

        # 1) 全量 optimizer state
        state_dict   = full_optim_sd['optimizer_state_dict']["state"]
        param_groups = full_optim_sd['optimizer_state_dict']["param_groups"]
        fp32_params  = full_optim_sd['fp32_flat_groups']

        # 2) 过滤 state
        full_optim_sd['optimizer_state_dict']["state"] = {
            pid: s for pid, s in state_dict.items() if pid in idx_set
        }
        full_optim_sd['optimizer_state_dict']["param_groups"] = [
            g for g in param_groups if g["params"][0] in idx_set
        ]
        full_optim_sd['fp32_flat_groups'] = [fp32_params[i] for i in idx_list]

        zero_sd = {
            'optimizer_state_dict': full_optim_sd,
            'ds_config': self.config,
            'ds_version': torch.__version__,   # 这里原来写 version，替换成你实际用的 version 变量
        }
    else:
        zero_sd = dict(
            optimizer_state_dict=self.optimizer.state_dict(),
            ds_config=self.config,
            ds_version=torch.__version__,
        )

    self.checkpoint_engine.save(zero_sd, zero_checkpoint_name)

    if self.global_rank == 0:
        self._copy_recovery_script(save_path)

    ckpt_type = 'zero' if self.zero_optimization() else 'bf16_zero'
    return ckpt_type



def apply_deepspeed_patch():
    """
    在训练脚本最开始调用一次：
        from streamingcheck.integration.ds_patch import apply_deepspeed_patch
        apply_deepspeed_patch()
    """
    import deepspeed
    from deepspeed.runtime.engine import DeepSpeedEngine
    DeepSpeedEngine._save_zero_checkpoint = patched__save_zero_checkpoint
    # 可选：也可以 patch save_checkpoint，让 should_save_layers 传递更靠前
    return True