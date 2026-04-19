# streamingcheck/integration/ds_patch.py
from __future__ import annotations
import types
import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

import torch
import torch.distributed as dist

# --------- 全局计时统计 ----------
_timing_stats = defaultdict(list)
_timing_lock = threading.Lock()

def record_timing(name: str, elapsed: float):
    """记录计时数据"""
    with _timing_lock:
        _timing_stats[name].append(elapsed)

def get_timing_stats():
    """获取计时统计"""
    with _timing_lock:
        return dict(_timing_stats)

def print_timing_summary():
    """打印计时汇总"""
    stats = get_timing_stats()
    if not stats:
        print("[Timing] No timing data collected")
        return

    print("\n" + "=" * 70)
    print("Checkpoint Timing Summary")
    print("=" * 70)
    for name, times in sorted(stats.items()):
        if times:
            avg = sum(times) / len(times)
            total = sum(times)
            print(f"  {name:40s}: avg={avg:.3f}s, total={total:.3f}s, count={len(times)}")
    print("=" * 70 + "\n")

# --------- 只复制张量，容器复用结构（避免深拷贝） ----------
def _snapshot_no_deepcopy(obj, _memo=None):
    """
    生成“异步保存快照”：仅对 Tensor/ndarray 做真实数据复制，
    其他元数据（int/str/float/bool/None）原样复用，
    容器（dict/list/tuple/set）只重建一层结构，内部按需处理。
    使用 _memo 保持共享/别名关系 & 避免重复处理。
    """
    if _memo is None:
        _memo = {}

    oid = id(obj)
    if oid in _memo:
        return _memo[oid]

    # 1) Torch Tensor：必须断开 + 搬 CPU + 克隆
    if torch.is_tensor(obj):
        out = obj.detach().cpu().clone()
        _memo[oid] = out
        return out

    # 2) NumPy（可选处理，避免遗漏）
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            out = np.array(obj, copy=True)  # 深拷贝数据，但只限 ndarray
            _memo[oid] = out
            return out
    except Exception:
        pass

    # 3) 不可变/小对象：直接复用（不会被训练线程改写）
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj

    # 4) dict：只重建一层壳，值递归
    if isinstance(obj, dict):
        new_d = {}
        _memo[oid] = new_d
        for k, v in obj.items():
            # 假设 key 可哈希：通常是 str/int
            new_d[k] = _snapshot_no_deepcopy(v, _memo)
        return new_d

    # 5) list / tuple：重建容器壳
    if isinstance(obj, list):
        new_l = []
        _memo[oid] = new_l
        new_l.extend(_snapshot_no_deepcopy(v, _memo) for v in obj)
        return new_l

    if isinstance(obj, tuple):
        # tuple 需要一次性构造；先放占位，保持别名
        placeholder = []
        _memo[oid] = placeholder
        new_t = tuple(_snapshot_no_deepcopy(v, _memo) for v in obj)
        _memo[oid] = new_t
        return new_t

    # 6) set：重建集合（一般很少含张量，这里保险处理）
    if isinstance(obj, set):
        new_s = set()
        _memo[oid] = new_s
        for v in obj:
            new_s.add(_snapshot_no_deepcopy(v, _memo))
        return new_s

    # 7) 其他类型（例如自定义 config 对象）：直接复用引用
    #    通常它们不可变或不会在训练步骤中被后台线程读取/修改。
    _memo[oid] = obj
    return obj


# --------- 有界异步保存器 ----------
def _ensure_async_saver(self, max_inflight=2):
    if not hasattr(self, "_async_q"):
        self._async_q = queue.Queue(maxsize=max_inflight)
        self._async_closed = False
        def _loop():
            while True:
                item = self._async_q.get()
                if item is None:
                    self._async_q.task_done()
                    break
                payload, path, enqueue_time = item
                try:
                    # 记录从入队到开始保存的等待时间
                    wait_time = time.time() - enqueue_time
                    record_timing("async_queue_wait", wait_time)

                    # 实际磁盘写入
                    disk_start = time.time()
                    self.checkpoint_engine.save(payload, path)
                    disk_elapsed = time.time() - disk_start
                    record_timing("async_disk_write", disk_elapsed)

                    if dist.is_initialized() and dist.get_rank() == 0:
                        print(f"[async-save] disk_write={disk_elapsed:.3f}s, queue_wait={wait_time:.3f}s, path={os.path.basename(path)}")
                except Exception as e:
                    print(f"[async-save][ERROR] {e}")
                finally:
                    self._async_q.task_done()
        self._async_bg = threading.Thread(target=_loop, daemon=False)  # 改为 non-daemon
        self._async_bg.start()

def _async_save(self, payload, path):
    _ensure_async_saver(self)
    if getattr(self, "_async_closed", False):
        # 如果已经关闭，直接同步保存
        try:
            sync_start = time.time()
            self.checkpoint_engine.save(payload, path)
            record_timing("sync_disk_write_fallback", time.time() - sync_start)
        except Exception as e:
            print(f"[async-save-fallback][ERROR] {e}")
    else:
        enqueue_time = time.time()
        self._async_q.put((payload, path, enqueue_time))

def _async_flush(self, close=False):
    if hasattr(self, "_async_q") and not getattr(self, "_async_closed", False):
        self._async_q.join()
        if close:
            self._async_closed = True
            self._async_q.put(None)
            self._async_bg.join(timeout=30)  # 最多等待 30 秒
            if self._async_bg.is_alive():
                print("[async-save][WARN] Background save thread did not finish in time")


# --------- 你的保存函数（只复制张量，避免深拷贝元数据） ----------
def patched__save_zero_checkpoint(self, save_path, tag):
    ckpt_total_start = time.time()

    zero_checkpoint_name = self._get_zero_ckpt_name(save_path, tag)

    save_layers = getattr(self, "should_save_layers", None)

    if dist.is_initialized() and dist.get_world_size() > 1:
        obj_list = [save_layers]
        dist.broadcast_object_list(obj_list, src=0)
        save_layers = obj_list[0]

    # 注意：调用一次 state_dict（ZeRO 下这也是一个大头，但必须做）
    state_dict_start = time.time()
    full_optim_sd = self.optimizer.state_dict()
    state_dict_elapsed = time.time() - state_dict_start
    record_timing("optimizer_state_dict", state_dict_elapsed)

    if save_layers:
        real_layers = list(save_layers)
        num_param_groups = len(full_optim_sd['optimizer_state_dict']["param_groups"])
        bias = num_param_groups // 2

        # 尝试多个来源读取 model_ties_embeddings
        model_ties_embeddings = getattr(self, "model_ties_embeddings", None)
        if model_ties_embeddings is None:
            # 尝试从 optimizer 的属性读取（可能需要 unwrap DeepSpeed 包装的 optimizer）
            opt = self.optimizer
            while opt is not None:
                if hasattr(opt, "model_ties_embeddings"):
                    model_ties_embeddings = opt.model_ties_embeddings
                    break
                # DeepSpeed wraps optimizer, try to get the inner optimizer
                opt = getattr(opt, "optimizer", None)
        if model_ties_embeddings is None:
            # 尝试从 model.config 读取 tie_word_embeddings
            if hasattr(self, "module") and hasattr(self.module, "config"):
                model_ties_embeddings = getattr(self.module.config, "tie_word_embeddings", False)
            elif hasattr(self, "model") and hasattr(self.model, "config"):
                model_ties_embeddings = getattr(self.model.config, "tie_word_embeddings", False)
            else:
                model_ties_embeddings = False
        if model_ties_embeddings:
            # weight_tying = True: embedding 和 lm_head 共享权重
            fixed_keys = [0, bias]
            half_layers = [i + bias for i in real_layers if i not in fixed_keys]
        else:
            # weight_tying = False: embedding 和 lm_head 不共享权重
            fixed_keys = [0, bias, bias+1]
            half_layers = [i + bias + 1 for i in real_layers if i not in fixed_keys]

        idx_list = real_layers + half_layers
        idx_set  = set(idx_list)

        state_dict   = full_optim_sd['optimizer_state_dict']["state"]
        param_groups = full_optim_sd['optimizer_state_dict']["param_groups"]
        fp32_params  = full_optim_sd['fp32_flat_groups']

        # 仅重建“壳”，内部张量稍后在 snapshot 时复制
        opt_sd_shrink = {
            "state": {pid: state_dict[pid] for pid in idx_set if pid in state_dict},
            "param_groups": [g for g in param_groups if g["params"] and (g["params"][0] in idx_set)],
        }
        fp32_shrink = [fp32_params[i] for i in idx_list]

        optim_all = dict(full_optim_sd)  # 浅拷贝外壳（不递归）
        optim_all['optimizer_state_dict'] = opt_sd_shrink
        optim_all['fp32_flat_groups']     = fp32_shrink

        zero_sd = {
            'optimizer_state_dict': optim_all,
            'ds_config': self.config,
            'ds_version': torch.__version__,
        }
    else:
        zero_sd = dict(
            optimizer_state_dict=full_optim_sd,
            ds_config=self.config,
            ds_version=torch.__version__,
        )

    # 关键：生成"只复制张量数据"的快照，其他元数据复用（避免深拷贝）
    snapshot_start = time.time()
    frozen = _snapshot_no_deepcopy(zero_sd)
    snapshot_elapsed = time.time() - snapshot_start
    record_timing("snapshot_copy", snapshot_elapsed)

    # 入队异步保存，立刻返回继续训练
    _async_save(self, frozen, zero_checkpoint_name)

    if self.global_rank == 0:
        self._copy_recovery_script(save_path)

    # 记录同步部分的总时间（不含异步磁盘写入）
    sync_total_elapsed = time.time() - ckpt_total_start
    record_timing("checkpoint_sync_total", sync_total_elapsed)

    if self.global_rank == 0:
        print(f"[ckpt-timing] step={tag} | state_dict={state_dict_elapsed:.3f}s | snapshot={snapshot_elapsed:.3f}s | sync_total={sync_total_elapsed:.3f}s")

    return 'zero' if self.zero_optimization() else 'bf16_zero'


def apply_deepspeed_patch():
    """
    在训练脚本最开始调用一次：
        from streamingcheck.integration.ds_patch import apply_deepspeed_patch
        apply_deepspeed_patch()
    """
    import deepspeed
    from deepspeed.runtime.engine import DeepSpeedEngine
    DeepSpeedEngine._save_zero_checkpoint = patched__save_zero_checkpoint
    DeepSpeedEngine._async_flush = _async_flush  # 暴露 flush 方法
    # 可选：也可以 patch save_checkpoint，让 should_save_layers 传递更靠前
    return True


def apply_no_optimizer_resume_patch():
    """
    Monkey-patch HF Trainer's deepspeed_load_checkpoint to skip optim/scheduler
    states on resume. Used by the --no-load-optimizer flag.

    After patching, resume only loads model weight shards from
    `global_step*/zero_pp_rank_*_model_states.pt`. DS engine then calls
    `optimizer._restore_from_bit16_weights()` to init fp32 masters from bf16
    weights — momentum/variance start at zero. Idempotent.
    """
    from transformers.integrations import deepspeed as hf_ds

    if getattr(hf_ds, "_sc_no_opt_patched", False):
        return

    def patched(engine, checkpoint_path, load_module_strict=True):
        import glob
        if not sorted(glob.glob(f"{checkpoint_path}/global_step*")):
            raise ValueError(f"Can't find a valid checkpoint at {checkpoint_path}")
        load_path, _ = engine.load_checkpoint(
            checkpoint_path,
            load_module_strict=load_module_strict,
            load_optimizer_states=False,
            load_lr_scheduler_states=False,
        )
        if load_path is None:
            raise ValueError(f"[deepspeed] failed to resume from {checkpoint_path}")

    hf_ds.deepspeed_load_checkpoint = patched

    # 关键：trainer.py 在 import 时已经把原函数绑定到了本地名字上
    # （from .integrations.deepspeed import deepspeed_load_checkpoint）
    # 必须同时替换 trainer 模块里的那份引用，否则 patch 不生效
    import transformers.trainer as _trainer_mod
    _trainer_mod.deepspeed_load_checkpoint = patched

    hf_ds._sc_no_opt_patched = True
    return True