# layercheck/integration/ds_patch.py
from __future__ import annotations
import os
import queue
import threading
import time
from collections import defaultdict

import torch
import torch.distributed as dist

# --------- overlap switch ----------
# Off by default. Overlapping the write with training is orthogonal to layer-wise
# selection, so every number in the paper is measured with fully blocking writes and
# LayerCheck is compared against a DeepSpeed baseline that also blocks. Set
# LAYERCHECK_ASYNC_CKPT=1 (or pass async_save=True) to enable the background writer.
_ASYNC_SAVE = os.environ.get("LAYERCHECK_ASYNC_CKPT", "0").lower() in ("1", "true", "yes")

# --------- global timing statistics ----------
_timing_stats = defaultdict(list)
_timing_lock = threading.Lock()

def record_timing(name: str, elapsed: float):
    """Record one timing sample."""
    with _timing_lock:
        _timing_stats[name].append(elapsed)

def get_timing_stats():
    """Return the collected timings."""
    with _timing_lock:
        return dict(_timing_stats)

def print_timing_summary():
    """Print a timing summary."""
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

    # t_ckpt as the paper defines it: everything the trainer waits on. With the overlap
    # path off, trainer_save_checkpoint already contains the disk write.
    blocking = stats.get("trainer_save_checkpoint", [])
    if blocking:
        t_ckpt = sum(blocking) + sum(stats.get("async_flush_blocking", []))
        print("-" * 70)
        print(f"  {'t_ckpt (blocking, reported)':40s}: total={t_ckpt:.3f}s, "
              f"count={len(blocking)}, avg={t_ckpt/len(blocking):.3f}s")
        if not _ASYNC_SAVE:
            print("  overlap disabled (LAYERCHECK_ASYNC_CKPT=0): disk write is included")
    print("=" * 70 + "\n")

# --------- snapshot: copy tensors only, reuse the container shape ----------
def _snapshot_no_deepcopy(obj, _memo=None):
    """
    Build a snapshot for the async save. Tensors and ndarrays are copied for real,
    scalar metadata is reused as is, and containers are rebuilt one level at a time.
    _memo preserves aliasing and stops the same object being copied twice.
    """
    if _memo is None:
        _memo = {}

    oid = id(obj)
    if oid in _memo:
        return _memo[oid]

    # 1) tensors: detach, move to CPU, clone
    if torch.is_tensor(obj):
        out = obj.detach().cpu().clone()
        _memo[oid] = out
        return out

    # 2) numpy arrays
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            out = np.array(obj, copy=True)  # copies the buffer
            _memo[oid] = out
            return out
    except Exception:
        pass

    # 3) immutable scalars: reuse, the training thread cannot mutate them
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj

    # 4) dict: rebuild one level, recurse into the values
    if isinstance(obj, dict):
        new_d = {}
        _memo[oid] = new_d
        for k, v in obj.items():
            # keys are hashable, normally str or int
            new_d[k] = _snapshot_no_deepcopy(v, _memo)
        return new_d

    # 5) list and tuple: rebuild the container
    if isinstance(obj, list):
        new_l = []
        _memo[oid] = new_l
        new_l.extend(_snapshot_no_deepcopy(v, _memo) for v in obj)
        return new_l

    if isinstance(obj, tuple):
        # a tuple is built in one shot, so memo a placeholder first to keep aliases
        placeholder = []
        _memo[oid] = placeholder
        new_t = tuple(_snapshot_no_deepcopy(v, _memo) for v in obj)
        _memo[oid] = new_t
        return new_t

    # 6) set: rarely holds tensors, handled for completeness
    if isinstance(obj, set):
        new_s = set()
        _memo[oid] = new_s
        for v in obj:
            new_s.add(_snapshot_no_deepcopy(v, _memo))
        return new_s

    # 7) anything else, such as a config object: reuse the reference. These are
    #    immutable or untouched by the training step.
    _memo[oid] = obj
    return obj


# --------- bounded async saver ----------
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
                    # time spent waiting in the queue
                    wait_time = time.time() - enqueue_time
                    record_timing("async_queue_wait", wait_time)

                    # the actual disk write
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
        self._async_bg = threading.Thread(target=_loop, daemon=False)  # non-daemon so the write completes on shutdown
        self._async_bg.start()

def _async_save(self, payload, path):
    if not _ASYNC_SAVE:
        # Default. The paper reports fully blocking writes, so the disk write stays on
        # the training thread and shows up in checkpoint_sync_total.
        sync_start = time.time()
        self.checkpoint_engine.save(payload, path)
        record_timing("blocking_disk_write", time.time() - sync_start)
        return
    _ensure_async_saver(self)
    if getattr(self, "_async_closed", False):
        # once closed, fall back to a synchronous save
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
        flush_start = time.time()
        self._async_q.join()
        # Draining at the end of training blocks the trainer, so it belongs in the
        # checkpoint cost even though the writes themselves ran in the background.
        record_timing("async_flush_blocking", time.time() - flush_start)
        if close:
            self._async_closed = True
            self._async_q.put(None)
            self._async_bg.join(timeout=30)  # wait at most 30 s
            if self._async_bg.is_alive():
                print("[async-save][WARN] Background save thread did not finish in time")


# --------- the patched save path ----------
def patched__save_zero_checkpoint(self, save_path, tag):
    ckpt_total_start = time.time()

    zero_checkpoint_name = self._get_zero_ckpt_name(save_path, tag)

    save_layers = getattr(self, "should_save_layers", None)

    if dist.is_initialized() and dist.get_world_size() > 1:
        obj_list = [save_layers]
        dist.broadcast_object_list(obj_list, src=0)
        save_layers = obj_list[0]

    # state_dict() is expensive under ZeRO but unavoidable
    state_dict_start = time.time()
    full_optim_sd = self.optimizer.state_dict()
    state_dict_elapsed = time.time() - state_dict_start
    record_timing("optimizer_state_dict", state_dict_elapsed)

    if save_layers:
        real_layers = list(save_layers)
        num_param_groups = len(full_optim_sd['optimizer_state_dict']["param_groups"])
        bias = num_param_groups // 2

        # model_ties_embeddings can come from several places
        model_ties_embeddings = getattr(self, "model_ties_embeddings", None)
        if model_ties_embeddings is None:
            # from the optimizer, unwrapping the DeepSpeed wrapper if needed
            opt = self.optimizer
            while opt is not None:
                if hasattr(opt, "model_ties_embeddings"):
                    model_ties_embeddings = opt.model_ties_embeddings
                    break
                # DeepSpeed wraps optimizer, try to get the inner optimizer
                opt = getattr(opt, "optimizer", None)
        if model_ties_embeddings is None:
            # from model.config.tie_word_embeddings
            if hasattr(self, "module") and hasattr(self.module, "config"):
                model_ties_embeddings = getattr(self.module.config, "tie_word_embeddings", False)
            elif hasattr(self, "model") and hasattr(self.model, "config"):
                model_ties_embeddings = getattr(self.model.config, "tie_word_embeddings", False)
            else:
                model_ties_embeddings = False
        if model_ties_embeddings:
            # tied: embedding and lm_head share weights
            fixed_keys = [0, bias]
            half_layers = [i + bias for i in real_layers if i not in fixed_keys]
        else:
            # untied: embedding and lm_head are separate
            fixed_keys = [0, bias, bias+1]
            half_layers = [i + bias + 1 for i in real_layers if i not in fixed_keys]

        idx_list = real_layers + half_layers
        idx_set  = set(idx_list)

        state_dict   = full_optim_sd['optimizer_state_dict']["state"]
        param_groups = full_optim_sd['optimizer_state_dict']["param_groups"]
        fp32_params  = full_optim_sd['fp32_flat_groups']

        # rebuild the shell only; tensors are copied by the snapshot below
        opt_sd_shrink = {
            "state": {pid: state_dict[pid] for pid in idx_set if pid in state_dict},
            "param_groups": [g for g in param_groups if g["params"] and (g["params"][0] in idx_set)],
        }
        fp32_shrink = [fp32_params[i] for i in idx_list]

        optim_all = dict(full_optim_sd)  # shallow copy of the outer dict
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

    # Snapshot copies tensor data and reuses everything else.
    snapshot_start = time.time()
    frozen = _snapshot_no_deepcopy(zero_sd)
    snapshot_elapsed = time.time() - snapshot_start
    record_timing("snapshot_copy", snapshot_elapsed)

    # hand off to the writer thread and return to training
    _async_save(self, frozen, zero_checkpoint_name)

    if self.global_rank == 0:
        self._copy_recovery_script(save_path)

    # time the synchronous part only, excluding the background write
    sync_total_elapsed = time.time() - ckpt_total_start
    record_timing("checkpoint_sync_total", sync_total_elapsed)

    if self.global_rank == 0:
        print(f"[ckpt-timing] step={tag} | state_dict={state_dict_elapsed:.3f}s | snapshot={snapshot_elapsed:.3f}s | sync_total={sync_total_elapsed:.3f}s")

    return 'zero' if self.zero_optimization() else 'bf16_zero'


def apply_trainer_timing_patch():
    """
    Time the whole blocking checkpoint path, not just the ZeRO optimizer shard.

    `checkpoint_sync_total` covers `_save_zero_checkpoint` only. HF Trainer's
    `_save_checkpoint` also writes model.safetensors, the DeepSpeed model shards,
    rng_state_*.pth, scheduler.pt and trainer_state.json — several seconds per save
    that no timer used to see. `trainer_save_checkpoint` is the number to report as
    t_ckpt, and it is measured identically for LayerCheck and for the baseline.
    """
    import transformers.trainer as _trainer_mod
    Trainer = _trainer_mod.Trainer

    if getattr(Trainer, "_lc_timed_save", False):
        return False

    original = Trainer._save_checkpoint

    def timed_save_checkpoint(self, *args, **kwargs):
        start = time.time()
        try:
            return original(self, *args, **kwargs)
        finally:
            record_timing("trainer_save_checkpoint", time.time() - start)

    Trainer._save_checkpoint = timed_save_checkpoint
    Trainer._lc_timed_save = True
    return True


def apply_deepspeed_patch(async_save: bool | None = None):
    """
    Call once at the top of the training script.
        from layercheck.integration.ds_patch import apply_deepspeed_patch
        apply_deepspeed_patch()

    async_save=None keeps the LAYERCHECK_ASYNC_CKPT default (off). Pass True only to
    measure the optional overlap path; the paper's numbers are all taken with it off.
    """
    global _ASYNC_SAVE
    if async_save is not None:
        _ASYNC_SAVE = bool(async_save)

    import deepspeed
    from deepspeed.runtime.engine import DeepSpeedEngine
    DeepSpeedEngine._save_zero_checkpoint = patched__save_zero_checkpoint
    DeepSpeedEngine._async_flush = _async_flush  # expose flush

    apply_trainer_timing_patch()

    # Called before dist init, so fall back to the launcher's rank env.
    if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))) == 0:
        mode = "async (overlapped)" if _ASYNC_SAVE else "blocking"
        print(f"[layercheck] checkpoint writes: {mode}")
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

    # trainer.py binds the original function to a local name at import time,
    # （from .integrations.deepspeed import deepspeed_load_checkpoint）
    # so that reference has to be replaced too or the patch has no effect.
    import transformers.trainer as _trainer_mod
    _trainer_mod.deepspeed_load_checkpoint = patched

    hf_ds._sc_no_opt_patched = True
    return True