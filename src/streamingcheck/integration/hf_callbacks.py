# -*- coding: utf-8 -*-
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, List

from transformers import TrainerCallback, TrainingArguments, TrainerState
from transformers.trainer_callback import ExportableState, TrainerControl
from transformers.trainer_utils import IntervalStrategy
from transformers.trainer_utils import SaveStrategy  # 新版里 SaveStrategy 也来自 trainer_utils

import torch.distributed as dist


class StepTimerCallback(TrainerCallback):
    """
    记录每个 training step 的时间，用于分析 checkpoint 和 training 的 overlap。
    """

    def __init__(self, print_every: int = 10):
        """
        Args:
            print_every: 每隔多少步打印一次详细时间
        """
        self.print_every = print_every
        self._step_start_time = None
        self._step_times = []
        self._ckpt_steps = []  # 记录有 checkpoint 的步

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start_time = time.time()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._step_start_time is not None:
            elapsed = time.time() - self._step_start_time
            self._step_times.append((state.global_step, elapsed, control.should_save))

            if control.should_save:
                self._ckpt_steps.append(state.global_step)

            # 只在 rank 0 打印
            is_main = not dist.is_initialized() or dist.get_rank() == 0

            if is_main and state.global_step % self.print_every == 0:
                # 计算最近 print_every 步的统计
                recent = self._step_times[-self.print_every:]
                avg_time = sum(t[1] for t in recent) / len(recent)
                ckpt_in_recent = sum(1 for t in recent if t[2])

                print(f"[step-timer] step={state.global_step} | this_step={elapsed:.3f}s | "
                      f"avg_last_{self.print_every}={avg_time:.3f}s | ckpt_count={ckpt_in_recent}")

        return control

    def on_train_end(self, args, state, control, **kwargs):
        is_main = not dist.is_initialized() or dist.get_rank() == 0
        if not is_main or not self._step_times:
            return control

        # 汇总统计
        all_times = [t[1] for t in self._step_times]
        ckpt_times = [t[1] for t in self._step_times if t[2]]
        non_ckpt_times = [t[1] for t in self._step_times if not t[2]]

        print("\n" + "=" * 70)
        print("Step Timing Summary")
        print("=" * 70)
        print(f"  Total steps:           {len(all_times)}")
        print(f"  Checkpoint steps:      {len(ckpt_times)}")
        print(f"  Non-checkpoint steps:  {len(non_ckpt_times)}")
        print("-" * 70)

        if all_times:
            print(f"  All steps avg:         {sum(all_times)/len(all_times):.3f}s")
        if ckpt_times:
            print(f"  Checkpoint steps avg:  {sum(ckpt_times)/len(ckpt_times):.3f}s")
        if non_ckpt_times:
            print(f"  Non-ckpt steps avg:    {sum(non_ckpt_times)/len(non_ckpt_times):.3f}s")

        if ckpt_times and non_ckpt_times:
            overhead = sum(ckpt_times)/len(ckpt_times) - sum(non_ckpt_times)/len(non_ckpt_times)
            print("-" * 70)
            print(f"  Checkpoint overhead:   {overhead:.3f}s per checkpoint step")
            print(f"  (This is the sync part that blocks training)")

        print("=" * 70 + "\n")

        # 打印 ds_patch 的计时统计
        try:
            from streamingcheck.integration.ds_patch import print_timing_summary
            print_timing_summary()
        except ImportError:
            pass

        return control

@dataclass
class StreamingCheckpointConfig(ExportableState):
    """
    用于持久化你的自定义配置到 trainer_state.json 的 stateful_callbacks 区域。
    """
    should_save_steps_before: int = 200
    early_interval: int = 100  # 你代码里的“每100步一次”的节奏

    # ---- ExportableState 接口 ----
    def state(self) -> Dict[str, Any]:
        return {
            "args": {
                "should_save_steps_before": int(self.should_save_steps_before),
                "early_interval": int(self.early_interval),
            },
            "attributes": {},
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "StreamingCheckpointConfig":
        args = state.get("args", {})
        return cls(
            should_save_steps_before=int(args.get("should_save_steps_before", 200)),
            early_interval=int(args.get("early_interval", 100)),
        )


class StreamingCheckpointFlowCallback(TrainerCallback, ExportableState):
    """
    不改库源码，复刻你对 DefaultFlowCallback.on_step_end 的保存触发逻辑。
    - 正常 save_steps 触发
    - 前 should_save_steps_before 步内，每 early_interval 步也触发
    - 每次触发时写入 control.should_save_layers（默认清空，由其他回调填充也可）
    """

    def __init__(self, should_save_steps_before: int = 200, early_interval: int = 100):
        self.cfg = StreamingCheckpointConfig(
            should_save_steps_before=should_save_steps_before,
            early_interval=early_interval,
        )

    # ---- ExportableState 接口（把配置持久化到 stateful_callbacks）----
    def state(self) -> Dict[str, Any]:
        return self.cfg.state()

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "StreamingCheckpointFlowCallback":
        cfg = StreamingCheckpointConfig.from_state(state)
        return cls(
            should_save_steps_before=cfg.should_save_steps_before,
            early_interval=cfg.early_interval,
        )

    # ---- 训练时逻辑 ----
    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        # ============== Log ==============
        if state.global_step == 1 and getattr(args, "logging_first_step", False):
            control.should_log = True
        if args.logging_strategy == IntervalStrategy.STEPS and state.global_step % state.logging_steps == 0:
            control.should_log = True

        # ============== Evaluate ==============
        if (
            args.eval_strategy == IntervalStrategy.STEPS
            and state.global_step % state.eval_steps == 0
            and args.eval_delay <= state.global_step
        ):
            control.should_evaluate = True

        # ============== Save ==============
        normal_step_save = (
            args.save_strategy == SaveStrategy.STEPS
            and state.save_steps > 0
            and state.global_step % state.save_steps == 0
        )
        early_phase_save = (
            args.save_strategy == SaveStrategy.STEPS
            and state.save_steps > 0
            and state.global_step <= int(self.cfg.should_save_steps_before)
            and state.global_step % int(self.cfg.early_interval) == 0
        )
        if normal_step_save or early_phase_save:
            setattr(control, "should_save_layers", [])  # 动态属性即可
            control.should_save = True

        # ============== End training（结束时再保存一次） ==============
        if state.global_step >= state.max_steps:
            control.should_training_stop = True
            if args.save_strategy == SaveStrategy.STEPS:
                setattr(control, "should_save_layers", [])
                control.should_save = True

        return control