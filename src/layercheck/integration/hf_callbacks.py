# -*- coding: utf-8 -*-
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Any, Dict

from transformers import TrainerCallback, TrainingArguments, TrainerState
from transformers.trainer_callback import ExportableState, TrainerControl
from transformers.trainer_utils import IntervalStrategy
from transformers.trainer_utils import SaveStrategy

import torch.distributed as dist


class StepTimerCallback(TrainerCallback):
    """
Time every training step, to see how far checkpointing overlaps training.
    """

    def __init__(self, print_every: int = 10):
        """
        Args:
            print_every: how often to print a detailed breakdown
        """
        self.print_every = print_every
        self._step_start_time = None
        self._step_times = []
        self._ckpt_steps = []   # steps that wrote a checkpoint

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start_time = time.time()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._step_start_time is not None:
            elapsed = time.time() - self._step_start_time
            self._step_times.append((state.global_step, elapsed, control.should_save))

            if control.should_save:
                self._ckpt_steps.append(state.global_step)

            # rank 0 prints
            is_main = not dist.is_initialized() or dist.get_rank() == 0

            if is_main and state.global_step % self.print_every == 0:
                # stats over the last print_every steps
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

        # final summary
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

        # Trainer runs _maybe_log_save_evaluate *after* on_step_end, so the window timed
        # here closes before the checkpoint is written. These step times are net training
        # only; the checkpoint cost is in ds_patch's trainer_save_checkpoint.
        print("-" * 70)
        print(f"  Sum of step times:     {sum(all_times):.3f}s  (net training, excludes saves)")
        print(f"  (checkpoint cost is reported separately below, not in these step times)")

        print("=" * 70 + "\n")

        # timings collected by ds_patch
        try:
            from layercheck.integration.ds_patch import print_timing_summary
            print_timing_summary()
        except ImportError:
            pass

        return control

@dataclass
class LayerCheckpointConfig(ExportableState):
    """
Persist the callback configuration into trainer_state.json.
    """
    should_save_steps_before: int = 200
    early_interval: int = 100   # save cadence during the early phase

    # ---- ExportableState ----
    def state(self) -> Dict[str, Any]:
        return {
            "args": {
                "should_save_steps_before": int(self.should_save_steps_before),
                "early_interval": int(self.early_interval),
            },
            "attributes": {},
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "LayerCheckpointConfig":
        args = state.get("args", {})
        return cls(
            should_save_steps_before=int(args.get("should_save_steps_before", 200)),
            early_interval=int(args.get("early_interval", 100)),
        )


class LayerCheckpointFlowCallback(TrainerCallback, ExportableState):
    """
    Reimplements DefaultFlowCallback.on_step_end's save trigger without patching
    transformers.
    - fires on the normal save_steps cadence
    - also fires every early_interval steps while below should_save_steps_before
    - clears control.should_save_layers on each trigger, for MyLayerFlagCB to fill
    """

    def __init__(self, should_save_steps_before: int = 200, early_interval: int = 100):
        self.cfg = LayerCheckpointConfig(
            should_save_steps_before=should_save_steps_before,
            early_interval=early_interval,
        )

    # ---- ExportableState, persisted into stateful_callbacks ----
    def state(self) -> Dict[str, Any]:
        return self.cfg.state()

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "LayerCheckpointFlowCallback":
        cfg = LayerCheckpointConfig.from_state(state)
        return cls(
            should_save_steps_before=cfg.should_save_steps_before,
            early_interval=cfg.early_interval,
        )

    # ---- training-time logic ----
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
            setattr(control, "should_save_layers", [])
            control.should_save = True

        # ============== save once more at the end of training ==============
        if state.global_step >= state.max_steps:
            control.should_training_stop = True
            if args.save_strategy == SaveStrategy.STEPS:
                setattr(control, "should_save_layers", [])
                control.should_save = True

        return control