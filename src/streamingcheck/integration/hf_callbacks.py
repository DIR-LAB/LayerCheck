# # hf_callback.py
# from dataclasses import dataclass, field, asdict
# from transformers.trainer_callback import TrainerState as HFTrainerState
# from transformers.trainer_callback import TrainerCallback
# from transformers.trainer_utils import IntervalStrategy, SaveStrategy

# class LayerSaveFlowCallback(TrainerCallback):
#     def on_step_end(self, args, state, control, **kwargs):
#         # === 你的原逻辑，原样保留 ===
#         if state.global_step == 1 and args.logging_first_step:
#             control.should_log = True
#         if args.logging_strategy == IntervalStrategy.STEPS and state.global_step % state.logging_steps == 0:
#             control.should_log = True

#         if (
#             args.eval_strategy == IntervalStrategy.STEPS
#             and state.global_step % state.eval_steps == 0
#             and args.eval_delay <= state.global_step
#         ):
#             control.should_evaluate = True

#         if (
#             args.save_strategy == SaveStrategy.STEPS
#             and state.save_steps > 0
#             and state.global_step % state.save_steps == 0
#         ) or (
#             args.save_strategy == SaveStrategy.STEPS
#             and state.save_steps > 0
#             and state.global_step <= state.should_save_steps_before
#             and state.global_step % 100 == 0
#         ):
#             control.should_save_layers = []
#             control.should_save = True

#         if state.global_step >= state.max_steps:
#             control.should_training_stop = True
#             if args.save_strategy == SaveStrategy.STEPS:
#                 control.should_save_layers = []
#                 control.should_save = True

#         return control

#     def on_epoch_end(self, args, state, control, **kwargs):
#         if args.logging_strategy == IntervalStrategy.EPOCH:
#             control.should_log = True
#         if args.eval_strategy == IntervalStrategy.EPOCH and args.eval_delay <= state.epoch:
#             control.should_evaluate = True
#         if args.save_strategy == SaveStrategy.EPOCH:
#             control.should_save = True
#         return control

    # def on_save(self, args, state, control, **kwargs):
    #     # 仅做一次同步：把 control.should_save_layers 抄到 DeepSpeedEngine
    #     model = kwargs.get("model", None)
    #     engine = getattr(model, "deepspeed", None) or getattr(model, "model_wrapped", None)
    #     if engine is not None:
    #         setattr(engine, "should_save_layers", getattr(control, "should_save_layers", None))
    #     return control


# # ---------------- LayerSaveController (手动指定保存哪些层) ----------------

# class LayerSaveController(TrainerCallback):
#     """
#     手动把要保存的层列表塞进 control。
#     兼容两种字段：
#       - control.should_save_layers   （你的旧字段）
#       - control._sc_layers_to_save   （我们自用字段）
#     """
#     def __init__(self, layers_to_checkpoint: Optional[List[Any]] = None):
#         self.layers_to_checkpoint = list(layers_to_checkpoint or [])

#     def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
#         control.should_save_layers = self.layers_to_checkpoint
#         control._sc_layers_to_save = self.layers_to_checkpoint
#         control.should_save = True
#         return control

# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, List

from transformers import TrainerCallback, TrainingArguments, TrainerState
from transformers.trainer_callback import ExportableState, TrainerControl
from transformers.trainer_utils import IntervalStrategy
from transformers.trainer_utils import SaveStrategy  # 新版里 SaveStrategy 也来自 trainer_utils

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