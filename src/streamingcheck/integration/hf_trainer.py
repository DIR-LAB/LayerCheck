# streamingcheck/integration/hf_trainer.py
from __future__ import annotations
from typing import Optional, List
from dataclasses import asdict
# from streamingcheck.integration.hf_callbacks import MyTrainerState
import os, json, time, contextlib, logging
import warnings
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn import DataParallel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.utils.data.distributed import DistributedSampler
from packaging import version
from transformers import Trainer
from transformers.trainer import is_sagemaker_mp_enabled, remove_dummy_checkpoint
from contextlib import contextmanager
from transformers.utils import is_torch_xla_available, SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from transformers.trainer import _is_peft_model
from accelerate.utils import DeepSpeedSchedulerWrapper
from transformers.trainer_pt_utils import (
    DistributedTensorGatherer,
    EvalLoopContainer,
    IterableDatasetShard,
    LabelSmoother,
    LayerWiseDummyOptimizer,
    LengthGroupedSampler,
    SequentialDistributedSampler,
    distributed_broadcast_scalars,
    distributed_concat,
    find_batch_size,
    get_model_param_count,
    get_module_class_from_name,
    get_parameter_names,
    nested_concat,
    nested_detach,
    nested_numpify,
    nested_xla_mesh_reduce,
    reissue_pt_warnings,
    remove_dummy_checkpoint,
    set_rng_state_for_device,
)

logger = logging.getLogger(__name__)

# Name of the files used for checkpointing
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCALER_NAME = "scaler.pt"
OPTIMIZER_NAME_BIN = "optimizer.bin"
SCHEDULER_NAME = "scheduler.pt"
FSDP_MODEL_NAME = "pytorch_model_fsdp"

from dataclasses import dataclass, asdict, field
from transformers.trainer_callback import TrainerState as HFTrainerState

@dataclass
class MyTrainerState(HFTrainerState):
    should_save_layers: list[int] = field(default_factory=list)
    should_save_steps_before: int = 10


class StreamingTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        base = asdict(self.state)            # 取原 HF TrainerState 字段
        self.state = MyTrainerState(**base)  # 替换为你自己的 state

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        Will save the model, so you can reload it using `from_pretrained()`.
        Will only save from the main process.
        """
        @contextmanager
        def _gather_param(param):
            # 模块级 deepspeed (与你给的保持一致)
            with deepspeed.zero.GatheredParameters([param]):
                if dist.get_rank() == 0:
                    yield param.detach().cpu()
                else:
                    yield None

        if output_dir is None:
            output_dir = self.args.output_dir

        if is_torch_xla_available():
            self._save_tpu(output_dir)

        elif is_sagemaker_mp_enabled():
            os.makedirs(output_dir, exist_ok=True)
            state_dict = self.model_wrapped.state_dict()
            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
            from transformers.integrations import IS_SAGEMAKER_MP_POST_1_10
            if IS_SAGEMAKER_MP_POST_1_10:
                Path(os.path.join(output_dir, "user_content.pt")).touch()

        elif self.is_fsdp_enabled:
            if ("FULL_STATE_DICT" in str(self.accelerator.state.fsdp_plugin.state_dict_type)) and (
                version.parse(accelerate_version) > version.parse("0.24.1")
            ):
                state_dict = self.accelerator.get_state_dict(self.model)
                if self.args.should_save:
                    self._save(output_dir, state_dict=state_dict)

        elif self.is_deepspeed_enabled:
            try:
                save_layers = getattr(self.control, "should_save_layers", None)
                print(f"save_layers: {save_layers}, step: {self.state.global_step}")
                engine = self.deepspeed  # DeepSpeedEngine
                # setattr(engine, "should_save_layers", save_layers)

                if save_layers:
                    full_sd = self.accelerator.get_state_dict(engine)
                    if full_sd:
                        # 固定键（LLaMA 权重名）
                        fixed_keys = [
                            "model.norm.weight",          # final norm
                            "lm_head.weight",             # lm_head
                            "model.embed_tokens.weight",  # embed
                        ]

                        n_layers = getattr(getattr(self.model, "config", None), "num_hidden_layers", None)
                        if n_layers is None:
                            # 若拿不到就走和你原版一致的行为（不抛错，直接仅按 save_layers 过滤层模块）
                            pass

                        # 统一把传进来的层号转成字符串做前缀匹配
                        idx_list = [str(i-1) for i in save_layers]

                        real_keys = []
                        if "-1" in idx_list:
                            real_keys.append(fixed_keys[0])  # norm
                        if n_layers is not None and str(n_layers) in idx_list:
                            real_keys.append(fixed_keys[1])  # lm_head
                        if n_layers is not None and str(n_layers + 1) in idx_list:
                            real_keys.append(fixed_keys[2])  # embed

                        # 组子 state_dict（层前缀 + 固定键）
                        sub_sd = {
                            k: v
                            for k, v in full_sd.items()
                            if (k in real_keys) or any(k.startswith(f"model.layers.{i}.") for i in idx_list)
                        }

                        # 保存子集
                        self._save(output_dir, state_dict=sub_sd)

                else:
                    # 全量保存（DeepSpeed gather 全量 fp32 权重）
                    state_dict = self.accelerator.get_state_dict(engine)
                    if self.args.should_save:
                        self._save(output_dir, state_dict=state_dict)

            except ValueError:
                # 保持你给的异常分支
                self.args.logging_strategy = self.args.logging_strategy  # no-op 防静态检查
                self.args.save_strategy = self.args.save_strategy        # no-op
                self.args.evaluation_strategy = self.args.evaluation_strategy  # no-op

                if self.args.should_save:
                    self._save(output_dir, state_dict={})
                remove_dummy_checkpoint(self.args.should_save, output_dir, [WEIGHTS_NAME, SAFE_WEIGHTS_NAME])
                self.model_wrapped.save_checkpoint(output_dir)

        elif self.args.should_save:
            self._save(output_dir)

        # Push to Hub 与原版一致
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save", revision=self.args.hub_revision)

    def _save_optimizer_and_scheduler(self, output_dir):
        if is_torch_xla_available():
            xm.rendezvous("saving_optimizer_states")
            if self.is_fsdp_xla_v1_enabled:
                optm = {
                    "optimizer": self.optimizer.state_dict(),
                    "shard_metadata": self.model.get_shard_metadata(),
                }
                xm.save(
                    optm,
                    os.path.join(
                        output_dir, f"rank{self.args.process_index}-of-{self.args.world_size}-{OPTIMIZER_NAME}"
                    ),
                    master_only=False,
                )
            else:
                xm.save(self.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))
            with warnings.catch_warnings(record=True) as caught_warnings:
                xm.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))
                reissue_pt_warnings(caught_warnings)

        elif is_sagemaker_mp_enabled():
            opt_state_dict = self.optimizer.local_state_dict(gather_if_shard=False)
            smp.barrier()
            if smp.rdp_rank() == 0 or smp.state.cfg.shard_optimizer_state:
                smp.save(
                    opt_state_dict,
                    os.path.join(output_dir, OPTIMIZER_NAME),
                    partial=True,
                    v3=smp.state.cfg.shard_optimizer_state,
                )

        elif self.is_deepspeed_enabled:
            import inspect

            # 用每个 rank 各自的决定，不做分发
            save_layers = list(getattr(self.control, "should_save_layers", []))
            setattr(self.model_wrapped, "should_save_layers", save_layers)

            tag = f"global_step{self.state.global_step}"
            self.deepspeed.global_steps = self.state.global_step

            accept_exclude_frozen_parameters = "exclude_frozen_parameters" in set(
                inspect.signature(self.model_wrapped.save_checkpoint).parameters.keys()
            )
            if accept_exclude_frozen_parameters and _is_peft_model(self.model):
                self.model_wrapped.save_checkpoint(output_dir, exclude_frozen_parameters=True, tag=tag)
            else:
                self.model_wrapped.save_checkpoint(output_dir, tag=tag)

            # 可选：清空，避免下次误用
            # setattr(self.model_wrapped, "should_save_layers", [])

        elif self.is_fsdp_enabled:
            save_fsdp_model(
                self.accelerator.state.fsdp_plugin, self.accelerator, self.model, output_dir, **_get_fsdp_ckpt_kwargs()
            )
            save_fsdp_optimizer(
                self.accelerator.state.fsdp_plugin, self.accelerator, self.optimizer, self.model, output_dir
            )

        elif self.args.should_save:
            torch.save(self.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))

        # 保存 scheduler
        is_deepspeed_custom_scheduler = self.is_deepspeed_enabled and not isinstance(
            self.lr_scheduler, DeepSpeedSchedulerWrapper
        )
        if (
            self.args.should_save
            and (not self.is_deepspeed_enabled or is_deepspeed_custom_scheduler)
            and not is_torch_xla_available()
        ):
            with warnings.catch_warnings(record=True) as caught_warnings:
                torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))
            reissue_pt_warnings(caught_warnings)