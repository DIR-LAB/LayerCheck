# streamingcheck/integration/hf_trainer.py
from __future__ import annotations
import inspect
import logging
import os
import subprocess
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, List

import torch
import torch.distributed as dist
from packaging import version
from transformers import Trainer
from transformers.trainer import is_sagemaker_mp_enabled, remove_dummy_checkpoint, _is_peft_model
from transformers.trainer_callback import TrainerState as HFTrainerState
from transformers.trainer_pt_utils import reissue_pt_warnings
from transformers.utils import is_torch_xla_available, SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from accelerate.utils import DeepSpeedSchedulerWrapper

logger = logging.getLogger(__name__)

# Name of the files used for checkpointing
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCALER_NAME = "scaler.pt"
OPTIMIZER_NAME_BIN = "optimizer.bin"
SCHEDULER_NAME = "scheduler.pt"
FSDP_MODEL_NAME = "pytorch_model_fsdp"

def _same_filesystem(path_a: str, path_b: str) -> bool:
    try:
        return os.stat(path_a).st_dev == os.stat(Path(path_b).parent).st_dev
    except FileNotFoundError:
        # if the parent directory is not created, use the parent of the parent
        parent = Path(path_b).parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        return os.stat(path_a).st_dev == os.stat(parent).st_dev

def _atomic_dir_copy_or_move(src: str, dst: str):
    os.makedirs(dst, exist_ok=True)  # 确保目标目录存在

    # 同盘：用 cp -a --reflink=auto（支持覆盖）
    if _same_filesystem(src, dst):
        subprocess.run(
            ["cp", "-a", "--reflink=auto", f"{src}/.", dst],
            check=True
        )
    else:
        # 跨盘：用 rsync，但不加 --delete，避免删已有文件
        subprocess.run(
            ["rsync", "-a", f"{src}/", dst],
            check=True
        )

def _background_ship_and_cleanup(src: str, dst: str, cleanup_src: bool = True):
    """
    把 src/ 的“内容”同步到 dst/（不套 src 目录，不删除 dst 里的其它文件）。
    使用 rsync --remove-source-files 实现“传一个删一个”，最后清理 src 中的空目录。
    """
    # 基本健壮性校验：避免把目录同步到自己或其子目录中
    src_real = os.path.realpath(src)
    dst_real = os.path.realpath(dst)
    if src_real == dst_real or dst_real.startswith(src_real.rstrip(os.sep) + os.sep):
        print(f"[ship][ERROR] invalid src/dst: src='{src_real}' dst='{dst_real}'")
        return

    os.makedirs(dst, exist_ok=True)

    try:
        # -a: 保留权限/时间戳/符号链接等；--remove-source-files: 每个文件成功后删除源文件
        # 注意：不使用 --delete，保持“不会删 dst 里其它文件”的语义
        subprocess.run(
            [
                "rsync", "-a",
                "--remove-source-files",
                # 可选：网络/慢盘环境下更稳妥的临时文件策略
                # "--partial", "--partial-dir=.rsync-partial",
                src.rstrip("/") + "/",
                dst.rstrip("/") + "/",
            ],
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"[ship][ERROR] rsync exit code {e.returncode}: {e}")
        return
    except Exception as e:
        print(f"[ship][ERROR] {e}")
        return

    if cleanup_src:
        # 把 src 里已经变成空的目录删掉；不会影响 dst
        try:
            # 自底向上删除空目录
            for root, dirs, files in os.walk(src, topdown=False):
                # 若该层没有文件且所有子目录都为空（已被删），就删掉该目录
                if not files and not os.listdir(root):
                    try:
                        os.rmdir(root)
                    except OSError:
                        # 目录非空或权限问题，忽略
                        pass
            # 若整个 src 已被清空，则移除顶层空目录（可选）
            if os.path.isdir(src) and not os.listdir(src):
                try:
                    os.rmdir(src)
                except OSError:
                    pass
        except Exception as e:
            print(f"[ship][CLEANUP][WARN] {e}")


@dataclass
class MyTrainerState(HFTrainerState):
    should_save_layers: list[int] = field(default_factory=list)
    should_save_steps_before: int = 10


class StreamingTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        # 【重要】在调用 super().__init__ 之前，保存用户传入的优化器
        # 因为 DeepSpeed 初始化时会把 self.optimizer 设为 None
        optimizers = kwargs.get('optimizers', (None, None))
        self._user_optimizer = optimizers[0] if optimizers else None
        
        super().__init__(*args, **kwargs)
        base = asdict(self.state)            # get the original HF TrainerState fields
        self.state = MyTrainerState(**base)  # replace with your own state

    def create_optimizer(self):
        """
        重写 create_optimizer 以支持用户自定义优化器（如 AdamX）与 DeepSpeed 配合使用。
        DeepSpeed 初始化时会把 self.optimizer 设为 None，然后调用此方法。
        我们需要返回用户传入的优化器，而不是创建新的默认优化器。
        """
        # 如果用户传入了优化器，使用它
        if self._user_optimizer is not None:
            self.optimizer = self._user_optimizer
            # 打印确认信息
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"[StreamingTrainer] Using user-provided optimizer: {type(self.optimizer).__name__}")
            return self.optimizer
        
        # 否则使用默认行为
        return super().create_optimizer()

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        Will save the model, so you can reload it using `from_pretrained()`.
        Will only save from the main process.
        """
        start_time = time.time()
        @contextmanager
        def _gather_param(param):
            # module level deepspeed (keep the original behavior)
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
                engine = self.deepspeed  # DeepSpeedEngine
                # setattr(engine, "should_save_layers", save_layers)

                if save_layers:
                    full_sd = self.accelerator.get_state_dict(engine)
                    if full_sd:
                        # fixed keys (LLaMA weight names)
                        fixed_keys = [
                            "model.norm.weight",          # final norm
                            "lm_head.weight",             # lm_head
                            "model.embed_tokens.weight",  # embed
                        ]

                        n_layers = getattr(getattr(self.model, "config", None), "num_hidden_layers", None)
                        if n_layers is None:
                            # if not get, go with the original behavior (no error, just filter layers by save_layers)
                            pass

                        # 获取 weight_tie 配置
                        weight_tie = getattr(getattr(self.model, "config", None), "tie_word_embeddings", False)

                        # unify the layer numbers passed in to string for prefix matching
                        idx_list = [str(i-1) for i in save_layers]

                        real_keys = []
                        if "-1" in idx_list:
                            real_keys.append(fixed_keys[0])  # norm

                        if not weight_tie:
                            # 没有 weight_tie: 索引 n+1 → lm_head, 索引 n+2 → embed
                            if n_layers is not None and str(n_layers) in idx_list:
                                real_keys.append(fixed_keys[1])  # lm_head
                            if n_layers is not None and str(n_layers + 1) in idx_list:
                                real_keys.append(fixed_keys[2])  # embed
                        else:
                            # 有 weight_tie: 索引 n+1 → embed（lm_head 和 embed 共享）
                            if n_layers is not None and str(n_layers) in idx_list:
                                real_keys.append(fixed_keys[2])  # embed

                        # if n_layers is not None and str(n_layers) in idx_list:
                        #     real_keys.append(fixed_keys[2])  # embed

                        # group sub state_dict (layer prefix + fixed keys)
                        sub_sd = {
                            k: v
                            for k, v in full_sd.items()
                            if (k in real_keys) or any(k.startswith(f"model.layers.{i}.") for i in idx_list)
                        }

                        # save sub set
                        self._save(output_dir, state_dict=sub_sd)

                        # 显式清理，避免 CUDA 内存泄漏和 C++ 析构异常
                        del sub_sd, full_sd
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                else:
                    # save full (DeepSpeed gather full fp32 weights)
                    # 注意：这里需要确保不会因为内存问题崩溃
                    try:
                        state_dict = self.accelerator.get_state_dict(engine)
                        if self.args.should_save:
                            self._save(output_dir, state_dict=state_dict)
                        # 显式清理
                        del state_dict
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception as e:
                        # 如果 get_state_dict 失败（例如内存不足），回退到 DeepSpeed checkpoint
                        print(f"[WARN] Failed to save full model via get_state_dict: {e}")
                        print(f"[INFO] Falling back to DeepSpeed checkpoint format")
                        if self.args.should_save:
                            self._save(output_dir, state_dict={})
                        remove_dummy_checkpoint(self.args.should_save, output_dir, [WEIGHTS_NAME, SAFE_WEIGHTS_NAME])
                        self.model_wrapped.save_checkpoint(output_dir)

            except ValueError:
                # keep the original exception branch
                self.args.logging_strategy = self.args.logging_strategy  # no-op for static check
                self.args.save_strategy = self.args.save_strategy        # no-op
                self.args.evaluation_strategy = self.args.evaluation_strategy  # no-op

                if self.args.should_save:
                    self._save(output_dir, state_dict={})
                remove_dummy_checkpoint(self.args.should_save, output_dir, [WEIGHTS_NAME, SAFE_WEIGHTS_NAME])
                self.model_wrapped.save_checkpoint(output_dir)

        elif self.args.should_save:
            self._save(output_dir)

        # Push to Hub with the original behavior
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save", revision=self.args.hub_revision)

        # 确保所有进程都完成保存（避免进程间不同步）
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        end_time = time.time()
        print(f"save_model time: {end_time - start_time} seconds")

    def _save_optimizer_and_scheduler(self, output_dir):
        start_time = time.time()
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
            # use each rank's decision, no distribution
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

        elif self.is_fsdp_enabled:
            save_fsdp_model(
                self.accelerator.state.fsdp_plugin, self.accelerator, self.model, output_dir, **_get_fsdp_ckpt_kwargs()
            )
            save_fsdp_optimizer(
                self.accelerator.state.fsdp_plugin, self.accelerator, self.optimizer, self.model, output_dir
            )

        elif self.args.should_save:
            torch.save(self.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))

        # save scheduler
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

        # 确保所有进程都完成保存
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        # Flush 异步保存队列（如果使用了 patched DeepSpeed）
        if self.is_deepspeed_enabled and hasattr(self.model_wrapped, "_async_flush"):
            self.model_wrapped._async_flush(close=False)

        end_time = time.time()
        print(f"save_optimizer_and_scheduler time: {end_time - start_time} seconds")