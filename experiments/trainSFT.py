import time as _time
_PROGRAM_START = _time.time()

from layercheck.integration.ds_patch import apply_deepspeed_patch
apply_deepspeed_patch()


import os
import sys
from dataclasses import dataclass, field
from typing import Optional
import re
from transformers import HfArgumentParser, TrainingArguments, set_seed, DataCollatorForLanguageModeling, TrainerCallback
import torch

# ---- CUDA determinism: must be set before any CUDA op ----
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from torch.optim import AdamW
from torch import nn  # Also needed for nn.Module type hint
from collections import defaultdict
import deepspeed
from utilsSFT import create_and_prepare_model, create_wikitext_datasets, create_OpenThoughts_datasets, create_medqa_datasets
import torch.distributed as dist
from layercheck.integration.hf_trainer import LayerTrainer as Trainer
from layercheck.integration.hf_callbacks import LayerCheckpointFlowCallback, StepTimerCallback
from layercheck.integration.optim.adamx import AdamX
from layercheck.integration.experiment_config import create_experiment_config
from accelerate import Accelerator
import inspect
import warnings

# initialised in main() from the parsed arguments
cb = None

def unwrap_optimizer(opt):
    while hasattr(opt, "optimizer"):
        opt = opt.optimizer
    return opt


class MyLayerFlagCB(TrainerCallback):
    def __init__(self, should_save_steps_before: int = 200):
        self.should_save_steps_before = should_save_steps_before

    def on_step_end(self, args, state, control, **kwargs):
        # 1. during the early phase, let the full model be saved
        if state.global_step <= self.should_save_steps_before:
            return control

        # 2. on the normal save_steps cadence, save the full model
        if state.global_step % state.save_steps == 0:
            return control

        # 3. save the full model at the end, so the run does not finish on a
        #    partial checkpoint
        if state.global_step >= state.max_steps - 1:
            return control

        adamw = unwrap_optimizer(kwargs["optimizer"])
        local_layers = getattr(adamw, "layers_to_checkpoint", [])
        local_flag   = bool(local_layers)

        if dist.is_initialized():
            flag = torch.tensor([int(local_flag)], device=args.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            global_should = bool(flag.item())
        else:
            global_should = local_flag

        if not global_should:
            return control

        if dist.is_initialized():
            world_size = dist.get_world_size()
            gathered = [None] * world_size
            dist.all_gather_object(gathered, local_layers)
            layers_to_save = next((lst for lst in gathered if lst), [])
        else:
            layers_to_save = local_layers
        control.should_save_layers = layers_to_save
        control.should_save = True
        return control


# Define and parse arguments.
@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """

    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    chat_template_format: Optional[str] = field(
        default="none",
        metadata={
            "help": "chatml|zephyr|none. Pass `none` if the dataset is already formatted with the chat template."
        },
    )
    lora_alpha: Optional[int] = field(default=16)
    lora_dropout: Optional[float] = field(default=0.1)
    lora_r: Optional[int] = field(default=64)
    lora_target_modules: Optional[str] = field(
        default="q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj",
        metadata={"help": "comma separated list of target modules to apply LoRA layers to"},
    )
    use_nested_quant: Optional[bool] = field(
        default=False,
        metadata={"help": "Activate nested quantization for 4bit base models"},
    )
    bnb_4bit_compute_dtype: Optional[str] = field(
        default="float16",
        metadata={"help": "Compute dtype for 4bit base models"},
    )
    bnb_4bit_quant_storage_dtype: Optional[str] = field(
        default="uint8",
        metadata={"help": "Quantization storage dtype for 4bit base models"},
    )
    bnb_4bit_quant_type: Optional[str] = field(
        default="nf4",
        metadata={"help": "Quantization type fp4 or nf4"},
    )
    use_flash_attn: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables Flash attention for training."},
    )
    use_peft_lora: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables PEFT LoRA for training."},
    )
    use_8bit_quantization: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables loading model in 8bit."},
    )
    use_4bit_quantization: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables loading model in 4bit."},
    )
    use_reentrant: Optional[bool] = field(
        default=False,
        metadata={"help": "Gradient Checkpointing param. Refer the related docs"},
    )
    use_unsloth: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables UnSloth for training."},
    )

    # ==================== Experiment Configuration ====================
    # Experiment layout: directory structure and log paths.
    experiments_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root for all experiments. Set it to use the managed layout; leave empty to use output_dir"},
    )
    # With experiments_root set, output_dir becomes {experiments_root}/{run_name}/checkpoints.

    # ==================== Optimizer Configuration ====================
    optimizer_type: Optional[str] = field(
        default="adamx",
        metadata={"help": "Optimizer type: adamx or adamw"},
    )
    layer_num: Optional[int] = field(
        default=28,
        metadata={"help": "Number of transformer layers"},
    )
    checkpoint_threshold: Optional[float] = field(
        default=1000.0,
        metadata={"help": "Drift threshold. A layer is saved once its accumulated update crosses lr times this"},
    )
    embed_lm_head_checkpoint_threshold: Optional[float] = field(
        default=None,
        metadata={"help": "Drift threshold for embed and lm_head"},
    )
    model_ties_embeddings: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether input embeddings and the output head share weights. None reads model.config.tie_word_embeddings"},
    )
    max_steps_without_checkpoint: Optional[int] = field(
        default=250,
        metadata={"help": "Forced checkpoint interval: max steps a layer may go unsaved"},
    )
    no_load_optimizer: Optional[bool] = field(
        default=False,
        metadata={"help": "On resume, skip optimizer and scheduler states. DeepSpeed rebuilds "
                          "the optimizer from bf16 weights with momentum and variance at 0"},
    )

    # ==================== Logging Configuration ====================
    # Derived from experiments_root when it is set.
    update_log_path: Optional[str] = field(
        default=None,
        metadata={"help": "Per-layer update-magnitude log. Leave empty to derive it"},
    )
    mean_weight_log_path: Optional[str] = field(
        default=None,
        metadata={"help": "Per-layer mean-weight log. Leave empty to derive it"},
    )
    thr_log_path: Optional[str] = field(
        default=None,
        metadata={"help": "Threshold log. Leave empty to derive it"},
    )
    flag_log_path: Optional[str] = field(
        default=None,
        metadata={"help": "Checkpoint-flag log. Leave empty to derive it"},
    )
    only_rank0: Optional[bool] = field(
        default=True,
        metadata={"help": "Only rank 0 writes logs"},
    )

    # ==================== Layer Checkpoint Configuration ====================
    should_save_steps_before: Optional[int] = field(
        default=200,
        metadata={"help": "Save more often during the first N steps"},
    )
    early_interval: Optional[int] = field(
        default=100,
        metadata={"help": "Save cadence while below should_save_steps_before"},
    )

    # ==================== Deprecated, kept for older commands ====================
    threshold: Optional[float] = field(
        default=None,
        metadata={"help": "Deprecated, use checkpoint_threshold"},
    )
    weight_tie: Optional[bool] = field(
        default=None,
        metadata={"help": "Deprecated, use model_ties_embeddings"},
    )



@dataclass
class DataTrainingArguments:
    dataset_name: Optional[str] = field(
        default="timdettmers/openassistant-guanaco",
        metadata={"help": "The preference dataset to use."},
    )
    dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to local dataset. Will be used instead of dataset_name if provided. "
                          "run.sh always supplies this (resolved from configs/datasets.yaml + "
                          "$LAYERCHECK_DATA_ROOT); only relevant when invoking trainSFT.py directly."},
    )
    dataset_key: Optional[str] = field(
        default=None,
        metadata={"help": "Which dataset builder to use: openthoughts, wikitext or medqa"},
    )
    tokenized_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pre-tokenized dataset. If provided, will load from this path instead of tokenizing again."},
    )
    packing: Optional[bool] = field(
        default=False,
        metadata={"help": "Use packing dataset creating."},
    )
    dataset_text_field: str = field(default="text", metadata={"help": "Dataset field to use as input text."})
    max_seq_length: Optional[int] = field(default=512)
    append_concat_token: Optional[bool] = field(
        default=False,
        metadata={"help": "If True, appends `eos_token_id` at the end of each sample being packed."},
    )
    add_special_tokens: Optional[bool] = field(
        default=False,
        metadata={"help": "If True, tokenizers adds special tokens to each sample being packed."},
    )
    splits: Optional[str] = field(
        default="train,test",
        metadata={"help": "Comma separate list of the splits to use from the dataset."},
    )


# dataset name -> builder
DATASET_CREATE_FN_MAP = {
    "openthoughts": create_OpenThoughts_datasets,
    "wikitext": create_wikitext_datasets,
    "medqa": create_medqa_datasets,
}

def get_parameter_groups(model: nn.Module, weight_decay: float):
    """
    Organize parameters into groups:
    1) no_decay parameters divided by layers
    2) decay parameters divided by layers

    param_group_id is assigned in order, starting at 0.
    """
    no_decay = ["bias", "layernorm", "Layer_norm", "norm"]

    # bucket the parameters
    no_decay_dict = defaultdict(lambda: {"params": []})
    layer_decay_dict = defaultdict(lambda: {"params": []})

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Match layer pattern first
        match = re.search(r'(?:^|\.)(layers\.(\d+))\.', name)
        layer_key = int(match.group(2)) if match else name

        # Then check if parameter should have weight decay
        if any(nd in name for nd in no_decay):
            no_decay_dict[layer_key]["params"].append(param)
        else:
            layer_decay_dict[layer_key]["params"].append(param)

    # Construct final param_groups list
    param_groups = []
    param_group_id = 0  # Add a counter for param_group_id

    # Helper function to sort keys (layers first, then "other")
    def sort_keys(x): return (isinstance(x, int), x)

    # Add no_decay groups by layer
    sorted_keys = sorted(no_decay_dict.keys(), key=sort_keys)
    for key in sorted_keys:
        group_params = no_decay_dict[key]["params"]
        if group_params:  # Only add if there are parameters in this group
            param_groups.append({
                "params": group_params,
                "weight_decay": 0.0,
                "layer": key,
                "decoupled_weight_decay": False,
                "param_group_id": param_group_id
            })
            param_group_id += 1

    # Add decay groups by layer
    sorted_keys = sorted(layer_decay_dict.keys(), key=sort_keys)
    for key in sorted_keys:
        group_params = layer_decay_dict[key]["params"]
        if group_params:  # Only add if there are parameters in this group
            param_groups.append({
                "params": group_params,
                "weight_decay": weight_decay,
                "layer": key,
                "decoupled_weight_decay": True,
                "param_group_id": param_group_id
            })
            param_group_id += 1

    # print the parameter names per group, to verify the layer mapping
    param_to_name = {id(p): name for name, p in model.named_parameters()}
    print("=" * 60)
    print("Param Group Mapping:")
    print("=" * 60)
    for g in param_groups:
        pgid = g["param_group_id"]
        layer = g["layer"]
        wd = g["weight_decay"]
        names = [param_to_name.get(id(p), "?") for p in g["params"]]
        print(f"pgid={pgid:3d} | layer={str(layer):30s} | wd={wd} | params={names[:2]}{'...' if len(names) > 2 else ''}")
    print("=" * 60)

    return param_groups


def main(model_args, data_args, training_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    # ==================== deprecated argument handling ====================
    if model_args.threshold is not None:
        warnings.warn(
            "'threshold' is deprecated, use 'checkpoint_threshold'",
            DeprecationWarning,
            stacklevel=2
        )
        model_args.checkpoint_threshold = model_args.threshold

    if model_args.weight_tie is not None:
        warnings.warn(
            "'weight_tie' is deprecated, use 'model_ties_embeddings'",
            DeprecationWarning,
            stacklevel=2
        )
        model_args.model_ties_embeddings = model_args.weight_tie

    # ==================== experiment layout ====================
    exp_config = None
    if model_args.experiments_root and training_args.run_name:
        exp_config = create_experiment_config(
            run_name=training_args.run_name,
            experiments_root=model_args.experiments_root,
            auto_create_dirs=True,
        )

        # derive output_dir and the log paths
        training_args.output_dir = exp_config.get_output_dir()
        log_paths = exp_config.get_log_paths()

        # only fill in what the caller left empty
        if model_args.update_log_path is None:
            model_args.update_log_path = log_paths["update_log_path"]
        if model_args.mean_weight_log_path is None:
            model_args.mean_weight_log_path = log_paths["mean_weight_log_path"]
        if model_args.thr_log_path is None:
            model_args.thr_log_path = log_paths["thr_log_path"]
        if model_args.flag_log_path is None:
            model_args.flag_log_path = log_paths["flag_log_path"]

        if not dist.is_initialized() or dist.get_rank() == 0:
            print("\n" + "=" * 70)
            print("Experiment layout:")
            print("=" * 70)
            print(exp_config)
            print("=" * 70 + "\n")

            # write meta/experiment_info.txt now, so a later crash still leaves a record
            from datetime import datetime as _dt
            from pathlib import Path as _Path
            meta_dir = _Path(exp_config.experiment_dir) / "meta"
            meta_dir.mkdir(parents=True, exist_ok=True)
            info_path = meta_dir / "experiment_info.txt"
            with open(info_path, "w") as f:
                f.write(f"run_name: {training_args.run_name}\n")
                f.write(f"experiment_dir: {exp_config.experiment_dir}\n")
                f.write(f"started_at: {_dt.now().isoformat()}\n")
                f.write(f"\n--- Model ---\n")
                f.write(f"model_name_or_path: {model_args.model_name_or_path}\n")
                f.write(f"layer_num: {model_args.layer_num}\n")
                f.write(f"model_ties_embeddings: {model_args.model_ties_embeddings}\n")
                f.write(f"\n--- Dataset ---\n")
                f.write(f"dataset_key: {data_args.dataset_key}\n")
                f.write(f"dataset_path: {data_args.dataset_path}\n")
                f.write(f"\n--- Optimizer ---\n")
                f.write(f"optimizer_type: {model_args.optimizer_type}\n")
                f.write(f"checkpoint_threshold: {model_args.checkpoint_threshold}\n")
                f.write(f"embed_lm_head_checkpoint_threshold: {model_args.embed_lm_head_checkpoint_threshold}\n")
                f.write(f"max_steps_without_checkpoint: {model_args.max_steps_without_checkpoint}\n")
                f.write(f"\n--- Training ---\n")
                f.write(f"learning_rate: {training_args.learning_rate}\n")
                f.write(f"seed: {training_args.seed}\n")
                f.write(f"max_steps: {training_args.max_steps}\n")
                f.write(f"num_train_epochs: {training_args.num_train_epochs}\n")
                f.write(f"per_device_train_batch_size: {training_args.per_device_train_batch_size}\n")
                f.write(f"resume_from_checkpoint: {training_args.resume_from_checkpoint}\n")

    # fall back to default log paths when no experiment layout is used
    if model_args.update_log_path is None:
        model_args.update_log_path = "logs/layer_update_mag.jsonl"
    if model_args.mean_weight_log_path is None:
        model_args.mean_weight_log_path = "logs/mean_weight.jsonl"
    if model_args.thr_log_path is None:
        model_args.thr_log_path = "logs/checkpoint_threshold.jsonl"
    if model_args.flag_log_path is None:
        model_args.flag_log_path = "logs/checkpoint_flags.jsonl"

    # older transformers has no keep_torch_compile parameter on unwrap_model
    sig = inspect.signature(Accelerator.unwrap_model)
    if "keep_torch_compile" not in sig.parameters:
        original = Accelerator.unwrap_model

        def patched_unwrap_model(self, model, *args, **kwargs):
            # drop the extra keyword
            kwargs.pop("keep_torch_compile", None)
            return original(self, model, *args, **kwargs)

        Accelerator.unwrap_model = patched_unwrap_model

    # model
    import time as _time
    model_load_start = _time.time()
    model, peft_config, tokenizer = create_and_prepare_model(model_args, data_args, training_args)
    model_load_end = _time.time()
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"\n{'='*70}")
        print(f"Model loading time (create_and_prepare_model): {model_load_end - model_load_start:.2f}s")
        print(f"  (includes: Disk → CPU → GPU transfer)")
        print(f"{'='*70}\n")

    if model_args.use_flash_attn:
        # Move model to GPU if not already
        if torch.cuda.is_available():
            model = model.to('cuda')
        else:
            raise RuntimeError("CUDA is not available but Flash Attention requires GPU.")


    class CausalLMDataCollator(DataCollatorForLanguageModeling):
        def __call__(self, features, return_tensors=None):
            batch = super().__call__(features, return_tensors=return_tensors)
            # ignore padded positions in the loss
            pad_id = tokenizer.pad_token_id
            if "labels" in batch:
                batch["labels"][batch["labels"] == pad_id] = -100
            return batch

    collator = CausalLMDataCollator(tokenizer, mlm=False)

    # gradient ckpt
    model.config.use_cache = not training_args.gradient_checkpointing
    training_args.gradient_checkpointing = training_args.gradient_checkpointing and not model_args.use_unsloth
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": model_args.use_reentrant}

    # pick the dataset builder from dataset_key
    if data_args.dataset_key and data_args.dataset_key in DATASET_CREATE_FN_MAP:
        create_dataset_fn = DATASET_CREATE_FN_MAP[data_args.dataset_key]
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"Dataset builder: {create_dataset_fn.__name__} (dataset_key={data_args.dataset_key})")
    else:
        # default for older commands
        create_dataset_fn = create_OpenThoughts_datasets
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"Dataset builder: create_OpenThoughts_datasets (default)")

    train_dataset, eval_dataset = create_dataset_fn(
        tokenizer,
        data_args,
        training_args,
        apply_chat_template=model_args.chat_template_format != "none",
    )

    param_groups = get_parameter_groups(
        model,
        training_args.weight_decay
    )

    # param-group summary
    if not dist.is_initialized() or dist.get_rank() == 0:
        print("\n" + "=" * 70)
        print("Param groups:")
        print(f"  groups: {len(param_groups)}")
        pgid_list = [g.get('param_group_id') for g in param_groups]
        print(f"  param_group_id range: {min(pgid_list)} ~ {max(pgid_list)}")
        print("=" * 70 + "\n")

    # detect weight tying from the model config
    if model_args.model_ties_embeddings is None:
        model_ties_embeddings = getattr(model.config, 'tie_word_embeddings', False)
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"Detected model_ties_embeddings = {model_ties_embeddings} (from model.config.tie_word_embeddings)")
    else:
        model_ties_embeddings = model_args.model_ties_embeddings

    # the group count has to match the AdamX slot count or logs stay empty
    if model_args.optimizer_type == "adamx":
        expected_slots = model_args.layer_num * 2 + (2 if model_ties_embeddings else 3)
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"\nAdamX:")
            print(f"  layer_num: {model_args.layer_num}")
            print(f"  model_ties_embeddings: {model_ties_embeddings}")
            print(f"  expected slots: {expected_slots}")
            print(f"  param groups  : {len(param_groups)}")
            if len(param_groups) != expected_slots:
                print(f"  WARNING: group count does not match the slot count, logs may stay empty")
                print(f"  WARNING: {expected_slots - len(param_groups)} groups missing")
            else:
                print(f"  group count matches the slot count")
            print()

    # Create optimizer based on configuration
    if model_args.optimizer_type == "adamx":
        optimizer = AdamX(
            param_groups,
            lr=training_args.learning_rate,
            layer_num=model_args.layer_num,
            checkpoint_threshold=model_args.checkpoint_threshold,
            embed_lm_head_checkpoint_threshold=model_args.embed_lm_head_checkpoint_threshold,
            model_ties_embeddings=model_ties_embeddings,
            max_steps_without_checkpoint=model_args.max_steps_without_checkpoint,
            update_log_path=model_args.update_log_path,
            mean_weight_log_path=model_args.mean_weight_log_path,
            thr_log_path=model_args.thr_log_path,
            flag_log_path=model_args.flag_log_path,
            only_rank0=model_args.only_rank0,
            layers_to_checkpoint=[],
        )
    elif model_args.optimizer_type == "adamw":
        optimizer = AdamW(
            param_groups,
            lr=training_args.learning_rate,
        )
    else:
        raise ValueError(f"Unknown optimizer type: {model_args.optimizer_type}")

    global cb
    cb = LayerCheckpointFlowCallback(
        should_save_steps_before=model_args.should_save_steps_before,
        early_interval=model_args.early_interval,
    )

    timer_cb = StepTimerCallback(print_every=1)

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        # HF Trainer renamed `tokenizer` -> `processing_class` in transformers 4.46+
        processing_class=tokenizer,
        # optimizers=(optimizer, None),
        optimizers=(optimizer, None),
        callbacks=[
        cb,          # fixed-cadence saves
        timer_cb,    # per-step timing
    ],
        data_collator=collator,
        args=TrainingArguments(
            # max_seq_length=data_args.max_seq_length,
            bf16=training_args.bf16,
            max_steps=training_args.max_steps,
            num_train_epochs=training_args.num_train_epochs,
            learning_rate=training_args.learning_rate,
            lr_scheduler_type=training_args.lr_scheduler_type,
            weight_decay=training_args.weight_decay,
            warmup_ratio=training_args.warmup_ratio,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            gradient_checkpointing=training_args.gradient_checkpointing,
            max_grad_norm=training_args.max_grad_norm,
            per_device_train_batch_size=training_args.per_device_train_batch_size,
            per_device_eval_batch_size=training_args.per_device_eval_batch_size,
            logging_steps=training_args.logging_steps,
            log_level=training_args.log_level,
            logging_strategy=training_args.logging_strategy,
            save_strategy=training_args.save_strategy,
            save_steps=training_args.save_steps,
            eval_strategy=training_args.eval_strategy,
            eval_steps=training_args.eval_steps,
            output_dir=training_args.output_dir,
            # packing=data_args.packing,
            # remove_unused_columns=False,
            # ---- wandb and logging ----
            run_name=training_args.run_name,
            report_to=training_args.report_to,
            seed=training_args.seed,
        ),
    )

    cp_cb = MyLayerFlagCB(should_save_steps_before=model_args.should_save_steps_before)
    cp_cb.trainer_ref = trainer

    trainer.add_callback(cp_cb)    

    # Monkey patch _prepare_inputs to ensure proper tensor types
    orig_prepare_inputs = trainer._prepare_inputs
    def safe_prepare_inputs(inputs):
        out = orig_prepare_inputs(inputs)
        # integer fields must be long
        for k in ("input_ids", "attention_mask", "labels", "position_ids"):
            if k in out and isinstance(out[k], torch.Tensor):
                out[k] = out[k].long()
        return out
    trainer._prepare_inputs = safe_prepare_inputs

    trainer.accelerator.print(f"{trainer.model}")
    if hasattr(trainer.model, "print_trainable_parameters()"):
        trainer.model.print_trainable_parameters()


    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint

    # measure checkpoint load time
    import time

    train_call_start = time.time()

    class CheckpointLoadTimerCallback(TrainerCallback):
        def __init__(self, train_call_start_time, program_start_time):
            self.train_call_start = train_call_start_time
            self.program_start = program_start_time
            self.train_begin_time = None
            self.first_step_time = None
            self.logged = False

        def on_train_begin(self, args, state, control, **kwargs):
            self.train_begin_time = time.time()
            if not dist.is_initialized() or dist.get_rank() == 0:
                elapsed = self.train_begin_time - self.train_call_start
                from_program_start = self.train_begin_time - self.program_start
                print(f"\n{'='*70}")
                print(f"Train begin (after checkpoint load)")
                print(f"Time from train() call to train_begin: {elapsed:.2f} seconds")
                print(f"Time from program start to train_begin: {from_program_start:.2f} seconds")
                print(f"{'='*70}")

        def on_step_begin(self, args, state, control, **kwargs):
            if self.first_step_time is None:
                self.first_step_time = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            if not self.logged and self.train_begin_time is not None:
                self.logged = True
                if not dist.is_initialized() or dist.get_rank() == 0:
                    now = time.time()
                    train_begin_to_step = self.first_step_time - self.train_begin_time if self.first_step_time else 0
                    total_init = self.first_step_time - self.train_call_start if self.first_step_time else 0
                    first_step_duration = now - self.first_step_time if self.first_step_time else 0
                    total_from_program_start = self.first_step_time - self.program_start if self.first_step_time else 0
                    setup_before_train = self.train_call_start - self.program_start
                    print(f"\n{'='*70}")
                    print(f"Checkpoint Load Timing Summary:")
                    print(f"  - program start to train() call: {setup_before_train:.2f}s (model/data/optimizer setup)")
                    print(f"  - train() call to train_begin: {self.train_begin_time - self.train_call_start:.2f}s (includes checkpoint load)")
                    print(f"  - train_begin to first_step_begin: {train_begin_to_step:.2f}s")
                    print(f"  - first step duration: {first_step_duration:.2f}s")
                    print(f"  - Total init time (train() to first_step_begin): {total_init:.2f}s")
                    print(f"  -------")
                    print(f"  - TOTAL recovery time (program start to first_step_begin): {total_from_program_start:.2f}s")
                    print(f"{'='*70}\n")

    if checkpoint is not None:
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"\n{'='*70}")
            print(f"Loading checkpoint from: {checkpoint}")
            print(f"{'='*70}")

    load_timer_cb = CheckpointLoadTimerCallback(train_call_start, _PROGRAM_START)
    trainer.add_callback(load_timer_cb)

    if model_args.no_load_optimizer and checkpoint is not None:
        from layercheck.integration.ds_patch import apply_no_optimizer_resume_patch
        apply_no_optimizer_resume_patch()
        if not dist.is_initialized() or dist.get_rank() == 0:
            print("[no-opt-resume] skip optim/scheduler states; AdamX starts fresh.")

    # ---- probe: dump optimizer state on first step (any resume) ----
    if checkpoint is not None:
        _probe_tag = "noopt" if model_args.no_load_optimizer else "normal"
        class _OptimProbe(TrainerCallback):
            _fired = False
            def on_step_begin(self, args, state, control, **kwargs):
                if self._fired:
                    return
                self._fired = True
                if dist.is_initialized() and dist.get_rank() != 0:
                    return
                engine = getattr(trainer, "deepspeed", None)
                if engine is None:
                    print(f"[optim-probe:{_probe_tag}] no trainer.deepspeed, skipping")
                    return
                zero_opt = getattr(engine, "optimizer", None)
                if zero_opt is None:
                    print(f"[optim-probe:{_probe_tag}] no engine.optimizer, skipping")
                    return
                inner_opt = getattr(zero_opt, "optimizer", zero_opt)
                st = inner_opt.state
                pids = list(st.keys())[:3]
                print(f"[optim-probe:{_probe_tag}] step={state.global_step}, "
                      f"optimizer={type(inner_opt).__name__}, "
                      f"num_param_states={len(st)}, showing first {len(pids)}")
                for pid in pids:
                    s = st[pid]
                    print(f"  param {pid}: keys={list(s.keys())}")
                    for k in ("exp_avg", "exp_avg_sq"):
                        if k in s:
                            t = s[k]
                            if isinstance(t, torch.Tensor):
                                t = t.float()
                                print(f"    {k}: shape={t.shape}, "
                                      f"abs_max={t.abs().max():.6e}, "
                                      f"mean={t.mean():.6e}, "
                                      f"num_zeros={int((t == 0).sum())}/{t.numel()}")
                            else:
                                print(f"    {k}: {t}")
                    if "step" in s:
                        print(f"    step: {s['step']}")
        trainer.add_callback(_OptimProbe())

    trainer.train(resume_from_checkpoint=checkpoint)

    # drain the async save queue before anything else
    if trainer.is_deepspeed_enabled and hasattr(trainer.model_wrapped, "_async_flush"):
        if dist.get_rank() == 0:
            print("Flushing async checkpoint saves...")
        trainer.model_wrapped._async_flush(close=False)

    # saving final model
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model()
    elif trainer.is_deepspeed_enabled:
        if dist.get_rank() == 0:
            print("Saving final trained model...")

        # a full save can still fail on OOM
        try:
            trainer.save_model()
        except Exception as e:
            if dist.get_rank() == 0:
                print(f"[WARN] Direct model save failed: {e}")
                print("[INFO] Model weights are saved in checkpoint format only.")
                print("[INFO] Use DeepSpeed's zero_to_fp32.py script to convert if needed.")

        # barrier
        if dist.is_initialized():
            dist.barrier()

        # final flush
        if hasattr(trainer.model_wrapped, "_async_flush"):
            if dist.get_rank() == 0:
                print("Final flush of async saves...")
            trainer.model_wrapped._async_flush(close=True)

        # barrier
        if dist.is_initialized():
            dist.barrier()

        if dist.get_rank() == 0:
            print(f"Training output saved to {training_args.output_dir}")
    else:
        trainer.save_model()

    # final barrier
    if dist.is_initialized():
        dist.barrier()

    if dist.get_rank() == 0:
        print("Training completed successfully!")


if __name__ == "__main__":
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    main(model_args, data_args, training_args)