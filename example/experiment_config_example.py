"""
experiment.ipynb 的新配置方式示例

展示如何使用新的统一配置系统
"""

from datetime import datetime

# ==================== 方式 1: 使用新的统一配置系统（推荐）====================

# 1. 实验元信息
RUN_NAME = f"qwen2.5-7b_medqa_thr1500_{datetime.now():%m%d_%H%M}"
EXPERIMENTS_ROOT = "/lvs0/rccs-hpbdrt/minqiu/experiments"

# 2. 基础配置
config = {
    # === Experiment Metadata ===
    "run_name": RUN_NAME,
    "experiments_root": EXPERIMENTS_ROOT,  # 🔑 关键：指定这个后，output_dir 和日志路径都会自动生成

    # === Model ===
    "config_file": "/home/users/u0001609/StreamingCheck/deepspeed_config_z3_qlora.yaml",
    "model_name_or_path": "Qwen/Qwen2.5-7B",
    "dataset_name": "Malikeh1375/medical-question-answering-datasets",
    "dataset_path": "/lvs0/rccs-hpbdrt/minqiu/local_datasets/medical-question-answering-datasets",

    # === 数据配置 ===
    "splits": "train",
    "dataset_text_field": "text",
    "chat_template_format": "llama3",
    "max_seq_length": 2048,

    # === 训练配置 ===
    "bf16": True,
    "num_train_epochs": 1,
    "learning_rate": 1e-5,
    "lr_scheduler_type": "linear",
    "weight_decay": 1e-5,
    "warmup_ratio": 0.0,
    "gradient_accumulation_steps": 2,
    "gradient_checkpointing": True,
    "max_grad_norm": 1.0,

    # === Batch size ===
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,

    # === 日志和保存 ===
    "logging_steps": 5,
    "log_level": "info",
    "logging_strategy": "steps",
    "save_strategy": "steps",
    "save_steps": 100,
    "eval_strategy": "steps",
    "eval_steps": 100,

    # === Optimizer ===
    "optimizer_type": "adamx",
    "layer_num": 28,
    "checkpoint_threshold": 1500,  # ✅ 新名称
    "model_ties_embeddings": False,  # ✅ 新名称 (Qwen2.5-7B 没有 weight tying)
    "max_steps_without_checkpoint": 500,
    "only_rank0": True,

    # === StreamingCheckpoint ===
    "should_save_steps_before": 200,
    "early_interval": 100,

    # === 其他 ===
    "seed": 100,
    "add_special_tokens": False,
    "append_concat_token": False,
    "packing": True,
    "use_reentrant": True,
    "use_flash_attn": True,

    # 📝 注意：不需要再指定这些路径，会自动生成：
    # - output_dir → {experiments_root}/{run_name}/checkpoints
    # - update_log_path → {experiments_root}/{run_name}/logs/layer_update_mag.jsonl
    # - weight_log_path → {experiments_root}/{run_name}/logs/layer_weight_max.jsonl
    # - thr_log_path → {experiments_root}/{run_name}/logs/checkpoint_threshold.jsonl
    # - flag_log_path → {experiments_root}/{run_name}/logs/checkpoint_flags.jsonl
}

print("=" * 70)
print("✅ 使用新配置系统（推荐）")
print("=" * 70)
print(f"实验名称: {RUN_NAME}")
print(f"实验根目录: {EXPERIMENTS_ROOT}")
print(f"\n目录结构将自动创建为:")
print(f"  {EXPERIMENTS_ROOT}/")
print(f"  └── {RUN_NAME}/")
print(f"      ├── checkpoints/      # 模型保存")
print(f"      ├── logs/             # 训练日志")
print(f"      ├── analysis/         # 后处理分析")
print(f"      └── config.json       # 配置备份")
print("=" * 70)

# ==================== 方式 2: 旧的手动配置方式（向后兼容）====================

config_legacy = {
    "run_name": "qwen2.5-7b_medqa_legacy",

    # 手动指定所有路径
    "output_dir": "/lvs0/rccs-hpbdrt/minqiu/Output-Qwen2.5-7B/legacy",
    "update_log_path": "logs_new/updates_qwen2.5-7b_legacy.jsonl",
    "weight_log_path": "logs_new/weights_qwen2.5-7b_legacy.jsonl",
    "thr_log_path": "logs_new/thr_qwen2.5-7b_legacy.jsonl",
    "flag_log_path": "logs_new/flags_qwen2.5-7b_legacy.jsonl",

    # 其他配置...
    "model_name_or_path": "Qwen/Qwen2.5-7B",
    "checkpoint_threshold": 1500,
    "model_ties_embeddings": False,
    # ...
}

print("\n" + "=" * 70)
print("⚠️  旧配置方式（仍然支持）")
print("=" * 70)
print("需要手动指定所有路径，不够直观")
print("=" * 70)

# ==================== 构建训练命令 ====================

def build_train_command(config):
    """构建训练命令"""
    cmd = f"accelerate launch --config_file \"{config['config_file']}\" trainSFT.py"

    for key, value in config.items():
        if key == "config_file":
            continue

        # 处理布尔值
        if isinstance(value, bool):
            cmd += f" \\\n--{key} {str(value)}"
        # 处理数值
        elif isinstance(value, (int, float)):
            cmd += f" \\\n--{key} {value}"
        # 处理字符串
        else:
            cmd += f" \\\n--{key} \"{value}\""

    return cmd

# 使用示例
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("训练命令预览（前几行）:")
    print("=" * 70)
    cmd = build_train_command(config)
    print("\n".join(cmd.split("\n")[:15]))
    print("  ...")
    print("=" * 70)
