"""
实验配置管理工具

提供统一的实验目录结构和日志路径管理
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime
import json


@dataclass
class ExperimentConfig:
    """
    实验配置类，管理实验的所有路径和元数据

    目录结构:
    experiments_root/
    └── {run_name}/
        ├── checkpoints/         # 模型 checkpoint
        │   ├── step-100/
        │   ├── step-200/
        │   └── merged/          # LLMTailor merge 结果
        ├── logs/                # 训练日志
        │   ├── layer_update_mag.jsonl
        │   ├── mean_weight.jsonl
        │   ├── checkpoint_threshold.jsonl
        │   └── checkpoint_flags.jsonl
        ├── analysis/            # 后处理分析
        │   └── risk_index.json
        ├── config.json          # 保存的完整配置
        └── wandb/               # WandB 本地文件（可选）
    """

    # 必需参数
    run_name: str
    experiments_root: str | Path = "/tmp/experiments"

    # 可选：自动生成的路径（通常不需要手动指定）
    experiment_dir: Optional[Path] = field(default=None, init=False, repr=False)
    checkpoints_dir: Optional[Path] = field(default=None, init=False, repr=False)
    logs_dir: Optional[Path] = field(default=None, init=False, repr=False)
    analysis_dir: Optional[Path] = field(default=None, init=False, repr=False)

    # 日志文件路径（自动生成）
    update_log_path: Optional[str] = field(default=None, init=False)
    mean_weight_log_path: Optional[str] = field(default=None, init=False)
    thr_log_path: Optional[str] = field(default=None, init=False)
    flag_log_path: Optional[str] = field(default=None, init=False)
    config_path: Optional[Path] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        """初始化后自动生成所有路径"""
        # 确保 experiments_root 是 Path 对象
        if isinstance(self.experiments_root, str):
            self.experiments_root = Path(self.experiments_root)

        # 生成实验目录
        self.experiment_dir = self.experiments_root / self.run_name
        self.checkpoints_dir = self.experiment_dir / "checkpoints"
        self.logs_dir = self.experiment_dir / "logs"
        self.analysis_dir = self.experiment_dir / "analysis"

        # 生成日志文件路径
        self.update_log_path = str(self.logs_dir / "layer_update_mag.jsonl")
        self.mean_weight_log_path = str(self.logs_dir / "mean_weight.jsonl")
        self.thr_log_path = str(self.logs_dir / "checkpoint_threshold.jsonl")
        self.flag_log_path = str(self.logs_dir / "checkpoint_flags.jsonl")
        self.config_path = self.experiment_dir / "config.json"

    def create_directories(self, exist_ok: bool = True) -> None:
        """创建所有必需的目录"""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=exist_ok)
        self.logs_dir.mkdir(parents=True, exist_ok=exist_ok)
        self.analysis_dir.mkdir(parents=True, exist_ok=exist_ok)

    def save_config(self, config_dict: dict) -> None:
        """
        保存完整配置到 JSON 文件

        Args:
            config_dict: 要保存的配置字典
        """
        self.create_directories()

        # 添加元数据
        config_with_meta = {
            "experiment_meta": {
                "run_name": self.run_name,
                "experiment_dir": str(self.experiment_dir),
                "created_at": datetime.now().isoformat(),
            },
            "config": config_dict,
        }

        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(config_with_meta, f, indent=2, ensure_ascii=False)

        print(f"配置已保存到: {self.config_path}")

    @classmethod
    def load_config(cls, config_path: str | Path) -> tuple[ExperimentConfig, dict]:
        """
        从 JSON 文件加载配置

        Args:
            config_path: config.json 路径

        Returns:
            (ExperimentConfig, config_dict) 元组
        """
        config_path = Path(config_path)

        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        meta = data.get("experiment_meta", {})
        run_name = meta.get("run_name")
        experiment_dir = Path(meta.get("experiment_dir", config_path.parent))
        experiments_root = experiment_dir.parent

        exp_config = cls(run_name=run_name, experiments_root=experiments_root)
        config_dict = data.get("config", {})

        return exp_config, config_dict

    def get_output_dir(self) -> str:
        """获取模型输出目录（checkpoint 目录）"""
        return str(self.checkpoints_dir)

    def get_log_paths(self) -> dict[str, str]:
        """获取所有日志文件路径的字典"""
        return {
            "update_log_path": self.update_log_path,
            "mean_weight_log_path": self.mean_weight_log_path,
            "thr_log_path": self.thr_log_path,
            "flag_log_path": self.flag_log_path,
        }

    def get_analysis_path(self, filename: str) -> Path:
        """获取分析结果文件路径"""
        return self.analysis_dir / filename

    def __str__(self) -> str:
        """友好的字符串表示"""
        return (
            f"ExperimentConfig(\n"
            f"  run_name='{self.run_name}',\n"
            f"  experiment_dir='{self.experiment_dir}',\n"
            f"  checkpoints_dir='{self.checkpoints_dir}',\n"
            f"  logs_dir='{self.logs_dir}'\n"
            f")"
        )


def create_experiment_config(
    run_name: str,
    experiments_root: str | Path = "/tmp/experiments",
    auto_create_dirs: bool = True,
) -> ExperimentConfig:
    """
    便捷函数：创建实验配置并自动创建目录

    Args:
        run_name: 实验名称
        experiments_root: 实验根目录
        auto_create_dirs: 是否自动创建目录

    Returns:
        ExperimentConfig 实例

    Example:
        >>> exp_config = create_experiment_config(
        ...     run_name="qwen2.5-7b_medqa_test",
        ...     experiments_root="/lvs0/rccs-hpbdrt/minqiu/experiments"
        ... )
        >>> optimizer = AdamX(
        ...     param_groups,
        ...     lr=1e-5,
        ...     **exp_config.get_log_paths()
        ... )
    """
    exp_config = ExperimentConfig(run_name=run_name, experiments_root=experiments_root)

    if auto_create_dirs:
        exp_config.create_directories()

    return exp_config
