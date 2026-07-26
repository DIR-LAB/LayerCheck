"""Experiment layout: one directory structure and one set of log paths."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime
import json


@dataclass
class ExperimentConfig:
    """
    All paths and metadata for one experiment.

    Directory layout:
    experiments_root/
    └── {run_name}/
        ├── checkpoints/         # model checkpoints
        │   ├── step-100/
        │   ├── step-200/
        │   └── merged/          # LLMTailor output
        ├── logs/                # training logs
        │   ├── layer_update_mag.jsonl
        │   ├── mean_weight.jsonl
        │   ├── checkpoint_threshold.jsonl
        │   └── checkpoint_flags.jsonl
        ├── analysis/            # post-processing
        ├── config.json          # the saved configuration
        └── wandb/               # WandB local files, optional
    """

    # required
    run_name: str
    experiments_root: str | Path = "/tmp/experiments"

    # derived paths, filled in by __post_init__
    experiment_dir: Optional[Path] = field(default=None, init=False, repr=False)
    checkpoints_dir: Optional[Path] = field(default=None, init=False, repr=False)
    logs_dir: Optional[Path] = field(default=None, init=False, repr=False)
    analysis_dir: Optional[Path] = field(default=None, init=False, repr=False)

    # derived log paths
    update_log_path: Optional[str] = field(default=None, init=False)
    mean_weight_log_path: Optional[str] = field(default=None, init=False)
    thr_log_path: Optional[str] = field(default=None, init=False)
    flag_log_path: Optional[str] = field(default=None, init=False)
    config_path: Optional[Path] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        """Derive every path from run_name and experiments_root."""
        if isinstance(self.experiments_root, str):
            self.experiments_root = Path(self.experiments_root)

        # experiment directories
        self.experiment_dir = self.experiments_root / self.run_name
        self.checkpoints_dir = self.experiment_dir / "checkpoints"
        self.logs_dir = self.experiment_dir / "logs"
        self.analysis_dir = self.experiment_dir / "analysis"

        # log files
        self.update_log_path = str(self.logs_dir / "layer_update_mag.jsonl")
        self.mean_weight_log_path = str(self.logs_dir / "mean_weight.jsonl")
        self.thr_log_path = str(self.logs_dir / "checkpoint_threshold.jsonl")
        self.flag_log_path = str(self.logs_dir / "checkpoint_flags.jsonl")
        self.config_path = self.experiment_dir / "config.json"

    def create_directories(self, exist_ok: bool = True) -> None:
        """Create every directory in the layout."""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=exist_ok)
        self.logs_dir.mkdir(parents=True, exist_ok=exist_ok)
        self.analysis_dir.mkdir(parents=True, exist_ok=exist_ok)

    def save_config(self, config_dict: dict) -> None:
        """
        Write the full configuration to JSON.

        Args:
            config_dict: configuration to save
        """
        self.create_directories()

        # stamp with metadata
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

        print(f"Config saved to: {self.config_path}")

    @classmethod
    def load_config(cls, config_path: str | Path) -> tuple[ExperimentConfig, dict]:
        """
        Load a configuration from JSON.

        Args:
            config_path: path to config.json

        Returns:
            (ExperimentConfig, config_dict)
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
        """Directory the trainer writes checkpoints to."""
        return str(self.checkpoints_dir)

    def get_log_paths(self) -> dict[str, str]:
        """Every log path, keyed by name."""
        return {
            "update_log_path": self.update_log_path,
            "mean_weight_log_path": self.mean_weight_log_path,
            "thr_log_path": self.thr_log_path,
            "flag_log_path": self.flag_log_path,
        }

    def get_analysis_path(self, filename: str) -> Path:
        """Path to an analysis output file."""
        return self.analysis_dir / filename

    def __str__(self) -> str:
        """Readable summary."""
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
    Build an ExperimentConfig and create its directories.

    Args:
        run_name: name of the experiment
        experiments_root: root all experiments live under
        auto_create_dirs: create the directories right away

    Returns:
        the ExperimentConfig

    Example:
        >>> exp_config = create_experiment_config(
        ...     run_name="qwen2.5-7b_medqa_test",
        ...     experiments_root="/path/to/experiments"  # or $LAYERCHECK_EXPERIMENTS_ROOT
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
