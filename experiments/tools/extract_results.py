"""
从 trainer_state.json 提取结构化实验数据。
用法：python extract_results.py /path/to/experiment_dir
"""
import json
import sys
from pathlib import Path


def extract(exp_dir: Path):
    exp_dir = Path(exp_dir)

    # 找 trainer_state.json（在 checkpoints 子目录下）
    candidates = list(exp_dir.glob("checkpoints/**/trainer_state.json"))
    if not candidates:
        candidates = list(exp_dir.glob("**/trainer_state.json"))
    if not candidates:
        print(f"WARNING: trainer_state.json not found in {exp_dir}")
        return

    state = json.load(open(candidates[0]))
    log_history = state.get("log_history", [])

    # 1. loss_curve.jsonl — 每条一个 step
    loss_path = exp_dir / "logs" / "loss_curve.jsonl"
    loss_path.parent.mkdir(parents=True, exist_ok=True)
    loss_entries = []
    with open(loss_path, "w") as f:
        for entry in log_history:
            if "loss" in entry:
                row = {
                    "step": entry["step"],
                    "loss": entry["loss"],
                    "grad_norm": entry.get("grad_norm"),
                    "lr": entry.get("learning_rate"),
                }
                f.write(json.dumps(row) + "\n")
                loss_entries.append(row)

    # 2. summary.json
    summary = {
        "total_steps": state.get("global_step"),
        "max_steps": state.get("max_steps"),
        "epochs": state.get("epoch"),
        "final_loss": loss_entries[-1]["loss"] if loss_entries else None,
        "initial_loss": loss_entries[0]["loss"] if loss_entries else None,
        "train_batch_size": state.get("train_batch_size"),
        "total_flos": state.get("total_flos"),
        "logging_steps": state.get("logging_steps"),
        "save_steps": state.get("save_steps"),
    }

    summary_path = exp_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Extracted: {loss_path} ({len(loss_entries)} entries)")
    print(f"Extracted: {summary_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_results.py /path/to/experiment_dir")
        sys.exit(1)
    extract(sys.argv[1])
