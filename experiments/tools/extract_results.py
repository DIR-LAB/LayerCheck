"""
Extract structured experiment data from trainer_state.json.
Usage: python extract_results.py /path/to/experiment_dir
"""
import json
import re
import sys
from pathlib import Path


def _detect_resume_step(exp_dir: Path) -> int:
    """Resume step from the resume_from_checkpoint path in meta/experiment_info.txt.

    Returns 0 when this is not a resume run, meaning nothing gets filtered."""
    info_path = exp_dir / "meta" / "experiment_info.txt"
    if not info_path.exists():
        return 0
    for line in info_path.read_text().splitlines():
        if line.startswith("resume_from_checkpoint:"):
            val = line.split(":", 1)[1].strip()
            if val in ("None", ""):
                return 0
            # .../checkpoint-200 -> 200
            m = re.search(r"checkpoint-(\d+)", val)
            if m:
                return int(m.group(1))
    return 0


def extract(exp_dir: Path):
    exp_dir = Path(exp_dir)

    # trainer_state.json lives under checkpoints/
    candidates = list(exp_dir.glob("checkpoints/**/trainer_state.json"))
    if not candidates:
        candidates = list(exp_dir.glob("**/trainer_state.json"))
    if not candidates:
        print(f"WARNING: trainer_state.json not found in {exp_dir}")
        return

    # Pick the trainer_state.json with the HIGHEST global_step. Layer
    # checkpoint creates many checkpoint-N dirs per run; glob order is not
    # by step, so just taking [0] would use an early (partial) snapshot.
    def _step_of(path):
        try:
            with open(path) as fp:
                return json.load(fp).get("global_step", 0) or 0
        except Exception:
            return 0
    candidates.sort(key=_step_of)
    chosen = candidates[-1]
    state = json.load(open(chosen))
    log_history = state.get("log_history", [])

    # on a resume run, keep only the entries this run produced
    resume_step = _detect_resume_step(exp_dir)
    if resume_step > 0:
        total_before = len(log_history)
        log_history = [e for e in log_history if e.get("step", 0) > resume_step]
        print(f"Resume detected (step {resume_step}): filtered {total_before} → {len(log_history)} log entries")

    print(f"Using: {chosen}  (step={state.get('global_step')}, {len(log_history)} log entries, out of {len(candidates)} candidates)")

    # 1. loss_curve.jsonl, one record per logged step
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
        "resume_step": resume_step if resume_step > 0 else None,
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
