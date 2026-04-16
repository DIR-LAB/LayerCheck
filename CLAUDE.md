# StreamingCheck

## Project Overview
StreamingCheck studies layer-selective checkpointing during LLM training. The core component AdamX monitors per-layer update magnitudes on top of AdamW, and saves only the layers that exceed a threshold, reducing checkpoint overhead. Downstream, LLMTailor merges partial checkpoints into a complete model.

## Repository Layout
```
StreamingCheck/
├── src/streamingcheck/        # Library code (installable package)
├── experiments/               # Experiment scripts + configs + plots
│   ├── configs/               # YAML configs (defaults, models, datasets)
│   ├── tools/                 # Auxiliary Python scripts (result extraction, diagnostics)
│   ├── plot/                  # Plotting modules
│   ├── run.sh                 # Experiment launcher (mode+override interface)
│   ├── trainSFT.py            # Training entry point
│   ├── utilsSFT.py            # Model loading + dataset creation functions
│   ├── Plot.ipynb             # Analysis/plotting notebook
│   └── Evaluation.ipynb       # Evaluation notebook
├── legacy/                    # Old notebooks and docs, not actively used
├── LLMTailor/                 # Git submodule — layer-wise checkpoint merging
├── deepspeed_config_z3_qlora.yaml  # DeepSpeed ZeRO-3 config
├── CLAUDE.md                  # This file — agent-facing project guide
├── DESIGN.md                  # Detailed per-file responsibility map (not in git)
└── README.md
```

For detailed per-file responsibilities, see [DESIGN.md](DESIGN.md).

## Key Source Files
- `src/streamingcheck/integration/optim/adamx.py` — AdamX optimizer (layer monitoring + JSONL logging)
- `src/streamingcheck/integration/hf_trainer.py` — StreamingTrainer (selective layer saving with DeepSpeed)
- `src/streamingcheck/integration/hf_callbacks.py` — StreamingCheckpointFlowCallback + StepTimerCallback
- `src/streamingcheck/integration/ds_patch.py` — DeepSpeed async checkpoint patching
- `src/streamingcheck/integration/experiment_config.py` — ExperimentConfig path management
- `src/streamingcheck/autopatch.py` — Optional auto-patch entry
- `experiments/trainSFT.py` — Training entry (argparse → optimizer/trainer/callbacks)
- `experiments/utilsSFT.py` — Dataset creation functions (`create_*_datasets`)
- `experiments/run.sh` — Shell launcher (parses mode+override, calls accelerate)
- `experiments/tools/extract_results.py` — Post-training extraction from trainer_state.json
- `experiments/configs/` — YAML configs
- `LLMTailor/` — Submodule for layer-wise merging

## Experiment Output Structure
Each experiment outputs to `{experiments_root}/{run_name}/`:
```
├── meta/
│   ├── experiment_info.txt    # Config snapshot (written before training starts)
│   ├── launch_command.sh      # Exact command for reproduction
│   └── defaults.yaml          # Copy of default parameters
├── summary.json               # Extracted after training (steps, loss, timing)
├── checkpoints/               # DeepSpeed checkpoints + trainer_state.json
└── logs/
    ├── loss_curve.jsonl        # Extracted from trainer_state.json
    ├── layer_update_mag.jsonl  # Per-step per-layer u_max (AdamX)
    ├── mean_weight.jsonl       # Per-step per-layer mean weight (AdamX)
    ├── checkpoint_threshold.jsonl
    └── checkpoint_flags.jsonl  # Which layers saved at which steps
```

## Critical Constraints
- `layer_num` MUST match actual model layers (Qwen2.5-7B=28, 3B=36, Llama-3.2-1B=16)
- `model_ties_embeddings` MUST match model.config.tie_word_embeddings (None=auto-detect)
- AdamX slot count = layer_num*2 + (2 if ties else 3), must equal param_groups count exactly

## Model Registry
| model_key | model_name_or_path | layer_num | ties_embeddings |
|---|---|---|---|
| qwen2.5-3b | Qwen/Qwen2.5-3B | 36 | true |
| qwen2.5-7b | Qwen/Qwen2.5-7B | 28 | false |
| llama-3.2-1b | meta-llama/Llama-3.2-1B | 16 | true |

can add if needed...

## Dataset Registry
| dataset_key | batch_size | create_fn |
|---|---|---|
| openthoughts | 4 | create_OpenThoughts_datasets |
| wikitext | 4 | create_wikitext_datasets |
| medqa | 8 | create_medqa_datasets |

can add if needed...

Dataset dispatch is handled in `experiments/trainSFT.py` via `DATASET_CREATE_FN_MAP`. Each dataset has its own preprocessing in `experiments/utilsSFT.py`.

## Running Experiments
Use `experiments/run.sh` (not notebooks) for training. Run from the repo root:
```bash
cd /home/users/u0001609/StreamingCheck
./experiments/run.sh orig  --model qwen2.5-7b --dataset openthoughts --threshold 100
./experiments/run.sh merge --model qwen2.5-7b --dataset openthoughts --threshold 1000 --merge-step 931 --resume /path
```

## Do NOT Modify
- `LLMTailor/` — submodule, maintained separately
- `deepspeed_config_z3_qlora.yaml` — stable
- `legacy/` — archived old notebooks and docs, do not touch, and no need to touch.

## Deprecated Parameters (do not use)
- `threshold` -> use `checkpoint_threshold`
- `weight_tie` -> use `model_ties_embeddings`

## Agent Rules
- **All changes must be reflected in CLAUDE.md and DESIGN.md.** Before making a change, read these two docs. After making a change, update them to reflect additions / deletions / renames.
- After changing adamx.py, verify slot calculation logic is intact
- After changing hf_trainer.py save_model, verify layer filtering logic is correct
- Do not add training logic to notebooks; training only through `experiments/trainSFT.py`
- New experiments should use `experiments/run.sh`, not notebook cells
