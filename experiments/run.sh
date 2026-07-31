#!/bin/bash
# LayerCheck experiment launcher
#
# Usage:
#   ./run.sh orig  --model qwen2.5-7b --dataset openthoughts --threshold 100
#   ./run.sh orig  --model qwen2.5-7b --dataset openthoughts --threshold 100 --resume /path/to/ckpt
#   ./run.sh merge --model qwen2.5-7b --dataset openthoughts --threshold 1000 \
#                  --merge-step 931 --resume /path/to/merged/checkpoint
#   ./run.sh orig  --model qwen2.5-3b --dataset medqa --threshold 10 \
#                  --embed-threshold 50 --seed 42 --lr 2e-5
#
# All other parameters come from configs/defaults.yaml
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

# ==================== Portable path roots ====================
# All external data/model/output locations are overridable via env vars.
# Defaults keep everything inside the repo (under output/, which is gitignored),
# so a fresh clone runs without configuration. Point them at real storage for
# anything larger than a smoke test, e.g.
#   export LAYERCHECK_EXPERIMENTS_ROOT=/scratch/$USER/layercheck/runs
# LAYERCHECK_MODEL_CACHE defaults to empty, which means the standard
# ~/.cache/huggingface location.
: "${LAYERCHECK_DATA_ROOT:=$REPO_ROOT/output/datasets}"
: "${LAYERCHECK_MODEL_CACHE:=}"
: "${LAYERCHECK_EXPERIMENTS_ROOT:=$REPO_ROOT/output/runs}"
: "${LAYERCHECK_MERGED_ROOT:=$REPO_ROOT/output/merged_runs}"
export LAYERCHECK_DATA_ROOT LAYERCHECK_MODEL_CACHE LAYERCHECK_EXPERIMENTS_ROOT LAYERCHECK_MERGED_ROOT

# ==================== Parse mode ====================
if [[ $# -lt 1 ]]; then
    echo "Usage: run.sh <orig|merge> --model M --dataset D --threshold T [options]"
    echo ""
    echo "Modes:"
    echo "  orig   Train from pretrained model. --resume optional (failure recovery)"
    echo "  merge  Continue from merged checkpoint. --resume and --merge-step required"
    echo ""
    echo "Required:"
    echo "  --model M          Model key (qwen2.5-3b, qwen2.5-7b, llama-3.2-1b)"
    echo "  --dataset D        Dataset key (openthoughts, wikitext, medqa)"
    echo "  --threshold T      Checkpoint threshold value"
    echo ""
    echo "Optional overrides:"
    echo "  --resume PATH          Checkpoint path to resume from"
    echo "  --merge-step N         Merge checkpoint source step (required for merge mode)"
    echo "  --embed-threshold N    Embed/lm_head layer threshold"
    echo "  --max-steps-no-ckpt N  Max steps without forced checkpoint"
    echo "  --no-load-optimizer    Skip loading optimizer/scheduler states on resume"
    echo "                         (optimizer restarts from zero momentum)"
    echo "  --early-interval N     Early-phase save interval (default: from defaults.yaml)"
    echo "  --seed N               Random seed (default: 100)"
    echo "  --lr FLOAT             Learning rate (default: 1e-5)"
    echo "  --epochs N             Num train epochs"
    echo "  --max-steps N          Max training steps"
    echo "  --save-steps N         Full checkpoint every N steps (default: 10000)"
    echo "  --optimizer-type TYPE   Optimizer: adamx (default) or adamw"
    echo "  --experiments-root P   Override output root directory"
    exit 1
fi

MODE="$1"
shift

if [[ "$MODE" != "orig" && "$MODE" != "merge" ]]; then
    echo "ERROR: Mode must be 'orig' or 'merge', got '$MODE'"
    exit 1
fi

# ==================== Parse overrides ====================
MODEL="" DATASET="" THR=""
RESUME="" MERGE_STEP="" EMBED_THR=""
NO_LOAD_OPT="" OVERRIDE_EARLY_INTERVAL=""
OVERRIDE_SEED="" OVERRIDE_LR="" OVERRIDE_EPOCHS="" OVERRIDE_MAX_STEPS=""
OVERRIDE_MAX_STEPS_NO_CKPT="" OVERRIDE_EXPERIMENTS_ROOT="" OVERRIDE_SAVE_STEPS=""
OVERRIDE_OPTIMIZER_TYPE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)              MODEL="$2"; shift 2 ;;
        --dataset)            DATASET="$2"; shift 2 ;;
        --threshold)          THR="$2"; shift 2 ;;
        --resume)             RESUME="$2"; shift 2 ;;
        --merge-step)         MERGE_STEP="$2"; shift 2 ;;
        --embed-threshold)    EMBED_THR="$2"; shift 2 ;;
        --max-steps-no-ckpt)  OVERRIDE_MAX_STEPS_NO_CKPT="$2"; shift 2 ;;
        --no-load-optimizer)  NO_LOAD_OPT="1"; shift ;;
        --early-interval)     OVERRIDE_EARLY_INTERVAL="$2"; shift 2 ;;
        --seed)               OVERRIDE_SEED="$2"; shift 2 ;;
        --lr)                 OVERRIDE_LR="$2"; shift 2 ;;
        --epochs)             OVERRIDE_EPOCHS="$2"; shift 2 ;;
        --max-steps)          OVERRIDE_MAX_STEPS="$2"; shift 2 ;;
        --experiments-root)   OVERRIDE_EXPERIMENTS_ROOT="$2"; shift 2 ;;
        --save-steps)         OVERRIDE_SAVE_STEPS="$2"; shift 2 ;;
        --optimizer-type)     OVERRIDE_OPTIMIZER_TYPE="$2"; shift 2 ;;
        *) echo "ERROR: Unknown option: $1"; exit 1 ;;
    esac
done

# ==================== Validate required params ====================
[[ -z "$MODEL" ]]   && echo "ERROR: --model required" && exit 1
[[ -z "$DATASET" ]] && echo "ERROR: --dataset required" && exit 1
[[ -z "$THR" ]]     && echo "ERROR: --threshold required" && exit 1

if [[ "$MODE" == "merge" ]]; then
    [[ -z "$RESUME" ]]     && echo "ERROR: merge mode requires --resume" && exit 1
    [[ -z "$MERGE_STEP" ]] && echo "ERROR: merge mode requires --merge-step" && exit 1
fi

# ==================== Read YAML configs via Python ====================
read_yaml_section() {
    # Usage: read_yaml_section <file> <key>
    # Outputs: VAR=VALUE lines for eval
    python3 -c "
import yaml, sys, os
with open('$1') as f:
    data = yaml.safe_load(f)
key = '$2'
if key:
    data = data.get(key)
    if data is None:
        print(f'echo \"ERROR: key \\\"$2\\\" not found in $1\"; exit 1', file=sys.stderr)
        sys.exit(1)
if isinstance(data, dict):
    for k, v in data.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                print(f'{k2}={os.path.expandvars(str(v2))}')
        else:
            print(f'{k}={os.path.expandvars(str(v))}')
"
}

read_yaml_flat() {
    # Read all nested values from defaults.yaml as flat key=value
    python3 -c "
import yaml, os
with open('$1') as f:
    data = yaml.safe_load(f)
for section, values in data.items():
    if isinstance(values, dict):
        for k, v in values.items():
            print(f'{k}={os.path.expandvars(str(v))}')
    else:
        print(f'{section}={os.path.expandvars(str(values))}')
"
}

# Validate model key exists
python3 -c "
import yaml, sys
with open('configs/models.yaml') as f:
    data = yaml.safe_load(f)
if '$MODEL' not in data:
    print(f'ERROR: model \"$MODEL\" not found in models.yaml. Available: {list(data.keys())}')
    sys.exit(1)
" || exit 1

# Validate dataset key exists
python3 -c "
import yaml, sys
with open('configs/datasets.yaml') as f:
    data = yaml.safe_load(f)
if '$DATASET' not in data:
    print(f'ERROR: dataset \"$DATASET\" not found in datasets.yaml. Available: {list(data.keys())}')
    sys.exit(1)
" || exit 1

# Load defaults (flat)
eval "$(read_yaml_flat configs/defaults.yaml)"

# Load model config
eval "$(read_yaml_section configs/models.yaml "$MODEL")"

# Load dataset config
eval "$(read_yaml_section configs/datasets.yaml "$DATASET")"

# ==================== Apply overrides ====================
OVERRIDES_CHANGED=""

if [[ -n "$EMBED_THR" ]]; then
    embed_lm_head_checkpoint_threshold="$EMBED_THR"
    OVERRIDES_CHANGED+="  embed_lm_head_checkpoint_threshold: ${EMBED_THR}\n"
fi
if [[ -n "$OVERRIDE_MAX_STEPS_NO_CKPT" ]]; then
    max_steps_without_checkpoint="$OVERRIDE_MAX_STEPS_NO_CKPT"
    OVERRIDES_CHANGED+="  max_steps_without_checkpoint: ${OVERRIDE_MAX_STEPS_NO_CKPT}\n"
fi
if [[ -n "$OVERRIDE_EARLY_INTERVAL" ]]; then
    early_interval="$OVERRIDE_EARLY_INTERVAL"
    OVERRIDES_CHANGED+="  early_interval: ${OVERRIDE_EARLY_INTERVAL}\n"
fi
if [[ -n "$OVERRIDE_SEED" ]]; then
    seed="$OVERRIDE_SEED"
    OVERRIDES_CHANGED+="  seed: ${OVERRIDE_SEED}\n"
fi
if [[ -n "$OVERRIDE_LR" ]]; then
    learning_rate="$OVERRIDE_LR"
    OVERRIDES_CHANGED+="  learning_rate: ${OVERRIDE_LR}\n"
fi
if [[ -n "$OVERRIDE_EPOCHS" ]]; then
    num_train_epochs="$OVERRIDE_EPOCHS"
    OVERRIDES_CHANGED+="  num_train_epochs: ${OVERRIDE_EPOCHS}\n"
fi
if [[ -n "$OVERRIDE_MAX_STEPS" ]]; then
    max_steps="$OVERRIDE_MAX_STEPS"
    OVERRIDES_CHANGED+="  max_steps: ${OVERRIDE_MAX_STEPS}\n"
fi
if [[ -n "$OVERRIDE_SAVE_STEPS" ]]; then
    save_steps="$OVERRIDE_SAVE_STEPS"
    OVERRIDES_CHANGED+="  save_steps: ${OVERRIDE_SAVE_STEPS}\n"
fi
if [[ -n "$OVERRIDE_OPTIMIZER_TYPE" ]]; then
    optimizer_type="$OVERRIDE_OPTIMIZER_TYPE"
    OVERRIDES_CHANGED+="  optimizer_type: ${OVERRIDE_OPTIMIZER_TYPE}\n"
fi

# ==================== Construct run_name ====================
RUN_NAME="${MODE}__${MODEL}__${DATASET}__thr${THR}"

# orig with resume: extract step from path
if [[ "$MODE" == "orig" && -n "$RESUME" ]]; then
    RESUME_STEP=$(basename "$RESUME" | grep -oP '\d+' | tail -1)
    [[ -n "$RESUME_STEP" ]] && RUN_NAME+="__resume${RESUME_STEP}"
fi

# merge: append source step
[[ "$MODE" == "merge" && -n "$MERGE_STEP" ]] && RUN_NAME+="__step${MERGE_STEP}"

# Non-default override tags (every override must appear in the name)
[[ -n "$NO_LOAD_OPT" ]] && RUN_NAME+="__noopt"
[[ -n "$OVERRIDE_EARLY_INTERVAL" ]] && RUN_NAME+="__ei${OVERRIDE_EARLY_INTERVAL}"
[[ -n "$EMBED_THR" ]] && RUN_NAME+="__embthr${EMBED_THR}"
[[ -n "$OVERRIDE_MAX_STEPS_NO_CKPT" ]] && RUN_NAME+="__maxnockpt${OVERRIDE_MAX_STEPS_NO_CKPT}"
[[ -n "$OVERRIDE_SEED" && "$OVERRIDE_SEED" != "100" ]] && RUN_NAME+="__seed${OVERRIDE_SEED}"
[[ -n "$OVERRIDE_LR" ]] && RUN_NAME+="__lr${OVERRIDE_LR}"
[[ -n "$OVERRIDE_EPOCHS" ]] && RUN_NAME+="__ep${OVERRIDE_EPOCHS}"
[[ -n "$OVERRIDE_MAX_STEPS" ]] && RUN_NAME+="__maxsteps${OVERRIDE_MAX_STEPS}"
[[ -n "$OVERRIDE_SAVE_STEPS" ]] && RUN_NAME+="__save${OVERRIDE_SAVE_STEPS}"
[[ -n "$OVERRIDE_OPTIMIZER_TYPE" ]] && RUN_NAME+="__opt${OVERRIDE_OPTIMIZER_TYPE}"

# Timestamp
RUN_NAME+="__$(date +%Y%m%d_%H%M)"

# ==================== Set experiments root ====================
if [[ -n "$OVERRIDE_EXPERIMENTS_ROOT" ]]; then
    EXPERIMENTS_ROOT="$OVERRIDE_EXPERIMENTS_ROOT"
elif [[ "$MODE" == "merge" ]]; then
    EXPERIMENTS_ROOT="$LAYERCHECK_MERGED_ROOT"
else
    EXPERIMENTS_ROOT="$LAYERCHECK_EXPERIMENTS_ROOT"
fi

EXP_DIR="${EXPERIMENTS_ROOT}/${RUN_NAME}"

# ==================== Display config ====================
echo "============================================================"
echo "Experiment: ${RUN_NAME}"
echo "Output:     ${EXP_DIR}/"
echo "Mode:       ${MODE}"
echo ""
echo "--- Changed Parameters (frequently tuned) ---"
echo "  model:                ${MODEL} (${model_name_or_path})"
echo "  dataset:              ${DATASET}"
echo "  checkpoint_threshold: ${THR}"
[[ -n "$RESUME" ]] && echo "  resume:               ${RESUME}"
[[ -n "$MERGE_STEP" ]] && echo "  merge_step:           ${MERGE_STEP}"
[[ -n "$NO_LOAD_OPT" ]] && echo "  no_load_optimizer:    true (optimizer will restart from zero momentum)"
echo ""
if [[ -n "$OVERRIDES_CHANGED" ]]; then
    echo "--- Changed Parameters (differ from defaults) ---"
    echo -e "$OVERRIDES_CHANGED"
fi
echo "--- Default Parameters (unchanged) ---"
echo "  bf16: ${bf16}, num_train_epochs: ${num_train_epochs}, learning_rate: ${learning_rate}"
echo "  lr_scheduler_type: ${lr_scheduler_type}, weight_decay: ${weight_decay}"
echo "  gradient_accumulation_steps: ${gradient_accumulation_steps}, seed: ${seed}"
echo "  max_seq_length: ${max_seq_length}, save_steps: ${save_steps}"
echo "  batch_size: ${batch_size}, optimizer: ${optimizer_type}"
echo "============================================================"

# ==================== Save metadata ====================
mkdir -p "${EXP_DIR}/meta"
cp configs/defaults.yaml "${EXP_DIR}/meta/"

# ==================== Build command ====================
CMD="accelerate launch --config_file \"${config_file}\" trainSFT.py"

# Experiment identity
CMD+=" --run_name \"${RUN_NAME}\""
CMD+=" --experiments_root \"${EXPERIMENTS_ROOT}\""

# Model
CMD+=" --model_name_or_path \"${model_name_or_path}\""
CMD+=" --layer_num ${layer_num}"
CMD+=" --model_ties_embeddings ${model_ties_embeddings}"

# Dataset
CMD+=" --dataset_name \"${dataset_name}\""
CMD+=" --dataset_path \"${dataset_path}\""
CMD+=" --dataset_key \"${DATASET}\""
CMD+=" --per_device_train_batch_size ${batch_size}"
CMD+=" --per_device_eval_batch_size ${batch_size}"

# Optimizer
CMD+=" --optimizer_type ${optimizer_type}"
CMD+=" --checkpoint_threshold ${THR}"
CMD+=" --max_steps_without_checkpoint ${max_steps_without_checkpoint}"
CMD+=" --only_rank0 ${only_rank0}"
[[ -n "$EMBED_THR" ]] && CMD+=" --embed_lm_head_checkpoint_threshold ${EMBED_THR}"

# Layer checkpoint
CMD+=" --should_save_steps_before ${should_save_steps_before}"
CMD+=" --early_interval ${early_interval}"

# Data
CMD+=" --splits \"${splits}\""
CMD+=" --dataset_text_field \"${dataset_text_field}\""
CMD+=" --chat_template_format \"${chat_template_format}\""
CMD+=" --max_seq_length ${max_seq_length}"
CMD+=" --add_special_tokens ${add_special_tokens}"
CMD+=" --append_concat_token ${append_concat_token}"
CMD+=" --packing ${packing}"

# Training
CMD+=" --bf16 ${bf16}"
CMD+=" --num_train_epochs ${num_train_epochs}"
CMD+=" --learning_rate ${learning_rate}"
CMD+=" --lr_scheduler_type ${lr_scheduler_type}"
CMD+=" --weight_decay ${weight_decay}"
CMD+=" --warmup_ratio ${warmup_ratio}"
CMD+=" --gradient_accumulation_steps ${gradient_accumulation_steps}"
CMD+=" --gradient_checkpointing ${gradient_checkpointing}"
CMD+=" --max_grad_norm ${max_grad_norm}"
CMD+=" --seed ${seed}"
[[ -n "$OVERRIDE_MAX_STEPS" ]] && CMD+=" --max_steps ${OVERRIDE_MAX_STEPS}"

# Logging
CMD+=" --logging_steps ${logging_steps}"
CMD+=" --log_level ${log_level}"
CMD+=" --logging_strategy ${logging_strategy}"
CMD+=" --save_strategy ${save_strategy}"
CMD+=" --save_steps ${save_steps}"
CMD+=" --eval_strategy ${eval_strategy}"
CMD+=" --eval_steps ${eval_steps}"
CMD+=" --report_to ${report_to}"

# Runtime
CMD+=" --use_reentrant ${use_reentrant}"
CMD+=" --use_flash_attn ${use_flash_attn}"

# Resume
[[ -n "$RESUME" ]] && CMD+=" --resume_from_checkpoint \"${RESUME}\""
[[ -n "$NO_LOAD_OPT" ]] && CMD+=" --no_load_optimizer true"

# Save launch command
echo "$CMD" > "${EXP_DIR}/meta/launch_command.sh"

# ==================== Resource knobs ====================
# With the pinned dependency set from the `Tian` env (transformers 4.51.3,
# datasets 3.5.1, deepspeed 0.17.4), num_proc=32 runs fine on both qc-a100
# and a100 — matches the original notebook-driven workflow. Override any of
# these in the shell before calling run.sh if a specific partition misbehaves.
: "${HF_MAP_NUM_PROC:=32}"              # HF datasets .map(num_proc=...) per rank
: "${TOKENIZERS_PARALLELISM:=false}"    # standard HF advice for multi-proc training
: "${TORCH_COMPILE_DISABLE:=1}"         # trainSFT.py does not call torch.compile
: "${TORCHINDUCTOR_COMPILE_THREADS:=1}" # harmless when torch.compile is off
: "${WANDB_PROJECT:=huggingface}"    # HF Trainer reads this when report_to=wandb
export HF_MAP_NUM_PROC TOKENIZERS_PARALLELISM
export TORCH_COMPILE_DISABLE TORCHINDUCTOR_COMPILE_THREADS
export WANDB_PROJECT

echo "[resource] HF_MAP_NUM_PROC=${HF_MAP_NUM_PROC}, TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM}"

# ==================== Launch ====================
LOG_FILE="${EXP_DIR}/logs/train.log"
mkdir -p "$(dirname "$LOG_FILE")"
eval "$CMD" 2>&1 | tee "$LOG_FILE"
EXIT_CODE=${PIPESTATUS[0]}

# ==================== Post-training extraction ====================
if [[ $EXIT_CODE -eq 0 ]]; then
    echo ""
    echo "Training completed. Extracting results..."
    python3 "${SCRIPT_DIR}/tools/extract_results.py" "${EXP_DIR}"
else
    echo ""
    echo "Training failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE
