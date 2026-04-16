# StreamCheck

**StreamCheck** is a research-driven framework for **efficient and fault-tolerant checkpointing in Large Language Model (LLM) training**.  
Instead of periodically saving the entire model and optimizer states, StreamCheck introduces **layer-wise streaming checkpointing**, which selectively saves only the layers that undergo significant updates. This reduces storage costs, improves I/O efficiency, and accelerates recovery while preserving training effectiveness.

---

## Key Features

- **Selective Layer Checkpointing**  
  Dynamically identifies and stores layers with significant updates, minimizing redundant storage.

- **Streaming-Friendly I/O**  
  Uses lightweight and incremental checkpoint operations to reduce contention between training and I/O.

- **Compatibility with Distributed Training**  
  Works with **DeepSpeed ZeRO-3**, and HuggingFace `Trainer` integration.

- **Quick Recovery**  
  With the LLMTailor tool inside of the StreamCheck, streaming checkpoints can be merged into one checkpoint quickly.

- **Optimizer State Handling**  
  Tracks layer-wise optimizer states (e.g., Adam momentum/variance) and reconstructs them efficiently during recovery.

---

## LLMTailor Integration

**StreamCheck** includes a companion tool, **LLMTailor**, designed for **layer-wise slicing and merging of LLMs and their optimizer states**.  
LLMTailor enables:

- Cutting and reassembling LLM checkpoints at the **layer granularity**.  
- Handling auxiliary layers (e.g., embeddings, `lm_head`, norms) consistently across different checkpoints.  
- Supporting **multi-GPU / ZeRO sharded optimizer states** during merging.  
- YAML-based configuration for flexible merge/cut planning.  

This makes LLMTailor useful not only for StreamCheck’s partial checkpoint recovery but also for **model surgery tasks** such as merging experts, splitting layers, or building Frankenstein checkpoints.

---


## Getting Started

### Installation

```bash
git clone https://github.com/your-org/StreamCheck.git
cd StreamCheck

# Install dependencies
pip install -r requirements.txt
```
> **Note:** For LLMTailor, ensure you have PyTorch and pydantic==2.9.2

## Usage

**Attention:** Before using it, please comment this line in the deepspeed.py. You can find this line in path-to-your-python/site-packages/transformers/integrations/deepspeed.py

```python
trainer.optimizer = None  # important for when deepspeed_init is used as re-init
```

An example with Training with StreamCheck (HuggingFace + DeepSpeed):

```bash
accelerate launch --config_file "experiments/configs/deepspeed_config_z3_qlora.yaml"  StreamingCheck/experiments/trainSFT.py \
--model_name_or_path "Qwen/Qwen2.5-7B" \
--dataset_name "ccdv/pubmed-summarization" \
--dataset_path "local_datasets/pubmed-summarization" \
--output_dir "Qwen2.5-7B-test1" \
--splits "train" \
--dataset_text_field "article" \
--chat_template_format "none" \
--max_seq_length 2048 \
--bf16 True \
--num_train_epochs 1 \
--learning_rate 1e-5 \
--lr_scheduler_type "linear" \
--weight_decay 1e-5 \
--warmup_ratio 0.0 \
--gradient_accumulation_steps 2 \
--gradient_checkpointing True \
--max_grad_norm 1.0 \
--per_device_train_batch_size 2 \
--per_device_eval_batch_size 4 \
--logging_steps 10 \
--log_level "info" \
--logging_strategy "steps" \
--save_strategy "steps" \
--save_steps 100 \
--eval_strategy "steps" \
--eval_steps 100 \
--add_special_tokens False \
--append_concat_token False \
--packing True \
--use_reentrant True \
--use_flash_attn False \
--seed 100 \
--use_peft_lora False \
--lora_r 8 \
--lora_alpha 16 \
--lora_dropout 0.1 \
--lora_target_modules "all-linear" \
--use_4bit_quantization False \
--use_nested_quant False \
--bnb_4bit_compute_dtype "bfloat16" \
--bnb_4bit_quant_storage_dtype "bfloat16"
```

The config of StreamingCheck are in the file: trainLLM.py, especially the config of the revised optimizer:

```python
optimizer = AdamX(
    param_groups,
    lr=1e-5,
    layer_num=28,
    K=100.0,
    threshold_end=1e-5,
    layers_to_checkpoint=[], 
    update_log_path="logs/updates.jsonl",
    thr_log_path="logs/thr.jsonl",
    flag_log_path="logs/flags.jsonl",
    only_rank0=True,
)
```

Select layers & Merge with LLMTailor:

```bash
python LLMTailor/examples/start_merge.py
```
