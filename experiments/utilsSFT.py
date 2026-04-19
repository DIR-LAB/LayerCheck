import os
from enum import Enum

import torch
from datasets import DatasetDict, load_dataset, load_from_disk

# Allow overriding HF datasets `num_proc` via env var. On clusters with tight
# per-user process limits (e.g. RCCS qc-a100 with ulimit -u=512), hardcoding
# num_proc=32 on every rank explodes (8 ranks * 32 = 256 workers just for
# dataset prep). Set HF_MAP_NUM_PROC=2 or 4 there.
HF_MAP_NUM_PROC = int(os.environ.get("HF_MAP_NUM_PROC", "32"))
from datasets.builder import DatasetGenerationError
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig

DEFAULT_CHATML_CHAT_TEMPLATE = "{% for message in messages %}\n{{'' + message['role'] + '\n' + message['content'] + '' + '\n'}}{% if loop.last and add_generation_prompt %}{{'assistant\n' }}{% endif %}{% endfor %}"
DEFAULT_ZEPHYR_CHAT_TEMPLATE = "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}\n{{ '\n'  + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '' }}\n{% endif %}\n{% endfor %}"
DEFAULT_LLAMA3_CHAT_TEMPLATE = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"

class Llama3SpecialTokens(str, Enum):
    user = "<|start_header_id|>user<|end_header_id|>"
    assistant = "<|start_header_id|>assistant<|end_header_id|>"
    system = "<|start_header_id|>system<|end_header_id|>"
    eos_token = "<|eot_id|>"
    bos_token = "<|begin_of_text|>"
    pad_token = "<pad>"

    @classmethod
    def list(cls):
        return [c.value for c in cls]

class ZephyrSpecialTokens(str, Enum):
    user = ""
    assistant = ""
    system = ""
    eos_token = "</s>"
    bos_token = "<s>"
    pad_token = "<pad>"

    @classmethod
    def list(cls):
        return [c.value for c in cls]

class ChatmlSpecialTokens(str, Enum):
    user = "user"
    assistant = "assistant"
    system = "system"
    eos_token = ""
    bos_token = "<s>"
    pad_token = "<pad>"

    @classmethod
    def list(cls):
        return [c.value for c in cls]

def format_sft(example):
    # 处理为空的 instruction, input, output
    instruction = example.get("instruction", "")
    if instruction:
        instruction = instruction.strip()

    user_input = example.get("input", "")
    if user_input:
        user_input = user_input.strip()

    output = example.get("output", "")
    if output:
        output = output.strip()

    # 构建 prompt
    prompt = instruction
    if user_input:
        prompt += "\n\n" + user_input

    # 创建标准的消息格式
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": output}
    ]
    # print(messages[0])
    return {"messages": messages}

def format_conversations(example):
    """
    处理 conversations 格式的数据
    输入格式: {"system": "...", "conversations": [{"from": "user", "value": "..."}, {"from": "assistant", "value": "..."}]}
    输出格式: {"messages": [{"role": "system/user/assistant", "content": "..."}]}
    """
    messages = []
    
    # 添加 system 消息（如果存在）
    if "system" in example and example["system"]:
        system_content = example["system"].strip()
        if system_content:
            messages.append({"role": "system", "content": system_content})
    
    # 转换 conversations 为 messages
    if "conversations" in example:
        for conv in example["conversations"]:
            role = conv.get("from", "")
            content = conv.get("value", "")
            
            # 将 "from" 映射到 "role"
            if role == "user":
                messages.append({"role": "user", "content": content})
            elif role == "assistant":
                messages.append({"role": "assistant", "content": content})
            elif role == "system":
                messages.append({"role": "system", "content": content})
    
    return {"messages": messages}

def create_wikitext_datasets(tokenizer, data_args, training_args, apply_chat_template=False, use_sft_format=False, use_conversations_format=False):

    # 1. 先加载原始数据集
    raw_datasets = DatasetDict()
    for split in data_args.splits.split(","):
        # dataset = load_dataset(data_args.dataset_name, 'all-processed', cache_dir=data_args.dataset_path, split=split)
        dataset = load_dataset(data_args.dataset_name, "wikitext-2-raw-v1", cache_dir=data_args.dataset_path, split=split)
        raw_datasets[split.strip()] = dataset

    # 检查数据集列名
    column_names = raw_datasets["train"].column_names
    print(f"Dataset columns: {column_names}")

    # Conversations 格式化（处理 system + conversations 列）
    if use_conversations_format and "conversations" in column_names:
        # 动态获取需要删除的列
        columns_to_remove = [col for col in ["system", "conversations", "__index_level_0__"]
                           if col in column_names]
        raw_datasets = raw_datasets.map(
            format_conversations,
            remove_columns=columns_to_remove,
        )
    # SFT格式化
    elif use_sft_format and "instruction" in column_names:
        # 动态获取需要删除的列，只删除存在的列
        columns_to_remove = [col for col in ["instruction", "input", "output", "__index_level_0__"]
                           if col in column_names]
        raw_datasets = raw_datasets.map(
            format_sft,
            remove_columns=columns_to_remove,
        )

    # 如果数据集有 "text" 列但没有 "content" 列，将 "text" 重命名为 "content"
    column_names = raw_datasets["train"].column_names
    if "text" in column_names and "content" not in column_names:
        raw_datasets = raw_datasets.rename_column("text", "content")
        print("Renamed 'text' column to 'content'")

    # 2. 应用 chat template
    if apply_chat_template and "messages" in raw_datasets["train"].column_names:
        def preprocess(samples):
            batch = [tokenizer.apply_chat_template(conv, tokenize=False) for conv in samples["messages"]]
            return {"content": batch}
        # 保存原始列名以便后续删除
        columns_before_chat = raw_datasets["train"].column_names
        raw_datasets = raw_datasets.map(
            preprocess,
            batched=True,
            remove_columns=columns_before_chat,
            num_proc=HF_MAP_NUM_PROC,
        )

    # 3. tokenize 成 input_ids
    def tokenize_function(samples):
        result = tokenizer(
            samples["content"],
            truncation=True,
            max_length=data_args.max_seq_length,
            padding=False,
        )
        return result

    # 保存tokenize前的列名以便删除
    columns_before_tokenize = raw_datasets["train"].column_names
    raw_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=columns_before_tokenize,
        num_proc=HF_MAP_NUM_PROC,
    )

    def is_non_empty(example):
        if "input_ids" not in example:
            return False
        if isinstance(example["input_ids"], list):
            if len(example["input_ids"]) == 0:
                return False
        else:
            # datasets 有时是 pyarrow 数组
            if int(len(example["input_ids"])) == 0:
                return False
        if "attention_mask" in example:
            # attention_mask 里至少有一个 1
            return any(x == 1 for x in example["attention_mask"])
        # 没有 attention_mask 也允许，但只要至少有 token
        return True

    raw_datasets = raw_datasets.filter(is_non_empty, num_proc=HF_MAP_NUM_PROC)

    train_data = raw_datasets["train"]
    valid_data = raw_datasets.get("test", None)
    if valid_data is None:
        raw_datasets = raw_datasets["train"].train_test_split(test_size=0.1)
        train_data = raw_datasets["train"]
        valid_data = raw_datasets["test"]


    print(f"Size of the train set: {len(train_data)}. Size of the validation set: {len(valid_data)}")
    print(f"A sample of train dataset: {train_data[0]}")

    return train_data, valid_data

import time
import torch

def create_and_prepare_model(args, data_args, training_args):
    """
    Timed version with fine-grained breakdown.
    Goal: disambiguate:
      - HF shard loading time (storage + CPU deserialize)
      - tokenizer loading time
      - embedding resize time
      - any accidental GPU sync/copy time (usually near-zero here unless unsloth/quant does something)
    """

    def _is_main():
        try:
            import torch.distributed as dist
            return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:
            return True

    def _sync_cuda():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _log(msg):
        if _is_main():
            print(msg, flush=True)

    def _timer(name, t0, t1):
        _log(f"[MODEL-LOAD-TIMER] {name:<35s}: {t1 - t0:.2f}s")

    # ------------------- sanity info -------------------
    _log("\n" + "=" * 80)
    _log("[MODEL-LOAD-TIMER] create_and_prepare_model() breakdown")
    _log(f"[MODEL-LOAD-TIMER] bf16={training_args.bf16}  flash_attn={getattr(args,'use_flash_attn',False)}  "
         f"unsloth={getattr(args,'use_unsloth',False)}  4bit={getattr(args,'use_4bit_quantization',False)}  "
         f"8bit={getattr(args,'use_8bit_quantization',False)}")
    _log("=" * 80)

    t_total0 = time.time()

    # ------------------- optional unsloth import -------------------
    t0 = time.time()
    if getattr(args, "use_unsloth", False):
        from unsloth import FastLanguageModel
    t1 = time.time()
    _timer("import unsloth (if enabled)", t0, t1)

    # ------------------- bnb / quant config -------------------
    bnb_config = None
    quant_storage_dtype = None

    t0 = time.time()
    if getattr(args, "use_4bit_quantization", False):
        from transformers import BitsAndBytesConfig

        compute_dtype = getattr(torch, args.bnb_4bit_compute_dtype)
        quant_storage_dtype = getattr(torch, args.bnb_4bit_quant_storage_dtype)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=args.use_4bit_quantization,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=args.use_nested_quant,
            bnb_4bit_quant_storage=quant_storage_dtype,
        )

        if compute_dtype == torch.float16:
            major, _ = torch.cuda.get_device_capability()
            if major >= 8:
                _log("=" * 80)
                _log("Your GPU supports bfloat16, you can accelerate training with --bf16")
                _log("=" * 80)

    elif getattr(args, "use_8bit_quantization", False):
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(load_in_8bit=args.use_8bit_quantization)
    t1 = time.time()
    _timer("build quantization config", t0, t1)

    # ------------------- distributed unsloth guard -------------------
    t0 = time.time()
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
        and getattr(args, "use_unsloth", False)
    ):
        raise NotImplementedError("Unsloth is not supported in distributed training")
    t1 = time.time()
    _timer("distributed checks", t0, t1)

    # ------------------- load model -------------------
    # NOTE: HF "Loading checkpoint shards" will appear here.
    t0 = time.time()
    _sync_cuda()
    t0s = time.time()

    if getattr(args, "use_unsloth", False):
        model, _ = FastLanguageModel.from_pretrained(
            model_name=args.model_name_or_path,
            cache_dir="",
            max_seq_length=data_args.max_seq_length,
            dtype=None,
            load_in_4bit=getattr(args, "use_4bit_quantization", False),
        )
        _log("[MODEL-LOAD-TIMER] use_unsloth=True")
    else:
        from transformers import AutoModelForCausalLM

        torch_dtype = torch.bfloat16 if training_args.bf16 else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            cache_dir="/lvs0/rccs-hpbdrt/minqiu/local_models",
            quantization_config=bnb_config,
            trust_remote_code=True,
            attn_implementation="flash_attention_2" if getattr(args, "use_flash_attn", False) else "eager",
            torch_dtype=torch_dtype,
        )

    _sync_cuda()
    t1s = time.time()
    _timer("from_pretrained (model weights)", t0s, t1s)

    t1 = time.time()
    _timer("load model (total section)", t0, t1)

    # ------------------- peft config creation (no actual injection here) -------------------
    peft_config = None
    t0 = time.time()
    if getattr(args, "use_peft_lora", False) and not getattr(args, "use_unsloth", False):
        from peft import LoraConfig
        peft_config = LoraConfig(
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            r=args.lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=args.lora_target_modules.split(",")
            if args.lora_target_modules != "all-linear"
            else args.lora_target_modules,
        )
    t1 = time.time()
    _timer("build peft_config (LoRA)", t0, t1)

    # ------------------- tokenizer + special tokens -------------------
    special_tokens = None
    chat_template = None

    t0 = time.time()
    if args.chat_template_format == "chatml":
        special_tokens = ChatmlSpecialTokens
        chat_template = DEFAULT_CHATML_CHAT_TEMPLATE
    elif args.chat_template_format == "zephyr":
        special_tokens = ZephyrSpecialTokens
        chat_template = DEFAULT_ZEPHYR_CHAT_TEMPLATE
    elif args.chat_template_format == "llama3":
        special_tokens = Llama3SpecialTokens
        chat_template = DEFAULT_LLAMA3_CHAT_TEMPLATE
    t1 = time.time()
    _timer("select chat template/special tokens", t0, t1)

    # load tokenizer
    t0 = time.time()
    from transformers import AutoTokenizer
    if special_tokens is not None:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            cache_dir="/lvs0/rccs-hpbdrt/minqiu/local_models",
            pad_token=special_tokens.pad_token.value,
            bos_token=special_tokens.bos_token.value,
            eos_token=special_tokens.eos_token.value,
            additional_special_tokens=special_tokens.list(),
            trust_remote_code=True,
            use_fast=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({'pad_token': '<pad>'})

        model.config.pad_token_id = tokenizer.pad_token_id
        tokenizer.chat_template = chat_template
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            cache_dir="/lvs0/rccs-hpbdrt/minqiu/local_models",
            trust_remote_code=True,
            use_fast=True,
        )
        tokenizer.pad_token = tokenizer.eos_token
        _log("[MODEL-LOAD-TIMER] special_tokens is None")
    t1 = time.time()
    _timer("load tokenizer", t0, t1)

    # ------------------- resize embeddings (can touch GPU if model already on GPU; usually CPU here) -------------------
    t0 = time.time()
    _sync_cuda()
    t0s = time.time()
    if special_tokens is not None:
        # NOTE: this can be expensive on big models; and if model is on GPU it will sync/copy.
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8, mean_resizing=False)
    _sync_cuda()
    t1s = time.time()
    _timer("resize_token_embeddings (if any)", t0s, t1s)
    t1 = time.time()
    _timer("embedding resize (total section)", t0, t1)

    # ------------------- unsloth peft injection (may add work) -------------------
    t0 = time.time()
    if getattr(args, "use_unsloth", False):
        model = FastLanguageModel.get_peft_model(
            model,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            r=args.lora_r,
            target_modules=args.lora_target_modules.split(",")
            if args.lora_target_modules != "all-linear"
            else args.lora_target_modules,
            use_gradient_checkpointing=training_args.gradient_checkpointing,
            random_state=training_args.seed,
            max_seq_length=data_args.max_seq_length,
        )
    t1 = time.time()
    _timer("unsloth get_peft_model (if enabled)", t0, t1)

    # ------------------- total -------------------
    _sync_cuda()
    t_total1 = time.time()
    _log("-" * 80)
    _log(f"[MODEL-LOAD-TIMER] TOTAL create_and_prepare_model: {t_total1 - t_total0:.2f}s")
    _log("-" * 80 + "\n")

    return model, peft_config, tokenizer


def format_openthoughts(example):
    """
    处理 OpenThoughts 格式的数据
    输入格式: {"system": "...", "conversations": [{"from": "user", "value": "..."}, {"from": "assistant", "value": "..."}]}
    输出格式: {"messages": [{"role": "system/user/assistant", "content": "..."}]}
    
    OpenThoughts 数据集的特点:
    - system 包含关于思考过程的提示词（包含 <|begin_of_thought|> 等特殊标记说明）
    - assistant 的回复包含 <|begin_of_thought|>...<|end_of_thought|> 和 <|begin_of_solution|>...<|end_of_solution|> 结构
    """
    messages = []
    
    # 添加 system 消息（如果存在）
    if "system" in example and example["system"]:
        system_content = example["system"].strip()
        if system_content:
            messages.append({"role": "system", "content": system_content})
    
    # 转换 conversations 为 messages
    if "conversations" in example:
        for conv in example["conversations"]:
            role = conv.get("from", "")
            content = conv.get("value", "")
            
            # 清理内容中的多余空白
            if content:
                content = content.strip()
            
            # 将 "from" 映射到 "role"
            if role == "user":
                messages.append({"role": "user", "content": content})
            elif role == "assistant":
                messages.append({"role": "assistant", "content": content})
            elif role == "system":
                messages.append({"role": "system", "content": content})
    
    return {"messages": messages}


def create_OpenThoughts_datasets(tokenizer, data_args, training_args, apply_chat_template=False):
    """
    创建并预处理 OpenThoughts 数据集
    
    OpenThoughts 数据集特点:
    - 包含 system 和 conversations 两列
    - system: 包含思考过程的系统提示词
    - conversations: 包含 user/assistant 对话，assistant 回复带有结构化思考过程
    
    Args:
        tokenizer: 分词器
        data_args: 数据参数，需包含 dataset_name, dataset_path, splits, max_seq_length
        training_args: 训练参数
        apply_chat_template: 是否应用 chat template
    
    Returns:
        train_data, valid_data: 处理后的训练集和验证集
    """
    
    # 1. 加载原始数据集
    raw_datasets = DatasetDict()
    
    # 检查是否是 Arrow disk 格式（目录下有 dataset_info.json 或 state.json）
    is_arrow_format = False
    if data_args.dataset_path and os.path.exists(data_args.dataset_path):
        # 检查根目录或 split 子目录是否有 Arrow 格式标记文件
        if os.path.exists(os.path.join(data_args.dataset_path, "dataset_info.json")):
            is_arrow_format = True
        elif os.path.exists(os.path.join(data_args.dataset_path, "train", "dataset_info.json")):
            is_arrow_format = True
        elif os.path.exists(os.path.join(data_args.dataset_path, "state.json")):
            is_arrow_format = True
    
    for split in data_args.splits.split(","):
        split = split.strip()
        try:
            if is_arrow_format:
                # Arrow disk 格式：使用 load_from_disk
                split_path = os.path.join(data_args.dataset_path, split)
                if os.path.exists(split_path):
                    dataset = load_from_disk(split_path)
                else:
                    dataset = load_from_disk(data_args.dataset_path)
            else:
                # HuggingFace cache 格式：使用 load_dataset
                dataset = load_dataset(
                    data_args.dataset_name, 
                    "default",
                    cache_dir=data_args.dataset_path, 
                    split=split
                )
        except Exception as e:
            print(f"Warning: Error loading split '{split}': {e}")
            # 如果指定的 split 不存在，尝试只加载 train
            if split != "train":
                print(f"Falling back to 'train' split...")
                dataset = load_dataset(
                    data_args.dataset_name,
                    "default",
                    cache_dir=data_args.dataset_path,
                    split="train"
                )
            else:
                raise RuntimeError(f"Cannot load dataset {data_args.dataset_name}: {e}")
        raw_datasets[split] = dataset
    
    # 检查数据集列名
    column_names = raw_datasets["train"].column_names
    print(f"OpenThoughts Dataset columns: {column_names}")
    print(f"Dataset size: {len(raw_datasets['train'])}")
    
    # 2. 格式化：将 system + conversations 转换为 messages 格式
    if "conversations" in column_names:
        # 动态获取需要删除的列
        columns_to_remove = [col for col in ["system", "conversations", "__index_level_0__"]
                           if col in column_names]
        raw_datasets = raw_datasets.map(
            format_openthoughts,
            remove_columns=columns_to_remove,
            num_proc=HF_MAP_NUM_PROC,
            desc="Formatting OpenThoughts conversations"
        )
        print("Converted conversations format to messages format")
    else:
        raise ValueError("OpenThoughts dataset must contain 'conversations' column")
    
    # 3. 应用 chat template（如果需要）
    if apply_chat_template and "messages" in raw_datasets["train"].column_names:
        def preprocess(samples):
            batch = []
            for conv in samples["messages"]:
                try:
                    text = tokenizer.apply_chat_template(conv, tokenize=False)
                    batch.append(text)
                except Exception as e:
                    print(f"Error applying chat template: {e}")
                    # 回退：直接拼接内容
                    text = ""
                    for msg in conv:
                        text += f"{msg['role']}: {msg['content']}\n"
                    batch.append(text)
            return {"content": batch}
        
        # 保存原始列名以便后续删除
        columns_before_chat = raw_datasets["train"].column_names
        raw_datasets = raw_datasets.map(
            preprocess,
            batched=True,
            remove_columns=columns_before_chat,
            num_proc=HF_MAP_NUM_PROC,
            desc="Applying chat template"
        )
        print("Applied chat template")
    elif "messages" in raw_datasets["train"].column_names:
        # 不使用 chat template，直接拼接 messages
        def concat_messages(samples):
            batch = []
            for conv in samples["messages"]:
                text = ""
                for msg in conv:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    text += f"<|{role}|>\n{content}\n"
                batch.append(text)
            return {"content": batch}
        
        columns_before = raw_datasets["train"].column_names
        raw_datasets = raw_datasets.map(
            concat_messages,
            batched=True,
            remove_columns=columns_before,
            num_proc=HF_MAP_NUM_PROC,
            desc="Concatenating messages"
        )
        print("Concatenated messages without chat template")
    
    # 4. Tokenize
    def tokenize_function(samples):
        result = tokenizer(
            samples["content"],
            truncation=True,
            max_length=data_args.max_seq_length,
            padding=False,
        )
        return result
    
    columns_before_tokenize = raw_datasets["train"].column_names
    raw_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=columns_before_tokenize,
        num_proc=HF_MAP_NUM_PROC,
        desc="Tokenizing"
    )
    
    # 5. 过滤空样本
    def is_non_empty(example):
        if "input_ids" not in example:
            return False
        if isinstance(example["input_ids"], list):
            if len(example["input_ids"]) == 0:
                return False
        else:
            if int(len(example["input_ids"])) == 0:
                return False
        if "attention_mask" in example:
            return any(x == 1 for x in example["attention_mask"])
        return True
    
    raw_datasets = raw_datasets.filter(is_non_empty, num_proc=HF_MAP_NUM_PROC, desc="Filtering empty samples")
    
    # 6. 分割训练集和验证集
    train_data = raw_datasets["train"]
    valid_data = raw_datasets.get("test", raw_datasets.get("validation", None))
    
    if valid_data is None:
        # 如果没有验证集，从训练集中分割
        raw_datasets = raw_datasets["train"].train_test_split(test_size=0.05, seed=42)
        train_data = raw_datasets["train"]
        valid_data = raw_datasets["test"]
    
    print(f"Size of the train set: {len(train_data)}. Size of the validation set: {len(valid_data)}")
    print(f"A sample of train dataset (first 500 chars of decoded input): ")
    sample_text = tokenizer.decode(train_data[0]["input_ids"][:200])
    print(f"{sample_text}...")
    
    return train_data, valid_data


def format_medqa(example):
    """
    处理 MedQA 格式的数据
    输入格式: {"instruction": "...", "input": "...", "output": "..."}
    输出格式: {"messages": [{"role": "system/user/assistant", "content": "..."}]}
    
    MedQA 数据集特点:
    - instruction: 系统指令（如 "If you are a doctor, please answer the medical questions..."）
    - input: 患者的问题描述
    - output: 医生的回复
    """
    messages = []
    
    # 获取各字段
    instruction = example.get("instruction", "")
    if instruction:
        instruction = instruction.strip()
    
    user_input = example.get("input", "")
    if user_input:
        user_input = user_input.strip()
    
    output = example.get("output", "")
    if output:
        output = output.strip()
    
    # 将 instruction 作为 system message（如果存在且非空）
    if instruction:
        messages.append({"role": "system", "content": instruction})
    
    # 将 input 作为 user message
    if user_input:
        messages.append({"role": "user", "content": user_input})
    
    # 将 output 作为 assistant message
    if output:
        messages.append({"role": "assistant", "content": output})
    
    return {"messages": messages}


def create_medqa_datasets(tokenizer, data_args, training_args, apply_chat_template=False):
    """
    创建并预处理 MedQA 数据集
    
    MedQA 数据集特点:
    - 包含 instruction, input, output 三列
    - instruction: 系统指令（通常是 "If you are a doctor, please answer the medical questions..."）
    - input: 患者的问题描述
    - output: 医生/模型的回复
    
    Args:
        tokenizer: 分词器
        data_args: 数据参数，需包含 dataset_name, dataset_path, splits, max_seq_length
        training_args: 训练参数
        apply_chat_template: 是否应用 chat template
    
    Returns:
        train_data, valid_data: 处理后的训练集和验证集
    """
    
    # 1. 加载原始数据集
    raw_datasets = DatasetDict()
    
    # 检查是否是 Arrow disk 格式
    is_arrow_format = False
    if data_args.dataset_path and os.path.exists(data_args.dataset_path):
        if os.path.exists(os.path.join(data_args.dataset_path, "dataset_info.json")):
            is_arrow_format = True
        elif os.path.exists(os.path.join(data_args.dataset_path, "train", "dataset_info.json")):
            is_arrow_format = True
        elif os.path.exists(os.path.join(data_args.dataset_path, "state.json")):
            is_arrow_format = True
    
    for split in data_args.splits.split(","):
        split = split.strip()
        try:
            if is_arrow_format:
                # Arrow disk 格式：使用 load_from_disk
                split_path = os.path.join(data_args.dataset_path, split)
                if os.path.exists(split_path):
                    dataset = load_from_disk(split_path)
                else:
                    dataset = load_from_disk(data_args.dataset_path)
            else:
                # HuggingFace cache 格式：使用 load_dataset
                dataset = load_dataset(
                    data_args.dataset_name, 
                    "all-processed",
                    cache_dir=data_args.dataset_path, 
                    split=split
                )
        except Exception as e:
            print(f"Warning: Error loading split '{split}': {e}")
            if split != "train":
                print(f"Falling back to 'train' split...")
                dataset = load_dataset(
                    data_args.dataset_name,
                    "all-processed",
                    cache_dir=data_args.dataset_path,
                    split="train"
                )
            else:
                raise RuntimeError(f"Cannot load dataset {data_args.dataset_name}: {e}")
        raw_datasets[split] = dataset
    
    # 检查数据集列名
    column_names = raw_datasets["train"].column_names
    print(f"MedQA Dataset columns: {column_names}")
    print(f"Dataset size: {len(raw_datasets['train'])}")
    
    # 2. 格式化：将 instruction + input + output 转换为 messages 格式
    if "instruction" in column_names or "input" in column_names or "output" in column_names:
        columns_to_remove = [col for col in ["instruction", "input", "output", "__index_level_0__"]
                           if col in column_names]
        raw_datasets = raw_datasets.map(
            format_medqa,
            remove_columns=columns_to_remove,
            num_proc=HF_MAP_NUM_PROC,
            desc="Formatting MedQA data"
        )
        print("Converted MedQA format to messages format")
    else:
        raise ValueError("MedQA dataset must contain 'instruction', 'input', or 'output' columns")
    
    # 3. 应用 chat template（如果需要）
    if apply_chat_template and "messages" in raw_datasets["train"].column_names:
        def preprocess(samples):
            batch = []
            for conv in samples["messages"]:
                try:
                    text = tokenizer.apply_chat_template(conv, tokenize=False)
                    batch.append(text)
                except Exception as e:
                    print(f"Error applying chat template: {e}")
                    # 回退：直接拼接内容
                    text = ""
                    for msg in conv:
                        text += f"{msg['role']}: {msg['content']}\n"
                    batch.append(text)
            return {"content": batch}
        
        columns_before_chat = raw_datasets["train"].column_names
        raw_datasets = raw_datasets.map(
            preprocess,
            batched=True,
            remove_columns=columns_before_chat,
            num_proc=HF_MAP_NUM_PROC,
            desc="Applying chat template"
        )
        print("Applied chat template")
    elif "messages" in raw_datasets["train"].column_names:
        # 不使用 chat template，直接拼接 messages
        def concat_messages(samples):
            batch = []
            for conv in samples["messages"]:
                text = ""
                for msg in conv:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    text += f"<|{role}|>\n{content}\n"
                batch.append(text)
            return {"content": batch}
        
        columns_before = raw_datasets["train"].column_names
        raw_datasets = raw_datasets.map(
            concat_messages,
            batched=True,
            remove_columns=columns_before,
            num_proc=HF_MAP_NUM_PROC,
            desc="Concatenating messages"
        )
        print("Concatenated messages without chat template")
    
    # 4. Tokenize
    def tokenize_function(samples):
        result = tokenizer(
            samples["content"],
            truncation=True,
            max_length=data_args.max_seq_length,
            padding=False,
        )
        return result
    
    columns_before_tokenize = raw_datasets["train"].column_names
    raw_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=columns_before_tokenize,
        num_proc=HF_MAP_NUM_PROC,
        desc="Tokenizing"
    )
    
    # 5. 过滤空样本
    def is_non_empty(example):
        if "input_ids" not in example:
            return False
        if isinstance(example["input_ids"], list):
            if len(example["input_ids"]) == 0:
                return False
        else:
            if int(len(example["input_ids"])) == 0:
                return False
        if "attention_mask" in example:
            return any(x == 1 for x in example["attention_mask"])
        return True
    
    raw_datasets = raw_datasets.filter(is_non_empty, num_proc=HF_MAP_NUM_PROC, desc="Filtering empty samples")
    
    # 6. 分割训练集和验证集
    train_data = raw_datasets["train"]
    valid_data = raw_datasets.get("test", raw_datasets.get("validation", None))
    
    if valid_data is None:
        # 如果没有验证集，从训练集中分割 5%
        raw_datasets = raw_datasets["train"].train_test_split(test_size=0.05, seed=42)
        train_data = raw_datasets["train"]
        valid_data = raw_datasets["test"]
    
    print(f"Size of the train set: {len(train_data)}. Size of the validation set: {len(valid_data)}")
    print(f"A sample of train dataset (first 200 tokens decoded): ")
    sample_text = tokenizer.decode(train_data[0]["input_ids"][:200])
    print(f"{sample_text}...")
    
    return train_data, valid_data