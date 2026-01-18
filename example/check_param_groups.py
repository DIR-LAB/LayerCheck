"""
Check parameter groups between merged model and checkpoint
"""
import torch
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import defaultdict
import re

def get_parameter_groups_info(model, weight_decay=0.01):
    """Same as your get_parameter_groups but returns info instead"""
    no_decay = ["bias", "layernorm", "Layer_norm", "norm"]

    no_decay_dict = defaultdict(lambda: {"params": [], "names": []})
    layer_decay_dict = defaultdict(lambda: {"params": [], "names": []})

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Match layer pattern
        match = re.search(r'(?:^|\.)(layers\.(\d+))\.', name)
        layer_key = int(match.group(2)) if match else name

        # Check if parameter should have weight decay
        if any(nd in name for nd in no_decay):
            no_decay_dict[layer_key]["params"].append(param)
            no_decay_dict[layer_key]["names"].append(name)
        else:
            layer_decay_dict[layer_key]["params"].append(param)
            layer_decay_dict[layer_key]["names"].append(name)

    # Count groups
    param_groups_info = []

    def sort_keys(x):
        return (isinstance(x, int), x)

    # No decay groups
    sorted_keys = sorted(no_decay_dict.keys(), key=sort_keys)
    for key in sorted_keys:
        if no_decay_dict[key]["params"]:
            param_groups_info.append({
                "type": "no_decay",
                "layer": key,
                "num_params": len(no_decay_dict[key]["params"]),
                "param_names": no_decay_dict[key]["names"]
            })

    # Decay groups
    sorted_keys = sorted(layer_decay_dict.keys(), key=sort_keys)
    for key in sorted_keys:
        if layer_decay_dict[key]["params"]:
            param_groups_info.append({
                "type": "decay",
                "layer": key,
                "num_params": len(layer_decay_dict[key]["params"]),
                "param_names": layer_decay_dict[key]["names"]
            })

    return param_groups_info

def main():
    if len(sys.argv) != 2:
        print("Usage: python check_param_groups.py <model_path>")
        sys.exit(1)

    model_path = sys.argv[1]
    print(f"Loading model from: {model_path}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True
        )

        print(f"\nModel loaded successfully!")
        print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

        # Get parameter groups
        groups_info = get_parameter_groups_info(model)

        print(f"\n{'='*80}")
        print(f"Total parameter groups: {len(groups_info)}")
        print(f"{'='*80}\n")

        for i, group in enumerate(groups_info):
            print(f"Group {i}:")
            print(f"  Type: {group['type']}")
            print(f"  Layer: {group['layer']}")
            print(f"  Num params: {group['num_params']}")
            print(f"  Param names preview: {group['param_names'][:3]}")
            print()

        # Summary by layer
        print(f"\n{'='*80}")
        print("Summary by layer:")
        print(f"{'='*80}")

        layer_summary = defaultdict(lambda: {"no_decay": 0, "decay": 0})
        for group in groups_info:
            layer_summary[group['layer']][group['type']] = group['num_params']

        for layer in sorted(layer_summary.keys(), key=lambda x: (isinstance(x, int), x)):
            summary = layer_summary[layer]
            print(f"Layer {layer}: no_decay={summary['no_decay']}, decay={summary['decay']}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
