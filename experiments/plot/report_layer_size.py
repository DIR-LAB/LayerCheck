import argparse
import json
import os
import re
from collections import defaultdict
from math import prod

def human_bytes(n: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    x = float(n)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            return f"{x:.2f} {u}"
        x /= 1024.0
    return f"{x:.2f} TiB"

def try_get_itemsize(dtype) -> int:
    """
    dtype may be torch.dtype (framework='pt') or numpy dtype (framework='numpy').
    """
    # torch dtype
    try:
        import torch
        if isinstance(dtype, torch.dtype):
            # cheap way to get element size
            return torch.empty((), dtype=dtype).element_size()
    except Exception:
        pass

    # numpy dtype
    try:
        import numpy as np
        dt = np.dtype(dtype)
        return int(dt.itemsize)
    except Exception:
        pass

    # safetensors might return strings like 'F16', 'F32', 'BF16', 'I64' in some modes
    s = str(dtype).upper()
    table = {
        "F16": 2, "FLOAT16": 2, "HALF": 2,
        "BF16": 2, "BRAINFLOAT16": 2,
        "F32": 4, "FLOAT32": 4,
        "F64": 8, "FLOAT64": 8,
        "I8": 1, "INT8": 1,
        "U8": 1, "UINT8": 1,
        "I16": 2, "INT16": 2,
        "U16": 2, "UINT16": 2,
        "I32": 4, "INT32": 4,
        "U32": 4, "UINT32": 4,
        "I64": 8, "INT64": 8,
        "U64": 8, "UINT64": 8,
        "BOOL": 1,
    }
    if s in table:
        return table[s]

    raise ValueError(f"Unknown dtype for itemsize: {dtype} (type={type(dtype)})")

def infer_group(param_name: str) -> str:
    """
    Try to group by transformer layer index.
    Common patterns:
      - model.layers.N.
      - transformer.h.N.
      - gpt_neox.layers.N.
    """
    patterns = [
        r"\bmodel\.layers\.(\d+)\.",
        r"\btransformer\.h\.(\d+)\.",
        r"\bgpt_neox\.layers\.(\d+)\.",
        r"\blayers\.(\d+)\.",  # fallback (may be too broad, but useful)
    ]
    for p in patterns:
        m = re.search(p, param_name)
        if m:
            return f"layer_{int(m.group(1))}"

    # embeddings / lm_head common names
    if re.search(r"(embed|embedding)", param_name, re.IGNORECASE):
        return "embeddings"
    if re.search(r"(lm_head|output|classifier)", param_name, re.IGNORECASE):
        return "lm_head"
    return "others"

def list_shards(ckpt_dir: str):
    # Typical: model-00001-of-00004.safetensors
    shard_re = re.compile(r"model-\d{5}-of-\d{5}\.safetensors$")
    files = [f for f in os.listdir(ckpt_dir) if shard_re.search(f)]
    files.sort()
    if not files:
        # fallback: any .safetensors
        files = [f for f in os.listdir(ckpt_dir) if f.endswith(".safetensors")]
        files.sort()
    return [os.path.join(ckpt_dir, f) for f in files]

def get_layer_sizes(ckpt_dir: str, print_info: bool = True) -> dict:
    """
    Get layer sizes from checkpoint directory.

    Args:
        ckpt_dir: Directory containing *.safetensors shards
        print_info: Whether to print size info

    Returns:
        dict with keys: 'attention layer', 'embeddings', 'lm_head', 'others', 'total', 'percentages'
    """
    shards = list_shards(ckpt_dir)
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in: {ckpt_dir}")

    try:
        from safetensors import safe_open
    except Exception as e:
        raise RuntimeError("Cannot import safetensors. Please run: pip install safetensors") from e

    # Choose framework: prefer torch if available
    framework = "pt"
    try:
        import torch  # noqa: F401
    except Exception:
        framework = "numpy"

    per_tensor_bytes = {}  # name -> bytes
    per_tensor_meta = {}   # name -> (shape, dtype_str, shard)

    for shard_path in shards:
        with safe_open(shard_path, framework=framework, device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                shape = None
                dtype = None
                try:
                    sl = f.get_slice(k)
                    shape = tuple(sl.get_shape())
                    dtype = sl.get_dtype()
                except Exception:
                    t = f.get_tensor(k)
                    shape = tuple(t.shape)
                    dtype = t.dtype

                itemsize = try_get_itemsize(dtype)
                nbytes = int(prod(shape) * itemsize)

                per_tensor_bytes[k] = per_tensor_bytes.get(k, 0) + nbytes
                per_tensor_meta[k] = (shape, str(dtype), os.path.basename(shard_path))

    # Aggregate by "layer"
    per_group = defaultdict(int)
    for name, nbytes in per_tensor_bytes.items():
        per_group[infer_group(name)] += nbytes

    # Sort groups
    def group_sort_key(g):
        m = re.match(r"layer_(\d+)$", g)
        if m:
            return (0, int(m.group(1)))
        order = {"embeddings": 1, "lm_head": 2, "others": 3}
        return (1, order.get(g, 99))

    groups_sorted = sorted(per_group.items(), key=lambda x: group_sort_key(x[0]))
    total = sum(per_group.values())

    # Aggregate all layers into "attention layer"
    aggregated = {
        "attention layer": 0,
        "embeddings": 0,
        "lm_head": 0,
        "others": 0,
    }
    for g, b in groups_sorted:
        if g.startswith("layer_"):
            aggregated["attention layer"] += b
        elif g in aggregated:
            aggregated[g] = b
        else:
            aggregated["others"] += b

    if print_info:
        print("\n=== Size by category ===")
        for cat in ["attention layer", "embeddings", "lm_head", "others"]:
            b = aggregated[cat]
            pct = 100.0 * b / total if total > 0 else 0
            print(f"{cat:>16s} : {human_bytes(b):>12s} ({pct:5.2f}%)")
        print(f"{'TOTAL':>16s} : {human_bytes(total):>12s} (100.00%)")

    # Return results
    result = {
        "attention layer": aggregated["attention layer"],
        "embeddings": aggregated["embeddings"],
        "lm_head": aggregated["lm_head"],
        "others": aggregated["others"],
        "total": total,
        "percentages": {
            "attention layer": 100.0 * aggregated["attention layer"] / total if total > 0 else 0,
            "embeddings": 100.0 * aggregated["embeddings"] / total if total > 0 else 0,
            "lm_head": 100.0 * aggregated["lm_head"] / total if total > 0 else 0,
            "others": 100.0 * aggregated["others"] / total if total > 0 else 0,
        }
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=str, required=True, help="Directory containing *.safetensors shards")
    args = ap.parse_args()

    # Use the new function
    result = get_layer_sizes(args.ckpt_dir, print_info=True)
    print(f"\nResult dict: {result}")

if __name__ == "__main__":
    main()