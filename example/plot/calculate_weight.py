import argparse
import os
import re
import json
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

def list_shards(ckpt_dir: str):
    shard_re = re.compile(r"model-\d{5}-of-\d{5}\.safetensors$")
    files = sorted([f for f in os.listdir(ckpt_dir) if shard_re.search(f)])
    if not files:
        files = sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".safetensors")])
    return [os.path.join(ckpt_dir, f) for f in files]

def infer_group(param_name: str) -> str:
    patterns = [
        r"\bmodel\.layers\.(\d+)\.",
        r"\btransformer\.h\.(\d+)\.",
        r"\bgpt_neox\.layers\.(\d+)\.",
        r"\blayers\.(\d+)\.",  # fallback（可能稍宽）
    ]
    for p in patterns:
        m = re.search(p, param_name)
        if m:
            return f"layer_{int(m.group(1))}"

    if re.search(r"(embed|embedding)", param_name, re.IGNORECASE):
        return "embeddings"
    if re.search(r"(lm_head|output|classifier)", param_name, re.IGNORECASE):
        return "lm_head"
    return "others"

class LayerStats:
    """
    统计 mean(|w|), max(|w|) 精确；
    median(|w|) 用 reservoir sampling 近似（可调 reservoir_size）。
    """
    def __init__(self, reservoir_size: int, device="cpu"):
        import torch
        self.torch = torch
        self.device = device

        self.sum_abs = 0.0
        self.count = 0
        self.max_abs = 0.0

        self.reservoir_size = int(reservoir_size)
        self.reservoir = None  # torch tensor [<=reservoir_size]
        self.seen = 0          # total number of sampled points seen (for reservoir logic)

    def _reservoir_update(self, samples):
        torch = self.torch
        samples = samples.to(torch.float32)

        m = samples.numel()
        if m == 0 or self.reservoir_size <= 0:
            return

        # init reservoir
        if self.reservoir is None:
            take = min(self.reservoir_size, m)
            self.reservoir = samples[:take].clone()
            self.seen = take
            samples = samples[take:]
            m = samples.numel()
            if m == 0:
                return

        # reservoir already full or partially full
        # If not full yet, fill first
        cur = self.reservoir.numel()
        if cur < self.reservoir_size:
            take = min(self.reservoir_size - cur, m)
            self.reservoir = self.torch.cat([self.reservoir, samples[:take].clone()], dim=0)
            self.seen += take
            samples = samples[take:]
            m = samples.numel()
            if m == 0:
                return

        # Now reservoir is full
        # Vectorized reservoir replacement:
        # For each new element, draw j in [0, seen + idx]
        # If j < reservoir_size, replace reservoir[j]
        # To keep it vectorized, approximate by drawing j in [0, seen+m-1] then masking.
        # This is standard and works.
        old_seen = self.seen
        new_seen = old_seen + m
        j = torch.randint(low=0, high=new_seen, size=(m,), device="cpu")  # cpu RNG
        mask = j < self.reservoir_size
        idx_res = j[mask].to(torch.int64)
        if idx_res.numel() > 0:
            self.reservoir[idx_res] = samples[mask]
        self.seen = new_seen

    def update_from_tensor(self, w, per_tensor_sample_max: int):
        torch = self.torch
        # abs stats (exact)
        a = w.abs()
        self.sum_abs += a.sum(dtype=torch.float64).item()
        self.count += a.numel()
        tmax = a.max().item()
        if tmax > self.max_abs:
            self.max_abs = tmax

        # samples for median (approx)
        n = a.numel()
        k = min(int(per_tensor_sample_max), n)
        if k <= 0:
            return

        flat = a.view(-1).to("cpu")
        if n <= k:
            samples = flat
        else:
            # sample with replacement (fast)
            idx = torch.randint(low=0, high=n, size=(k,), device="cpu")
            samples = flat[idx]
        self._reservoir_update(samples)

    def finalize(self):
        import math
        torch = self.torch
        mean = self.sum_abs / self.count if self.count > 0 else float("nan")
        mx = self.max_abs if self.count > 0 else float("nan")
        if self.reservoir is None or self.reservoir.numel() == 0:
            med = float("nan")
        else:
            med = torch.median(self.reservoir).item()
        return {"mean_abs": mean, "max_abs": mx, "median_abs_approx": med, "count": self.count}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=str, required=True, help="Directory containing safetensors shards")
    ap.add_argument("--key_regex", type=str, default=r".*\.weight$", help="Which tensors count as weights (regex)")
    ap.add_argument("--reservoir_size", type=int, default=200000, help="Per-layer reservoir size for median estimation")
    ap.add_argument("--per_tensor_sample_max", type=int, default=200000, help="Max samples drawn from each tensor for median")
    ap.add_argument("--out_csv", type=str, default=None, help="Optional: write results to CSV")
    ap.add_argument("--out_json", type=str, default=None, help="Optional: write results to JSON")
    args = ap.parse_args()

    ckpt_dir = args.ckpt_dir
    shards = list_shards(ckpt_dir)
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in: {ckpt_dir}")

    import torch
    from safetensors import safe_open

    key_pat = re.compile(args.key_regex)

    # group -> stats
    stats = defaultdict(lambda: LayerStats(reservoir_size=args.reservoir_size))
    # for info
    shard_total_bytes = 0

    print("=== Shards ===")
    for s in shards:
        print(" -", os.path.basename(s))
        shard_total_bytes += os.path.getsize(s)
    print("Total shard file size:", human_bytes(shard_total_bytes))
    print("Using key_regex:", args.key_regex)
    print("Median is estimated via sampling; mean/max are exact.\n")

    for shard_path in shards:
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not key_pat.match(k):
                    continue
                g = infer_group(k)

                # load tensor (per tensor)
                w = f.get_tensor(k)
                # ensure float/half/bf16/int all ok (abs works)
                if not torch.is_tensor(w):
                    w = torch.tensor(w)

                stats[g].update_from_tensor(w, per_tensor_sample_max=args.per_tensor_sample_max)

    # finalize + sort
    rows = []
    for g, st in stats.items():
        d = st.finalize()
        rows.append((g, d["count"], d["mean_abs"], d["max_abs"], d["median_abs_approx"]))

    def gkey(name):
        m = re.match(r"layer_(\d+)$", name)
        if m:
            return (0, int(m.group(1)))
        order = {"embeddings": 1, "lm_head": 2, "others": 3}
        return (1, order.get(name, 99), name)

    rows.sort(key=lambda x: gkey(x[0]))

    # print
    header = f"{'group':>12s}  {'numel':>12s}  {'mean(|w|)':>14s}  {'max(|w|)':>14s}  {'median(|w|)~':>14s}"
    print(header)
    print("-" * len(header))
    for g, cnt, mean, mx, med in rows:
        print(f"{g:>12s}  {cnt:12d}  {mean:14.6g}  {mx:14.6g}  {med:14.6g}")

    # optional save
    if args.out_json:
        out = []
        for g, cnt, mean, mx, med in rows:
            out.append({
                "group": g,
                "numel": cnt,
                "mean_abs": mean,
                "max_abs": mx,
                "median_abs_approx": med,
                "key_regex": args.key_regex,
                "reservoir_size": args.reservoir_size,
                "per_tensor_sample_max": args.per_tensor_sample_max,
            })
        with open(args.out_json, "w") as wf:
            json.dump(out, wf, indent=2)
        print("\nWrote JSON:", args.out_json)

    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as wf:
            w = csv.writer(wf)
            w.writerow(["group", "numel", "mean_abs", "max_abs", "median_abs_approx",
                        "key_regex", "reservoir_size", "per_tensor_sample_max"])
            for g, cnt, mean, mx, med in rows:
                w.writerow([g, cnt, mean, mx, med,
                            args.key_regex, args.reservoir_size, args.per_tensor_sample_max])
        print("Wrote CSV:", args.out_csv)

if __name__ == "__main__":
    main()