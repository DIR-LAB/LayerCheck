
#!/usr/bin/env bash
set -euo pipefail
TORCH=${1:-"2.7.1"}
HF=${2:-"4.53.1"}
DS=${3:-"0.17.2"}

python - <<PY
import sys, os, shutil, site, time
from packaging import version
import importlib

# Version guards
import torch, transformers
assert version.parse(torch.__version__).base_version == "${TORCH}", f"torch {torch.__version__} != ${TORCH}"
assert version.parse(transformers.__version__).base_version == "${HF}", f"transformers {transformers.__version__} != ${HF}"

try:
    import deepspeed
    assert version.parse(deepspeed.__version__).base_version == "${DS}", f"deepspeed {deepspeed.__version__} != ${DS}"
except Exception:
    pass

# Site-packages
sp = site.getsitepackages()[0] if site.getsitepackages() else site.getusersitepackages()

# Vendor sources
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vendor = os.path.join(root, "src", "streamingcheck", "vendor")

mapping = [
    (os.path.join(sp, "transformers", "trainer.py"), os.path.join(vendor, "user_transformers_trainer.py")),
    (os.path.join(sp, "transformers", "trainer_callback.py"), os.path.join(vendor, "user_transformers_trainer_callback.py")),
    (os.path.join(sp, "torch", "optim", "adam.py"), os.path.join(vendor, "user_torch_adam.py")),
]

# deepspeed optional
try:
    import deepspeed
    mapping.append((os.path.join(sp, "deepspeed", "runtime", "engine.py"),
                    os.path.join(vendor, "user_deepspeed_engine.py")))
except Exception:
    pass

ts = time.strftime("%Y%m%d-%H%M%S")
backup_dir = os.path.join(root, f"backup-{ts}")
os.makedirs(backup_dir, exist_ok=True)

for dst, src in mapping:
    if os.path.exists(src) and os.path.exists(dst):
        rel = os.path.relpath(dst, sp)
        bkp = os.path.join(backup_dir, rel)
        os.makedirs(os.path.dirname(bkp), exist_ok=True)
        shutil.copy2(dst, bkp)
        shutil.copy2(src, dst)
        print("Replaced:", dst)

print("Backup saved to", backup_dir)
PY
