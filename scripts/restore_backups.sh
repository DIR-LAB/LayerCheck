
#!/usr/bin/env bash
set -euo pipefail
BACKUP_DIR=${1:-""}
if [ -z "$BACKUP_DIR" ]; then
  echo "Usage: scripts/restore_backups.sh <backup-dir>"
  exit 1
fi

python - <<PY
import os, shutil, site, sys
backup = sys.argv[1]
sp = site.getsitepackages()[0] if site.getsitepackages() else site.getusersitepackages()

for root, _, files in os.walk(backup):
    for f in files:
        src = os.path.join(root, f)
        rel = os.path.relpath(src, backup)
        dst = os.path.join(sp, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        print("Restored:", dst)
PY
