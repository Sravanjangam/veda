#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:?KAGGLE_API_TOKEN must be set in the environment}"
export PYTHONPATH="$ROOT"
LOG="$ROOT/monitor.log"
KERNEL="sravan830/veda-train-v11"
VER=11

log() { echo "[$(date '+%H:%M:%S')] $1" >> "$LOG"; }

rebuild_and_push() {
    VER=$((VER + 1))
    KERNEL="sravan830/veda-train-v${VER}"
    cd /tmp/new-kernel
    /Users/user/hugging-face/.venv/bin/python << 'PYEOF'
import base64
import re
from pathlib import Path
veda_dir = Path("/Users/user/veda/veda")
header = '''#!/usr/bin/env python
import subprocess, sys, os, json, time, math, types, base64
from pathlib import Path
print("[1/3] Installing deps...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.40", "datasets>=2.18", "accelerate>=0.28",
                "safetensors>=0.4", "peft>=0.10"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("  Done.")
veda_pkg = types.ModuleType("veda")
veda_pkg.__path__ = []
sys.modules["veda"] = veda_pkg
'''
parts = [header]
for modname in ["validate", "model", "pack", "data", "train", "serve"]:
    code = (veda_dir / f"{modname}.py").read_text()
    b64 = base64.b64encode(code.encode()).decode()
    parts.append(f'''
_m = types.ModuleType("veda.{modname}")
exec(compile(base64.b64decode("{b64}").decode(), "veda/{modname}.py", "exec"), _m.__dict__)
sys.modules["veda.{modname}"] = _m
''')
train_code = (veda_dir / "train_kaggle.py").read_text()
# FIX (v11 lesson): train_kaggle.py already ends with its own __main__ guard.
# Strip it before appending ours, or training runs TWICE (~5 GPU-h wasted).
train_code = re.sub(r'\nif __name__ == [\'"]__main__[\'"]:\s+main\(\)\s*$', '',
                    train_code)
parts.append(f"\n{train_code}\n\nif __name__ == '__main__':\n    main()\n")
full = "\n".join(parts)
Path("/tmp/new-kernel/kernel.py").write_text(full)
PYEOF
    cat > kernel-metadata.json << EOF
{"id":"$KERNEL","title":"VEDA v${VER}","code_file":"kernel.py","language":"python","kernel_type":"script","is_private":"false","enable_gpu":"true","enable_tpu":"false","enable_internet":"true","machine_shape":"","dataset_sources":["sravan830/veda-mixture"],"competition_sources":[],"kernel_sources":[],"model_sources":[]}
EOF
    kaggle kernels push -p . 2>&1
    log "PUSHED $KERNEL"
}

log "=== WATCH STARTED ==="
for i in $(seq 1 48); do
    STATUS=$(kaggle kernels status "$KERNEL" 2>&1)
    log "[$i/48] $STATUS"

    if echo "$STATUS" | grep -q "COMPLETE"; then
        log "=== TRAINING COMPLETE ==="
        mkdir -p /Users/user/veda/checkpoints
        kaggle kernels output "$KERNEL" -p /Users/user/veda/checkpoints --force 2>&1
        log "=== DONE ==="
        break
    elif echo "$STATUS" | grep -q "ERROR"; then
        LOGS=$(kaggle kernels logs "$KERNEL" 2>&1)
        log "ERROR LOGS: $LOGS"
        # Auto-fix known issues
        if echo "$LOGS" | grep -q "CUDA out of memory"; then
            sed -i '' 's/--bs.*[0-9]*/--bs 4/' /Users/user/veda/veda/train_kaggle.py
            log "Fixed: OOM -> batch_size=4"
        fi
        if echo "$LOGS" | grep -q "CUDA error"; then
            log "Fixed: CUDA error -> retrying"
        fi
        rebuild_and_push
        sleep 180  # wait for install phase
    else
        # RUNNING - just log
        LOGS=$(kaggle kernels logs "$KERNEL" 2>&1)
        if [ -n "$LOGS" ] && [ "$LOGS" != "[]" ]; then
            LAST=$(echo "$LOGS" | python3 -c "
import sys,json
try:
    data=json.loads(sys.stdin.read())
    for e in data[-5:]:
        m=e.get('data','').strip()
        if m: print(m[:300])
except: pass
" 2>&1)
            if [ -n "$LAST" ]; then
                log "LOGS: $LAST"
            fi
        fi
    fi
    sleep 600  # 10 minutes
done
log "=== WATCH ENDED ==="
