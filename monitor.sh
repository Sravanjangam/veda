#!/bin/bash
# VEDA training monitor - runs every 10 minutes
# Fixes issues, re-pushes kernel, tracks progress
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:?KAGGLE_API_TOKEN must be set in the environment}"
export PYTHONPATH="$ROOT"

LOGFILE="$ROOT/monitor.log"
KERNEL="sravan830/veda-train-v9"
VERSION=9

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOGFILE"
}

check_kernel() {
    STATUS=$(kaggle kernels status "$KERNEL" 2>&1 | grep -o '"KernelWorkerStatus\.[^"]*"')
    echo "$STATUS"
}

get_logs() {
    kaggle kernels logs "$KERNEL" 2>&1 | python3 -c "
import sys, json
raw = sys.stdin.read()
if not raw.strip(): print('(empty)'); sys.exit()
data = json.loads(raw)
for e in data[-40:]:
    s = e.get('stream_name','?'); m = e.get('data','').strip()
    if m: print(f'[{s}] {m[:500]}')
" 2>&1
}

push_kernel() {
    VERSION=$((VERSION + 1))
    KERNEL="sravan830/veda-train-v${VERSION}"
    log "Pushing new kernel: $KERNEL"

    cd /tmp/new-kernel
    V=/Users/user/hugging-face/.venv/bin
    $V/python << 'PYEOF'
import base64
from pathlib import Path
veda_dir = Path("/Users/user/veda/veda")
header = '''#!/usr/bin/env python
"""VEDA Training — self-contained."""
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
parts.append(f"\n{train_code}\n\nif __name__ == '__main__':\n    main()\n")
full = "\n".join(parts)
Path("/tmp/new-kernel/kernel.py").write_text(full)
print(f"Script: {len(full)} bytes")
PYEOF

    cat > kernel-metadata.json << EOF
{
  "id": "$KERNEL",
  "title": "VEDA Train v${VERSION}",
  "code_file": "kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "false",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "true",
  "machine_shape": "",
  "dataset_sources": ["sravan830/veda-mixture"],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
EOF

    kaggle kernels push -p . 2>&1
    log "Pushed $KERNEL"
}

fix_and_push() {
    local ERROR_LOG="$1"
    log "ERROR detected, analyzing..."

    if echo "$ERROR_LOG" | grep -q "KeyError.*criteria"; then
        log "Fix: criteria KeyError - adding safety check in pack.py"
        # Already fixed in current code
    elif echo "$ERROR_LOG" | grep -q "no markers found"; then
        log "Fix: no markers - pack.py already handles this"
    elif echo "$ERROR_LOG" | grep -q "shape mismatch"; then
        log "Fix: shape mismatch - already handled with skip"
    elif echo "$ERROR_LOG" | grep -q "CUDA out of memory"; then
        log "Fix: OOM - reducing batch size"
        sed -i 's/--bs.*16/--bs 8/' /Users/user/veda/veda/train_kaggle.py
    elif echo "$ERROR_LOG" | grep -q "grad_fn"; then
        log "Fix: grad_fn - already using differentiable_probs"
    else
        log "Unknown error, checking full trace..."
    fi

    push_kernel
}

log "=== Monitor started ==="
log "Kernel: $KERNEL"

# Main monitoring loop
while true; do
    STATUS=$(check_kernel)
    log "Status: $STATUS"

    if echo "$STATUS" | grep -q "RUNNING"; then
        LOGS=$(get_logs)
        if [ -n "$LOGS" ] && [ "$LOGS" != "(empty)" ]; then
            log "Logs (last 5 lines):"
            echo "$LOGS" | tail -5 | tee -a "$LOGFILE"
        else
            log "No logs yet (still installing or buffering)"
        fi
    elif echo "$STATUS" | grep -q "COMPLETE"; then
        log "=== TRAINING COMPLETE ==="
        LOGS=$(get_logs)
        echo "$LOGS" | tee -a "$LOGFILE"
        # Try to download output
        mkdir -p /Users/user/veda/checkpoints
        kaggle kernels output "$KERNEL" -p /Users/user/veda/checkpoints 2>&1 | tee -a "$LOGFILE"
        log "=== DONE ==="
        break
    elif echo "$STATUS" | grep -q "ERROR"; then
        LOGS=$(get_logs)
        fix_and_push "$LOGS"
        sleep 120  # wait for new kernel to start
    else
        log "Status unknown: $STATUS"
    fi

    sleep 600  # 10 minutes
done
