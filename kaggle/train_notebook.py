"""
VEDA Training — paste this into a Kaggle notebook cell.
Prerequisites: GPU T4 x2 enabled, dataset sravan830/veda-mixture added.
"""
import subprocess, sys, os, json, time, math
from pathlib import Path

# ── Step 1: Install & clone ──────────────────────────────────────────────
print("[1/8] Installing dependencies...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.40", "datasets>=2.18", "accelerate>=0.28",
                "safetensors>=0.4", "peft>=0.10"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[2/8] Cloning veda repo...")
subprocess.run(["git", "clone", "--depth", "1",
                "https://github.com/Sravanjangam/veda.git",
                "/tmp/veda"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, "/tmp/veda")

# ── Step 2: Validate mixture ─────────────────────────────────────────────
DATA = Path("/kaggle/input/veda-mixture")
OUT  = Path("/kaggle/working/veda-out"); OUT.mkdir(parents=True, exist_ok=True)

print("[3/8] Validating mixture...")
from veda.validate import assert_mixture_quality
train_rows = [json.loads(l) for l in open(DATA / "train.jsonl")]
cal_rows   = [json.loads(l) for l in open(DATA / "cal.jsonl")]
ts = assert_mixture_quality(train_rows, "train")
cs = assert_mixture_quality(cal_rows, "cal", check_dominance=False)
print(f"  Train: {ts['rows']} rows, sources: {ts['sources']}")
print(f"  Cal:   {cs['rows']} rows, sources: {cs['sources']}")

# ── Step 3: Load model ───────────────────────────────────────────────────
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, Dataset
from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.train import rlcd_loss
from veda.validate import assert_finite, assert_batch_keys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[4/8] Device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    print(f"  Memory: {props.total_memory / 1024**3:.1f}GB")

BACKBONE = "answerdotai/ModernBERT-base"
tok = AutoTokenizer.from_pretrained(BACKBONE)
try:
    enc = AutoModel.from_pretrained(BACKBONE, attn_implementation="flash_attention_2")
    print("  Flash Attention 2 enabled")
except Exception:
    enc = AutoModel.from_pretrained(BACKBONE)
    print("  Flash Attention not available, using default")

model = ParallelDecisionModel(enc, enc.config.hidden_size).to(device)

# Optional LoRA
LORA_RANK = 8
if LORA_RANK > 0:
    try:
        from peft import LoraConfig, get_peft_model
        lora_cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK*2,
                              target_modules=["q_proj","k_proj","v_proj"],
                              lora_dropout=0.05, bias="none")
        model.encoder = get_peft_model(model.encoder, lora_cfg)
        model.encoder.print_trainable_parameters()
    except ImportError:
        print("  peft not available, full training")

total_params = sum(p.numel() for p in model.parameters())
train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total params: {total_params:,}  Trainable: {train_params:,}")

# ── Step 4: Dataset ──────────────────────────────────────────────────────
class MixDS(Dataset):
    def __init__(self, path):
        with open(path) as f:
            self.rows = [json.loads(l) for l in f if l.strip()]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        s = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"])
        p = pack_row(tok, s, r["questions"], max_len=512)
        return p, r["targets"], r["kinds"]

def collate(batch):
    packs, tgts, kinds = zip(*batch)
    return ({k: torch.tensor([p[k] for p in packs])
             for k in ("input_ids","attention_mask","marker_pos","marker_mask","marker_group")},
            tgts, kinds)

train_ds = MixDS(DATA/"train.jsonl")
cal_ds   = MixDS(DATA/"cal.jsonl")
train_dl = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate)
cal_dl   = DataLoader(cal_ds,   batch_size=16, collate_fn=collate)
print(f"[5/8] Data loaded: {len(train_ds)} train, {len(cal_ds)} cal")

# ── Step 5: Eval helper ──────────────────────────────────────────────────
def brier_eval():
    model.eval(); tot, n = 0.0, 0
    with torch.no_grad():
        for b, tgts, kinds in cal_dl:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**{k: b[k] for k in ("input_ids","attention_mask","marker_pos","marker_mask","marker_group")})
            for s in range(out["scores"].shape[0]):
                mask = b["marker_mask"][s].bool()
                dec = model.decide(out["scores"][s][mask], out["temps"][s][mask], out["groups"][s][mask])
                for d, t in zip(dec, tgts[s]):
                    tot += ((torch.tensor(d["probs"]) - torch.tensor(t))**2).sum().item(); n += 1
    model.train()
    return tot / max(1, n)

# ── Step 6: Training loop ────────────────────────────────────────────────
EPOCHS = 4; LR = 2e-5; GRAD_ACCUM = 2
opt = torch.optim.AdamW(model.parameters(), lr=LR)
total_steps = len(train_dl) * EPOCHS // GRAD_ACCUM
sched = get_linear_schedule_with_warmup(opt, total_steps // 10, total_steps)
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

prev_ece, rising, t0 = 1.0, 0, time.time()
print(f"[6/8] Training {EPOCHS} epochs, {total_steps} steps...")

for ep in range(EPOCHS):
    tot, steps = 0.0, 0; opt.zero_grad()
    for bi, (b, tgts, kinds) in enumerate(train_dl):
        b = {k: v.to(device) for k, v in b.items()}
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out_ = model(**{k: b[k] for k in ("input_ids","attention_mask","marker_pos","marker_mask","marker_group")})
            probs, tt = [], []
            for s in range(out_["scores"].shape[0]):
                mask = b["marker_mask"][s].bool()
                dec = model.decide(out_["scores"][s][mask], out_["temps"][s][mask], out_["groups"][s][mask])
                for d, t in zip(dec, tgts[s]):
                    probs.append(torch.tensor(d["probs"], device=device, dtype=torch.float32))
                    tt.append(torch.tensor(t, device=device, dtype=torch.float32))
            loss = rlcd_loss({"probs": probs}, tt, [k for ks in kinds for k in ks]) / GRAD_ACCUM
        scaler.scale(loss).backward()
        tot += loss.item() * GRAD_ACCUM
        if (bi+1) % GRAD_ACCUM == 0:
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); steps += 1
        if bi % 200 == 0:
            print(f"  ep{ep} batch{bi}: loss={loss.item():.4f}")
    ece = brier_eval()
    dt = time.time() - t0
    print(f"  epoch {ep}: loss={tot/len(train_dl):.4f} cal-brier={ece:.4f} time={dt/60:.1f}min")
    torch.save(model.state_dict(), OUT / f"ep{ep}.pt")
    rising = rising + 1 if ece > prev_ece else 0; prev_ece = ece
    if rising >= 2:
        print("  ABORT: calibration rising 2 epochs"); break

# ── Step 7: Save ─────────────────────────────────────────────────────────
(OUT / "done.txt").write_text(f"done in {time.time()-t0:.0f}s\n")
print(f"[7/8] Training complete. Checkpoints: {OUT}")
print(f"[8/8] Total time: {(time.time()-t0)/60:.1f} minutes")
print("Model ready for evaluation!")
