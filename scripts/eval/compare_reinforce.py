"""
compare_reinforce — 对比原始双向底模 vs REINFORCE 微调后模型
==============================================================
对比指标: F1, F1_tau, token compression, PPL
"""
import sys
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_bidir_16m import make_model_bidir
from arch.model_reinforce_16m import make_model_reinforce_16m
from reward import RewardFunction
from config import DATA_DIR, QWEN_MODEL_DIR, LOG_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--ri_ckpt", type=str, default="model_final.pt", help="REINFORCE checkpoint filename")
args = ap.parse_args()

device = "cuda"

# Load data
meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
max_len = meta["seq_len"]
val_npz = np.load(DATA_DIR / "val.npz.npy", allow_pickle=True).item()
val_bytes_np = val_npz["bytes"]
val_mask_np = val_npz["mask"]
del val_npz

val_x = torch.from_numpy(val_bytes_np).long().to(device)
val_y = torch.from_numpy(val_mask_np).long().to(device)
N = val_x.shape[0]
print(f"[data] val={val_x.shape}, N={N}")

# ---- Load base model ----
print("\n[1] Loading base bidir model...")
base_model = make_model_bidir(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=max_len, dropout=0.0).to(device)
base_ckpt = torch.load(PROJECT_ROOT / "models/byte_seg/checkpoints_bidir_16m/model_best.pt", map_location=device, weights_only=False)
base_model.load_state_dict(base_ckpt["model_state"])
base_model.eval()
print(f"  base F1_tau={base_ckpt.get('f1_tau', '?')}, step={base_ckpt.get('step', '?')}")

# ---- Load REINFORCE model ----
print("\n[2] Loading REINFORCE model...")
ri_model = make_model_reinforce_16m(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=max_len, dropout=0.0).to(device)
ri_ckpt = torch.load(PROJECT_ROOT / "models/byte_seg/checkpoints_reinforce" / args.ri_ckpt, map_location=device, weights_only=False)
ri_model.load_state_dict(ri_ckpt["model_state"])
ri_model.eval()
print(f"  RI step={ri_ckpt.get('step', '?')}, best_reward={ri_ckpt.get('best_reward', '?')}")

# ---- Evaluate F1 + threshold search ----
def eval_f1(model, model_type="base"):
    CHUNK = 500
    all_logits = []
    with torch.no_grad():
        for start in range(0, N, CHUNK):
            end = min(start + CHUNK, N)
            if model_type == "base":
                logits = model(val_x[start:end])
            else:
                logits = model(val_x[start:end])
            all_logits.append(logits)
    all_logits = torch.cat(all_logits, dim=0)

    true_nl = val_y[:, :-1]
    logits_nl = all_logits[:, :-1]

    pred_nl = (logits_nl > 0).long()
    tp = ((pred_nl == 1) & (true_nl == 1)).float().sum().item()
    fp = ((pred_nl == 1) & (true_nl == 0)).float().sum().item()
    fn = ((pred_nl == 0) & (true_nl == 1)).float().sum().item()
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1_default = 2 * prec * rec / (prec + rec + 1e-8)

    best_f1_tau = f1_default
    best_tau = 0.0
    for tau in np.arange(-2.0, 2.01, 0.05):
        pred_t = (logits_nl > tau).long()
        tp_t = ((pred_t == 1) & (true_nl == 1)).float().sum().item()
        fp_t = ((pred_t == 1) & (true_nl == 0)).float().sum().item()
        fn_t = ((pred_t == 0) & (true_nl == 1)).float().sum().item()
        p_t = tp_t / (tp_t + fp_t + 1e-8)
        r_t = tp_t / (tp_t + fn_t + 1e-8)
        f1_t = 2 * p_t * r_t / (p_t + r_t + 1e-8)
        if f1_t > best_f1_tau:
            best_f1_tau = f1_t
            best_tau = tau

    pred_best = (logits_nl > best_tau).long()
    n_cut = pred_best.sum().item()
    n_total = pred_best.nelement()
    cut_ratio = n_cut / n_total

    return f1_default, best_f1_tau, best_tau, prec, rec, cut_ratio

print("\n[3] Evaluating F1...")
base_f1, base_f1_tau, base_tau, base_p, base_r, base_cut = eval_f1(base_model, "base")
ri_f1, ri_f1_tau, ri_tau, ri_p, ri_r, ri_cut = eval_f1(ri_model, "ri")

print(f"\n{'='*60}")
print(f"  F1 Comparison (val set, N={N})")
print(f"{'='*60}")
print(f"{'':20s} {'Base':>10s} {'REINFORCE':>10s} {'Delta':>10s}")
print(f"{'-'*50}")
print(f"{'F1_default':20s} {base_f1:10.4f} {ri_f1:10.4f} {ri_f1-base_f1:+10.4f}")
print(f"{'F1_tau':20s} {base_f1_tau:10.4f} {ri_f1_tau:10.4f} {ri_f1_tau-base_f1_tau:+10.4f}")
print(f"{'optimal_tau':20s} {base_tau:10.2f} {ri_tau:10.2f}")
print(f"{'Precision':20s} {base_p:10.4f} {ri_p:10.4f} {ri_p-base_p:+10.4f}")
print(f"{'Recall':20s} {base_r:10.4f} {ri_r:10.4f} {ri_r-base_r:+10.4f}")
print(f"{'cut_ratio':20s} {base_cut:10.4f} {ri_cut:10.4f} {ri_cut-base_cut:+10.4f}")

# ---- Token compression ----
print(f"\n[4] Computing token compression (subsample=200)...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(str(QWEN_MODEL_DIR))

def _split_by_mask(raw: bytes, mask) -> list:
    segments = []
    start = 0
    for i in range(len(mask) - 1):
        if mask[i] == 1:
            segments.append(raw[start:i + 1])
            start = i + 1
    if start < len(raw):
        segments.append(raw[start:])
    return segments if segments else [raw]

def compute_stats(model, model_type, n_samples=200):
    idx = np.arange(n_samples)
    x = torch.from_numpy(val_bytes_np[idx]).long().to(device)
    with torch.no_grad():
        logits = model(x)
        actions = (logits > 0).long()

    total_bytes = 0
    total_tokens = 0
    n_segs = 0
    for i in range(n_samples):
        raw = bytes(val_bytes_np[idx[i]].tolist())
        n_bytes = len(raw)
        if n_bytes == 0:
            continue
        mask = actions[i, :n_bytes].cpu().numpy()
        segments = _split_by_mask(raw, mask)
        tok_count = sum(len(tokenizer.encode(seg.decode("utf-8", errors="replace"), add_special_tokens=False)) for seg in segments)
        total_bytes += n_bytes
        total_tokens += tok_count
        n_segs += len(segments)

    comp_ratio = total_bytes / total_tokens if total_tokens > 0 else 0
    avg_seg_len = total_bytes / n_segs if n_segs > 0 else 0
    return comp_ratio, avg_seg_len, total_tokens

base_comp, base_seg_len, base_tokens = compute_stats(base_model, "base")
ri_comp, ri_seg_len, ri_tokens = compute_stats(ri_model, "ri")

print(f"\n{'='*60}")
print(f"  Token Compression Comparison (subsample=200)")
print(f"{'='*60}")
print(f"{'':20s} {'Base':>10s} {'REINFORCE':>10s} {'Delta':>10s}")
print(f"{'-'*50}")
print(f"{'bytes/tokens':20s} {base_comp:10.4f} {ri_comp:10.4f} {ri_comp-base_comp:+10.4f}")
print(f"{'avg_seg_len':20s} {base_seg_len:10.2f} {ri_seg_len:10.2f} {ri_seg_len-base_seg_len:+10.2f}")
print(f"{'total_tokens':20s} {base_tokens:10d} {ri_tokens:10d} {ri_tokens-base_tokens:+10d}")

# ---- Reward ----
print(f"\n[5] Computing Reward (subsample=64)...")
reward_fn = RewardFunction(
    qwen_model_dir=str(QWEN_MODEL_DIR),
    device=device, alpha=1.0, beta=1.0,
    max_len=max_len, ppl_micro_batch=4,
)

def compute_ppl_stats(model, model_type, n_samples=64):
    idx = np.arange(n_samples)
    x = torch.from_numpy(val_bytes_np[idx]).long().to(device)
    with torch.no_grad():
        logits = model(x)
        actions = (logits > 0).long()

    byte_arrays = [bytes(val_bytes_np[idx[i]].tolist()) for i in range(n_samples)]
    rewards = reward_fn.compute_reward(byte_arrays, actions)
    return rewards.mean().item(), rewards.std().item()

base_r_mean, base_r_std = compute_ppl_stats(base_model, "base")
ri_r_mean, ri_r_std = compute_ppl_stats(ri_model, "ri")

print(f"\n{'='*60}")
print(f"  Reward Comparison (subsample=64)")
print(f"{'='*60}")
print(f"{'':20s} {'Base':>10s} {'REINFORCE':>10s}")
print(f"{'-'*40}")
print(f"{'R_mean':20s} {base_r_mean:10.4f} {ri_r_mean:10.4f}")
print(f"{'R_std':20s} {base_r_std:10.4f} {ri_r_std:10.4f}")

# ---- Save to log ----
log_path = LOG_DIR / "compare_reinforce.log"
with open(log_path, "a", encoding="utf-8") as f:
    f.write(f"\n\n===== compare_reinforce @ {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    f.write(f"ckpt: {args.ri_ckpt}\n")
    f.write(f"{'':20s} {'Base':>10s} {'REINFORCE':>10s} {'Delta':>10s}\n")
    f.write(f"{'F1_tau':20s} {base_f1_tau:10.4f} {ri_f1_tau:10.4f} {ri_f1_tau-base_f1_tau:+10.4f}\n")
    f.write(f"{'F1_default':20s} {base_f1:10.4f} {ri_f1:10.4f} {ri_f1-base_f1:+10.4f}\n")
    f.write(f"{'bytes/tokens':20s} {base_comp:10.4f} {ri_comp:10.4f} {ri_comp-base_comp:+10.4f}\n")
    f.write(f"{'total_tokens':20s} {base_tokens:10d} {ri_tokens:10d} {ri_tokens-base_tokens:+10d}\n")
    f.write(f"{'R_mean':20s} {base_r_mean:10.4f} {ri_r_mean:10.4f}\n")
print(f"\n[log] saved to {log_path}")