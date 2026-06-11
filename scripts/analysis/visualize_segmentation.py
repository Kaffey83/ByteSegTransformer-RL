"""
visualize_segmentation — 优雅展示各模型对同一句子的切分差异
==============================================================
生成 HTML 页面，彩色高亮不同模型的切分结果，对比 token 数和 PPL。
"""
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_causal_16m import make_model_large
from arch.model_bidir_16m import make_model_bidir
from arch.model_ppo_16m import make_model_ppo
from arch.model_reinforce_16m import make_model_reinforce_16m
from reward import RewardFunction
from config import DATA_DIR, QWEN_MODEL_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--n_sentences", type=int, default=12, help="Number of sentences to show")
ap.add_argument("--ppo_ckpt", type=str, default="model_best.pt")
ap.add_argument("--ri_ckpt", type=str, default="model_best.pt")
ap.add_argument("--output", type=str, default="logs/segmentation_compare.html")
args = ap.parse_args()

device = "cuda"

# ---- Load data ----
meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
max_len = meta["seq_len"]
val_npz = np.load(DATA_DIR / "val.npz.npy", allow_pickle=True).item()
val_bytes_np = val_npz["bytes"]
val_mask_np = val_npz["mask"]
del val_npz

tokenizer = AutoTokenizer.from_pretrained(str(QWEN_MODEL_DIR))

# ---- Segment colors (pastel palette) ----
SEG_COLORS = [
    "#e8f5e9", "#fff3e0", "#e3f2fd", "#fce4ec", "#f3e5f5",
    "#e0f7fa", "#fff8e1", "#e8eaf6", "#efebe9", "#e1f5fe",
    "#f1f8e9", "#fff9c4", "#e9e9e9", "#f0f4c3", "#dcedc8",
]

def split_by_mask(raw: bytes, mask) -> list:
    segments = []
    start = 0
    for i in range(len(mask) - 1):
        if mask[i] == 1:
            segments.append(raw[start:i + 1])
            start = i + 1
    if start < len(raw):
        segments.append(raw[start:])
    return segments if segments else [raw]

def qwen_segment(text: str) -> list:
    """Qwen BPE token → merge bytes into segments matching our granularity"""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    decoded = [tokenizer.decode([t]) for t in tokens]
    return decoded

def count_tokens_qwen(segments: list) -> int:
    return sum(len(tokenizer.encode(s.decode("utf-8", errors="replace") if isinstance(s, bytes) else s, add_special_tokens=False)) for s in segments)

# ---- Load models ----
print("Loading models...")
models = {}

# 1. Qwen reference (no model needed, just tokenizer)
models["Qwen-BPE"] = None

# 2. Causal base
print("  [1/4] Causal base...")
causal_base = make_model_large(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=max_len, dropout=0.0).to(device)
ckpt = torch.load(PROJECT_ROOT / "models/byte_seg/checkpoints_causal_16m/model_best.pt", map_location=device, weights_only=False)
causal_base.load_state_dict(ckpt["model_state"])
causal_base.eval()
models["Causal-Base"] = causal_base

# 3. PPO best
print("  [2/4] PPO...")
ppo_model = make_model_ppo(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=max_len, dropout=0.0).to(device)
try:
    ckpt = torch.load(PROJECT_ROOT / "models/byte_seg/checkpoints_ppo" / args.ppo_ckpt, map_location=device, weights_only=False)
    ppo_model.load_state_dict(ckpt["model_state"])
    ppo_model.eval()
    models["PPO-RL"] = ppo_model
    print(f"    PPO step={ckpt.get('step', '?')}")
except Exception as e:
    print(f"    PPO load failed: {e}")
    models["PPO-RL"] = None

# 4. Bidir base
print("  [3/4] Bidir base...")
bidir_base = make_model_bidir(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=max_len, dropout=0.0).to(device)
ckpt = torch.load(PROJECT_ROOT / "models/byte_seg/checkpoints_bidir_16m/model_best.pt", map_location=device, weights_only=False)
bidir_base.load_state_dict(ckpt["model_state"])
bidir_base.eval()
models["Bidir-Base"] = bidir_base

# 5. REINFORCE best
print("  [4/4] REINFORCE...")
ri_model = make_model_reinforce_16m(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=max_len, dropout=0.0).to(device)
try:
    ckpt = torch.load(PROJECT_ROOT / "models/byte_seg/checkpoints_reinforce" / args.ri_ckpt, map_location=device, weights_only=False)
    ri_model.load_state_dict(ckpt["model_state"])
    ri_model.eval()
    models["REINFORCE-RL"] = ri_model
    print(f"    RI step={ckpt.get('step', '?')}")
except Exception as e:
    print(f"    RI load failed: {e}")
    models["REINFORCE-RL"] = None

# ---- Reward for PPL ----
print("Loading Qwen LM for PPL...")
reward_fn = RewardFunction(
    qwen_model_dir=str(QWEN_MODEL_DIR),
    device=device, alpha=1.0, beta=1.0,
    max_len=max_len, ppl_micro_batch=4,
)

# ---- Select interesting sentences ----
# Pick sentences with varied length and content
np.random.seed(42)
n_avail = val_bytes_np.shape[0]
sample_idx = np.random.choice(n_avail, size=min(500, n_avail), replace=False)

# Find sentences with actual Chinese content (non-trivial length)
sentences_info = []
for i in sample_idx:
    raw = bytes(val_bytes_np[i].tolist())
    # Remove trailing zeros
    raw = raw.rstrip(b'\x00')
    if len(raw) < 10 or len(raw) > 200:
        continue
    try:
        text = raw.decode("utf-8")
    except:
        continue
    # Must have some CJK characters
    has_cjk = any('\u4e00' <= c <= '\u9fff' for c in text)
    if not has_cjk:
        continue
    sentences_info.append((i, text, raw))
    if len(sentences_info) >= args.n_sentences:
        break

print(f"\nSelected {len(sentences_info)} sentences")

# ---- Compute segmentations ----
results = []

for sent_i, (idx, text, raw_bytes) in enumerate(sentences_info):
    x = torch.from_numpy(val_bytes_np[idx:idx+1]).long().to(device)
    n_bytes = len(raw_bytes)

    seg_data = {}

    # Qwen BPE
    qwen_segs = qwen_segment(text)
    qwen_tok_count = len(tokenizer.encode(text, add_special_tokens=False))
    seg_data["Qwen-BPE"] = {"segments": qwen_segs, "tokens": qwen_tok_count, "n_segs": len(qwen_segs)}

    # Model-based segmentations
    model_list = [("Causal-Base", "causal"), ("PPO-RL", "ppo"),
                  ("Bidir-Base", "bidir"), ("REINFORCE-RL", "ri")]

    for name, mtype in model_list:
        model = models.get(name)
        if model is None:
            seg_data[name] = {"segments": [text], "tokens": -1}
            continue
        with torch.no_grad():
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            actions = (logits > 0).long()

        mask = actions[0, :n_bytes].cpu().numpy()
        segments = split_by_mask(raw_bytes, mask)
        seg_strs = [s.decode("utf-8", errors="replace") for s in segments]
        tok_count = count_tokens_qwen(segments)
        seg_data[name] = {"segments": seg_strs, "tokens": tok_count, "n_segs": len(seg_strs)}

    # Compute PPL for each segmentation (subsample to save time)
    ppl_data = {}
    for name, data in seg_data.items():
        if data["tokens"] < 0:
            ppl_data[name] = float("inf")
            continue
        # Use the actions from model or reconstruct for Qwen
        if name == "Qwen-BPE":
            # Reconstruct mask from Qwen tokens
            qwen_mask = np.zeros(n_bytes, dtype=np.int64)
            pos = 0
            for tok_str in qwen_segs[:-1]:
                tok_bytes = tok_str.encode("utf-8")
                pos += len(tok_bytes)
                if pos < n_bytes:
                    qwen_mask[pos - 1] = 1
            actions_for_ppl = torch.from_numpy(qwen_mask).long().unsqueeze(0).to(device)
        else:
            model_name = name
            model = models.get(model_name)
            if model is None:
                ppl_data[name] = float("inf")
                continue
            with torch.no_grad():
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
                actions_for_ppl = (logits > 0).long()

        with torch.no_grad():
            r = reward_fn.compute_reward([raw_bytes], actions_for_ppl[:1])
            ppl_data[name] = r.item()

    results.append({
        "text": text,
        "seg_data": seg_data,
        "ppl_data": ppl_data,
    })
    print(f"  [{sent_i+1}/{len(sentences_info)}] {text[:30]}...")

# ---- Generate HTML ----
print("\nGenerating HTML...")

model_order = ["Qwen-BPE", "Causal-Base", "PPO-RL", "Bidir-Base", "REINFORCE-RL"]
model_colors = {
    "Qwen-BPE": "#1b5e20",
    "Causal-Base": "#0d47a1",
    "PPO-RL": "#b71c1c",
    "Bidir-Base": "#4a148c",
    "REINFORCE-RL": "#e65100",
}

html_parts = []
html_parts.append("""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Segmentation Comparison</title>
<style>
body { font-family: 'Noto Sans SC', 'Microsoft YaHei', sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #fafafa; }
h1 { text-align: center; color: #333; }
.sentence-card { background: white; border-radius: 12px; padding: 20px; margin: 20px 0; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
.sentence-header { font-size: 14px; color: #888; margin-bottom: 8px; }
.sentence-text { font-size: 16px; color: #555; margin-bottom: 16px; padding: 8px; background: #f5f5f5; border-radius: 6px; word-break: break-all; }
.model-row { display: flex; align-items: flex-start; margin: 8px 0; padding: 10px; border-radius: 8px; }
.model-row:nth-child(even) { background: #f8f9fa; }
.model-label { min-width: 130px; font-weight: bold; font-size: 14px; padding-top: 2px; }
.segmentation { flex: 1; font-size: 18px; line-height: 2.0; word-break: break-all; }
.seg { padding: 2px 4px; border-radius: 4px; margin: 0 1px; display: inline-block; }
.stats { min-width: 120px; text-align: right; font-size: 13px; color: #666; padding-top: 4px; }
.stats .tok { font-weight: bold; }
.stats .ppl { color: #999; }
.legend { text-align: center; margin: 20px 0; }
.legend span { display: inline-block; margin: 0 12px; font-weight: bold; font-size: 14px; }
.diff-highlight { border-bottom: 2px solid; }
</style>
</head>
<body>
<h1>🔍 Segmentation Comparison — 各模型切分对比</h1>
<div class="legend">
""")

for name in model_order:
    color = model_colors.get(name, "#333")
    html_parts.append(f'<span style="color:{color}">■ {name}</span>\n')

html_parts.append("""</div>
""")

for ri, result in enumerate(results):
    html_parts.append(f'<div class="sentence-card">\n')
    html_parts.append(f'<div class="sentence-header">Sentence #{ri+1}</div>\n')
    html_parts.append(f'<div class="sentence-text">{result["text"]}</div>\n')

    # Find Qwen baseline
    qwen_data = result["seg_data"].get("Qwen-BPE", {})
    qwen_tok = qwen_data.get("tokens", 0)
    qwen_segs_n = qwen_data.get("n_segs", 0)

    for name in model_order:
        if name not in result["seg_data"]:
            continue
        data = result["seg_data"][name]
        color = model_colors.get(name, "#333")
        tok = data["tokens"]
        n_segs = data.get("n_segs", len(data["segments"]))
        ppl = result["ppl_data"].get(name, float("inf"))

        # Build colored segments
        seg_html = ""
        for si, seg in enumerate(data["segments"]):
            bg = SEG_COLORS[si % len(SEG_COLORS)]
            seg_html += f'<span class="seg" style="background:{bg};border-bottom:2px solid {color}">{seg}</span>'

        # Stats: segment count + Qwen token count
        seg_diff = n_segs - qwen_segs_n if qwen_segs_n > 0 else 0
        seg_str = f'{n_segs}'
        seg_diff_str = f' ({seg_diff:+d})' if seg_diff != 0 else ''
        tok_diff = tok - qwen_tok if qwen_tok > 0 and tok > 0 else 0
        tok_diff_str = f' ({tok_diff:+d})' if tok_diff != 0 and tok > 0 else ''
        ppl_str = f'R={ppl:.3f}' if ppl != float("inf") else ''

        html_parts.append(f'<div class="model-row">\n')
        html_parts.append(f'  <div class="model-label" style="color:{color}">{name}</div>\n')
        html_parts.append(f'  <div class="segmentation">{seg_html}</div>\n')
        html_parts.append(f'  <div class="stats"><span class="tok">{seg_str}{seg_diff_str}</span> segs, <span class="tok">{tok}{tok_diff_str}</span> tok<br><span class="ppl">{ppl_str}</span></div>\n')
        html_parts.append(f'</div>\n')

    html_parts.append('</div>\n')

html_parts.append('</body></html>')

output_path = PROJECT_ROOT / args.output
output_path.parent.mkdir(parents=True, exist_ok=True)
with open(output_path, "w", encoding="utf-8") as f:
    f.write("".join(html_parts))

print(f"\n✅ HTML saved to {output_path}")
print(f"   Open in browser: file:///{str(output_path).replace(chr(92), '/')}")