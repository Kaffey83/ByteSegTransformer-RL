"""
test_oov_ppl — 测试 OOV 词表扩展对 PPL 的影响 (不训练)
==========================================================
用 RI 分词器切分 → OOV 用单个新 token (子词加权平均初始化) → 算 PPL
对比: Baseline BPE vs Compressed (OOV 单 token)

核心问题: 不微调的情况下, 压缩输入能否保持/改善 PPL?
"""
import sys
import json
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_reinforce_16m import make_model_reinforce_16m
from config import DATA_DIR, QWEN_MODEL_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--ri_ckpt", type=str, default="model_best.pt")
ap.add_argument("--oov_info", type=str, default=str(PROJECT_ROOT / "models" / "qwen-lora" / "oov_info.json"),
                help="Pre-computed OOV info from preprocess step")
ap.add_argument("--n_oov", type=int, default=24000, help="Top-K OOV to add (only if no oov_info)")
ap.add_argument("--min_freq", type=int, default=10, help="Min OOV freq (only if no oov_info)")
ap.add_argument("--n_samples", type=int, default=200, help="Number of val samples to test")
ap.add_argument("--max_ppl_len", type=int, default=256, help="Max token length for PPL computation")
args = ap.parse_args()

device = "cuda"

# ============================================================
#  Load RI model
# ============================================================
print("=" * 60)
print("  OOV PPL Test (no training)")
print("=" * 60)

meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
max_len = meta["seq_len"]

ri_model = make_model_reinforce_16m(
    d_model=384, n_layers=10, n_heads=8, n_kv_heads=2,
    max_len=max_len, dropout=0.0
).to(device)

ri_ckpt_path = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_reinforce" / args.ri_ckpt
ckpt = torch.load(ri_ckpt_path, map_location=device, weights_only=False)
ri_model.load_state_dict(ckpt["model_state"])
ri_model.eval()
print(f"  RI model: step={ckpt.get('step', '?')}")

# Load val data
val_npz = np.load(DATA_DIR / "val.npz.npy", allow_pickle=True).item()
val_bytes = val_npz["bytes"]
del val_npz

# ============================================================
#  Helpers
# ============================================================
qwen_tokenizer = AutoTokenizer.from_pretrained(str(QWEN_MODEL_DIR))
orig_vocab = qwen_tokenizer.vocab_size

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

@torch.no_grad()
def segment_text(text: str) -> list:
    raw = text.encode("utf-8")
    all_segs = []
    start = 0
    while start < len(raw):
        end = min(start + max_len, len(raw))
        while end < len(raw) and (raw[end] & 0xC0) == 0x80:
            end -= 1
        if end <= start:
            end = start + 1
        chunk = raw[start:end]
        n = len(chunk)
        padded = np.zeros(max_len, dtype=np.uint8)
        padded[:n] = np.frombuffer(chunk, dtype=np.uint8)
        x = torch.from_numpy(padded).long().unsqueeze(0).to(device)
        out = ri_model(x)
        logits = out[0] if isinstance(out, tuple) else out
        actions = (logits > 0).long()
        mask = actions[0, :n].cpu().numpy()
        segs = split_by_mask(chunk, mask)
        all_segs.extend(segs)
        start = end
    return [s.decode("utf-8", errors="replace") for s in all_segs]


# ============================================================
#  Load OOV info
# ============================================================
print("\n[1] Loading OOV info...")

oov_info_path = Path(args.oov_info)

if oov_info_path.exists():
    print(f"  Loading pre-computed OOV from {oov_info_path}")
    oov_info = json.loads(oov_info_path.read_text(encoding="utf-8"))
    oov_words = oov_info["oov_words"]
    oov_to_id = {w: int(i) for w, i in oov_info["oov_to_id"].items()}
    oov_embeddings_precomputed = oov_info.get("oov_embeddings", {})
    orig_vocab = oov_info["original_vocab_size"]
    hidden_size = oov_info["hidden_size"]
    print(f"  Loaded {len(oov_words)} OOV tokens from full corpus")
    print(f"  New vocab: {orig_vocab} -> {orig_vocab + len(oov_words)}")
    print(f"  Has pre-computed embeddings: {len(oov_embeddings_precomputed)} tokens")
else:
    print(f"  [WARNING] No oov_info.json found, computing OOV from val samples (unreliable!)")
    oov_embeddings_precomputed = {}

    np.random.seed(42)
    n_avail = val_bytes.shape[0]
    sample_idx = np.random.choice(n_avail, size=args.n_samples, replace=False)
    oov_counter = Counter()
    for idx in sample_idx:
        raw = bytes(val_bytes[idx].tolist()).rstrip(b'\x00')
        if len(raw) < 10:
            continue
        try:
            text = raw.decode("utf-8")
        except:
            continue
        segs = segment_text(text)
        for seg in segs:
            if not seg or seg.isspace():
                continue
            n_tok = len(qwen_tokenizer.encode(seg, add_special_tokens=False))
            if n_tok > 1:
                oov_counter[seg] += 1

    oov_filtered = [(w, f) for w, f in oov_counter.most_common() if f >= args.min_freq]
    if len(oov_filtered) > args.n_oov:
        oov_filtered = oov_filtered[:args.n_oov]
    oov_words = [w for w, _ in oov_filtered]
    oov_to_id = {w: orig_vocab + i for i, w in enumerate(oov_words)}
    print(f"  Selected {len(oov_words)} OOV tokens from val samples")

print("\n  Top 15 OOV:")
for w in oov_words[:15]:
    freq = oov_info.get("oov_freqs", {}).get(w, "?") if oov_info_path.exists() else "?"
    bpe = qwen_tokenizer.encode(w, add_special_tokens=False)
    bpe_str = "+".join(qwen_tokenizer.decode([t]) for t in bpe)
    print(f"    '{w}' freq={freq}  BPE=({bpe_str})")


# ============================================================
#  Sample val data for PPL testing
# ============================================================
print("\n[2] Segmenting val samples...")

np.random.seed(42)
n_avail = val_bytes.shape[0]
sample_idx = np.random.choice(n_avail, size=args.n_samples, replace=False)

samples = []  # (text, segments)
for idx in sample_idx:
    raw = bytes(val_bytes[idx].tolist()).rstrip(b'\x00')
    if len(raw) < 10:
        continue
    try:
        text = raw.decode("utf-8")
    except:
        continue
    segs = segment_text(text)
    samples.append((text, segs))

print(f"  Val samples for PPL test: {len(samples)}")


# ============================================================
#  Load Qwen model & extend embeddings
# ============================================================
print("\n[3] Loading Qwen & extending embeddings...")

model = AutoModelForCausalLM.from_pretrained(
    str(QWEN_MODEL_DIR),
    torch_dtype=torch.bfloat16,
    device_map=device,
    attn_implementation="sdpa",
)
model.eval()

# Get original embedding
if hasattr(model, 'model'):
    embed_layer = model.model.get_input_embeddings()
else:
    embed_layer = model.get_input_embeddings()
orig_embed = embed_layer.weight.data.clone()
hidden_size = orig_embed.shape[1]
print(f"  Original embedding: {orig_embed.shape}")

# Resize
model.resize_token_embeddings(orig_vocab + len(oov_words))
if hasattr(model, 'model'):
    embed_layer = model.model.get_input_embeddings()
else:
    embed_layer = model.get_input_embeddings()

# Initialize new embeddings — use pre-computed if available, else compute on-the-fly
with torch.no_grad():
    n_precomputed = 0
    for oov_word in oov_words:
        new_id = oov_to_id[oov_word]

        if oov_word in oov_embeddings_precomputed and len(oov_embeddings_precomputed[oov_word]) == hidden_size:
            emb_tensor = torch.tensor(oov_embeddings_precomputed[oov_word], dtype=torch.bfloat16, device=device)
            embed_layer.weight.data[new_id] = emb_tensor
            n_precomputed += 1
        else:
            subword_ids = qwen_tokenizer.encode(oov_word, add_special_tokens=False)
            subword_texts = [qwen_tokenizer.decode([tid]) for tid in subword_ids]
            total_len = 0
            weighted_sum = torch.zeros(hidden_size, dtype=torch.float32, device="cpu")
            for sid, stxt in zip(subword_ids, subword_texts):
                slen = len(stxt.encode("utf-8"))
                if sid < orig_vocab:
                    emb = orig_embed[sid].float().cpu()
                else:
                    emb = torch.zeros(hidden_size, dtype=torch.float32)
                weighted_sum += slen * emb
                total_len += slen
            if total_len > 0:
                avg_emb = (weighted_sum / total_len).to(torch.bfloat16).to(device)
            else:
                avg_emb = torch.zeros(hidden_size, dtype=torch.bfloat16, device=device)
            embed_layer.weight.data[new_id] = avg_emb

    print(f"  Used {n_precomputed} pre-computed, {len(oov_words)-n_precomputed} computed on-the-fly")

# Init lm_head new rows to zero (output vocab unchanged)
lm_head = model.get_output_embeddings()
if lm_head is not None:
    with torch.no_grad():
        lm_head.weight.data[orig_vocab:] = 0

print(f"  Extended embedding: {embed_layer.weight.shape}")


# ============================================================
#  Compute PPL for both representations
# ============================================================
print("\n[4] Computing PPL...")

@torch.no_grad()
def compute_ppl(model, input_ids, max_len=256):
    """Compute PPL for a single sequence. Returns (ppl, n_valid_tokens, total_ce)."""
    if len(input_ids) < 2:
        return float("inf"), 0, 0

    ids = input_ids[:max_len]
    n = len(ids)
    input_tensor = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = model(input_ids=input_tensor)
        logits = outputs.logits

    shift_logits = logits[0, :-1, :]
    shift_labels = torch.tensor(ids[1:], dtype=torch.long, device=device)

    # Only compute loss for labels in original vocab
    valid_mask = shift_labels < orig_vocab
    n_valid = valid_mask.sum().item()

    if n_valid == 0:
        return float("inf"), 0, 0

    token_ce = F.cross_entropy(
        shift_logits[valid_mask],
        shift_labels[valid_mask],
        reduction='none',
    )
    total_ce = token_ce.sum().item()
    mean_ce = total_ce / n_valid
    ppl = math.exp(min(mean_ce, 20))

    return ppl, n_valid, total_ce


results = []
total_baseline_tokens = 0
total_compressed_tokens = 0
total_baseline_nll = 0.0
total_compressed_nll = 0.0
total_bytes = 0

for si, (text, segs) in enumerate(samples):
    n_bytes = len(text.encode("utf-8"))
    total_bytes += n_bytes

    # Baseline: original BPE
    baseline_ids = qwen_tokenizer.encode(text, add_special_tokens=False)
    total_baseline_tokens += len(baseline_ids)

    # Compressed: OOV -> single token
    compressed_ids = []
    for seg in segs:
        if not seg or seg.isspace():
            continue
        if seg in oov_to_id:
            compressed_ids.append(oov_to_id[seg])
        else:
            compressed_ids.extend(qwen_tokenizer.encode(seg, add_special_tokens=False))
    total_compressed_tokens += len(compressed_ids)

    # Compute PPL
    ppl_base, n_valid_base, total_ce_base = compute_ppl(model, baseline_ids, max_len=args.max_ppl_len)
    ppl_comp, n_valid_comp, total_ce_comp = compute_ppl(model, compressed_ids, max_len=args.max_ppl_len)

    if ppl_base < 1e10:
        total_baseline_nll += total_ce_base
    if ppl_comp < 1e10:
        total_compressed_nll += total_ce_comp

    results.append({
        "text": text[:40],
        "n_bytes": n_bytes,
        "n_base": len(baseline_ids),
        "n_comp": len(compressed_ids),
        "ppl_base": ppl_base,
        "ppl_comp": ppl_comp,
    })

    if (si + 1) % 50 == 0:
        print(f"  [{si+1}/{len(samples)}] processed")


# ============================================================
#  Report
# ============================================================
print("\n" + "=" * 60)
print("  Results")
print("=" * 60)

ppl_bases = [r["ppl_base"] for r in results if r["ppl_base"] < 1e10]
ppl_comps = [r["ppl_comp"] for r in results if r["ppl_comp"] < 1e10]

avg_ppl_base = np.mean(ppl_bases) if ppl_bases else float("inf")
avg_ppl_comp = np.mean(ppl_comps) if ppl_comps else float("inf")
median_ppl_base = np.median(ppl_bases) if ppl_bases else float("inf")
median_ppl_comp = np.median(ppl_comps) if ppl_comps else float("inf")

compression_ratio = total_compressed_tokens / max(total_baseline_tokens, 1)
nll_per_byte_base = total_baseline_nll / max(total_bytes, 1)
nll_per_byte_comp = total_compressed_nll / max(total_bytes, 1)

print(f"\n  Samples: {len(results)}")
print(f"  OOV tokens added: {len(oov_words)}")
print(f"\n  {'Metric':<25} {'Baseline BPE':>15} {'Compressed':>15} {'Delta':>12}")
print(f"  {'-'*67}")
print(f"  {'Avg PPL':<25} {avg_ppl_base:>15.2f} {avg_ppl_comp:>15.2f} {avg_ppl_comp-avg_ppl_base:>+12.2f}")
print(f"  {'Median PPL':<25} {median_ppl_base:>15.2f} {median_ppl_comp:>15.2f} {median_ppl_comp-median_ppl_base:>+12.2f}")
print(f"  {'Total tokens':<25} {total_baseline_tokens:>15,} {total_compressed_tokens:>15,} {total_compressed_tokens-total_baseline_tokens:>+12,}")
print(f"  {'Compression ratio':<25} {'1.000':>15} {compression_ratio:>15.3f} {compression_ratio-1:>+12.3f}")
print(f"  {'NLL/byte':<25} {nll_per_byte_base:>15.4f} {nll_per_byte_comp:>15.4f} {nll_per_byte_comp-nll_per_byte_base:>+12.4f}")

print(f"\n  Per-sample (first 15):")
print(f"  {'#':<4} {'Bytes':>5} {'Base tok':>8} {'Comp tok':>8} {'PPL base':>10} {'PPL comp':>10} {'Delta':>8}")
print(f"  {'-'*55}")
for i, r in enumerate(results[:15]):
    delta = r["ppl_comp"] - r["ppl_base"]
    print(f"  {i:<4} {r['n_bytes']:>5} {r['n_base']:>8} {r['n_comp']:>8} "
          f"{r['ppl_base']:>10.2f} {r['ppl_comp']:>10.2f} {delta:>+8.2f}")

# Save
log_path = PROJECT_ROOT / "logs" / "test_oov_ppl.log"
with open(log_path, "w", encoding="utf-8") as f:
    f.write(f"OOV PPL Test Results\n")
    f.write(f"n_oov={len(oov_words)}, n_samples={len(results)}\n\n")
    for r in results:
        f.write(f"text={r['text'][:40]}  base_tok={r['n_base']}  comp_tok={r['n_comp']}  "
                f"ppl_base={r['ppl_base']:.2f}  ppl_comp={r['ppl_comp']:.2f}\n")
print(f"\n  Log saved to {log_path}")

print("\n" + "=" * 60)
if nll_per_byte_comp < nll_per_byte_base:
    print("  NLL/byte IMPROVED! Compressed input is more efficient per byte.")
    print("  -> OOV embeddings are well-initialized, compression is nearly free")
elif nll_per_byte_comp < nll_per_byte_base * 1.05:
    print("  NLL/byte close to baseline (< 5% degradation)")
    print("  -> LoRA fine-tuning should easily close the gap")
else:
    print("  NLL/byte is worse than baseline")
    print("  -> Need LoRA fine-tuning to adapt model to new tokens")
print("=" * 60)