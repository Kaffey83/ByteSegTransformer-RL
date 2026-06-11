"""
preprocess_qwen_lora — 输入词表扩展 Qwen3.5
================================================================
单流GPU处理,内存缓存,仅加载编码层,流式输出
"""
import sys
import json
import argparse
import numpy as np
import torch
import glob
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
from safetensors import safe_open

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_reinforce_16m import make_model_reinforce_16m
from config import DATA_DIR, QWEN_MODEL_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--ri_ckpt", type=str, default="model_best.pt")
ap.add_argument("--corpus", type=str, default=str(PROJECT_ROOT / "dataset" / "wikitext103.txt"))
ap.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "models" / "qwen-lora"))
ap.add_argument("--n_oov", type=int, default=24000)
ap.add_argument("--min_freq", type=int, default=50)
ap.add_argument("--seq_len", type=int, default=512)
ap.add_argument("--val_fraction", type=float, default=0.01)
ap.add_argument("--max_lines", type=int, default=0, help="0=all")
ap.add_argument("--gpu_batch", type=int, default=2048, help="RI inference batch size")
ap.add_argument("--read_chunk", type=int, default=16384, help="Lines to read at once")
args = ap.parse_args()

device = "cuda"

# ============================================================
#  Step 1: Load RI segmenter + Qwen tokenizer
# ============================================================
print("=" * 60)
print("  Step 1: Load RI segmenter + Qwen tokenizer")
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
print(f"  RI model loaded: step={ckpt.get('step', '?')}")

qwen_tokenizer = AutoTokenizer.from_pretrained(str(QWEN_MODEL_DIR))
orig_vocab_size = qwen_tokenizer.vocab_size
print(f"  Qwen tokenizer: vocab_size={orig_vocab_size}")


# ============================================================
#  Helpers
# ============================================================
def split_by_mask_single(raw: bytes, mask: np.ndarray) -> list:
    segments = []
    start = 0
    for i in range(len(mask) - 1):
        if mask[i] == 1:
            segments.append(raw[start:i + 1])
            start = i + 1
    if start < len(raw):
        segments.append(raw[start:])
    return segments if segments else [raw]


def split_worker(args_tuple):
    raw, mask = args_tuple
    segs = split_by_mask_single(raw, mask)
    return [s.decode("utf-8", errors="replace") for s in segs]


@torch.no_grad()
def segment_batch_gpu(batch_texts: list) -> tuple:
    B = len(batch_texts)
    all_raws = []
    all_lens = []
    is_short = []

    for text in batch_texts:
        raw = text.encode("utf-8")
        short = len(raw) <= max_len
        all_raws.append(raw)
        all_lens.append(len(raw))
        is_short.append(short)

    short_indices = [i for i in range(B) if is_short[i]]
    long_indices = [i for i in range(B) if not is_short[i]]

    short_masks = {}
    if short_indices:
        batch_tensor = torch.zeros(len(short_indices), max_len, dtype=torch.long, device=device)
        for j, idx in enumerate(short_indices):
            raw = all_raws[idx]
            n = all_lens[idx]
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
            batch_tensor[j, :n] = torch.from_numpy(arr).long()

        out = ri_model(batch_tensor)
        logits = out[0] if isinstance(out, tuple) else out
        actions = (logits > 0).long()

        for j, idx in enumerate(short_indices):
            n = all_lens[idx]
            short_masks[idx] = actions[j, :n].cpu().numpy()

        del batch_tensor, out, logits, actions

    return all_raws, all_lens, short_masks, long_indices


def segment_long_text(raw: bytes) -> list:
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
        with torch.no_grad():
            out = ri_model(x)
            logits = out[0] if isinstance(out, tuple) else out
            actions = (logits > 0).long()
        mask = actions[0, :n].cpu().numpy()
        segs = split_by_mask_single(chunk, mask)
        all_segs.extend(segs)
        start = end
    return [s.decode("utf-8", errors="replace") for s in all_segs]


def process_chunk(batch_texts):
    all_raws, all_lens, short_masks, long_indices = segment_batch_gpu(batch_texts)

    short_items = []
    for idx in sorted(short_masks.keys()):
        short_items.append((all_raws[idx], short_masks[idx]))

    short_segments = [split_worker(item) for item in short_items]

    long_segments = []
    for idx in long_indices:
        long_segments.append(segment_long_text(all_raws[idx]))

    results = [None] * len(batch_texts)
    short_idx_map = sorted(short_masks.keys())
    for i, idx in enumerate(short_idx_map):
        results[idx] = short_segments[i]
    for i, idx in enumerate(long_indices):
        results[idx] = long_segments[i]

    return results


# ============================================================
#  Step 2: Single-pass scan — GPU inference + cache + OOV count
# ============================================================
print("\n" + "=" * 60)
print("  Step 2: Single-pass segment & cache (GPU batch)")
print("=" * 60)

oov_counter = Counter()
total_lines = 0
total_segments = 0
cached_data = []  # (text, segments) — 64G RAM can hold this

with open(args.corpus, "r", encoding="utf-8") as f:
    chunk_lines = []
    for line in f:
        line = line.strip()
        if not line or len(line) < 4:
            continue
        chunk_lines.append(line)

        if len(chunk_lines) >= args.read_chunk:
            for b_start in range(0, len(chunk_lines), args.gpu_batch):
                batch = chunk_lines[b_start:b_start + args.gpu_batch]
                segments_batch = process_chunk(batch)

                # Collect segments for batch tokenization
                all_segs_flat = []
                for segs in segments_batch:
                    for seg in segs:
                        if seg and not seg.isspace():
                            all_segs_flat.append(seg)
                            total_segments += 1

                # Batch tokenize for OOV counting
                if all_segs_flat:
                    encodings = qwen_tokenizer(all_segs_flat, add_special_tokens=False)
                    for seg, ids in zip(all_segs_flat, encodings["input_ids"]):
                        if len(ids) > 1:
                            oov_counter[seg] += 1

                # Cache results
                for text, segs in zip(batch, segments_batch):
                    cached_data.append((text, segs))

            total_lines += len(chunk_lines)
            print(f"  lines={total_lines:,}, segs={total_segments:,}, "
                  f"oov_types={len(oov_counter):,}, cached={len(cached_data):,}")

            chunk_lines = []
            if args.max_lines > 0 and total_lines >= args.max_lines:
                break

    # Process remaining
    if chunk_lines:
        for b_start in range(0, len(chunk_lines), args.gpu_batch):
            batch = chunk_lines[b_start:b_start + args.gpu_batch]
            segments_batch = process_chunk(batch)
            all_segs_flat = []
            for segs in segments_batch:
                for seg in segs:
                    if seg and not seg.isspace():
                        all_segs_flat.append(seg)
                        total_segments += 1
            if all_segs_flat:
                encodings = qwen_tokenizer(all_segs_flat, add_special_tokens=False)
                for seg, ids in zip(all_segs_flat, encodings["input_ids"]):
                    if len(ids) > 1:
                        oov_counter[seg] += 1
            for text, segs in zip(batch, segments_batch):
                cached_data.append((text, segs))
        total_lines += len(chunk_lines)

print(f"\n  Total: lines={total_lines:,}, segments={total_segments:,}, "
      f"OOV types={len(oov_counter):,}, cached={len(cached_data):,}")

# Filter and take top-K
oov_filtered = [(w, f) for w, f in oov_counter.most_common() if f >= args.min_freq]
if len(oov_filtered) > args.n_oov:
    oov_filtered = oov_filtered[:args.n_oov]

oov_words = [w for w, _ in oov_filtered]
oov_to_id = {w: orig_vocab_size + i for i, w in enumerate(oov_words)}

print(f"  Selected {len(oov_words)} OOV tokens (min_freq={args.min_freq})")
print(f"  New vocab size: {orig_vocab_size + len(oov_words)}")

print("\n  Top 20 OOV:")
for w, f in oov_filtered[:20]:
    bpe_tokens = qwen_tokenizer.encode(w, add_special_tokens=False)
    bpe_str = "+".join(qwen_tokenizer.decode([t]) for t in bpe_tokens)
    print(f"    '{w}' freq={f}  BPE=({bpe_str})")

# Release RI model — free GPU memory
print("\n  Releasing RI model...")
del ri_model, ckpt
torch.cuda.empty_cache()
print("  RI model released, GPU memory freed")


# ============================================================
#  Step 3: Compute OOV embeddings (CPU only, from safetensors)
# ============================================================
print("\n" + "=" * 60)
print("  Step 3: Compute OOV embeddings (safetensors, CPU only)")
print("=" * 60)

# Load embedding weight from safetensors (no full model needed!)
st_files = glob.glob(str(QWEN_MODEL_DIR / "*.safetensors"))
embed_weight = None
for sf in st_files:
    with safe_open(sf, framework="pt", device="cpu") as st:
        if "model.embed_tokens.weight" in st.keys():
            embed_weight = st.get_tensor("model.embed_tokens.weight")
            break

if embed_weight is None:
    raise ValueError("Could not find embedding weight in safetensors")

embed_weight = embed_weight.float()  # Work in float32 on CPU
hidden_size = embed_weight.shape[1]
print(f"  Embedding: {embed_weight.shape} (loaded from safetensors, CPU)")

# Vectorized OOV embedding computation
oov_embeddings = {}
for i, oov_word in enumerate(oov_words):
    subword_ids = qwen_tokenizer.encode(oov_word, add_special_tokens=False)
    valid_ids = [sid for sid in subword_ids if sid < orig_vocab_size]

    if not valid_ids:
        avg_emb = torch.zeros(hidden_size, dtype=torch.float32)
    else:
        subword_lens = torch.tensor(
            [len(qwen_tokenizer.decode([tid]).encode("utf-8")) for tid in valid_ids],
            dtype=torch.float32
        )
        weights = subword_lens / subword_lens.sum()
        # Batch index + weighted sum in one step
        avg_emb = (embed_weight[valid_ids] * weights.unsqueeze(1)).sum(dim=0)

    oov_embeddings[oov_word] = avg_emb.bfloat16().numpy().tolist()

    if (i + 1) % 5000 == 0:
        print(f"  [{i+1}/{len(oov_words)}] embeddings computed")

print(f"  Computed embeddings for {len(oov_embeddings)} OOV tokens")

# Save OOV info
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

oov_info = {
    "oov_words": oov_words,
    "oov_freqs": {w: f for w, f in oov_filtered},
    "oov_to_id": oov_to_id,
    "oov_embeddings": oov_embeddings,
    "original_vocab_size": orig_vocab_size,
    "extended_vocab_size": orig_vocab_size + len(oov_words),
    "hidden_size": hidden_size,
}
with open(output_dir / "oov_info.json", "w", encoding="utf-8") as f:
    json.dump(oov_info, f, ensure_ascii=False, indent=2)
print(f"  Saved oov_info.json")

del embed_weight
# Don't need oov_embeddings dict anymore (saved to disk)


# ============================================================
#  Step 4: Re-tokenize from cache (CPU only, blazing fast)
# ============================================================
print("\n" + "=" * 60)
print("  Step 4: Re-tokenize from cache (CPU only)")
print("=" * 60)

seq_len = args.seq_len
val_fraction = args.val_fraction

train_inputs = []
train_labels = []
val_inputs = []
val_labels = []

np.random.seed(42)
total_input_tokens = 0
total_label_tokens = 0

# Process in batches for batch tokenization
batch_size = 4096
for i in range(0, len(cached_data), batch_size):
    batch_cached = cached_data[i:i + batch_size]
    texts = [x[0] for x in batch_cached]
    segs_list = [x[1] for x in batch_cached]

    # Batch tokenize original texts for labels
    text_encodings = qwen_tokenizer(texts, add_special_tokens=False)
    text_token_ids = text_encodings["input_ids"]

    # Build compressed input_ids per line
    for li, (text, segs) in enumerate(batch_cached):
        input_ids = []
        for seg in segs:
            if not seg or seg.isspace():
                continue
            if seg in oov_to_id:
                input_ids.append(oov_to_id[seg])
            else:
                input_ids.extend(qwen_tokenizer.encode(seg, add_special_tokens=False))

        label_ids = text_token_ids[li]

        if len(input_ids) < 10 or len(label_ids) < 10:
            continue

        total_input_tokens += len(input_ids)
        total_label_tokens += len(label_ids)

        for i_start in range(0, len(input_ids) - seq_len + 1, seq_len):
            i_chunk = input_ids[i_start:i_start + seq_len]
            if len(i_chunk) == seq_len:
                l_padded = np.full(seq_len, -100, dtype=np.int32)
                l_len = min(len(label_ids), seq_len)
                l_padded[:l_len] = label_ids[:l_len]

                if np.random.random() < val_fraction:
                    val_inputs.append(np.array(i_chunk, dtype=np.int32))
                    val_labels.append(l_padded)
                else:
                    train_inputs.append(np.array(i_chunk, dtype=np.int32))
                    train_labels.append(l_padded)

    if (i + batch_size) % 100000 < batch_size:
        compression = total_label_tokens / max(total_input_tokens, 1)
        print(f"  processed={min(i+batch_size, len(cached_data)):,}/{len(cached_data):,}, "
              f"train={len(train_inputs):,}, val={len(val_inputs):,}, "
              f"compression={compression:.3f}x")

# Free cache
del cached_data

compression = total_label_tokens / max(total_input_tokens, 1)
print(f"\n  Compression: {compression:.3f}x (input={total_input_tokens:,}, label={total_label_tokens:,})")


# ============================================================
#  Step 5: Save as memmap (stream write, no np.stack)
# ============================================================
print("\n" + "=" * 60)
print("  Step 5: Save pre-tokenized data as memmap")
print("=" * 60)

def save_memmap_safe(data_list, prefix, name):
    if not data_list:
        print(f"  No data for {prefix}, skipping")
        return 0
    n_seqs = len(data_list)
    seq_len = data_list[0].shape[0]
    bin_path = output_dir / f"{prefix}_data.bin"
    idx_path = output_dir / f"{prefix}_data.idx"
    # Stream write — no double memory from np.stack
    with open(bin_path, "wb") as f:
        for chunk in data_list:
            chunk.tofile(f)
    with open(idx_path, "w") as f:
        json.dump({"n_seqs": n_seqs, "seq_len": seq_len, "dtype": "int32"}, f)
    size_mb = n_seqs * seq_len * 4 / 1024 / 1024
    print(f"  {name}: {n_seqs:,} seqs x {seq_len} ({size_mb:.1f} MB)")
    return n_seqs

n_train = save_memmap_safe(train_inputs, "train_input", "Train input")
save_memmap_safe(train_labels, "train_label", "Train label")
n_val = save_memmap_safe(val_inputs, "val_input", "Val input")
save_memmap_safe(val_labels, "val_label", "Val label")

config = {
    "seq_len": seq_len,
    "n_train": n_train,
    "n_val": n_val,
    "original_vocab_size": orig_vocab_size,
    "extended_vocab_size": orig_vocab_size + len(oov_words),
    "n_oov": len(oov_words),
    "compression_ratio": compression,
    "min_freq": args.min_freq,
    "val_fraction": args.val_fraction,
}
with open(output_dir / "config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\n" + "=" * 60)
print(f"  Done! Output: {output_dir}")
print(f"  Train: {n_train:,}, Val: {n_val:,}")
print(f"  OOV: {len(oov_words)} tokens, compression: {compression:.3f}x")
print(f"  Vocab: {orig_vocab_size} -> {orig_vocab_size + len(oov_words)}")
print("=" * 60)