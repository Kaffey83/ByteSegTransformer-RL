"""
tokenize_qwen.py — 用 Qwen 分词器对 wikitext103.txt 切分，生成 byte-level 训练数据
================================================================================
输出: models/byte_seg/data/ 下的 train.npz.npy, val.npz.npy, meta.json

mask 含义:
  mask[i] = 1 表示在 byte i 后面切一刀
  最后一个 byte 的 mask 永远为 0 (无意义)
"""
import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer

# ===== 路径 (使用项目根目录) =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS = PROJECT_ROOT / "dataset" / "wikitext103.txt"
MODEL_DIR = PROJECT_ROOT / "models" / "qwen"
OUT_DIR = PROJECT_ROOT / "models" / "byte_seg" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===== 参数 =====
SEQ_LEN = 256
N_TRAIN = 200_000
N_VAL = 5_000
MIN_LEN = 8
MAX_LEN = SEQ_LEN
TRAIN_VAL_RATIO = N_TRAIN / (N_TRAIN + N_VAL)
SEED = 20250608
SAMPLE_FRACTION = 0.10

if "TINY_TEST" in os.environ:
    N_TRAIN = 500
    N_VAL = 100
    SAMPLE_FRACTION = 0.01
    print("[TINY_TEST] 小样本模式")
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
print(f"[设备] {device}, torch={torch.__version__}")

# ===== 加载分词器 =====
print(f"[1] 加载 Qwen 分词器: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
print(f"    vocab_size = {tokenizer.vocab_size}")

# ===== 读取 corpus (流式 reservoir sampling) =====
print(f"\n[2] 读取 corpus: {CORPUS}")
N_RESERVOIR = max(int((N_TRAIN + N_VAL) * 2.0), 50_000)
reservoir = []
seen = 0
with open(CORPUS, "r", encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n").rstrip("\r")
        if not line:
            continue
        seen += 1
        if len(reservoir) < N_RESERVOIR:
            reservoir.append(line)
        else:
            j = np.random.randint(0, seen)
            if j < N_RESERVOIR:
                reservoir[j] = line
        if (seen % 200_000) == 0:
            print(f"  ... 已扫 {seen:,} 行, reservoir {len(reservoir):,}")
print(f"    总行数: {seen:,}, 保留 {len(reservoir):,}")
np.random.shuffle(reservoir)
lines = reservoir

# ===== 处理样本 =====
_debug = {"too_short": 0, "bytes_mismatch": 0, "ok": 0}

def process_line(text: str):
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) < MIN_LEN:
        _debug["too_short"] += 1
        return None
    if len(raw) > MAX_LEN:
        raw = raw[:MAX_LEN]

    text_trunc = raw.decode("utf-8", errors="ignore")
    ids = tokenizer.encode(text_trunc, add_special_tokens=False)

    all_bytes = bytearray()
    for i, tid in enumerate(ids):
        s = tokenizer.decode([tid])
        b = s.encode("utf-8", errors="ignore")
        all_bytes.extend(b)

    if bytes(all_bytes) != raw:
        _debug["bytes_mismatch"] += 1
        return None

    mask = [0] * len(raw)
    pos = 0
    for i, tid in enumerate(ids):
        s = tokenizer.decode([tid])
        b = s.encode("utf-8", errors="ignore")
        n = len(b)
        pos += n
        if i < len(ids) - 1:
            mask[pos - 1] = 1
    mask[-1] = 0
    _debug["ok"] += 1
    return list(raw), mask

print(f"\n[3] 处理样本...")
t0 = time.time()
samples = []
for i, line in enumerate(lines):
    r = process_line(line)
    if r is not None:
        samples.append(r)
    if (i + 1) % 50_000 == 0:
        print(f"  ... {i+1:,} 行处理完, 有效 {len(samples):,}, 用时 {time.time()-t0:.1f}s")

print(f"  共 {len(samples):,} 有效样本, 用时 {time.time()-t0:.1f}s")
print(f"  调试: {_debug}")
if len(samples) < N_TRAIN + N_VAL:
    N_TRAIN = max(1000, int(len(samples) * TRAIN_VAL_RATIO))
    N_VAL = min(len(samples) - N_TRAIN, len(samples) // 20)
    print(f"  调整: N_TRAIN={N_TRAIN}, N_VAL={N_VAL}")

np.random.shuffle(samples)
train_samples = samples[:N_TRAIN]
val_samples = samples[N_TRAIN:N_TRAIN + N_VAL]
print(f"\n  训练集: {len(train_samples):,}")
print(f"  验证集: {len(val_samples):,}")

# ===== 写出 =====
def save_bin(samples, out_path):
    n = len(samples)
    bytes_arr = np.zeros((n, SEQ_LEN), dtype=np.uint8)
    mask_arr = np.zeros((n, SEQ_LEN), dtype=np.uint8)
    for i, (b_list, m_list) in enumerate(samples):
        L = len(b_list)
        bytes_arr[i, :L] = b_list
        mask_arr[i, :L] = m_list
    np.save(out_path, {"bytes": bytes_arr, "mask": mask_arr})
    print(f"  -> {out_path}  bytes:{bytes_arr.shape} mask:{mask_arr.shape}")

print(f"\n[4] 写出数据")
save_bin(train_samples, OUT_DIR / "train.npz")
save_bin(val_samples, OUT_DIR / "val.npz")

meta = {
    "vocab_size": 256, "seq_len": SEQ_LEN,
    "n_train": len(train_samples), "n_val": len(val_samples),
    "min_len": MIN_LEN, "max_len": MAX_LEN,
    "qwen_vocab": tokenizer.vocab_size, "qwen_class": type(tokenizer).__name__,
    "seed": SEED, "device": device,
}
with open(OUT_DIR / "meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(f"  -> {OUT_DIR / 'meta.json'}")