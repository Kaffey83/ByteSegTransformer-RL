"""
analyze_data_seg — 分析训练数据统计
动作: analyze | 目标: data | 补充: seg
==============================================================
分析 0/1 分布, 为 pos_weight 提供数据依据。
"""
import numpy as np
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "models" / "byte_seg" / "data"

print("=" * 60)
print("  训练数据分析 — Qwen BPE 切分 0/1 分布")
print("=" * 60)

meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
print(f"\n[meta] seq_len={meta['seq_len']}, n_train={meta['n_train']}, n_val={meta['n_val']}")

train_npz = np.load(DATA_DIR / "train.npz.npy", allow_pickle=True).item()
mask = train_npz["mask"]
bytes_data = train_npz["bytes"]

print(f"\n[1] 全局 0/1 分布")
n1 = int(mask.sum())
n0 = mask.size - n1
ratio_01 = n0 / n1
print(f"  mask=1 (切分点): {n1:>12,} ({n1/mask.size*100:.2f}%)")
print(f"  mask=0 (非切分): {n0:>12,} ({n0/mask.size*100:.2f}%)")
print(f"  0/1 比值:       {ratio_01:.4f}")
print(f"  -> 建议 pos_weight = {ratio_01:.2f}")

mask_nl = mask[:, :-1]
n1_nl = int(mask_nl.sum())
n0_nl = mask_nl.size - n1_nl
print(f"\n[2] 排除最后一位 (不参与 loss)")
print(f"  mask=1: {n1_nl:>12,} ({n1_nl/mask_nl.size*100:.2f}%)")
print(f"  mask=0: {n0_nl:>12,} ({n0_nl/mask_nl.size*100:.2f}%)")
print(f"  0/1 比值: {n0_nl/n1_nl:.4f}")

print(f"\n[3] 每位置切分率 (前30位)")
per_pos = mask_nl.sum(axis=0) / mask_nl.shape[0]
for i in range(min(30, len(per_pos))):
    bar = "#" * int(per_pos[i] * 100)
    print(f"  pos {i:>3}: {per_pos[i]*100:5.2f}% {bar}")
print(f"\n  平均切分率: {per_pos.mean()*100:.2f}%")
print(f"  最高: pos={per_pos.argmax()}, rate={per_pos.max()*100:.2f}%")
print(f"  最低: pos={per_pos.argmin()}, rate={per_pos.min()*100:.2f}%")

print(f"\n[4] 平均 token 长度")
seg_lengths = []
for i in range(min(mask.shape[0], 50000)):
    m = mask[i]
    valid = int((bytes_data[i] > 0).sum())
    if valid == 0:
        continue
    n_cuts = int(m[:valid].sum())
    n_tokens = n_cuts + 1
    seg_lengths.append(valid / n_tokens)
seg_lengths = np.array(seg_lengths)
print(f"  平均 token 长度 (bytes/token): {seg_lengths.mean():.2f}")
print(f"  中位数: {np.median(seg_lengths):.2f}")

print(f"\n[5] 样本有效长度分布")
valid_lens = []
for i in range(min(mask.shape[0], 10000)):
    valid = int((bytes_data[i] > 0).sum())
    valid_lens.append(valid)
valid_lens = np.array(valid_lens)
for threshold in [64, 128, 192, 256]:
    pct = (valid_lens >= threshold).mean() * 100
    print(f"  >= {threshold} bytes: {pct:.1f}%")
print(f"  平均有效长度: {valid_lens.mean():.1f}")

print(f"\n{'='*60}")
print(f"  结论: pos_weight 应设为 {ratio_01:.2f} (数据驱动)")
print(f"{'='*60}")