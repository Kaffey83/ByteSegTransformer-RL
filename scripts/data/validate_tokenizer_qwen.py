"""
validate_qwen.py — 验证 Qwen tokenizer 基础功能
"""
import torch
from pathlib import Path
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "qwen"
DATA_PATH = PROJECT_ROOT / "dataset" / "wikitext103.txt"

device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
print(f"[设备] torch={torch.__version__}, device={device}")

print(f"\n[1] 加载分词器: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
print(f"    vocab_size={tokenizer.vocab_size}, class={tokenizer.__class__.__name__}")

print(f"\n[2] 读取语料第一行")
with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.readline().rstrip("\n")
print(f"    长度={len(text)}, 内容={text[:100]}...")

print(f"\n[3] 切分")
ids = tokenizer.encode(text, add_special_tokens=False)
tokens = tokenizer.convert_ids_to_tokens(ids)
print(f"    token数={len(tokens)}, 压缩率={len(text)/len(tokens):.2f} 字符/token")

print(f"\n[4] 验证: decode还原")
reconstructed = tokenizer.decode(ids)
print(f"    一致: {reconstructed == text}")