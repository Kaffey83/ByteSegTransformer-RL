"""
infer_causal_16m — 推理 Causal 16M 模型
动作: infer | 目标: causal | 补充: 16m

加载模型, 对文本做切分, 对比 Qwen BPE。

路线: Causal
"""
import sys
import argparse
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_causal_16m import make_model_large
from config import QWEN_MODEL_DIR, CKPT_CAUSAL_16M_DIR

CKPT_DIR = CKPT_CAUSAL_16M_DIR
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    model = make_model_large(
        d_model=args["d_model"], n_layers=args["n_layers"],
        n_heads=args["n_heads"], n_kv_heads=args.get("n_kv_heads", 2),
        max_len=args["max_len"], dropout=args.get("dropout", 0.1),
    )
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    print(f"[加载] {ckpt_path}  step={ckpt.get('step','?')}  F1={ckpt.get('f1','?')}")
    return model, args


@torch.no_grad()
def predict_mask(model, byte_tensor: torch.Tensor) -> torch.Tensor:
    logits = model(byte_tensor.unsqueeze(0))[0]
    return (logits > 0).long()


def compare_one(tokenizer, model, text: str, max_len: int = 128):
    raw = text.encode("utf-8")
    if len(raw) > max_len:
        raw = raw[:max_len]
        text_use = raw.decode("utf-8", errors="ignore")
    else:
        text_use = text

    x = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).long().to(device)
    pred_mask = predict_mask(model, x).cpu().numpy()

    my_tokens = []
    start = 0
    for i in range(len(pred_mask) - 1):
        if pred_mask[i] == 1:
            my_tokens.append(raw[start:i+1].decode("utf-8", errors="replace"))
            start = i + 1
    if start < len(raw):
        my_tokens.append(raw[start:].decode("utf-8", errors="replace"))

    qwen_ids = tokenizer.encode(text_use, add_special_tokens=False)
    qwen_tokens = [tokenizer.decode([tid]) for tid in qwen_ids]

    print(f"  text: {text_use[:80]!r}{'...' if len(text_use)>80 else ''}")
    print(f"  [模型] ({len(my_tokens)}段):", " | ".join(f"{t!r}" for t in my_tokens[:12]))
    print(f"  [Qwen] ({len(qwen_tokens)}段):", " | ".join(f"{t!r}" for t in qwen_tokens[:12]))
    match = (len(my_tokens) == len(qwen_tokens))
    print(f"  段数一致: {match} (模型={len(my_tokens)}, Qwen={len(qwen_tokens)})")
    return match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(CKPT_DIR / "model_best_ema.pt"))
    ap.add_argument("--max_len", type=int, default=128)
    args = ap.parse_args()

    if not Path(args.ckpt).exists():
        fallback = CKPT_DIR / "model_best.pt"
        if fallback.exists():
            print(f"[提示] 使用 {fallback}")
            args.ckpt = str(fallback)
        else:
            print(f"[错误] checkpoint 不存在: {args.ckpt}"); sys.exit(1)

    model, margs = load_model(args.ckpt)
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_MODEL_DIR))

    samples = [
        "你好世界",
        "卫东区是中华人民共和国河南省平顶山市的一个市辖区。",
        "Hello, world! This is a test of the segmentation network.",
        "The quick brown fox jumps over the lazy dog.",
        "Qwen3.5-2B-Base 是一个强大的语言模型。",
        "今天天气真好，我们一起去公园玩吧！",
        "abc123def456",
        "A B  C   D    E",
        "©®™ 数学公式: x² + y² = z²",
        "卫东区是中华人民共和国河南省平顶山市的一个市辖区。面积103平方公里，总人口約32万人。",
    ]
    n_match = 0
    for i, s in enumerate(samples):
        print(f"\n--- 样本 {i+1}/{len(samples)} ---")
        if compare_one(tokenizer, model, s, args.max_len):
            n_match += 1
    print(f"\n段数匹配: {n_match}/{len(samples)}")


if __name__ == "__main__":
    main()