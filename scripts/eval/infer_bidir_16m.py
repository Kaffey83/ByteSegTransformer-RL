"""
infer_bidir_16m — 推理 Bidirectional 16M 模型
================================================
动作: infer | 目标: bidir | 补充: 16m

加载双向 EMA 模型，对输入文本做分词推理，对比 Qwen BPE 结果。
使用阈值优化后的最优 τ。

路线: Bidirectional
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_bidir_16m import make_model_bidir
from config import DATA_DIR

CKPT_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_bidir_16m"

# TODO: 实现完整推理逻辑 (类似 infer_v3.py 但加载双向模型)
def main():
    print("infer_bidir_16m — TODO: 实现双向模型推理")

if __name__ == "__main__":
    main()