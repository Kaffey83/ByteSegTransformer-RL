"""
config — 全局配置
====================
集中管理路径、超参数、设备。所有脚本从这里读取配置。
"""
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


# ===== 项目根目录 =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ===== 固定路径 =====
CORPUS_PATH = PROJECT_ROOT / "dataset" / "wikitext103.txt"
QWEN_MODEL_DIR = PROJECT_ROOT / "models" / "qwen"
DATA_DIR = PROJECT_ROOT / "models" / "byte_seg" / "data"
CKPT_CAUSAL_3M_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_causal_3m"
CKPT_CAUSAL_16M_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_causal_16m"
CKPT_BIDIR_16M_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_bidir_16m"
CKPT_PPO_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_ppo"
LOG_DIR = PROJECT_ROOT / "logs"


# ===== 设备 =====
def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

DEVICE = get_device()


@dataclass
class ModelConfig:
    """模型架构配置 (ByteSegTransformerLarge)"""
    vocab_size: int = 256           # byte-level: 0~255
    d_model: int = 384              # 隐藏维度
    n_heads: int = 8                # Q 注意力头数
    n_kv_heads: int = 2             # KV 头数 (GQA, 减少 KV cache)
    n_layers: int = 10              # Transformer 层数
    max_len: int = 128              # 最大序列长度 (字节)
    dropout: float = 0.1            # dropout 率
    ffn_expand: int = 4             # FFN 扩展倍数

    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def param_estimate(self) -> int:
        """粗略参数量估计"""
        d, L, H, HKV = self.d_model, self.n_layers, self.n_heads, self.n_kv_heads
        hd = self.head_dim()
        emb = 2 * self.vocab_size * d
        q = d * (H * hd)
        k = d * (HKV * hd)
        v = d * (HKV * hd)
        o = (H * hd) * d
        ffn = d * (d * self.ffn_expand) * 2
        ln = d * 2 * 2
        per_block = q + k + v + o + ffn + ln
        total = emb + L * per_block + d * 2 + d
        return total


@dataclass
class TrainConfig:
    """训练超参数配置"""
    # 数据
    seq_len: int = 128
    n_train: int = 200_000
    n_val: int = 5_000
    min_len: int = 8
    sample_fraction: float = 0.10

    # 优化
    steps: int = 10000
    batch: int = 192
    lr: float = 1.5e-4
    min_lr: float = 1e-5
    warmup_steps: int = 500
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # 类别均衡 (mask=1 约 25%, mask=0 约 75%)
    pos_weight: float = 3.0

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.999

    # 混合精度
    use_bf16: bool = True

    # 评估/保存
    eval_every: int = 500
    ckpt_every: int = 2000
    log_every: int = 50

    # 随机种子
    seed: int = 20260610

    # 恢复训练
    resume: Optional[str] = None