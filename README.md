# ByteSegTransformer — 基于 RL 微调的字节级分词器

[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-blue.svg)](LICENSE)

> 用 byte-level Transformer 拟合 Qwen BPE 切分行为，输出每字节位置的 0/1 切分决策，再通过 RL 微调优化「对 LLM 友好的切分」。

---

## 1. 核心思想

给定 UTF-8 字节序列 `b₁, b₂, ..., bₙ`，模型对每个字节位置输出二值决策：

- `mask[i] = 1` → 在第 i 个字节后切一刀
- `mask[i] = 0` → 不切

**示例**：`"你好世界"` → 12 字节 → Qwen 切分 `["你好", "世界"]` → mask = `[0,0,0,0,0,1,0,0,0,0,0,0]`

### 训练流程

```
Step 1: 监督预训练 — 用 Qwen BPE 标签做 BCE 监督，学「Qwen 怎么切」
Step 2: RL 微调    — 用 R_token_comp + R_lm_ppl 奖励，学「对 LLM 最友好的切法」
```

### 两条路线

| | Causal (因果掩码) | Bidirectional (双向) |
|---|---|---|
| **RL 算法** | PPO (Actor-Critic) | REINFORCE (with baseline) |
| **Value Head** | ✅ 需要估计优势函数 | ❌ 不需要 |
| **优势** | 可自回归生成 | F1 更高 (可看后文) |
| **底模 F1** | 0.9061 | **0.9730** |

---

## 2. 项目结构

```
RLANDNLP/
├── README.md                        # 本文件
├── dataset/
│   └── wikitext103.txt              # WikiText-103 语料 (515 MB, 可下载)
├── models/
│   ├── qwen/                        # Qwen 参考模型 (tokenizer + LM)
│   ├── qwen-lora/                   # LoRA 扩展词表输出
│   └── byte_seg/
│       ├── data/                    # 训练数据 (Qwen BPE 标签)
│       ├── checkpoints_causal_3m/  # Causal 3M 验证用
│       ├── checkpoints_causal_16m/ # Causal 16M (PPO 底模)
│       ├── checkpoints_bidir_16m/  # Bidir 16M (REINFORCE 底模)
│       ├── checkpoints_ppo/        # PPO 微调输出
│       └── checkpoints_reinforce/  # REINFORCE 微调输出
├── src/
│   ├── config.py                    # 全局配置 (路径、超参、设备)
│   ├── reward.py                    # RL 奖励: R_token_comp + R_lm_ppl
│   ├── arch/                        # 模型架构定义
│   │   ├── model_causal_3m.py       # Causal 3M (验证用)
│   │   ├── model_causal_16m.py      # Causal 16M (PPO 底模)
│   │   ├── model_bidir_16m.py       # Bidir 16M (REINFORCE 底模)
│   │   ├── model_ppo_16m.py         # PPO Actor-Critic
│   │   └── model_reinforce_16m.py   # REINFORCE Policy
│   └── data/
│       └── tokenize_qwen.py         # Qwen BPE 标签生成
├── scripts/
│   ├── data/                        # 数据准备
│   │   ├── download_datasets.py     # 下载 WikiText-103 + Qwen3.5-2B
│   │   ├── preprocess_qwen_lora.py  # LoRA 词表扩展预处理
│   │   └── validate_tokenizer_qwen.py # 验证 Qwen tokenizer
│   ├── train/                       # 训练
│   │   ├── train_causal_3m.py       # 监督训练 Causal 3M
│   │   ├── train_causal_16m.py      # 监督训练 Causal 16M
│   │   ├── train_bidir_16m.py       # 监督训练 Bidir 16M
│   │   ├── train_rl_ppo.py          # RL-PPO 微调
│   │   ├── train_rl_reinforce.py    # RL-REINFORCE 微调
│   │   └── train_qwen_lora.py       # LoRA 词表扩展训练
│   ├── eval/                        # 评估与推理
│   │   ├── infer_causal_16m.py      # Causal 推理
│   │   ├── infer_bidir_16m.py       # Bidir 推理
│   │   ├── test_oov_ppl.py          # OOV PPL 测试
│   │   ├── test_qwen_load.py        # Qwen 加载测试
│   │   ├── compare_ppo.py           # PPO checkpoint 对比
│   │   └── compare_reinforce.py     # REINFORCE checkpoint 对比
│   └── analysis/                    # 分析与可视化
│       ├── analyze_data_seg.py      # 分词数据分析
│       └── visualize_segmentation.py # 分词可视化
└── logs/                            # 训练日志
```

---

## 3. 环境与快速开始

```bash
conda activate torch_cuda
```

**硬件**：NVIDIA RTX 5070 Ti Laptop (12 GiB VRAM), 64GB RAM
**关键**：BF16 + TF32 + SDPA (flash attention)

```bash
# Step 0: 下载依赖
python scripts/data/download_datasets.py              # WikiText-103 + Qwen3.5-2B

# Step 1: 生成训练数据
python src/data/tokenize_qwen.py

# Step 2: 训练底模
python scripts/train/train_causal_16m.py      # Causal (PPO 路线)
python scripts/train/train_bidir_16m.py       # Bidir (REINFORCE 路线, 推荐)

# Step 3: RL 微调
python scripts/train/train_rl_ppo.py --base_ckpt models/byte_seg/checkpoints_causal_16m/model_best.pt
python scripts/train/train_rl_reinforce.py --base_ckpt models/byte_seg/checkpoints_bidir_16m/model_best.pt

# Step 4: 推理
python scripts/eval/infer_bidir_16m.py
```

---

## 4. 模型架构

### ByteSegTransformer (15.72M 参数)

| 组件 | 配置 |
|------|------|
| Byte Embedding | 256 → d_model=384 |
| Position Embedding | max_len=256 → 384 |
| Transformer Blocks | 10 层, 8 Q-heads, 2 KV-heads (GQA 4:1) |
| FFN | 384 → 1536 → 384, GELU |
| Output Head | Linear(384, 1) → per-position logit |
| Attention | `F.scaled_dot_product_attention` (SDPA/Flash) |

**Causal vs Bidir**：架构完全相同，唯一区别是 causal mask。分词是定长 NER 任务，切分点可看前后文，双向模型 F1 高 6.7%。

**RL 兼容**：
- `sample_actions(x, temperature)` → 从 Bernoulli 策略采样
- `greedy_decode(x)` → 贪心解码

---

## 5. 监督训练

### 配置

| 参数 | 值 |
|------|-----|
| 优化器 | AdamW, β=(0.9, 0.95), weight_decay=0.05 |
| LR | 1.5e-4 → 1e-5 (Warmup 1000 + Cosine Decay) |
| Batch | 128 |
| Loss | BCEWithLogitsLoss, **pos_weight=3.0** (类别均衡) |
| 混合精度 | BF16 + TF32 |
| EMA | decay=0.999 |
| 训练步数 | 15000 |

### 训练数据说明

> **注意**：上表中的监督训练和 RL 实验结果，均基于原始 `corpus.txt`（4.6 GB）语料获得。该语料由最大规模的 Wikipedia 百科（中英文混合截取）+ Emoji 数据组成，已不再包含在仓库中。当前仓库默认使用 WikiText-103（515 MB）作为替代语料，可由 `download_datasets.py` 下载。

### 结果

| 指标 | Bidir 16M | Causal 16M |
|------|-----------|------------|
| **F1_tau** | **0.9730** (τ=0.55) | 0.9061 (τ=0.95) |
| F1_default | 0.9687 | 0.8945 |
| val_loss | 0.1370 | 0.1906 |
| accuracy | 0.9756 | 0.9464 |
| 训练用时 | ~50 min | ~49 min |

![SFT Bidir vs Causal](logs/figures/sft_bidir_vs_causal.png)

---

## 6. RL 微调

### 奖励函数 (`src/reward.py`)

**核心**：

```
R(s, a) = alpha * R_token_comp + beta * R_lm_ppl
```

| 奖励 | 公式 | 含义 |
|------|------|------|
| R_token_comp | `(bytes/tokens - 1) / max(bytes-1, 1)` | 每个 token 承载越多字节 → 压缩越好 → 奖励越高 |
| R_lm_ppl | `-log(ppl) / log(baseline_ppl)` | Qwen 困惑度越低 → LLM 越能理解 → 奖励越高 |

**设计原则**：只优化 PPL 或 token 数量。

**Qwen LM**：BF16, SDPA, `use_cache=False`, frozen, 全在 GPU。

### 策略约束

用 `--kl_mode` 选择策略约束方式，防止策略偏离底模太远：

| 模式 | 公式 | 有界性 | 稳定性 |
|------|------|--------|--------|
| `kl` | Σ log(p_new/p_old) | ❌ 无界 | 差 (易爆炸) |
| `bce` **(默认)** | BCE(p_ref, p_new) | ✅ ≤0.693/维 | 好 |
| `l1` | \|p_new - p_ref\| | ✅ ≤1.0 | 最好 |

**历史教训**：KL 散度在 PPO 中极易爆炸（PPO_EPOCHS>1 时尤甚），BCE 是最稳定的默认选择。

### PPO 配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 底模 | Causal 16M best (F1=0.9061) | |
| steps / batch | 5000 / 64 | |
| lr | 3e-5 | |
| alpha / beta | 5.0 / 5.0 | 压缩与 PPL 等权 |
| clip_eps | 0.2 | PPO clip |
| kl_mode | bce | BCE 约束 |
| kl_coef | 0.05 | 约束系数 |
| entropy_coef | 0.05 | 熵 bonus |
| reward_subsample | 16 | PPL 子采样加速 |

### REINFORCE 配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 底模 | Bidir 16M best (F1=0.9730) | |
| steps / batch | 5000 / 64 | |
| lr | 5e-5 | |
| alpha / beta | 1.0 / 0.5 | |
| kl_mode | bce | BCE 约束 |
| baseline | EMA (decay=0.99) | 减方差 |

### 显存占用 (PPO 训练)

| 组件 | 显存 |
|------|------|
| Qwen LM (frozen, BF16, SDPA) | ~4.6 GB |
| PPO model + optimizer | ~1.0 GB |
| Ref model (frozen) | ~0.24 GB |
| CUDA overhead | ~0.5 GB |
| **峰值** | **~7.1 GB** |
| **剩余** | **~5 GB** |

---

## 7. RL 实验记录

### Exp1: PPO v1 — Mode Collapse (alpha=5, beta=5, lr=3e-5, kl_coef=0.05)

**结果**：Step 500 时 F1=0.0016，完全坍塌。`best_reward=-inf`。

| 阶段 | Steps | R | V | BCE | 状态 |
|------|-------|---|---|-----|------|
| Warmup | 1-160 | -8→-14 | -0.2→-8.5 | 0.1→0.6 | R 持续恶化 |
| 策略突变 | 170-200 | -14→-5 | -8.5→-5 | 0.8→**2.5** | BCE 爆表，策略跳变 |
| 伪稳定 | 200-270 | ≈-5.0 | ≈-5.0 | 1.0-2.2 | V 追踪但策略已偏 |
| 二次冲击 | 270-330 | -5→-14→-5 | 震荡 | 0.4-2.4 | 大幅波动 |
| **Eval** | **500** | — | — | — | **F1=0.0016 💀** |

**根因**：**Reward Hacking** — PPO 发现"不切分"→ 少 token → 高压缩率 → 高奖励。R_token_comp 不惩罚退化解，kl_coef=0.05 太弱压不住，lr=3e-5 步长太大导致策略突变。

![PPO Exp1 — Mode Collapse](logs/figures/ppo_exp1_a5_b5.png)

### Exp2: PPO v2 — 仍坍塌 (alpha=0.5, beta=0.5, lr=1e-5, kl_coef=0.5)

修正：降低奖励尺度 (alpha 5→0.5)、加强约束 (kl_coef 0.05→0.5)、降低 lr (3e-5→1e-5)、缩短训练 (5000→500 步)、增加保存频率 (每 50 步)。

**结果**：Step 150 时 F1=0.8940 看似稳定，但 Step 220 后 BCE 从 0.47 跳到 1.69，kl_coef 自适应升到 5.0 也压不住，Step 250 时 F1=0.7658 触发红线。

**关键发现**：
- `model_best.pt` (step 150) 是唯一有正收益的 checkpoint：F1 仅降 0.004，但 token 数减少 221，R 从 -1.56 改善到 -1.50
- `model_latest.pt` (step 200) 已开始漂移，F1 降 5%
- `model_final.pt` (step 500) 完全坍塌

**结论**：PPO 对此任务极不稳定，RL 微调窗口极窄（~150 步）。`model_best.pt` 证明微调方向正确但收益微小。需要更保守的方案：更小 lr、更短训练、或换用 REINFORCE。

![PPO Exp2 — 仍坍塌](logs/figures/ppo_exp2_a0.5_b0.5.png)

### RL 对比总览

![RL Comparison: PPO vs REINFORCE](logs/figures/rl_comparison.png)

### Exp3: REINFORCE + Bidir — 有趣的权衡 (alpha=0.5, beta=0.5, lr=1e-5, kl_coef=0.5)

用双向底模 (F1=0.973) + REINFORCE，应用 PPO 的教训：低 lr、强约束、短训练。

**训练过程**：Step 1-200 稳定 (F1=0.971, R 从 -0.60 改善到 -0.53)，Step 250+ BCE 开始缓慢上升 (0.05→0.29)，策略逐渐偏向"少切分"。Step 400 保存时 Windows 文件错误 crash。

**对比底模 (model_best.pt, step 350)**：

| 指标 | Base (Bidir) | REINFORCE | Delta |
|------|-------------|-----------|-------|
| F1_tau | 0.9732 | 0.9288 | -0.0444 |
| Precision | 0.9543 | **0.9983** | +0.0440 |
| Recall | 0.9858 | 0.8363 | -0.1495 |
| bytes/tokens | 3.19 | **3.30** | +0.11 |
| total_tokens | 16057 | **15514** | **-543** |
| R_mean | -1.10 | **-0.99** | +0.11 |
| R_std | 0.129 | **0.012** | -0.117 |

**关键发现**：
- 🎯 **Reward 显著改善**：R 从 -1.10 → -0.99 (+10%)，且方差极低 (0.012 vs 0.129)
- 📦 **Token 压缩有效**：少 543 个 token (-3.4%)，bytes/tokens 从 3.19 → 3.30
- ⚖️ **Precision/Recall 权衡**：Precision 达 0.998 (几乎不误切)，但 Recall 降至 0.836 (漏切多)
- 🔍 **策略倾向**：REINFORCE 学会了"不确定就不切"——更保守但更安全

**结论**：REINFORCE + 双向注意力确实产生了"魔法"——模型学会了更保守的切分策略，在减少 token 的同时几乎不误切。这是一个有趣的 **precision-first** 权衡。

![REINFORCE Training](logs/figures/reinforce_run1_fresh.png)

![REINFORCE Precision-Recall Tradeoff](logs/figures/reinforce_precision_recall.png)

### 模型对比总结

![Model Comparison Summary](logs/figures/model_comparison.png)

---

## 8. 词表扩展 (Qwen LoRA)

### 目标

将 RI 分词器发现的 OOV 高频片段注册为新 token，扩展 Qwen 词表，通过 LoRA 微调让 LLM 学会使用这些新 token。

### 流程

```
1. RI 分词 → 统计 OOV (Qwen BPE 需多个 subword 的片段)
2. 选 Top-K OOV (按频率排序，min_freq 过滤)
3. 计算新 token embedding (subword 加权平均)
4. 生成压缩的 input_ids (OOV → 单 token) + 原始 label_ids
5. LoRA 微调 Qwen
```

### 预处理脚本

```bash
# 下载 WikiText-103 语料 + Qwen3.5-2B 模型
python scripts/data/download_datasets.py              # 全部
python scripts/data/download_datasets.py --only wikitext  # 仅语料
python scripts/data/download_datasets.py --only qwen      # 仅模型

# 预处理 (单遍扫描, GPU 推理 + 内存缓存)
python scripts/data/preprocess_qwen_lora.py \
    --corpus dataset/wikitext103.txt \
    --n_oov 24000 --min_freq 50 \
    --gpu_batch 2048 --read_chunk 16384
```

---

## 9. 踩坑记录

### 坑 1：训练数据全放 GPU，白吃 840MB

训练数据保留在 CPU，只把 mini-batch 移到 GPU：
```python
x = torch.from_numpy(data).long()  # CPU
batch = x[idx].to(device)           # 只移 batch
```

### 坑 2：手动 attention 显存爆到 10.6GB

L=256 时 L²=65536，手动 `q @ k.T` 物化完整 attention 矩阵。

**修复**：用 `F.scaled_dot_product_attention` (SDPA)，自动选 flash attention / memory-efficient 后端：

| 方案 | 显存 | 速度 |
|------|------|------|
| 手动 attention | 10.6 GB | 1.5 sps |
| **SDPA** | **6.1 GB** | **5.0 sps** |

### 坑 3：评估后显存不释放

评估后 `torch.cuda.empty_cache()` 释放 reserved 显存。

### 坑 4：KL 散度爆炸 / Reward Hacking

PPO_EPOCHS>1 时 KL 极易爆炸。更深层问题：R_token_comp 奖励不惩罚退化解（不切分），策略发现 reward hacking 捷径。修复：PPO_EPOCHS=1 + BCE 约束 + 自适应 kl_coef + **降低 alpha** + **加大 kl_coef**。

### 坑 5：预处理两遍扫描浪费算力

原预处理对语料做两遍完整扫描（OOV 统计 + 重分词），每遍都做 GPU RI 推理。优化为单遍扫描 + 内存缓存中间结果，时间减半。

### 最终优化效果

| 指标 | 优化前 | 优化后 |
|------|--------|--------|
| 速度 | 0.57 sps | **4.60 sps** (8x) |
| 前向显存 | 10.6 GB | 6.1 GB |

---

## 10. 命名规范

所有文件名遵循 `动作_目标_补充.py` 三段式：

| 类别 | 示例 |
|------|------|
| 模型 | `model_causal_16m.py`, `model_ppo_16m.py` |
| 训练 | `train_causal_16m.py`, `train_rl_ppo.py` |
| 推理 | `infer_causal_16m.py` |
| 数据 | `tokenize_qwen.py`, `preprocess_qwen_lora.py` |

脚本按功能分目录：

| 目录 | 用途 |
|------|------|
| `scripts/data/` | 数据准备与下载 |
| `scripts/train/` | 模型训练 |
| `scripts/eval/` | 评估、推理、对比 |
| `scripts/analysis/` | 分析与可视化 |

---

## 11. 远景：从离散分词到连续潜空间

> 以下是对分词器进化路线的思考，从当前的字节级分词出发，走向连续化与扩散生成。

### 第一阶段：离散压缩（SFT 底模）

模型学会将连续的字节流，按照人类语言的习惯（BPE），切分成离散的 Token。这是建立基础的映射，是学会"人类的词汇"。

### 第二阶段：寻优重组（RL 探索）

打破人类的切分习惯。通过 Reward（比如 PPL + λ⋅ Token数），强迫模型在离散空间中寻找信息论上的最优解。模型开始把高频搭配（如 `in the meantime`）合并成单一 Token。

### 第三阶段：语义涌现（迭代进化）

切分器与 LLM 闭环迭代。LLM 越强，切分器就越能发现深层的语义关联。切分器不再是按"词频"切分，而是按"语义不可分割性"切分。**元 Token 诞生**——一个 Token 可能不再对应任何人类语言中的词，而是代表一种复杂的逻辑关系、一段固定的推理链、甚至一种情绪状态。

### 第四阶段：连续化与潜空间（VAE 化）

当元 Token 膨胀到极致，离散的 One-Hot 编码（词表矩阵）变得极度稀疏且难以泛化。此时，自然过渡到 VAE 架构：Encoder 将字节流映射为连续的潜变量 z，Decoder 从 z 还原输出。**我们彻底抛弃了离散的 Token 边界！**

### 第五阶段：原生推理范式（DiT + DDPM）

因为潜空间是连续的，我们不再需要用自回归（NTP）一点点往外蹦字。我们直接在潜空间上跑扩散模型！推理变成了：先在潜空间生成一个代表全局意图的粗略噪声分布，然后逐步去噪（推理细化），最后一步解码回自然语言。**从线性生成跃迁为全局并发生成。**

```
SFT (BPE 拟合) → RL (寻优重组) → 迭代 (语义涌现) → VAE (连续化) → DiT+DDPM (扩散推理)
     ↑ 当前                                                       ↑ 终极目标
```

---

## 致谢

Co-authored-by: GLM5.1
