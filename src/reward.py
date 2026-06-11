"""
reward.py — PPO 奖励函数
=====================================
R(s, a) = alpha * R_token_comp + beta * R_lm_ppl

R_token_comp: 等效 Token 压缩 — bytes/tokens 比率, 直接优化 token 数量
R_lm_ppl:    LM 困惑度奖励 — 确保 LLM 还能理解 (Qwen perplexity)

核心原则: 只优化 PPL 或 token 数量, 不加启发式约束。
"""
import math
import torch
import torch.nn.functional as F


def _split_by_mask(raw: bytes, mask) -> list:
    """根据 mask 切分 bytes 为 segments"""
    segments = []
    start = 0
    for i in range(len(mask) - 1):
        if mask[i] == 1:
            segments.append(raw[start:i + 1])
            start = i + 1
    if start < len(raw):
        segments.append(raw[start:])
    return segments if segments else [raw]


class RewardFunction:
    """
    PPO 奖励: Token 压缩 + PPL 质量

    Args:
        qwen_model_dir: Qwen LM 路径
        device: 计算设备 (GPU)
        alpha: R_token_comp 权重
        beta: R_lm_ppl 权重
        max_len: 最大字节长度
        ppl_micro_batch: PPL 微批次大小
    """

    def __init__(
        self,
        qwen_model_dir: str,
        device: str = "cuda",
        alpha: float = 1.0,
        beta: float = 0.5,
        max_len: int = 256,
        ppl_micro_batch: int = 4,
    ):
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.max_len = max_len
        self.ppl_micro_batch = ppl_micro_batch

        # 加载 Qwen tokenizer + LM (frozen, BF16, 全在 GPU)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"[Reward] loading Qwen: {qwen_model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(qwen_model_dir)
        self.lm = AutoModelForCausalLM.from_pretrained(
            qwen_model_dir,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="sdpa",
        )
        self.lm.config.use_cache = False  # PPL 不需要 KV 缓存
        self.lm.eval()
        for p in self.lm.parameters():
            p.requires_grad = False
        n_params = sum(p.numel() for p in self.lm.parameters())
        print(f"[Reward] Qwen loaded on {device}, {n_params / 1e9:.2f}B params, frozen, no_kv_cache")

        self._baseline_cache = {}

    # ============================================================
    #  Main entry
    # ============================================================

    @torch.no_grad()
    def compute_reward(
        self,
        byte_arrays: list,       # list of bytearray/bytes
        actions: torch.Tensor,    # [B, L] int64, 0/1 切分决策
    ) -> torch.Tensor:
        """
        Returns: rewards [B] float
        """
        B = len(byte_arrays)
        assert actions.shape[0] == B

        r_token = self._token_compression_reward(byte_arrays, actions)
        r_ppl = self._lm_ppl_reward(byte_arrays, actions)

        return self.alpha * r_token + self.beta * r_ppl

    # ============================================================
    #  R_token_comp: bytes / tokens 比率
    # ============================================================

    def _token_compression_reward(
        self,
        byte_arrays: list,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        R_token_comp = (bytes / tokens - 1) / max(bytes - 1, 1)

        bytes/tokens 越大 → 每个 token 承载越多字节 → 压缩越好 → 奖励越高
        归一化到 [0, 1] 附近
        """
        B = len(byte_arrays)
        rewards = []
        for i in range(B):
            raw = byte_arrays[i]
            n_bytes = len(raw)
            if n_bytes == 0:
                rewards.append(0.0)
                continue
            mask = actions[i, :n_bytes].cpu().numpy()
            segments = _split_by_mask(raw, mask)
            total_tokens = sum(
                len(self.tokenizer.encode(
                    seg.decode("utf-8", errors="replace"),
                    add_special_tokens=False,
                ))
                for seg in segments
            )
            if total_tokens == 0:
                rewards.append(0.0)
                continue
            ratio = n_bytes / total_tokens
            rewards.append((ratio - 1) / max(n_bytes - 1, 1))
        return torch.tensor(rewards, dtype=torch.float32, device=self.device)

    # ============================================================
    #  R_lm_ppl: Qwen perplexity (batched + micro-batch)
    # ============================================================

    @torch.no_grad()
    def _lm_ppl_reward(
        self,
        byte_arrays: list,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        R_lm_ppl = -log(ppl) / log(baseline_ppl)

        ppl 低 → LLM 理解好 → 奖励高
        baseline_ppl: Qwen 原始 BPE 切分的 perplexity (缓存)
        """
        B = len(byte_arrays)
        all_token_ids = []
        valid_lengths = []
        texts_for_baseline = []

        for i in range(B):
            raw = byte_arrays[i]
            if len(raw) == 0:
                all_token_ids.append([])
                valid_lengths.append(0)
                texts_for_baseline.append("")
                continue

            text = raw.decode("utf-8", errors="replace")
            mask = actions[i, :len(raw)].cpu().numpy()
            segments = _split_by_mask(raw, mask)
            ids = []
            for seg in segments:
                ids.extend(self.tokenizer.encode(
                    seg.decode("utf-8", errors="replace"),
                    add_special_tokens=False,
                ))
            all_token_ids.append(ids)
            valid_lengths.append(len(ids))
            texts_for_baseline.append(text)

        # Batch PPL
        valid_indices = [i for i in range(B) if valid_lengths[i] >= 2]
        ppl_map = self._compute_ppl_batch(all_token_ids, valid_indices, valid_lengths)

        # Baseline PPL (cached)
        baseline_ppls = self._get_baseline_ppl_batch(texts_for_baseline)

        rewards = []
        for i in range(B):
            ppl = ppl_map.get(i, 0.0)
            bp = baseline_ppls[i]
            if bp > 1 and ppl > 0:
                rewards.append(-math.log(max(ppl, 1e-10)) / math.log(max(bp, 1e-10)))
            else:
                rewards.append(0.0)

        return torch.tensor(rewards, dtype=torch.float32, device=self.device)

    # ============================================================
    #  Batched PPL computation (micro-batch + length-sort)
    # ============================================================

    @torch.no_grad()
    def _compute_ppl_batch(self, all_token_ids, valid_indices, valid_lengths):
        """Compute PPL for a batch of token ID lists using micro-batches."""
        if not valid_indices:
            return {}

        result = {}
        micro = self.ppl_micro_batch
        pad_id = self.tokenizer.pad_token_id or 0

        for mb_start in range(0, len(valid_indices), micro):
            mb_indices = valid_indices[mb_start:mb_start + micro]
            # Sort by length to minimize padding
            sorted_mb = sorted(mb_indices, key=lambda i: valid_lengths[i])
            max_t = valid_lengths[sorted_mb[-1]]

            batch_ids = []
            attn_masks = []
            for i in sorted_mb:
                ids = all_token_ids[i]
                pad_len = max_t - len(ids)
                batch_ids.append(ids + [pad_id] * pad_len)
                attn_masks.append([1] * len(ids) + [0] * pad_len)

            input_ids = torch.tensor(batch_ids, dtype=torch.long, device=self.device)
            attn_mask = torch.tensor(attn_masks, dtype=torch.long, device=self.device)

            with torch.amp.autocast(device_type=self.device, dtype=torch.bfloat16):
                outputs = self.lm(input_ids, attention_mask=attn_mask)
                logits = outputs.logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attn_mask[:, 1:].contiguous()

            token_ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='none',
            ).view(len(sorted_mb), -1)
            token_ce = token_ce * shift_mask.float()

            for j, i in enumerate(sorted_mb):
                n_valid = valid_lengths[i] - 1
                if n_valid > 0:
                    mean_ce = token_ce[j, :n_valid].sum().item() / n_valid
                    ppl = math.exp(min(mean_ce, 20.0))
                    result[i] = ppl

        return result

    # ============================================================
    #  Batch baseline PPL (with cache)
    # ============================================================

    @torch.no_grad()
    def _get_baseline_ppl_batch(self, texts: list) -> list:
        """Batch baseline PPL with caching"""
        B = len(texts)
        results = [1.0] * B
        uncached_indices = []
        uncached_texts = []

        for i in range(B):
            key = texts[i][:64] if texts[i] else ""
            if key in self._baseline_cache:
                results[i] = self._baseline_cache[key]
            elif len(texts[i]) > 0:
                uncached_indices.append(i)
                uncached_texts.append(texts[i])

        if not uncached_indices:
            return results

        all_ids = []
        lengths = []
        for text in uncached_texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            all_ids.append(ids)
            lengths.append(len(ids))

        valid_idx = [j for j in range(len(all_ids)) if lengths[j] >= 2]
        ppl_map = self._compute_ppl_batch(all_ids, valid_idx, lengths)

        for j in range(len(uncached_texts)):
            if j in ppl_map:
                orig_i = uncached_indices[j]
                key = texts[orig_i][:64] if texts[orig_i] else ""
                self._baseline_cache[key] = ppl_map[j]
                results[orig_i] = ppl_map[j]

        # Limit cache size
        if len(self._baseline_cache) > 10000:
            keys = list(self._baseline_cache.keys())
            for k in keys[:5000]:
                del self._baseline_cache[k]

        return results


class RewardCompOnly:
    """
    仅 Token 压缩奖励 (不需要 Qwen LM, 调试用)
    R = (bytes / tokens - 1) / max(bytes - 1, 1)
    """

    def __init__(self, qwen_model_dir: str = None, device: str = "cuda", alpha: float = 1.0):
        self.device = device
        self.alpha = alpha
        if qwen_model_dir:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(qwen_model_dir)
        else:
            self.tokenizer = None

    @torch.no_grad()
    def compute_reward(self, byte_arrays, actions):
        B = len(byte_arrays)
        rewards = []
        for i in range(B):
            raw = byte_arrays[i]
            n_bytes = len(raw)
            if n_bytes == 0:
                rewards.append(0.0)
                continue
            mask = actions[i, :n_bytes].cpu().numpy()
            segments = _split_by_mask(raw, mask)
            total_tokens = sum(
                len(self.tokenizer.encode(
                    seg.decode("utf-8", errors="replace"),
                    add_special_tokens=False,
                ))
                for seg in segments
            )
            if total_tokens == 0:
                rewards.append(0.0)
                continue
            ratio = n_bytes / total_tokens
            rewards.append(self.alpha * (ratio - 1) / max(n_bytes - 1, 1))
        return torch.tensor(rewards, dtype=torch.float32, device=self.device)