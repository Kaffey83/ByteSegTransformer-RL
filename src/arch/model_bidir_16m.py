"""
model_bidir_16m — Bidirectional 16M 模型
===========================================
双向 byte-level Transformer, 无 causal mask, GQA, SDPA, head_bias。

路线: Bidirectional -> RL-REINFORCE
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BidirectionalSelfAttention(nn.Module):
    """双向自注意力 (无 causal mask)"""
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        q_dim = n_heads * self.head_dim
        kv_dim = n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, q_dim, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x):
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        dropout_p = self.dropout if (self.dropout > 0 and self.training) else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = BidirectionalSelfAttention(d_model, n_heads, n_kv_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ByteSegTransformerBidir(nn.Module):
    """双向字节级分词 Transformer (无 causal mask)

    输入: bytes [bs, L] int64 (0..255)
    输出: logits [bs, L] float — 每位置切分 logit
    最后一位的 logit 不参与 loss (约定)
    """
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        n_layers: int = 10,
        max_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, n_kv_heads, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        """x: [bs, L] int64 (bytes 0..255) -> logits [bs, L]"""
        B, L = x.shape
        assert L <= self.max_len
        pos = torch.arange(L, device=x.device, dtype=torch.long)
        h = self.tok_emb(x) + self.pos_emb(pos)[None, :, :]
        h = self.emb_drop(h)
        for blk in self.blocks:
            if use_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        h = self.ln_f(h)
        return self.head(h).squeeze(-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def sample_actions(self, x: torch.Tensor, temperature: float = 1.0) -> tuple:
        """从策略中采样动作 (用于 RL)"""
        logits = self.forward(x)
        scaled_logits = logits / temperature
        probs = torch.sigmoid(scaled_logits)
        actions = torch.bernoulli(probs)
        log_prob_1 = -F.softplus(-scaled_logits)
        log_prob_0 = -F.softplus(scaled_logits)
        log_probs = actions * log_prob_1 + (1 - actions) * log_prob_0
        return actions.long(), log_probs, logits

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor) -> torch.Tensor:
        """贪心解码"""
        logits = self.forward(x)
        return (logits > 0).long()


def make_model_bidir(d_model: int = 384, n_layers: int = 10, n_heads: int = 8,
                     n_kv_heads: int = 2, max_len: int = 128, dropout: float = 0.1):
    return ByteSegTransformerBidir(
        vocab_size=256,
        d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads,
        n_layers=n_layers, max_len=max_len, dropout=dropout,
    )