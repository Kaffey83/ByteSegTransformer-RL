"""
model_ppo_16m — PPO Actor-Critic 16M 模型
=============================================
共享骨干 Actor-Critic, Causal, GQA, Policy Head + Value Head。

路线: Causal -> RL-PPO
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Causal self-attention with GQA, SDPA (flash attention)"""
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_len: int, dropout: float = 0.0):
        super().__init__()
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
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_len, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads, max_len, dropout)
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


class ByteSegTransformerPPO(nn.Module):
    """共享骨干 Actor-Critic for PPO

    输入: bytes [B, L] int64
    输出: policy_logits [B, L], value [B]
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
            TransformerBlock(d_model, n_heads, n_kv_heads, max_len, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.policy_head = nn.Linear(d_model, 1, bias=False)
        self.value_proj = nn.Linear(d_model, 1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor):
        """x: [B, L] int64 -> policy_logits [B, L], value [B]"""
        B, L = x.shape
        assert L <= self.max_len
        pos = torch.arange(L, device=x.device, dtype=torch.long)
        h = self.tok_emb(x) + self.pos_emb(pos)[None, :, :]
        h = self.emb_drop(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        policy_logits = self.policy_head(h).squeeze(-1)
        value = self.value_proj(h.mean(dim=1)).squeeze(-1)
        return policy_logits, value

    @torch.no_grad()
    def sample_actions(self, x: torch.Tensor, temperature: float = 1.0):
        """采样动作 + log_prob + 价值估计"""
        policy_logits, value = self.forward(x)
        scaled = policy_logits / temperature
        probs = torch.sigmoid(scaled)
        actions = torch.bernoulli(probs)
        log_p1 = -F.softplus(-scaled)
        log_p0 = -F.softplus(scaled)
        log_probs = actions * log_p1 + (1 - actions) * log_p0
        return actions.long(), log_probs, policy_logits, value

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor):
        policy_logits, value = self.forward(x)
        return (policy_logits > 0).long(), value

    def get_log_probs(self, x: torch.Tensor, actions: torch.Tensor, temperature: float = 1.0):
        """给定动作, 计算当前策略下的 log_prob (PPO 更新用)"""
        policy_logits, value = self.forward(x)
        scaled = policy_logits / temperature
        log_p1 = -F.softplus(-scaled)
        log_p0 = -F.softplus(scaled)
        log_probs = actions.float() * log_p1 + (1 - actions.float()) * log_p0
        return log_probs, policy_logits, value

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load_from_base_model(self, state_dict: dict):
        """从监督训练的底模加载骨干权重, 忽略 value_head"""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        print(f"  加载底模: missing={len(missing)} (expect value_proj), unexpected={len(unexpected)}")
        return missing, unexpected


def make_model_ppo(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2, max_len=128, dropout=0.1):
    return ByteSegTransformerPPO(
        vocab_size=256,
        d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads,
        n_layers=n_layers, max_len=max_len, dropout=dropout,
    )