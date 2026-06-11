"""
model_reinforce_16m — REINFORCE Policy, 16M params (Bidir 路线)
================================================================
双向模型作为 REINFORCE 策略网络。
与 PPO 不同，REINFORCE 不需要 Value Head，只需 Policy Head。
双向模型没有 causal mask，不能做自回归生成，
但 REINFORCE 是 episode-level 的，可以一次输出整段切分决策。

骨干: model_bidir_16m (无 causal mask, SDPA)

路线: Bidirectional → RL-REINFORCE
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class REINFORCESegModel16M(nn.Module):
    """
    REINFORCE 策略网络 (双向骨干)
    
    与 PPO Actor-Critic 的区别:
    - 无 Value Head (REINFORCE 用 baseline 而非 critic)
    - 无 causal mask (双向，可看全文)
    - 采样方式: 一次输出整段 0/1 决策
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone  # ByteSegTransformerBidir
    
    def forward(self, x):
        """前向传播，返回 logits"""
        return self.backbone(x)
    
    @torch.no_grad()
    def sample_actions(self, x, temperature=1.0):
        """从策略中采样动作 (episode-level)
        
        Args:
            x: [B, L] byte 序列
            temperature: 采样温度
            
        Returns:
            actions: [B, L] int64, 0/1 切分决策
            log_probs: [B, L] float, 每个动作的 log 概率
            logits: [B, L] float, 原始 logits
        """
        logits = self.backbone(x)
        scaled_logits = logits / temperature
        probs = torch.sigmoid(scaled_logits)
        actions = torch.bernoulli(probs)
        log_prob_1 = -F.softplus(-scaled_logits)
        log_prob_0 = -F.softplus(scaled_logits)
        log_probs = actions * log_prob_1 + (1 - actions) * log_prob_0
        return actions.long(), log_probs, logits
    
    @torch.no_grad()
    def greedy_decode(self, x):
        """贪心解码"""
        logits = self.backbone(x)
        return (logits > 0).long()
    
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def make_model_reinforce_16m(d_model=384, n_layers=10, n_heads=8, n_kv_heads=2,
                               max_len=256, dropout=0.05):
    """创建 16M 参数 REINFORCE 策略网络"""
    from arch.model_bidir_16m import make_model_bidir
    backbone = make_model_bidir(d_model, n_layers, n_heads, n_kv_heads, max_len, dropout)
    return REINFORCESegModel16M(backbone)