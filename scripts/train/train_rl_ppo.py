"""
train_rl_ppo — RL-PPO 微调 Causal 模型
==================================================
Actor-Critic 共享骨干, PPO clip, BCE/KL/L1 约束, 熵 bonus。
从监督训练的底模开始微调。

奖励: R = alpha * R_token_comp + beta * R_lm_ppl
  - R_token_comp: bytes/tokens 压缩率
  - R_lm_ppl: Qwen 困惑度 (越低越好)

全部模型在 GPU 上, 无动态卸载。
"""
import os
import sys
import json
import time
import math
import argparse
import contextlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_ppo_16m import make_model_ppo
from arch.model_causal_16m import make_model_large
from reward import RewardFunction, RewardCompOnly
from config import DATA_DIR, QWEN_MODEL_DIR, LOG_DIR

CKPT_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_ppo"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    ap = argparse.ArgumentParser(description="PPO 微调分词器")
    # Model
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--n_layers", type=int, default=10)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_kv_heads", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.05)
    # Training
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--value_lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # PPO
    ap.add_argument("--clip_eps", type=float, default=0.2, help="PPO clip epsilon")
    ap.add_argument("--kl_coef", type=float, default=0.5, help="约束惩罚系数")
    ap.add_argument("--kl_mode", type=str, default="bce", choices=["kl", "bce", "l1"],
                    help="约束模式: kl / bce / l1")
    ap.add_argument("--target_kl", type=float, default=3.0, help="约束早停阈值")
    ap.add_argument("--value_coef", type=float, default=0.5, help="Value loss coefficient")
    ap.add_argument("--entropy_coef", type=float, default=0.05, help="Entropy bonus")
    ap.add_argument("--temperature", type=float, default=1.0, help="采样温度")
    # Reward
    ap.add_argument("--alpha", type=float, default=0.5, help="Token 压缩奖励权重")
    ap.add_argument("--beta", type=float, default=0.5, help="PPL 奖励权重")
    ap.add_argument("--reward_subsample", type=int, default=16, help="PPL 子采样数")
    ap.add_argument("--ppl_micro_batch", type=int, default=4, help="PPL 微批次大小")
    ap.add_argument("--no_lm_reward", action="store_true", help="不用 PPL 奖励 (调试)")
    # Checkpoint / logging
    ap.add_argument("--base_ckpt", type=str, default=None, help="底模 checkpoint 路径")
    ap.add_argument("--no_bf16", action="store_true", default=False)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=50)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--seed", type=int, default=20260612)
    return ap.parse_args()


def get_lr(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = min(1.0, max(0.0, (step - args.warmup) / max(1, args.steps - args.warmup)))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


# ============================================================
#  Divergence functions
# ============================================================

def compute_kl(log_p_new, log_p_old):
    """原始 KL 散度"""
    return (log_p_new - log_p_old).sum(dim=-1).mean()


def compute_bce_divergence(new_logits, ref_probs):
    """逐维度 BCE 散度, 有界 max=0.693/维"""
    new_probs = torch.sigmoid(new_logits.float())
    ref_p = ref_probs.detach().float()
    return F.binary_cross_entropy(new_probs, ref_p, reduction='none').mean()


def compute_l1_divergence(new_logits, ref_probs):
    """L1 距离, 有界 [0,1]"""
    new_probs = torch.sigmoid(new_logits.float())
    ref_p = ref_probs.detach().float()
    return (new_probs - ref_p).abs().mean()


def compute_entropy(log_probs):
    return -log_probs.sum(dim=-1).mean()


# ============================================================
#  Evaluation
# ============================================================

@torch.no_grad()
def evaluate_ppo(model, val_bytes_np, val_mask_np, reward_fn, device, n_samples=500):
    """评估: greedy decode → F1 + 平均 reward + 压缩率"""
    model.eval()
    N = min(n_samples, val_bytes_np.shape[0])
    idx = np.arange(N)
    x = torch.from_numpy(val_bytes_np[idx]).long().to(device)
    y = torch.from_numpy(val_mask_np[idx]).long().to(device)

    actions, value = model.greedy_decode(x)
    pred_nl = actions[:, :-1]
    true_nl = y[:, :-1]
    tp = ((pred_nl == 1) & (true_nl == 1)).float().sum().item()
    fp = ((pred_nl == 1) & (true_nl == 0)).float().sum().item()
    fn = ((pred_nl == 0) & (true_nl == 1)).float().sum().item()
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)

    # Reward (子采样加速)
    eval_sub = min(64, N)
    byte_arrays = [bytes(val_bytes_np[i].tolist()) for i in range(eval_sub)]
    rewards = reward_fn.compute_reward(byte_arrays, actions[:eval_sub])
    avg_reward = rewards.mean().item()

    # Compression
    comp_rewards = []
    for i in range(N):
        raw = bytes(val_bytes_np[i].tolist())
        n_bytes = len(raw)
        if n_bytes == 0:
            continue
        mask = actions[i, :n_bytes]
        n_segments = (mask[:-1] == 1).sum().item() + 1
        comp_rewards.append(1.0 - n_segments / n_bytes)
    avg_comp = np.mean(comp_rewards) if comp_rewards else 0.0

    model.train()
    return f1, avg_reward, avg_comp


# ============================================================
#  Main
# ============================================================

def main():
    args = parse_args()
    use_bf16 = not args.no_bf16
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[CUDA] TF32=ON, GPU={gpu_mem:.1f}GB")

    print(f"{'='*60}")
    print(f"  PPO 微调分词器 (合并版)")
    print(f"{'='*60}")
    print(f"[device] {device}, bf16={'ON' if use_bf16 else 'OFF'}")
    print(f"[ckpt] {CKPT_DIR}")
    print(f"[kl_mode] {args.kl_mode}")

    # ---- Load data ----
    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    assert meta["seq_len"] == args.max_len, f"data seq_len={meta['seq_len']} != max_len={args.max_len}"
    train_npz = np.load(DATA_DIR / "train.npz.npy", allow_pickle=True).item()
    train_bytes_np = train_npz["bytes"]
    train_mask_np = train_npz["mask"]
    del train_npz
    N_TRAIN = train_bytes_np.shape[0]
    print(f"[data] train={train_bytes_np.shape}, N={N_TRAIN:,}")

    val_npz = np.load(DATA_DIR / "val.npz.npy", allow_pickle=True).item()
    val_bytes_np = val_npz["bytes"]
    val_mask_np = val_npz["mask"]
    del val_npz
    print(f"[data] val={val_bytes_np.shape}")

    # ---- Create models ----
    model = make_model_ppo(
        d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, n_kv_heads=args.n_kv_heads,
        max_len=args.max_len, dropout=args.dropout,
    ).to(device)
    print(f"[Policy+Value] {model.num_params()/1e6:.2f}M params")

    ref_model = make_model_large(
        d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, n_kv_heads=args.n_kv_heads,
        max_len=args.max_len, dropout=0.0,
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print(f"[Ref] {sum(p.numel() for p in ref_model.parameters())/1e6:.2f}M params, frozen")

    # ---- Load base or resume ----
    start_step = 1
    best_reward = -float("inf")
    ppo_ckpt = None
    if args.resume:
        print(f"\n[resume] {args.resume}")
        ppo_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ppo_ckpt["model_state"])
        ref_state = ppo_ckpt.get("ref_state")
        if ref_state:
            ref_model.load_state_dict(ref_state)
        start_step = ppo_ckpt.get("step", 0) + 1
        best_reward = ppo_ckpt.get("best_reward", -float("inf"))
    elif args.base_ckpt:
        print(f"\n[base_ckpt] {args.base_ckpt}")
        ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
        base_state = ckpt["model_state"]
        ppo_state = {}
        for k, v in base_state.items():
            if k == "head.weight":
                ppo_state["policy_head.weight"] = v
            elif k == "head.bias":
                pass  # PPO policy_head has no bias
            else:
                ppo_state[k] = v
        missing, unexpected = model.load_state_dict(ppo_state, strict=False)
        print(f"  loaded: missing={len(missing)} (expect value_proj), unexpected={len(unexpected)}")
        ref_model.load_state_dict(base_state)
        print(f"  base F1_tau={ckpt.get('f1_tau', '?')}, step={ckpt.get('step', '?')}")

    # ---- Optimizer ----
    policy_params = [p for n, p in model.named_parameters() if not n.startswith("value_proj")]
    value_params = [p for n, p in model.named_parameters() if n.startswith("value_proj")]
    opt = torch.optim.AdamW([
        {"params": policy_params, "lr": args.lr},
        {"params": value_params, "lr": args.value_lr},
    ], betas=(0.9, 0.95), weight_decay=args.weight_decay)

    if ppo_ckpt and "opt_state" in ppo_ckpt:
        opt.load_state_dict(ppo_ckpt["opt_state"])

    # ---- Reward function ----
    if args.no_lm_reward:
        reward_fn = RewardCompOnly(
            qwen_model_dir=str(QWEN_MODEL_DIR),
            device=device, alpha=args.alpha,
        )
        print(f"[Reward] token compression only, alpha={args.alpha}")
    else:
        reward_fn = RewardFunction(
            qwen_model_dir=str(QWEN_MODEL_DIR),
            device=device,
            alpha=args.alpha, beta=args.beta,
            max_len=args.max_len,
            ppl_micro_batch=args.ppl_micro_batch,
        )
        print(f"[Reward] alpha={args.alpha}, beta={args.beta}, micro_batch={args.ppl_micro_batch}")

    # ---- Logging ----
    log_f = open(LOG_DIR / "train_rl_ppo.log", "a", encoding="utf-8")
    log_f.write(f"\n\n===== rl_ppo run @ {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    log_f.write(f"args: {vars(args)}\n")
    log_f.flush()

    print(f"\n[PPO] steps={args.steps}, batch={args.batch}, lr={args.lr}, "
          f"clip={args.clip_eps}, kl={args.kl_coef}, kl_mode={args.kl_mode}")
    print(f"[Reward] subsample={args.reward_subsample}")
    t_start = time.time()

    adaptive_kl_coef = args.kl_coef
    TARGET_KL = args.target_kl

    autocast_ctx = torch.amp.autocast(device_type=device, dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    # ---- Training loop ----
    model.train()
    for step in range(start_step, args.steps + 1):
        cur_lr = get_lr(step, args)
        for pg_idx, pg in enumerate(opt.param_groups):
            pg["lr"] = cur_lr if pg_idx == 0 else min(cur_lr * 2, args.value_lr)

        idx = np.random.randint(0, N_TRAIN, args.batch)
        byte_batch = train_bytes_np[idx]
        x = torch.from_numpy(byte_batch).long().to(device)

        # Sample actions
        with autocast_ctx:
            actions, old_log_probs, old_logits, old_value = model.sample_actions(
                x, temperature=args.temperature
            )

        # Ref model forward
        with torch.no_grad():
            ref_logits = ref_model(x)
            ref_probs = torch.sigmoid(ref_logits)
            ref_scaled = ref_logits / args.temperature
            ref_log_p1 = -F.softplus(-ref_scaled)
            ref_log_p0 = -F.softplus(ref_scaled)
            ref_log_probs = actions.float() * ref_log_p1 + (1 - actions.float()) * ref_log_p0

        # Reward (子采样加速 PPL)
        sub = min(args.reward_subsample, args.batch)
        sub_indices = np.random.choice(args.batch, sub, replace=False)
        byte_arrays_sub = [bytes(byte_batch[i].tolist()) for i in sub_indices]
        rewards_sub = reward_fn.compute_reward(byte_arrays_sub, actions[sub_indices])
        avg_r_sub = rewards_sub.mean().item()
        rewards = torch.full((args.batch,), avg_r_sub, dtype=torch.float32, device=device)
        rewards[sub_indices] = rewards_sub

        advantages = rewards - old_value.detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO update (single epoch)
        with autocast_ctx:
            new_log_probs, new_logits, new_value = model.get_log_probs(
                x, actions, temperature=args.temperature
            )

        log_ratio = (new_log_probs - old_log_probs.detach()).sum(dim=-1)
        ratio = torch.exp(log_ratio)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = F.mse_loss(new_value, rewards.detach())
        entropy = compute_entropy(new_log_probs)

        # Divergence
        if args.kl_mode == "bce":
            div = compute_bce_divergence(new_logits, ref_probs)
        elif args.kl_mode == "l1":
            div = compute_l1_divergence(new_logits, ref_probs)
        else:
            div = compute_kl(new_log_probs, ref_log_probs.detach())

        # Divergence 早停
        if div.item() <= TARGET_KL:
            loss = (policy_loss + args.value_coef * value_loss
                    + adaptive_kl_coef * div - args.entropy_coef * entropy)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        avg_policy_loss = policy_loss.item()
        avg_value_loss = value_loss.item()
        avg_div = div.item()

        # Adaptive kl_coef
        if avg_div > TARGET_KL * 0.5:
            adaptive_kl_coef = min(adaptive_kl_coef * 1.5, args.kl_coef * 10)
        elif avg_div < TARGET_KL * 0.1:
            adaptive_kl_coef = max(adaptive_kl_coef * 0.9, args.kl_coef * 0.5)

        avg_reward = rewards.mean().item()
        avg_value = old_value.mean().item()

        # NaN/Inf 检测
        if math.isnan(avg_policy_loss) or math.isinf(avg_policy_loss):
            print(f"\nRED LINE: NaN/Inf at step={step}")
            log_f.write(f"RED LINE NaN/Inf at step {step}\n"); log_f.flush()
            break
        if avg_div > 10.0 and step > args.warmup:
            print(f"\nWARNING: {args.kl_mode}={avg_div:.4f} > 10.0, coef={adaptive_kl_coef:.4f}")

        # ---- Eval ----
        if step % args.eval_every == 0 or step == args.steps:
            if device == "cuda":
                torch.cuda.empty_cache()
            f1, eval_reward, eval_comp = evaluate_ppo(
                model, val_bytes_np, val_mask_np, reward_fn, device, n_samples=500
            )
            if device == "cuda":
                torch.cuda.empty_cache()
            model.train()

            # F1 坍塌检测
            if f1 < 0.80 and step > args.warmup:
                print(f"\nRED LINE: F1={f1:.4f} < 0.80! Mode collapse!")
                log_f.write(f"RED LINE F1 collapse at step {step}\n"); log_f.flush()
                break

            msg_eval = (f"  [eval] step {step}  F1={f1:.4f}  "
                        f"R={eval_reward:.4f}  comp={eval_comp:.4f}  best_R={best_reward:.4f}")
            print(msg_eval, flush=True)
            log_f.write(msg_eval + "\n"); log_f.flush()

            if eval_reward > best_reward:
                best_reward = eval_reward
                torch.save({
                    "step": step, "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "ref_state": ref_model.state_dict(),
                    "args": vars(args), "best_reward": best_reward,
                    "f1": f1, "eval_reward": eval_reward,
                }, CKPT_DIR / "model_best.pt")
                print(f"    * new best! R={eval_reward:.4f}, F1={f1:.4f}", flush=True)
                log_f.write(f"    * new best! R={eval_reward:.4f}, F1={f1:.4f}\n"); log_f.flush()

        # ---- Log ----
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t_start
            sps = (step - start_step + 1) / max(elapsed, 0.001)
            eta = (args.steps - step) / max(sps, 0.001)
            vram = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
            msg = (f"  step {step:>5}/{args.steps}  "
                   f"R={avg_reward:.4f}  V={avg_value:.4f}  "
                   f"pi_loss={avg_policy_loss:.4f}  V_loss={avg_value_loss:.4f}  "
                   f"{args.kl_mode}={avg_div:.4f}  kl_c={adaptive_kl_coef:.4f}  lr={cur_lr:.2e}  "
                   f"sps={sps:.2f}  vram={vram:.1f}G  ETA={eta/60:.1f}min")
            print(msg, flush=True)
            log_f.write(msg + "\n"); log_f.flush()

        # ---- Checkpoint ----
        if step % args.ckpt_every == 0:
            torch.save({
                "step": step, "model_state": model.state_dict(),
                "opt_state": opt.state_dict(),
                "ref_state": ref_model.state_dict(),
                "args": vars(args), "best_reward": best_reward,
            }, CKPT_DIR / "model_latest.pt")
            print(f"  [ckpt] step {step}", flush=True)

    # ---- Final save ----
    torch.save({
        "step": args.steps, "model_state": model.state_dict(),
        "opt_state": opt.state_dict(),
        "ref_state": ref_model.state_dict(),
        "args": vars(args), "best_reward": best_reward,
    }, CKPT_DIR / "model_final.pt")

    total_min = (time.time() - t_start) / 60
    print(f"\n{'='*60}")
    print(f"  PPO done! best_reward={best_reward:.4f}, time={total_min:.1f}min")
    print(f"  Checkpoints: {CKPT_DIR}")
    print(f"{'='*60}")
    log_f.write(f"\nbest_reward: {best_reward:.4f}\ntime: {total_min:.1f} min\n")
    log_f.close()


if __name__ == "__main__":
    main()