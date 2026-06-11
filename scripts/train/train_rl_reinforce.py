"""
train_rl_reinforce — RL-REINFORCE 微调 Bidirectional 模型
======================================================================
REINFORCE with baseline, BCE/KL/L1 约束, 熵 bonus。
从监督训练的双向底模开始微调。

奖励: R = alpha * R_token_comp + beta * R_lm_ppl
  - R_token_comp: bytes/tokens 压缩率
  - R_lm_ppl: Qwen 困惑度 (越低越好)

REINFORCE with baseline:
  ∇J = E[(R - b) ∇log π(a|s)]
  baseline b 用 reward 的 running mean 减方差

路线: Bidirectional → RL-REINFORCE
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
from arch.model_reinforce_16m import make_model_reinforce_16m
from arch.model_bidir_16m import make_model_bidir
from reward import RewardFunction, RewardCompOnly
from config import DATA_DIR, QWEN_MODEL_DIR, LOG_DIR

CKPT_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_reinforce"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    ap = argparse.ArgumentParser(description="REINFORCE 微调双向模型")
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
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # REINFORCE
    ap.add_argument("--kl_coef", type=float, default=0.5, help="约束惩罚系数")
    ap.add_argument("--kl_mode", type=str, default="bce", choices=["kl", "bce", "l1"],
                    help="约束模式: kl / bce / l1")
    ap.add_argument("--target_kl", type=float, default=3.0, help="约束早停阈值")
    ap.add_argument("--entropy_coef", type=float, default=0.01, help="熵 bonus 系数")
    ap.add_argument("--temperature", type=float, default=1.0)
    # Reward
    ap.add_argument("--alpha", type=float, default=0.5, help="Token 压缩奖励权重")
    ap.add_argument("--beta", type=float, default=0.5, help="PPL 奖励权重")
    ap.add_argument("--reward_subsample", type=int, default=16, help="PPL 子采样数")
    ap.add_argument("--ppl_micro_batch", type=int, default=4, help="PPL 微批次大小")
    ap.add_argument("--no_lm_reward", action="store_true", help="不用 PPL 奖励 (调试)")
    # Checkpoint / logging
    ap.add_argument("--base_ckpt", type=str, required=True, help="双向底模 checkpoint")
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
    """KL 散度"""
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


def compute_entropy(probs, log_p1, log_p0):
    """熵: H = -Σ [p*log(p) + (1-p)*log(1-p)]"""
    return -(probs * log_p1 + (1 - probs) * log_p0).sum(dim=-1).mean()


# ============================================================
#  Evaluation
# ============================================================

@torch.no_grad()
def evaluate_rl(model, val_bytes_np, val_mask_np, reward_fn, device, n_samples=500):
    """评估: greedy decode → F1 + 平均 reward + 压缩率"""
    model.eval()
    N = min(n_samples, val_bytes_np.shape[0])
    idx = np.arange(N)
    x = torch.from_numpy(val_bytes_np[idx]).long().to(device)
    y = torch.from_numpy(val_mask_np[idx]).long().to(device)

    actions = model.greedy_decode(x)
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
    print(f"  REINFORCE 微调双向模型 (合并版)")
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
    model = make_model_reinforce_16m(
        d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, n_kv_heads=args.n_kv_heads,
        max_len=args.max_len, dropout=args.dropout,
    ).to(device)
    print(f"[Policy] {model.num_params()/1e6:.2f}M params")

    ref_model = make_model_bidir(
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
    if args.resume:
        print(f"\n[resume] {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ref_state = ckpt.get("ref_state")
        if ref_state:
            ref_model.load_state_dict(ref_state)
        start_step = ckpt.get("step", 0) + 1
        best_reward = ckpt.get("best_reward", -float("inf"))
    else:
        print(f"\n[base_ckpt] {args.base_ckpt}")
        ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
        base_state = ckpt["model_state"]
        reinforce_state = {}
        for k, v in base_state.items():
            reinforce_state[f"backbone.{k}"] = v
        missing, unexpected = model.load_state_dict(reinforce_state, strict=False)
        print(f"  loaded: missing={len(missing)}, unexpected={len(unexpected)}")
        ref_model.load_state_dict(base_state)
        print(f"  base F1_tau={ckpt.get('f1_tau', '?')}, step={ckpt.get('step', '?')}")

    # ---- Optimizer ----
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    if args.resume and "opt_state" in ckpt:
        opt.load_state_dict(ckpt["opt_state"])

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
    log_f = open(LOG_DIR / "train_rl_reinforce.log", "a", encoding="utf-8")
    log_f.write(f"\n\n===== rl_reinforce run @ {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    log_f.write(f"args: {vars(args)}\n")
    log_f.flush()

    print(f"\n[REINFORCE] steps={args.steps}, batch={args.batch}, lr={args.lr}, "
          f"kl={args.kl_coef}, kl_mode={args.kl_mode}")
    print(f"[Reward] subsample={args.reward_subsample}")
    t_start = time.time()

    adaptive_kl_coef = args.kl_coef
    TARGET_KL = args.target_kl
    baseline_ema = 0.0
    reward_ema = 0.0

    autocast_ctx = torch.amp.autocast(device_type=device, dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    # ---- Training loop ----
    model.train()
    for step in range(start_step, args.steps + 1):
        cur_lr = get_lr(step, args)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # 1. 采样 mini-batch
        idx = np.random.randint(0, N_TRAIN, args.batch)
        byte_batch = train_bytes_np[idx]
        x = torch.from_numpy(byte_batch).long().to(device)

        # 2. Ref model forward
        with torch.no_grad():
            ref_logits = ref_model(x)
            ref_probs = torch.sigmoid(ref_logits)
            ref_scaled = ref_logits / args.temperature
            ref_log_p1 = -F.softplus(-ref_scaled)
            ref_log_p0 = -F.softplus(ref_scaled)
            pass  # ref_log_probs computed after actions are sampled

        # 3. 从当前策略采样动作
        with autocast_ctx:
            logits = model(x)
            scaled_logits = logits / args.temperature
            probs = torch.sigmoid(scaled_logits)
            actions = torch.bernoulli(probs.detach()).long()
            log_p1 = -F.softplus(-scaled_logits)
            log_p0 = -F.softplus(scaled_logits)
            log_probs = actions.float() * log_p1 + (1 - actions.float()) * log_p0

        # Ref log probs (needs actions)
        with torch.no_grad():
            ref_log_probs = actions.float() * ref_log_p1 + (1 - actions.float()) * ref_log_p0

        # 4. 计算奖励 (子采样加速 PPL)
        sub = min(args.reward_subsample, args.batch)
        sub_indices = np.random.choice(args.batch, sub, replace=False)
        byte_arrays_sub = [bytes(byte_batch[i].tolist()) for i in sub_indices]
        rewards_sub = reward_fn.compute_reward(byte_arrays_sub, actions[sub_indices])
        avg_r_sub = rewards_sub.mean().item()
        rewards = torch.full((args.batch,), avg_r_sub, dtype=torch.float32, device=device)
        rewards[sub_indices] = rewards_sub

        # 5. REINFORCE with baseline
        advantage = rewards - baseline_ema
        adv_std = advantage.std()
        if adv_std > 1e-8:
            advantage = advantage / (adv_std + 1e-8)

        policy_loss = -(advantage.detach() * log_probs.sum(dim=-1)).mean()

        # 6. Divergence
        if args.kl_mode == "bce":
            div = compute_bce_divergence(logits, ref_probs)
        elif args.kl_mode == "l1":
            div = compute_l1_divergence(logits, ref_probs)
        else:
            div = compute_kl(log_probs, ref_log_probs.detach())

        # 7. Entropy
        entropy = compute_entropy(probs, log_p1, log_p0)

        # 8. 总 loss (divergence 早停)
        if div.item() <= TARGET_KL:
            loss = policy_loss + adaptive_kl_coef * div - args.entropy_coef * entropy

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        avg_div = div.item()

        # Adaptive kl_coef
        if avg_div > TARGET_KL * 0.5:
            adaptive_kl_coef = min(adaptive_kl_coef * 1.5, args.kl_coef * 10)
        elif avg_div < TARGET_KL * 0.1:
            adaptive_kl_coef = max(adaptive_kl_coef * 0.9, args.kl_coef * 0.5)

        # 更新 baseline
        avg_r = rewards.mean().item()
        baseline_ema = 0.99 * baseline_ema + 0.01 * avg_r
        reward_ema = 0.95 * reward_ema + 0.05 * avg_r if step > 1 else avg_r

        # NaN/Inf 检测
        if math.isnan(policy_loss.item()) or math.isinf(policy_loss.item()):
            print(f"\nRED LINE: NaN/Inf at step={step}")
            log_f.write(f"RED LINE NaN/Inf at step {step}\n"); log_f.flush()
            break

        # ---- Eval ----
        if step % args.eval_every == 0 or step == args.steps:
            if device == "cuda":
                torch.cuda.empty_cache()
            f1, eval_reward, eval_comp = evaluate_rl(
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
                   f"R={avg_r:.4f} (ema={reward_ema:.4f})  "
                   f"pi_loss={policy_loss.item():.4f}  "
                   f"{args.kl_mode}={avg_div:.4f}  kl_c={adaptive_kl_coef:.4f}  "
                   f"H={entropy.item():.2f}  lr={cur_lr:.2e}  "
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
    print(f"  REINFORCE done! best_reward={best_reward:.4f}, time={total_min:.1f}min")
    print(f"  Checkpoints: {CKPT_DIR}")
    print(f"{'='*60}")
    log_f.write(f"\nbest_reward: {best_reward:.4f}\ntime: {total_min:.1f} min\n")
    log_f.close()


if __name__ == "__main__":
    main()