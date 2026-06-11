"""
train_bidir_16m — 训练 Bidirectional 16M 模型 (REINFORCE 底模)
==============================================================
动作: train | 目标: bidir | 补充: 16m

双向 ByteSegTransformer, 无 causal mask, SDPA, 阈值优化, EMA。
训练完成后用于 RL-REINFORCE 微调。

路线: Bidirectional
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
from arch.model_bidir_16m import make_model_bidir
from config import DATA_DIR, LOG_DIR

CKPT_DIR = PROJECT_ROOT / "models" / "byte_seg" / "checkpoints_bidir_16m"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    ap = argparse.ArgumentParser(description="训练 Bidirectional 16M 模型")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--n_layers", type=int, default=10)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_kv_heads", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--pos_weight", type=float, default=3.0,
                    help="BCE pos_weight (数据驱动: 0/1 ratio=3.19)")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--no_bf16", action="store_true", default=False)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--seed", type=int, default=20260610)
    return ap.parse_args()


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    def apply_shadow(self, model):
        orig = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                orig[n] = p.detach().clone()
                p.data.copy_(self.shadow[n].data)
        return orig

    @staticmethod
    def restore_params(model, orig):
        for n, p in model.named_parameters():
            if n in orig:
                p.data.copy_(orig[n].data)

    def state_dict(self):
        return {"decay": self.decay, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state):
        self.decay = state["decay"]
        for k, v in state["shadow"].items():
            if k in self.shadow:
                self.shadow[k].copy_(v)


def get_lr(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = min(1.0, max(0.0, (step - args.warmup) / max(1, args.steps - args.warmup)))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, val_x, val_y, bce, search_threshold=True):
    """评估模型，支持阈值优化搜索最优 tau 使 F1 最大"""
    model.eval()
    N_VAL = val_x.shape[0]
    CHUNK = 500

    all_logits = []
    for start in range(0, N_VAL, CHUNK):
        end = min(start + CHUNK, N_VAL)
        logits = model(val_x[start:end])
        all_logits.append(logits)
    all_logits = torch.cat(all_logits, dim=0)

    pred_nl = (all_logits[:, :-1] > 0).long()
    true_nl = val_y[:, :-1]
    val_loss = bce(all_logits[:, :-1].float(), true_nl.float()).item()
    acc = (pred_nl == true_nl).float().mean().item()
    tp = ((pred_nl == 1) & (true_nl == 1)).float().sum().item()
    fp = ((pred_nl == 1) & (true_nl == 0)).float().sum().item()
    fn = ((pred_nl == 0) & (true_nl == 1)).float().sum().item()
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)

    best_tau = 0.0
    best_f1 = f1

    if search_threshold:
        logits_nl = all_logits[:, :-1]
        best_f1_tau = f1
        for tau in np.arange(-2.0, 2.01, 0.05):
            pred_t = (logits_nl > tau).long()
            tp_t = ((pred_t == 1) & (true_nl == 1)).float().sum().item()
            fp_t = ((pred_t == 1) & (true_nl == 0)).float().sum().item()
            fn_t = ((pred_t == 0) & (true_nl == 1)).float().sum().item()
            p_t = tp_t / (tp_t + fp_t + 1e-8)
            r_t = tp_t / (tp_t + fn_t + 1e-8)
            f1_t = 2 * p_t * r_t / (p_t + r_t + 1e-8)
            if f1_t > best_f1_tau:
                best_f1_tau = f1_t
                best_tau = tau
        best_f1 = best_f1_tau

    return f1, prec, rec, acc, val_loss, best_f1, best_tau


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
        print(f"[CUDA] TF32=ON, cudnn.benchmark=ON, GPU显存={gpu_mem:.1f}GB")

    print(f"{'='*60}")
    print(f"  ByteSegTransformer Bidir 训练 (双向 + 阈值优化)")
    print(f"{'='*60}")
    print(f"[设备] {device}, torch={torch.__version__}")
    print(f"[混合精度] bf16={'开启' if use_bf16 else '关闭'}")

    meta_path = DATA_DIR / "meta.json"
    if not meta_path.exists():
        print(f"[错误] 数据不存在: {meta_path}")
        sys.exit(1)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["seq_len"] == args.max_len, f"数据 seq_len={meta['seq_len']} != max_len={args.max_len}"

    print(f"\n[数据] 加载 {DATA_DIR}")
    t0 = time.time()
    train_npz = np.load(DATA_DIR / "train.npz.npy", allow_pickle=True).item()
    val_npz = np.load(DATA_DIR / "val.npz.npy", allow_pickle=True).item()
    train_x = torch.from_numpy(train_npz["bytes"]).long()
    train_y = torch.from_numpy(train_npz["mask"]).long()
    val_x = torch.from_numpy(val_npz["bytes"]).long().to(device)
    val_y = torch.from_numpy(val_npz["mask"]).long().to(device)
    del train_npz, val_npz
    train_data_mb = (train_x.nelement() + train_y.nelement()) * 8 / 1e6
    val_data_mb = (val_x.nelement() + val_y.nelement()) * 8 / 1e6
    print(f"  train={train_x.shape} (CPU, {train_data_mb:.1f}MB), val={val_x.shape} (GPU, {val_data_mb:.1f}MB), 用时={time.time()-t0:.1f}s")

    model = make_model_bidir(
        d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, n_kv_heads=args.n_kv_heads,
        max_len=args.max_len, dropout=args.dropout,
    ).to(device)
    n_params = model.num_params()
    print(f"\n[模型] 双向, d={args.d_model}, L={args.n_layers}, H={args.n_heads}, HKV={args.n_kv_heads}, 参数={n_params:,} ({n_params/1e6:.2f}M)")
    print(f"  head_bias=True, dropout={args.dropout}")

    pos_w = torch.tensor([args.pos_weight], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    print(f"  BCE pos_weight={args.pos_weight} (数据驱动: 0/1 ratio=3.19)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    ema = EMA(model, decay=args.ema_decay)

    start_step, best_f1 = 1, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        if "ema_state" in ckpt:
            ema.load_state_dict(ckpt["ema_state"])
        start_step = ckpt.get("step", 0) + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        print(f"  恢复: step={start_step}, best_f1={best_f1:.4f}")

    log_path = LOG_DIR / "train_bidir_16m.log"
    log_f = open(log_path, "a", encoding="utf-8")
    log_f.write(f"\n\n===== bidir_16m run @ {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    log_f.write(f"args: {vars(args)}\ndata: train={train_x.shape[0]}, val={val_x.shape[0]}\nmodel params: {n_params}\nbf16: {use_bf16}\n")
    log_f.flush()

    print(f"\n[训练] steps={args.steps}, batch={args.batch}, lr={args.lr}, warmup={args.warmup}")
    t_start = time.time()
    N_TRAIN = train_x.shape[0]
    loss_ema = 0.0
    autocast_ctx = torch.amp.autocast(device_type=device, dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    model.train()
    for step in range(start_step, args.steps + 1):
        cur_lr = get_lr(step, args)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, N_TRAIN, (args.batch,))
        x, y = train_x[idx].to(device), train_y[idx].to(device)

        with autocast_ctx:
            logits = model(x)
        loss = bce(logits[:, :-1].float(), y[:, :-1].float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        ema.update(model)

        loss_val = loss.item()
        loss_ema = 0.95 * loss_ema + 0.05 * loss_val if step > 1 else loss_val

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t_start
            sps = (step - start_step + 1) / max(elapsed, 0.001)
            eta = (args.steps - step) / max(sps, 0.001)
            msg = f"  step {step:>6}/{args.steps}  loss={loss_val:.4f} (ema={loss_ema:.4f})  lr={cur_lr:.2e}  sps={sps:.2f}  ETA={eta/60:.1f}min"
            print(msg, flush=True)
            log_f.write(msg + "\n"); log_f.flush()

        if step % args.eval_every == 0 or step == args.steps:
            orig = ema.apply_shadow(model)
            f1, prec, rec, acc, val_loss, f1_tau, best_tau = evaluate(model, val_x, val_y, bce, search_threshold=True)
            ema.restore_params(model, orig)
            model.train()
            if device == "cuda":
                torch.cuda.empty_cache()

            msg = f"  [eval] step {step}  val_loss={val_loss:.4f}  acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  best={best_f1:.4f}"
            msg_tau = f"  [tau]  optimal_tau={best_tau:.2f}  F1_tau={f1_tau:.4f}"
            print(msg, flush=True)
            print(msg_tau, flush=True)
            log_f.write(msg + "\n" + msg_tau + "\n"); log_f.flush()

            effective_f1 = f1_tau
            if effective_f1 > best_f1:
                best_f1 = effective_f1
                torch.save({"step": step, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                            "ema_state": ema.state_dict(), "args": vars(args), "f1": f1, "f1_tau": f1_tau,
                            "best_tau": best_tau, "best_f1": best_f1},
                           CKPT_DIR / "model_best.pt")
                orig2 = ema.apply_shadow(model)
                torch.save({"step": step, "model_state": model.state_dict(), "args": vars(args),
                            "f1": f1, "f1_tau": f1_tau, "best_tau": best_tau},
                           CKPT_DIR / "model_best_ema.pt")
                ema.restore_params(model, orig2)
                print(f"    * 新最佳! F1_tau={f1_tau:.4f} (tau={best_tau:.2f}), F1_default={f1:.4f}", flush=True)
                log_f.write(f"    * 新最佳! F1_tau={f1_tau:.4f} (tau={best_tau:.2f}), F1_default={f1:.4f}\n"); log_f.flush()

        if step % args.ckpt_every == 0:
            torch.save({"step": step, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                        "ema_state": ema.state_dict(), "args": vars(args), "best_f1": best_f1},
                       CKPT_DIR / "model_latest.pt")

    torch.save({"step": args.steps, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                "ema_state": ema.state_dict(), "args": vars(args), "best_f1": best_f1},
               CKPT_DIR / "model_final.pt")
    orig = ema.apply_shadow(model)
    torch.save({"step": args.steps, "model_state": model.state_dict(), "args": vars(args), "f1": best_f1},
               CKPT_DIR / "model_final_ema.pt")
    ema.restore_params(model, orig)

    total_min = (time.time() - t_start) / 60
    print(f"\n{'='*60}")
    print(f"  训练完成! 最佳 F1_tau: {best_f1:.4f}, 用时: {total_min:.1f} 分钟")
    print(f"  Checkpoints: {CKPT_DIR}")
    print(f"{'='*60}")
    log_f.write(f"\n最佳 F1_tau: {best_f1:.4f}\n用时 {total_min:.1f} min\n")
    log_f.close()


if __name__ == "__main__":
    main()