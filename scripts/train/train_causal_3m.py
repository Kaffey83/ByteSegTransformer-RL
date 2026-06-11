"""
train_causal_3m — 训练 Causal 3M 模型 (验证用)
=================================================
动作: train | 目标: causal | 补充: 3m

小模型, 验证方案可行性。

路线: Causal
"""
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from arch.model_causal_3m import make_model
from config import DATA_DIR, CKPT_CAUSAL_3M_DIR, LOG_DIR

CKPT_DIR = CKPT_CAUSAL_3M_DIR

CKPT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    ap = argparse.ArgumentParser(description="训练 Causal 3M 模型")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=128)
    return ap.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"[设备] {device}, torch={torch.__version__}")

    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    assert meta["seq_len"] == args.max_len
    train_npz = np.load(DATA_DIR / "train.npz.npy", allow_pickle=True).item()
    val_npz = np.load(DATA_DIR / "val.npz.npy", allow_pickle=True).item()
    train_x = torch.from_numpy(train_npz["bytes"]).long().to(device)
    train_y = torch.from_numpy(train_npz["mask"]).long().to(device)
    val_x = torch.from_numpy(val_npz["bytes"]).long().to(device)
    val_y = torch.from_numpy(val_npz["mask"]).long().to(device)
    del train_npz, val_npz
    print(f"[数据] train={train_x.shape}, val={val_x.shape}")

    model = make_model(d_model=args.d_model, n_layers=args.n_layers,
                       n_heads=args.n_heads, max_len=args.max_len).to(device)
    print(f"[模型] 参数量: {model.num_params():,} ({model.num_params()/1e6:.2f}M)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    bce = nn.BCEWithLogitsLoss()

    log_f = open(LOG_DIR / "train_causal_3m.log", "a", encoding="utf-8")
    best_f1 = 0.0
    t_start = time.time()
    N_TRAIN = train_x.shape[0]

    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N_TRAIN, (args.batch,), device=device)
        logits = model(train_x[idx])
        loss = bce(logits[:, :-1].float(), train_y[idx, :-1].float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.time() - t_start
            sps = step / elapsed
            eta = (args.steps - step) / max(sps, 0.001)
            msg = f"  step {step:>5}/{args.steps}  loss={loss.item():.4f}  sps={sps:.1f}  ETA={eta/60:.1f}min"
            print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                val_logits = model(val_x)
                val_pred = (val_logits > 0).long()
                val_loss = bce(val_logits[:, :-1].float(), val_y[:, :-1].float()).item()
                tp = ((val_pred[:, :-1] == 1) & (val_y[:, :-1] == 1)).float().sum().item()
                fp = ((val_pred[:, :-1] == 1) & (val_y[:, :-1] == 0)).float().sum().item()
                fn = ((val_pred[:, :-1] == 0) & (val_y[:, :-1] == 1)).float().sum().item()
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                f1 = 2 * prec * rec / (prec + rec + 1e-8)
            msg = f"  [eval] step {step}  val_loss={val_loss:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}"
            print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()
            if f1 > best_f1:
                best_f1 = f1
                torch.save({"step": step, "model_state": model.state_dict(), "args": vars(args), "f1": f1},
                           CKPT_DIR / "model_best.pt")
                print(f"    * 新最佳! F1={f1:.4f}", flush=True)
            model.train()

        if step % args.ckpt_every == 0:
            torch.save({"step": step, "model_state": model.state_dict(), "args": vars(args)},
                       CKPT_DIR / "model_latest.pt")

    torch.save({"step": args.steps, "model_state": model.state_dict(), "args": vars(args)},
               CKPT_DIR / "model_final.pt")
    print(f"\n[完成] 最佳 F1: {best_f1:.4f}, 用时 {(time.time()-t_start)/60:.1f} min")
    log_f.close()


if __name__ == "__main__":
    main()