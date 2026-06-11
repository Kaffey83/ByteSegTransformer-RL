"""
train_qwen_lora — LoRA 微调 Qwen3.5 (手动实现, 无 PEFT 依赖)
=====================================================================
用预 tokenize 数据训练 LoRA adapter + 新 token embeddings.
"""
import sys
import json
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from config import QWEN_MODEL_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", type=str, default=str(PROJECT_ROOT / "models" / "qwen-lora"))
ap.add_argument("--qwen_dir", type=str, default=str(QWEN_MODEL_DIR))
ap.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "models" / "qwen-lora"))
# Training
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--seq_len", type=int, default=512)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--min_lr", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--weight_decay", type=float, default=0.01)
ap.add_argument("--grad_clip", type=float, default=1.0)
ap.add_argument("--grad_accum", type=int, default=8)
# LoRA
ap.add_argument("--lora_rank", type=int, default=8)
ap.add_argument("--lora_alpha", type=float, default=16.0)
ap.add_argument("--lora_dropout", type=float, default=0.0)
ap.add_argument("--lora_target", type=str, default="q_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
# Eval / save
ap.add_argument("--eval_every", type=int, default=200)
ap.add_argument("--ckpt_every", type=int, default=500)
ap.add_argument("--log_every", type=int, default=10)
args = ap.parse_args()

device = "cuda"


# ============================================================
#  Manual LoRA implementation
# ============================================================
class LoRALinear(nn.Module):
    """LoRA wrapper around an existing nn.Linear layer."""
    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        d_out = base_linear.out_features
        d_in = base_linear.in_features

        # LoRA matrices
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Freeze base weights
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        # Init: A with Kaiming, B with zeros → initial LoRA output is zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base(x)
        lora_in = self.lora_dropout(x)
        lora_out = (lora_in @ self.lora_A.T) @ self.lora_B.T * self.scaling
        return base_out + lora_out

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


def apply_lora_to_model(model, target_modules: list, rank: int, alpha: float, dropout: float = 0.0):
    """Apply LoRA to specified module names in all transformer layers."""
    lora_params = []
    n_replaced = 0

    # Find all transformer layers
    # Qwen3.5 structure: model.text_model.layers or model.model.layers
    layers = None
    for attr_path in ["model.model.layers", "model.text_model.layers", "model.layers"]:
        obj = model
        for attr in attr_path.split("."):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                obj = None
                break
        if obj is not None:
            layers = obj
            break

    if layers is None:
        print("[WARNING] Could not find transformer layers, trying all modules")
        # Fallback: search all modules
        return apply_lora_to_all(model, target_modules, rank, alpha, dropout)

    print(f"  Found {len(layers)} transformer layers")

    for layer_idx, layer in enumerate(layers):
        # Find target modules in this layer
        for name in target_modules:
            # Search in self_attn and mlp submodules
            for parent_name in ["self_attn", "mlp", ""]:
                if parent_name:
                    parent = getattr(layer, parent_name, None)
                    if parent is None:
                        continue
                    mod = getattr(parent, name, None)
                    full_name = f"{parent_name}.{name}" if parent_name else name
                else:
                    mod = getattr(layer, name, None)
                    full_name = name

                if mod is not None and isinstance(mod, nn.Linear):
                    # Replace with LoRA
                    lora_mod = LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
                    if parent_name:
                        setattr(parent, name, lora_mod)
                    else:
                        setattr(layer, name, lora_mod)
                    lora_params.extend([lora_mod.lora_A, lora_mod.lora_B])
                    n_replaced += 1

    print(f"  Applied LoRA to {n_replaced} modules, {len(lora_params)} parameter tensors")
    return lora_params


def apply_lora_to_all(model, target_modules, rank, alpha, dropout):
    """Fallback: apply LoRA to all matching modules anywhere in the model."""
    lora_params = []
    n_replaced = 0

    for name, mod in list(model.named_modules()):
        if any(t in name for t in target_modules) and isinstance(mod, nn.Linear):
            # Navigate to parent and replace
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            lora_mod = LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
            setattr(parent, parts[-1], lora_mod)
            lora_params.extend([lora_mod.lora_A, lora_mod.lora_B])
            n_replaced += 1

    print(f"  Applied LoRA to {n_replaced} modules (fallback search)")
    return lora_params


# ============================================================
#  Load data
# ============================================================
print("=" * 60)
print("  LoRA Fine-tuning Qwen3.5 with Extended Vocab")
print("=" * 60)

data_dir = Path(args.data_dir)
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

# Load config
with open(data_dir / "config.json") as f:
    data_config = json.load(f)
print(f"  Data config: {data_config}")

# Load memmap data
train_idx = json.loads((data_dir / "train_data.idx").read_text())
val_idx = json.loads((data_dir / "val_data.idx").read_text())
n_train = train_idx["n_seqs"]
n_val = val_idx["n_seqs"]
seq_len_data = train_idx["seq_len"]

train_data = np.memmap(str(data_dir / "train_data.bin"), dtype=np.int32,
                        mode="r", shape=(n_train, seq_len_data))
val_data = np.memmap(str(data_dir / "val_data.bin"), dtype=np.int32,
                      mode="r", shape=(n_val, seq_len_data))
print(f"  Train: {n_train} seqs, Val: {n_val} seqs, seq_len={seq_len_data}")


# ============================================================
#  Load model + tokenizer
# ============================================================
print("\n[1] Loading Qwen model...")
tokenizer = AutoTokenizer.from_pretrained(str(data_dir / "tokenizer_extended"))
print(f"  Extended tokenizer: vocab_size={len(tokenizer)}")

model = AutoModelForCausalLM.from_pretrained(
    args.qwen_dir,
    torch_dtype=torch.bfloat16,
    device_map=device,
    attn_implementation="sdpa",
)

# Resize embeddings for extended vocab
model.resize_token_embeddings(len(tokenizer))
print(f"  Resized embeddings to {len(tokenizer)}")

# Initialize new token embeddings from oov_info.json
oov_info_path = data_dir / "oov_info.json"
if oov_info_path.exists():
    oov_info = json.loads(oov_info_path.read_text(encoding="utf-8"))
    orig_vocab = oov_info["original_vocab_size"]
    hidden_size = oov_info["hidden_size"]

    # Get embedding layer
    if hasattr(model, 'model'):
        embed_layer = model.model.get_input_embeddings()
    else:
        embed_layer = model.get_input_embeddings()

    with torch.no_grad():
        for oov_word, emb_list in oov_info["oov_embeddings"].items():
            new_id = tokenizer.convert_tokens_to_ids(oov_word)
            if new_id >= orig_vocab:
                emb_tensor = torch.tensor(emb_list, dtype=torch.bfloat16, device=device)
                embed_layer.weight.data[new_id] = emb_tensor

    # Also handle tied lm_head
    if model.config.text_config.get("tie_word_embeddings", False) if hasattr(model.config, 'text_config') else model.config.tie_word_embeddings:
        print("  Copying new embeddings to tied lm_head")
        lm_head = model.get_output_embeddings()
        if lm_head is not None:
            with torch.no_grad():
                lm_head.weight.data[orig_vocab:] = embed_layer.weight.data[orig_vocab:]

    print(f"  Initialized {len(oov_info['oov_words'])} OOV embeddings")
else:
    print("  [WARNING] No oov_info.json found, new tokens have random embeddings")


# ============================================================
#  Apply LoRA
# ============================================================
print("\n[2] Applying LoRA...")
target_modules = args.lora_target.split(",")
lora_params = apply_lora_to_model(
    model, target_modules,
    rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout,
)

# Count trainable params
trainable_params = []
for name, param in model.named_parameters():
    if param.requires_grad:
        trainable_params.append(param)

n_trainable = sum(p.numel() for p in trainable_params)
n_total = sum(p.numel() for p in model.parameters())
print(f"  Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.2f}%)")

# Enable gradient checkpointing
if hasattr(model, 'gradient_checkpointing_enable'):
    model.gradient_checkpointing_enable()
    print("  Gradient checkpointing enabled")
elif hasattr(model, 'model') and hasattr(model.model, 'gradient_checkpointing_enable'):
    model.model.gradient_checkpointing_enable()
    print("  Gradient checkpointing enabled (via model.model)")


# ============================================================
#  Optimizer
# ============================================================
optimizer = torch.optim.AdamW(
    trainable_params,
    lr=args.lr,
    betas=(0.9, 0.95),
    weight_decay=args.weight_decay,
)

# LR scheduler: warmup + cosine decay
def get_lr(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(args.steps - args.warmup, 1)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))

scaler = torch.amp.GradScaler("cuda", enabled=False)  # BF16 doesn't need scaler


# ============================================================
#  Save/Load helpers
# ============================================================
def save_lora(model, path, tokenizer, step, val_loss, tag):
    """Save LoRA weights + new embeddings."""
    state = {"step": step, "val_loss": val_loss, "tag": tag}

    # Collect LoRA weights
    lora_state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            lora_state[name + ".lora_A"] = mod.lora_A.data.cpu()
            lora_state[name + ".lora_B"] = mod.lora_B.data.cpu()

    state["lora"] = lora_state

    # Collect new embedding rows (beyond original vocab)
    oov_info_path = data_dir / "oov_info.json"
    if oov_info_path.exists():
        oov_info = json.loads(oov_info_path.read_text(encoding="utf-8"))
        orig_vocab = oov_info["original_vocab_size"]
        embed_layer = model.model.get_input_embeddings() if hasattr(model, 'model') else model.get_input_embeddings()
        state["new_embeddings"] = embed_layer.weight.data[orig_vocab:].cpu()
        state["original_vocab_size"] = orig_vocab

    torch.save(state, path)
    print(f"  [ckpt] saved {path.name} (step={step}, {len(lora_state)} LoRA tensors)")


# ============================================================
#  Training loop
# ============================================================
print(f"\n[3] Training: steps={args.steps}, batch={args.batch}, "
      f"accum={args.grad_accum}, lr={args.lr}")
print(f"    LoRA rank={args.lora_rank}, alpha={args.lora_alpha}")
print(f"    Effective batch size: {args.batch * args.grad_accum}")

best_val_loss = float("inf")
step = 0
epoch_loss = 0.0
epoch_n = 0
t0 = torch.cuda.Event(enable_timing=True)
t1 = torch.cuda.Event(enable_timing=True)

# Random index generator
rng = np.random.default_rng(42)

for step in range(1, args.steps + 1):
    model.train()

    # Update LR
    lr = get_lr(step - 1)
    for pg in optimizer.param_groups:
        pg['lr'] = lr

    # Gradient accumulation
    accum_loss = 0.0
    optimizer.zero_grad()

    for micro in range(args.grad_accum):
        # Sample batch
        indices = rng.choice(n_train, size=args.batch, replace=False)
        batch_np = train_data[indices]  # [batch, seq_len]
        input_ids = torch.from_numpy(batch_np).long().to(device)

        # Shift for next-token prediction
        # input_ids[:, :-1] → predict input_ids[:, 1:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids[:, :-1])
            logits = outputs.logits  # [batch, seq_len-1, vocab]

            # Flatten
            shift_logits = logits.reshape(-1, logits.size(-1))
            shift_labels = input_ids[:, 1:].reshape(-1)

            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        # Scale for accumulation
        (loss / args.grad_accum).backward()
        accum_loss += loss.item()

    # Gradient clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)

    # Optimizer step
    optimizer.step()
    optimizer.zero_grad()

    epoch_loss += accum_loss
    epoch_n += 1

    # Logging
    if step % args.log_every == 0:
        avg_loss = epoch_loss / epoch_n
        ppl = math.exp(min(avg_loss, 20))
        vram = torch.cuda.max_memory_allocated() / 1024**3
        print(f"  step {step:5d}/{args.steps}  loss={avg_loss:.4f}  ppl={ppl:.2f}  "
              f"grad={grad_norm:.2f}  lr={lr:.2e}  vram={vram:.1f}G")
        epoch_loss = 0.0
        epoch_n = 0

    # Evaluation
    if step % args.eval_every == 0:
        model.eval()
        val_losses = []
        n_eval_batches = min(50, n_val // args.batch)

        with torch.no_grad():
            for ei in range(n_eval_batches):
                eval_indices = np.arange(ei * args.batch, (ei + 1) * args.batch) % n_val
                eval_batch = val_data[eval_indices]
                eval_ids = torch.from_numpy(eval_batch).long().to(device)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(input_ids=eval_ids[:, :-1])
                    logits = outputs.logits
                    shift_logits = logits.reshape(-1, logits.size(-1))
                    shift_labels = eval_ids[:, 1:].reshape(-1)
                    loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
                val_losses.append(loss.item())

        val_loss = np.mean(val_losses)
        val_ppl = math.exp(min(val_loss, 20))
        print(f"  [eval] step {step}  val_loss={val_loss:.4f}  val_ppl={val_ppl:.2f}  "
              f"best={best_val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save best
            save_lora(model, output_dir / "lora_best.pt", tokenizer, step, val_loss, "best")
            print(f"  ★ New best! val_loss={val_loss:.4f}")

        model.train()

    # Checkpoint
    if step % args.ckpt_every == 0:
        save_lora(model, output_dir / f"lora_step{step}.pt", tokenizer, step,
                  epoch_loss / max(epoch_n, 1), f"step{step}")

# Save final
save_lora(model, output_dir / "lora_final.pt", tokenizer, args.steps,
          epoch_loss / max(epoch_n, 1), "final")

print("\n" + "=" * 60)
print(f"  Done! best_val_loss={best_val_loss:.4f}")
print(f"  Output: {output_dir}")
print("=" * 60)


