"""
test_qwen_load — 测试 Qwen 模型加载方式
=============================================
测试 Qwen3_5ForConditionalGeneration 能否用于 PPL 计算。
必须加载到 CPU。
"""
import torch
import time

QWEN_DIR = "models/qwen"

print("=" * 60)
print("  Qwen 模型加载测试")
print("=" * 60)

# 1. 加载 tokenizer
print("\n[1] 加载 tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(QWEN_DIR)
print(f"  vocab_size = {tokenizer.vocab_size}")
print(f"  tokenizer type = {type(tokenizer).__name__}")

# 2. 尝试 AutoModelForCausalLM
print("\n[2] 尝试 AutoModelForCausalLM...")
from transformers import AutoModelForCausalLM
try:
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_DIR,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    print(f"  成功! 耗时 {time.time()-t0:.1f}s")
    print(f"  model type = {type(model).__name__}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params = {n_params/1e9:.2f}B")
    
    # 测试 PPL 计算
    print("\n[3] 测试 PPL 计算...")
    text = "Hello, this is a test sentence for perplexity computation."
    ids = tokenizer.encode(text, add_special_tokens=False)
    input_ids = torch.tensor([ids], dtype=torch.long)
    print(f"  input_ids shape = {input_ids.shape}")
    
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits
    print(f"  logits shape = {logits.shape}")
    
    # 计算 PPL
    import torch.nn.functional as F
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    ppl = loss.exp().item()
    print(f"  PPL = {ppl:.2f}")
    print("\n✅ AutoModelForCausalLM 可用!")
    
except Exception as e:
    print(f"  ❌ AutoModelForCausalLM 失败: {e}")
    
    # 3. 尝试 trust_remote_code
    print("\n[2b] 尝试 trust_remote_code=True...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            QWEN_DIR,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        print(f"  成功! model type = {type(model).__name__}")
    except Exception as e2:
        print(f"  ❌ trust_remote_code 也失败: {e2}")
        
        # 4. 尝试直接加载 Qwen3_5ForConditionalGeneration
        print("\n[2c] 尝试直接加载 Qwen3_5ForConditionalGeneration...")
        try:
            from transformers import AutoModel
            full_model = AutoModel.from_pretrained(
                QWEN_DIR,
                torch_dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
            print(f"  full model type = {type(full_model).__name__}")
            # 列出属性
            attrs = [a for a in dir(full_model) if not a.startswith('_')]
            model_attrs = [a for a in attrs if 'model' in a.lower() or 'lm' in a.lower() or 'language' in a.lower()]
            print(f"  model-related attrs = {model_attrs}")
        except Exception as e3:
            print(f"  ❌ 全部失败: {e3}")

# 5. 测试 Qwen vocab 查询 (用于 OOV 检测)
print("\n[4] 测试 vocab 查询...")
test_texts = ["Hello", " the", "ing", "xyz", "你好", "un"]
for t in test_texts:
    ids = tokenizer.encode(t, add_special_tokens=False)
    is_single = len(ids) == 1
    print(f"  '{t}' → {ids} ({'IV' if is_single else 'OOV→BPE'})")

print("\n" + "=" * 60)
print("  测试完成")
print("=" * 60)