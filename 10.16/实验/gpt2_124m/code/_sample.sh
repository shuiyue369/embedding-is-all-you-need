#!/bin/bash
# 采样：用当前检查点生成几段文本
set -u
cd /root/exp/code
CUDA_VISIBLE_DEVICES=1 python3 - <<'EOF'
import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build

ck = torch.load("/root/exp/ckpt/r4rn_full.pt", map_location="cpu", weights_only=False)
rg = float(ck.get("args", {}).get("row_norm", 0.0) or 0.0)
m = build(r=ck["r"], row_gamma=rg).to("cuda").eval()
m.load_state_dict(ck["model"], strict=False)
print(f"  检查点 step {ck.get('step')}  best {round(float(ck.get('best',0)),4)}  r={ck['r']}  γ={rg}")

try:
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    enc, dec = (lambda s: tok(s)["input_ids"]), (lambda ids: tok.decode(ids))
except Exception as e:
    print("  tokenizer 加载失败:", e); raise SystemExit

@torch.no_grad()
def gen(prompt, n=60, temp=0.8, topk=50, seed=0):
    torch.manual_seed(seed)
    ids = enc(prompt)
    x = torch.tensor([ids], device="cuda")
    for _ in range(n):
        lg = m.logits(x[:, -1024:])[:, -1, :] / temp
        if topk:
            v, _ = torch.topk(lg, topk)
            lg[lg < v[:, [-1]]] = -float("inf")
        p = F.softmax(lg, dim=-1)
        nxt = torch.multinomial(p, 1)
        x = torch.cat([x, nxt], dim=1)
    return dec(x[0].tolist())

prompts = [
    "The capital of France is",
    "In 2024, the most important development in artificial intelligence was",
    "Once upon a time, there was a small robot who",
    "The quick brown fox",
    "def fibonacci(n):",
]
for i, p in enumerate(prompts):
    out = gen(p, n=55, temp=0.8, topk=50, seed=100 + i)
    print()
    print(f"  [{i+1}] 提示：{p}")
    print(f"      {out[len(p):].strip()[:260]}")
EOF
