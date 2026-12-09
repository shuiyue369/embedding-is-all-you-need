"""在同一批验证窗口上评估 OpenAI 官方 GPT-2 124M，并用同样参数采样。"""
import sys, os
sys.path.insert(0, "/root/exp/code")
import numpy as np
import torch

from train_gpt2 import Shards, val_batches

VAL = "/root/data/fineweb10B/fineweb_val_000000.bin"
PROMPTS = [
    "The history of the Roman Empire spans more than a thousand years, beginning with the founding of the city of Rome on",
    "In 1969, NASA's Apollo 11 mission achieved the first crewed landing on the Moon, and the world watched in awe as two",
    "A large language model is trained on a massive corpus of text in order to predict the next token in a sequence, which",
    "The recipe for a classic French omelette requires three eggs, butter, salt, and a heavy skillet, along with a little",
    "During the Second World War, the development of radar technology fundamentally changed the nature of air defense and",
]

def main():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    dev = "cuda"
    torch.manual_seed(1234)

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"  OpenAI GPT-2 124M: 参数 {n:,}")

    # --- 与训练代码完全相同的验证窗口 ---
    val = Shards([VAL])
    vb = val_batches(1337, val)          # seed 与训练一致
    model = model.half()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for x, y in vb:
            x = x.to(dev); y = y.to(dev)
            for j in range(0, x.shape[0], 2):
                xs, ys = x[j:j+2], y[j:j+2]
                lg = model(input_ids=xs).logits.float()
                ls = torch.nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]), ys.reshape(-1), reduction="sum")
                tot += float(ls); cnt += ys.numel()
            torch.cuda.empty_cache()
    print(f"  官方 GPT-2 124M 在同一批 {cnt:,} 个 token 上：val loss {tot/cnt:.4f}  ppl {np.exp(tot/cnt):.2f}")

    # --- 同样参数采样 ---
    for i, p in enumerate(PROMPTS, 1):
        ids = tok.encode(p)
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            for _ in range(120):
                lg = model(x[:, -1024:]).logits[:, -1, :].float() / 0.85
                v, _ = torch.topk(lg, 40)
                lg[lg < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(torch.softmax(lg, dim=-1), 1)
                x = torch.cat([x, nxt], dim=1)
        print(f"\n  ── 官方 GPT-2 样本 {i}  提示词 {len(ids)} tok ──")
        print(f"  {tok.decode(x[0].tolist())}\n")

if __name__ == "__main__":
    main()
