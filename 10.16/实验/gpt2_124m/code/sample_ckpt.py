"""从指定检查点采样。5 条提示词，每条提示词 >= 15 token（会打印实际 token 数）。"""
import sys, os, json, time
sys.path.insert(0, "/root/exp/code")
import torch
import tiktoken
from gpt2_matrix import build

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sample_ckpt.pt"
N_NEW = int(sys.argv[2]) if len(sys.argv) > 2 else 120
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1234

PROMPTS = [
    "The history of the Roman Empire spans more than a thousand years, beginning with the founding of the city of Rome on",
    "In 1969, NASA's Apollo 11 mission achieved the first crewed landing on the Moon, and the world watched in awe as two",
    "A large language model is trained on a massive corpus of text in order to predict the next token in a sequence, which",
    "The recipe for a classic French omelette requires three eggs, butter, salt, and a heavy skillet, along with a little",
    "During the Second World War, the development of radar technology fundamentally changed the nature of air defense and",
]

def main():
    dev = "cuda"
    torch.manual_seed(SEED)
    enc = tiktoken.get_encoding("gpt2")

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    step = ck.get("step")
    best = ck.get("best")
    sd = ck["model"] if "model" in ck else ck
    print(f"  检查点: {os.path.basename(CKPT)}  step={step}  best_val={best if best is None else round(float(best),5)}")

    m = build(r=4, row_std=0.02, extra=True, row_gamma=0.3).to(dev).eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"  载入: missing={len(missing)} unexpected={len(unexpected)}  参数={m.n_params():,}")

    for i, p in enumerate(PROMPTS, 1):
        ids = enc.encode(p)
        ntok = len(ids)
        flag = "OK" if ntok >= 15 else "太短!"
        x = torch.tensor([ids], device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(N_NEW):
                lg = m.logits(x[:, -1024:])[:, -1, :].float()
                lg = lg / 0.85
                v, _ = torch.topk(lg, 40)
                lg[lg < v[:, [-1]]] = -float("inf")
                probs = torch.softmax(lg, dim=-1)
                nxt = torch.multinomial(probs, 1)
                x = torch.cat([x, nxt], dim=1)
        out = enc.decode(x[0].tolist())
        print(f"\n  ── 样本 {i}  提示词 {ntok} tok [{flag}] ──")
        print(f"  {out}\n")

if __name__ == "__main__":
    main()
